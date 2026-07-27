"""Custom knowledge-search tool that carries images (spec
docs/phase2_reranking_and_grounded_images_spec.md section 7.1).

Agno's default `search_knowledge_base` tool (auto-registered by
`Agent(search_knowledge=True)`) returns a plain string -- it has no path for
attaching images. This tool wraps the same `Knowledge.search()` call the
default tool uses, but returns a `ToolResult` with the actual figure crop
image attached whenever a retrieved chunk references one, so both the
reasoning model and (after `_attach_ui_image_urls` in app.py rehydrates
them) the Agent UI have something real to work with.

Images are attached as raw bytes (`Image(content=...)`), not a presigned
URL -- a vision-capable model provider (e.g. Google AI Studio, via
OpenRouter) fetches image URLs server-side, and refuses to fetch a
localhost-only MinIO URL ("Cannot fetch from private/localhost URLs",
confirmed live). Inline bytes need no such fetch. `agno.media.Image`
enforces exactly one of url/filepath/content, so a *separate* pass
(`_attach_ui_image_urls`, src/agent/app.py) swaps these bytes for a real
presigned URL before the answer reaches the UI, which needs a fetchable
`url`, not embedded bytes.

Output format is deliberately identical to the default tool's JSON dump of
`{"content", "meta_data"}` dicts, so `verify_citation()`
(src/agent/verification.py) keeps working unchanged -- it only cares that
the tool name contains "search" and that the result is that same JSON shape.

Also falls back to the figure_embeddings image-similarity index
(src/agent/fusion.py) whenever the top text result doesn't already carry a
confident figure reference of its own (see fusion.should_fuse_image_index) --
generalized beyond "only when the reranker score is low" after that
threshold alone was found, live, to still miss a real figure whenever a
confidently-ranked prose chunk with no figure_number outranked it (the
common shape for a textbook's conceptual figures). Additive and best-effort:
a failure here never blocks the text answer.

**Per-run state, not per-call state.** `search_manual` is one Python closure
shared for the lifetime of the Agent (`create_search_manual_tool` runs once
in `build_agent()`), but a single `agent.run()` frequently calls it many
times -- the model reformulating a query it isn't finding an answer for, or
searching once per step of a multi-figure procedure (both are normal, see
`_dedupe_images` in app.py). Found live: because the old per-call-local
`seen_figure_ids`/image list were reinitialized fresh on every call, the
exact same figure crop got re-fetched and re-attached as fresh inline bytes
on every one of 7 near-duplicate searches in a single turn -- 2.5MB of raw
image bytes sent to the model 7 times over in one turn, which is what
actually exhausted gemini-3.6-flash's mandatory reasoning budget and
produced an empty answer (the `MAX_CHUNK_CONTENT_CHARS` fix below caps text
per chunk, but did nothing about images, and the fusion fallback has no
built-in cap of its own -- confirmed live that a hard cosine-distance cutoff
does NOT reliably separate "genuinely relevant" from "merely nearest
available" at this corpus size, so bounding *volume* rather than trying to
threshold *relevance* is the fix that's actually robust). Both `_attach`'s
dedup set and the fusion budget below are now keyed by `run_context.run_id`
(an Agno-injected parameter, excluded from the tool's exposed schema) so
they persist across every call within one run, and are reset for the next
one -- not per-call (too narrow, this bug), not for the agent's whole
process lifetime (too broad, would wrongly suppress a legitimately relevant
repeat figure in an unrelated later conversation).
"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from dataclasses import dataclass, field

from agno.knowledge.knowledge import Knowledge
from agno.media import Image
from agno.run import RunContext
from agno.tools.function import ToolResult

from src.agent.fusion import rrf_fuse, search_figure_embeddings, should_fuse_image_index
from src.db import get_connection
from src.ingestion.image_embedder import embed_query_text
from src.ingestion.object_store import get_crop_bytes

logger = logging.getLogger(__name__)

# How many extra figures the image-similarity fallback may attach in a
# single tool call, on top of whatever the text search already found.
MAX_FUSED_FIGURES = 2

# How many DISTINCT figures the image-similarity fallback may attach across
# a WHOLE run (every search_manual call the model makes for one question) --
# separate from MAX_FUSED_FIGURES above, which only bounds one call. Without
# this, a model that reformulates the same unanswerable query repeatedly
# (found live: 7 near-duplicate searches for content that simply isn't in
# the ingested page range) triggers the fallback on every single call, each
# one pulling in more "nearest available" figures that were never actually
# relevant -- see the module docstring for why a distance threshold alone
# isn't a reliable enough signal to gate this instead. Direct figure_number
# matches from the text search itself are NOT capped here -- those are
# confirmed-relevant (the retrieval engine says this chunk IS about this
# figure), only the best-effort visual-similarity fallback is rationed.
MAX_FUSED_FIGURES_PER_RUN = 3

# Bounds memory in the long-lived `search_manual` closure (one process serves
# many runs over the agent's lifetime) by evicting the oldest run's state
# once this many distinct runs have touched it.
MAX_TRACKED_RUNS = 128

# Found live: a single large table chunk (a multi-page spec table, thousands
# of characters) fed into a later conversation turn -- stacked on top of
# num_history_runs context and gemini-3.6-flash's MANDATORY reasoning --
# exhausted the whole shared max_tokens budget on reasoning alone, leaving
# zero tokens for visible content. The run reports COMPLETED with empty
# content, so nothing renders and the UI just sits on its loading state
# forever with no error anywhere. Rule 6 in instructions.py already asks the
# model not to reproduce a whole table in its ANSWER, but that does nothing
# to stop an oversized chunk from entering context and eating the reasoning
# budget in the first place -- capped at the source instead, per chunk.
MAX_CHUNK_CONTENT_CHARS = 3000


def _cap_content_length(content: str, limit: int = MAX_CHUNK_CONTENT_CHARS) -> str:
    if len(content) <= limit:
        return content
    omitted = len(content) - limit
    return f"{content[:limit]}\n... [{omitted} more characters omitted -- ask a narrower question to see the rest]"


@dataclass
class FigureRecord:
    figure_id: str
    crop_object_key: str | None


def get_figure(manual_id: str, figure_number: str) -> FigureRecord | None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT figure_id, crop_object_key FROM figures WHERE manual_id = %s AND figure_number = %s",
            (manual_id, figure_number),
        )
        row = cur.fetchone()
        return FigureRecord(figure_id=row[0], crop_object_key=row[1]) if row else None


def get_figure_by_id(figure_id: str) -> FigureRecord | None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT figure_id, crop_object_key FROM figures WHERE figure_id = %s", (figure_id,))
        row = cur.fetchone()
        return FigureRecord(figure_id=row[0], crop_object_key=row[1]) if row else None


@dataclass
class _RunState:
    """Everything that must persist across every `search_manual` call within
    ONE `agent.run()`, keyed by `run_context.run_id` -- see the module
    docstring for why per-call-local state caused real, live duplicate-image
    resends."""

    seen_figure_ids: set[str] = field(default_factory=set)
    fused_count: int = 0


def create_search_manual_tool(knowledge: Knowledge):
    """Returns a `search_manual` tool function bound to `knowledge` via
    closure -- avoids constructing a new Knowledge/PgVector instance on
    every tool call, matching how `build_agent()` already owns one shared
    instance."""

    run_states: "OrderedDict[str, _RunState]" = OrderedDict()

    def _state_for(run_id: str) -> _RunState:
        if run_id not in run_states:
            if len(run_states) >= MAX_TRACKED_RUNS:
                run_states.popitem(last=False)
            run_states[run_id] = _RunState()
        run_states.move_to_end(run_id)
        return run_states[run_id]

    def search_manual(query: str, run_context: RunContext) -> ToolResult:
        """Search the manual's knowledge base for relevant procedure/section
        text. Returns matched text plus, when a retrieved chunk references a
        figure, the actual figure image so it can be shown alongside the
        answer.

        Args:
            query: The query to search for.
        """
        state = _state_for(run_context.run_id)
        docs = knowledge.search(query=query)
        docs_payload = [{"content": _cap_content_length(d.content), "meta_data": d.meta_data} for d in docs]

        images = []
        attached_figure_numbers: set[str] = set()

        def _attach(manual_id: str, figure_number: str) -> bool:
            figure = get_figure(manual_id=manual_id, figure_number=figure_number)
            if figure is None or not figure.crop_object_key or figure.figure_id in state.seen_figure_ids:
                return False
            state.seen_figure_ids.add(figure.figure_id)
            try:
                crop_bytes = get_crop_bytes(figure.crop_object_key)
            except Exception:
                # Image grounding is additive to the text answer -- a MinIO
                # hiccup should never fail the whole search.
                return False
            images.append(Image(content=crop_bytes, id=figure.figure_id))
            attached_figure_numbers.add(figure_number)
            return True

        for doc in docs:
            meta = doc.meta_data or {}
            figure_number = meta.get("figure_number")
            manual_id = meta.get("manual_id")
            if figure_number and manual_id:
                _attach(manual_id, figure_number)

        # Text search sometimes ranks a prose/body chunk above the figure
        # that actually illustrates the answer (the figure's VLM description
        # doesn't share much vocabulary with the surrounding text, worse for
        # a textbook's activity write-ups than a repair manual's numbered
        # steps) -- when the reranker itself is signaling a weak top match,
        # fall back to the parallel image-embedding index and fuse it in.
        # Additive only: wrapped so nothing here can fail the text answer,
        # including `should_fuse_image_index` itself (older/fake Document
        # stand-ins used in tests may not carry a `reranking_score` field).
        # Skips the (costly, and per the module docstring not reliably
        # relevance-separating) lookup entirely once this run has already
        # fused its budget -- not just discarding extra results afterward.
        try:
            if state.fused_count < MAX_FUSED_FIGURES_PER_RUN and docs and should_fuse_image_index(docs):
                manual_id = (docs[0].meta_data or {}).get("manual_id")
                if manual_id:
                    query_embedding = embed_query_text(query)
                    with get_connection() as conn:
                        image_figure_ids = search_figure_embeddings(conn, manual_id, query_embedding)
                    call_budget = min(MAX_FUSED_FIGURES, MAX_FUSED_FIGURES_PER_RUN - state.fused_count)
                    for figure_number in rrf_fuse(docs, image_figure_ids)[:call_budget]:
                        if _attach(manual_id, figure_number):
                            state.fused_count += 1
        except Exception:
            logger.warning("Image-fusion fallback failed for query=%r, continuing text-only.", query, exc_info=True)

        if attached_figure_numbers:
            # The citation-gate marker (`[FIG:<figure_number>]`, instructions.py
            # rule 2) is a standing rule the model has to remember unprompted
            # on every turn -- reliable for a repair-manual persona where
            # "show the diagram" is the default shape of a question, much
            # less reliable for e.g. a tutor persona answering a concept
            # question where a figure is genuinely useful but not obviously
            # what the question is "about." Found live: a correctly-attached,
            # correctly-relevant textbook figure got silently stripped by
            # verify_image_grounding() because the model never emitted the
            # marker, not because the image was wrong. Making the nudge
            # content-driven (only appears when this call actually attached
            # an image) instead of a standing instruction makes it far more
            # likely to survive regardless of persona/domain.
            docs_payload.append(
                {
                    "content": (
                        "[SYSTEM NOTE: figure(s) "
                        f"{', '.join(sorted(attached_figure_numbers))} were retrieved as image(s) "
                        "alongside this text. If your answer uses any of this content, you MUST "
                        f"include the literal marker [FIG:{sorted(attached_figure_numbers)[0]}] "
                        "(one per figure relied on) as instructed -- do not omit it just because "
                        "the content you're citing reads as ordinary text rather than the figure itself.]"
                    ),
                    "meta_data": {"chunk_type": "system_note"},
                }
            )

        return ToolResult(content=json.dumps(docs_payload), images=images or None)

    return search_manual
