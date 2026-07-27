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
(src/agent/fusion.py) when the text search's own reranker signals a weak top
match -- this was built in an earlier pass but never actually wired in here,
so it never ran. Additive and best-effort: a failure here never blocks the
text answer.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from agno.knowledge.knowledge import Knowledge
from agno.media import Image
from agno.tools.function import ToolResult

from src.agent.fusion import rrf_fuse, search_figure_embeddings, should_fuse_image_index
from src.db import get_connection
from src.ingestion.image_embedder import embed_query_text
from src.ingestion.object_store import get_crop_bytes

logger = logging.getLogger(__name__)

# How many extra figures the image-similarity fallback may attach on top of
# whatever the text search already found.
MAX_FUSED_FIGURES = 2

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


def create_search_manual_tool(knowledge: Knowledge):
    """Returns a `search_manual` tool function bound to `knowledge` via
    closure -- avoids constructing a new Knowledge/PgVector instance on
    every tool call, matching how `build_agent()` already owns one shared
    instance."""

    def search_manual(query: str) -> ToolResult:
        """Search the manual's knowledge base for relevant procedure/section
        text. Returns matched text plus, when a retrieved chunk references a
        figure, the actual figure image so it can be shown alongside the
        answer.

        Args:
            query: The query to search for.
        """
        docs = knowledge.search(query=query)
        text_content = json.dumps([{"content": _cap_content_length(d.content), "meta_data": d.meta_data} for d in docs])

        images = []
        seen_figure_ids: set[str] = set()

        def _attach(manual_id: str, figure_number: str) -> None:
            figure = get_figure(manual_id=manual_id, figure_number=figure_number)
            if figure is None or not figure.crop_object_key or figure.figure_id in seen_figure_ids:
                return
            seen_figure_ids.add(figure.figure_id)
            try:
                crop_bytes = get_crop_bytes(figure.crop_object_key)
            except Exception:
                # Image grounding is additive to the text answer -- a MinIO
                # hiccup should never fail the whole search.
                return
            images.append(Image(content=crop_bytes, id=figure.figure_id))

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
        try:
            if docs and should_fuse_image_index(docs):
                manual_id = (docs[0].meta_data or {}).get("manual_id")
                if manual_id:
                    query_embedding = embed_query_text(query)
                    with get_connection() as conn:
                        image_figure_ids = search_figure_embeddings(conn, manual_id, query_embedding)
                    for figure_number in rrf_fuse(docs, image_figure_ids)[:MAX_FUSED_FIGURES]:
                        _attach(manual_id, figure_number)
        except Exception:
            logger.warning("Image-fusion fallback failed for query=%r, continuing text-only.", query, exc_info=True)

        return ToolResult(content=text_content, images=images or None)

    return search_manual
