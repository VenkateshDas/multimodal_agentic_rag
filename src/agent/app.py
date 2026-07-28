"""Agent + retry-on-gate-failure wiring (spec sections 6.1 and 6.3)."""

from __future__ import annotations

import os

from agno.agent import Agent
from agno.db.postgres import PostgresDb
from agno.media import Image
from agno.models.openrouter import OpenRouter
from agno.run.agent import RunOutput

from src.agent.collections import DEFAULT_COLLECTION_ID, get_collection
from src.agent.instructions import build_citation_system_prompt
from src.agent.knowledge import get_knowledge
from src.agent.structure import create_document_outline_tool
from src.agent.tools import create_search_manual_tool, get_figure_by_id
from src.agent.verification import (
    VerificationResult,
    extract_figure_numbers_from_citation_block,
    verify_citation,
    verify_image_grounding,
)
from src.ingestion.object_store import presign_crop_url

REASONING_MODEL_ID = os.environ.get("REASONING_MODEL_ID", "google/gemini-3.5-flash-lite")

# Exported because the UI shows "n/LIMIT searches" while a run is in flight.
# It was hardcoded as 6 in StatusPill.tsx, so raising the limit here silently
# left the pill counting against the old number -- and it is the kind of
# duplicate that only ever gets noticed by someone watching a run tick past
# what the UI claims is the maximum. See build_agent() for why this value.
TOOL_CALL_LIMIT = 12

RETRY_CORRECTION_PROMPT = (
    "Your previous answer's citation didn't match the retrieved text, or was missing a "
    "'Verbatim source:' section. Try again: search the knowledge base if you haven't, "
    "then answer using an EXACT verbatim quote from the retrieved chunk in the "
    "'Verbatim source:' section."
)

DEGRADED_ANSWER_TEMPLATE = (
    "I found related information but can't confirm an exact match to the manual text -- "
    "here's what I found, please verify against the manual directly:\n\n{content}"
)


def build_agent(db_url: str, collection_id: str = DEFAULT_COLLECTION_ID) -> Agent:
    collection = get_collection(collection_id)
    knowledge = get_knowledge(table_name=collection.table_name, content_language=collection.content_language)
    return Agent(
        id=collection.agent_id,
        name=collection.agent_name,
        description=collection.description,
        model=OpenRouter(
            id=REASONING_MODEL_ID,
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            # OpenRouter's default max_tokens is 1024 (agno.models.openrouter.OpenRouter) --
            # far too small once a retrieved chunk is a large table (e.g. Table 1-3, 43 rows).
            # The model would run out of budget mid-answer and visibly cut off (see the
            # "continue you stopped" / "Part 1 --" failure mode). Raised well above the
            # largest observed chunk + citation block + prose.
            max_tokens=8000,
            # gemini-3.5-flash-lite makes reasoning mandatory, same as gemini-3.6-flash
            # before it -- extra_body={"reasoning": {"enabled": False}} (which worked for
            # GLM-5.2) gets a hard 400 "Reasoning is mandatory for this endpoint and
            # cannot be disabled" (confirmed live against this model specifically).
            # exclude=False keeps the reasoning text in the response (as
            # response_message.reasoning, separate from `content`, so it doesn't
            # corrupt the citation-gate text) -- surfaced to the Agent UI's
            # thinking/reasoning panel via RunOutput.reasoning_content.
            extra_body={
                "reasoning": {"exclude": False},
                # OpenRouter only reports usage.cost when the request asks for
                # it; agno maps that straight onto metrics.cost
                # (agno/models/openai/chat.py), which is what the UI's session
                # token/cost footer reads. Without this the footer can only
                # show token counts.
                "usage": {"include": True},
            },
        ),
        db=PostgresDb(db_url=db_url),
        knowledge=knowledge,
        # Agno's default search_knowledge_base tool only returns plain text --
        # it has no path for attaching images (spec phase2_reranking_and_grounded_images_spec.md
        # section 7.1). Disable it and register our own, which returns the
        # same text shape plus the figure crop image when a retrieved chunk
        # references one.
        search_knowledge=False,
        # NOTE on Agent UI's "Reasoning" panel: it only ever renders
        # extra_data.reasoning_steps (agent-ui/.../Messages.tsx), which Agno
        # populates specifically from ReasoningTools' `think`/`analyze` tool
        # calls (agent/_response.py update_reasoning_content_from_tool_call)
        # -- NOT from the raw provider `reasoning_content` string the model
        # returns (reasoning.exclude on the model's extra_body has zero
        # effect on the UI). ReasoningTools was tried here and REVERTED
        # while gemini-3.6-flash was the active REASONING_MODEL_ID:
        # gemini-3.6-flash is a Gemini 3-family model, and Gemini 3 +
        # OpenRouter has an active, widely-reported upstream bug where the
        # model's required "thought_signature" isn't preserved across
        # multiple sequential tool-calling turns -- exactly what
        # ReasoningTools' think/analyze/search sequence forces every turn.
        # It degrades into emitting a garbled pseudo function-call as
        # literal text ("subcall:default_api:search_manual{...}") instead of
        # a real tool call, confirmed live and matching reports across
        # several unrelated projects (Roo-Code #10307, lobehub #10986,
        # Cherry Studio #11418, continuedev #8980) as of 2026-07-26.
        # REASONING_MODEL_ID has since changed to gemini-3.5-flash-lite --
        # this specific thought_signature bug has NOT been re-verified
        # against it (it may or may not be Gemini-3-family / affected). Do
        # not re-add ReasoningTools (or anything else that forces
        # multi-turn tool calling) without checking this live first.
        tools=[
            create_search_manual_tool(knowledge),
            # Structural questions ("what is the last chapter?") have no
            # answer in the text -- no chunk says it is the last one -- so
            # search alone can only guess, and did (see src/agent/structure.py).
            create_document_outline_tool(collection.table_name, collection.citation_label),
        ],
        # Found live: asked a two-part question about content outside the
        # ingested page range, the model reformulated and re-searched 7
        # times in one turn (rule 1's "always search, even if you think you
        # already did" has no built-in stopping condition) -- each call's
        # retrieved text + attached images stacked into one turn's context
        # until the reasoning model's mandatory reasoning (see extra_body
        # note above -- true of every reasoning model tried on this project
        # so far) exhausted the whole max_tokens budget and produced an
        # empty answer. Combined with the
        # run-scoped image dedup/budget in create_search_manual_tool (which
        # stops the SAME figure being re-sent every call), this caps the
        # other half of the failure: unbounded reformulation itself. Past
        # this many calls Agno tells the model "tool call limit reached,
        # don't try again" (agno.models.base.create_tool_call_limit_error_result)
        # instead of erroring, so it still answers with whatever it already
        # retrieved. 6 covers the largest legitimate documented case (one
        # search per step of a multi-figure procedure, see _dedupe_images'
        # "3 figures across 6 searches" note) without leaving room for
        # unbounded reformulation past it.
        #
        # Raised from 6 once `document_outline` joined the toolset. Two things
        # changed: a structural question now costs one deterministic call
        # instead of a run of increasingly desperate reformulations, and a
        # legitimate "summarise this whole chapter" needs an outline lookup
        # plus several content searches, which 6 could not fund.
        #
        # Not 20. The failure this limit exists for is that retrieved text
        # accumulates across calls and the model's mandatory reasoning is
        # billed against the same `max_tokens` as the visible answer, so the
        # run completes with empty content and the UI waits forever. At the
        # 3000-char-per-chunk cap and 5 results a call, 12 calls is roughly
        # 180k characters of retrieved text in one turn; 20 would be 300k,
        # which is back inside the range that produced the empty answers.
        tool_call_limit=TOOL_CALL_LIMIT,
        # gemini-3.5-flash-lite has a real vision endpoint on OpenRouter
        # (confirmed live, same as gemini-3.6-flash before it -- unlike
        # GLM-5.2, which forced this to False -- see git history), so
        # tool-returned figure images can be sent back to the model itself
        # via Agno's default send_media_to_model=True, not just attached to
        # RunOutput for the UI. Left implicit (True is Agno's default) --
        # explicit here only as a marker that this was a deliberate choice,
        # not an oversight, if the reasoning model ever changes again.
        send_media_to_model=True,
        # Found live: with the default store_media=True, every turn's raw
        # image bytes (search_manual's inline base64 crops, sent to the
        # model per the send_media_to_model note above) get persisted into
        # this session's history. add_history_to_context then replays ALL
        # of a prior turn's messages -- images included -- on every
        # subsequent turn. Turn 2 re-sends turn 1's images, turn 3 re-sends
        # turns 1+2's, and so on: the request payload balloons every turn,
        # which is what looked like the agent "hanging" on the second
        # question (no error -- OpenRouter/Gemini just took far longer on a
        # payload carrying accumulating base64 image data with each turn).
        # store_media=False scrubs media from the copy persisted to the DB
        # only (agno/agent/_run.py _scrub_and_propagate_session_state) --
        # the current turn's caller-facing RunOutput (what the Agent UI
        # actually renders this turn) is never mutated, so this doesn't
        # touch the grounded-image feature itself, only stops old images
        # from being replayed turn after turn.
        store_media=False,
        add_history_to_context=True,
        # Raised from 5 once max_tool_calls_from_history stopped history from
        # carrying retrieved chunks (see below). Measured over 508 stored runs:
        # 89-95% of every replayed byte was tool results, so a history run now
        # costs roughly a twentieth of what it did -- questions average 66
        # characters and answers 606, against 9,933 for a tool result. Ten runs
        # of prose is cheaper than the five runs of prose-plus-evidence this
        # replaces.
        #
        # `num_history_runs`, NOT `num_history_messages`: Agno drops
        # `num_history_messages` with a warning when both are set
        # (agno/agent/agent.py:567), and a message count is the wrong unit here
        # anyway -- one run is 3 to 30 messages depending on how many times the
        # model reformulated its query, so a message budget silently keeps a
        # different number of turns for every conversation.
        num_history_runs=10,
        # History keeps the questions and the answers; it drops the raw
        # retrieved chunks that produced them. Two reasons, in order of
        # importance.
        #
        # 1. Correctness. Measured over 445 stored runs (excluding
        #    RETRY_CORRECTION_PROMPT runs, which are expected not to search):
        #    20.8% of turn-2-and-later runs made ZERO tool calls, against 5.9%
        #    of first turns -- 3.5x more likely to answer straight from
        #    replayed evidence despite rule 1 in instructions.py saying to
        #    search every time even when it believes it already did. 18 of
        #    those went further and quoted replayed history in their "Verbatim
        #    source:" section. verify_citation() only ever sees THIS run's
        #    tool results, so every one of those is passed=False no matter how
        #    good the answer was. The prompt was losing to ~29,000 characters
        #    of contrary evidence in the same window; removing the evidence is
        #    what actually fixes it.
        # 2. Cost. Tool results are 76% of all stored message content, and
        #    89-95% of what gets replayed. On the Tamil collection that is
        #    ~2.6x more expensive per character than on the HP manual (77,741
        #    input tokens per run against 21,873, measured), because Tamil
        #    tokenizes far worse.
        #
        # 0 is a real value, not a disabled one -- the guard is
        # `is not None` (agno/agent/_messages.py:1267), so an empty keep-set
        # drops every history tool result. Assistant messages that had only
        # tool calls are dropped with them and ones with prose keep the prose
        # (agno/utils/message.py:119-134), so no orphaned tool_call reference
        # ever reaches the provider.
        #
        # This CANNOT affect the citation gate: the filter runs on
        # `history_copy` alone, before the current turn's messages are
        # appended, so run_output.tools is untouched.
        max_tool_calls_from_history=0,
        instructions=build_citation_system_prompt(
            persona=collection.persona,
            citation_label=collection.citation_label,
            citation_example=collection.citation_example,
        ),
        markdown=True,
        # Found live: AgentOS serves this Agent directly (src/main.py) and
        # calls agent.run()/arun() itself -- ask_with_citation_gate() below
        # was never actually in that path, only in scripts (run_eval.py) and
        # this module's own tests. Without this, every real chat through the
        # Agent UI got raw, undeduped, un-rehydrated images (content bytes
        # with no url -- broken <img> tags in the browser). Agno calls
        # post_hooks with run_output as a mutable kwarg after the model
        # response is built, for both agent.run() and agent.arun(), so this
        # runs the same dedup + grounding-filter + URL-rehydration pipeline
        # on every live request, not just script-driven ones.
        post_hooks=[_drop_ungrounded_images, _fallback_when_content_is_empty],
    )


EMPTY_CONTENT_FALLBACK = (
    "Something went wrong generating a visible answer for that question (the "
    "run completed but produced no text -- often caused by a very large "
    "retrieved chunk exhausting the reasoning budget). Please try rephrasing "
    "your question more specifically, or ask again."
)


def _fallback_when_content_is_empty(run_output: RunOutput) -> None:
    """Found live: a run can finish with `status == COMPLETED` and empty
    `content` -- confirmed case was a huge table chunk plus multi-turn
    conversation history exhausting gemini-3.6-flash's *mandatory* reasoning
    against the shared max_tokens budget, leaving nothing for the visible
    answer (see MAX_CHUNK_CONTENT_CHARS in tools.py for the source-side fix).
    Nothing in AgentOS's live serving path surfaces this as an error, so the
    Agent UI just sits on its loading state forever with no feedback. This is
    the last line of defense regardless of what root cause produces empty
    content in the future."""
    if not (run_output.content or "").strip():
        run_output.content = EMPTY_CONTENT_FALLBACK


def _dedupe_images(run_output: RunOutput) -> None:
    """The same figure is often retrieved by more than one of the agent's
    own tool calls within a single run (e.g. one search per procedure step)
    -- each call's ToolResult carries its own image, and Agno concatenates
    every tool call's images onto RunOutput.images with no cross-call
    dedup, so a single answer citing 3 figures across 6 searches ends up
    attaching the same 3 images up to 6 times each. Keep first occurrence
    per figure id, preserving order."""
    if not run_output.images:
        return
    seen: set[str] = set()
    deduped = []
    for img in run_output.images:
        if img.id in seen:
            continue
        seen.add(img.id)
        deduped.append(img)
    run_output.images = deduped or None


def _attach_ui_image_urls(run_output: RunOutput) -> None:
    """Images reach here carrying raw bytes (Image.content) -- that's what
    let search_manual (src/agent/tools.py) send them inline to the
    vision-capable reasoning model without an external provider having to
    fetch a localhost-only MinIO URL server-side (confirmed live: Google AI
    Studio's "Cannot fetch from private/localhost URLs" error). The Agent
    UI's Images.tsx needs a real fetchable `url`, not embedded bytes, so
    swap each image for a freshly presigned MinIO URL before the run output
    leaves this module. `agno.media.Image` enforces exactly one of
    url/filepath/content, hence a full replacement, not an in-place edit."""
    if not run_output.images:
        return
    rehydrated = []
    for img in run_output.images:
        figure = get_figure_by_id(img.id) if img.id else None
        if figure is None or not figure.crop_object_key:
            continue
        rehydrated.append(Image(url=presign_crop_url(figure.crop_object_key), id=img.id))
    run_output.images = rehydrated or None


def _drop_ungrounded_images(run_output: RunOutput) -> None:
    """Image-grounding gate (spec phase2_reranking_and_grounded_images_spec.md
    section 7.3), applied in place. Attaching a real-but-wrong figure is its
    own hallucination-shaped failure mode -- a correct text answer with no
    image is strictly better than one paired with the wrong picture, so on a
    mismatch this drops only the offending image(s) rather than the whole
    answer or forcing a second agent run."""
    _dedupe_images(run_output)
    if verify_image_grounding(run_output):
        _attach_ui_image_urls(run_output)
        return
    cited_figures = extract_figure_numbers_from_citation_block(run_output.content or "")
    run_output.images = [
        img for img in (run_output.images or []) if img.id and img.id.split(":fig-", 1)[1] in cited_figures
    ] or None
    _attach_ui_image_urls(run_output)


def ask_with_citation_gate(agent: Agent, question: str, session_id: str | None = None) -> tuple[RunOutput, VerificationResult]:
    """Runs the agent, and on a citation-gate failure, re-prompts once before
    degrading to a raw-chunk-dump answer (spec section 6.3)."""
    run_output = agent.run(question, session_id=session_id)
    result = verify_citation(run_output)

    if result.passed:
        _drop_ungrounded_images(run_output)
        return run_output, result

    retry_output = agent.run(RETRY_CORRECTION_PROMPT, session_id=session_id)
    retry_result = verify_citation(retry_output)
    if retry_result.passed:
        _drop_ungrounded_images(retry_output)
        return retry_output, retry_result

    def _tool_text(output: RunOutput) -> str:
        if not output.tools:
            return ""
        return "\n".join(t.result for t in output.tools if t.result)

    # The retry prompt often reuses conversation history instead of calling the
    # knowledge-search tool again, leaving retry_output.tools empty -- fall back
    # to the original run's tool results before giving up (previously this
    # silently produced "(no retrieval results available)" even when the first
    # run had retrieved perfectly good chunks).
    # Check image grounding against the model's own (uncited-text-gate-failing)
    # content before it's overwritten below -- the degraded template has no
    # "Figure N" citation phrase at all, so checking against it would always
    # strip every image regardless of whether it was actually well-grounded.
    _drop_ungrounded_images(retry_output)

    retrieved_text = _tool_text(retry_output) or _tool_text(run_output)
    degraded = DEGRADED_ANSWER_TEMPLATE.format(content=retrieved_text or "(no retrieval results available)")
    retry_output.content = degraded
    return retry_output, retry_result
