"""AG-UI transport for one collection's agent.

This is an adaptation of `agno.os.interfaces.agui.router.attach_routes` --
not a reimplementation. Every Agno-event-to-AG-UI-event mapping still comes
from Agno's own `handlers`/`StreamState`/`input` modules, so reasoning
streaming, tool-call framing and text-message lifecycle stay whatever Agno
says they are and keep working across upgrades.

What the stock router has no hook for is publishing anything of our own
between RUN_STARTED and RUN_FINISHED. This project has four things the UI
needs that live outside the answer text: what the agent is doing right now,
which figure crops ended up grounded, whether the citation gate passed, and
what the session has cost so far. AG-UI's own `CustomEvent` is parsed but not
consumed by `@assistant-ui/react-ag-ui` (0.0.46 -- verified against the
package's dist), so `session_state` -> `STATE_SNAPSHOT` -> `useAgUiState()`
is the only structured side-channel that reaches a React component without
patching the frontend package. Those four keys are written here.

The agent itself is untouched: same `arun(stream=True, stream_events=True)`
call the stock router makes, same post_hooks, same tool_call_limit. Nothing
here buffers the stream -- the citation verdict is *reported* after the run
finishes, it does not gate or retry the answer (retry-on-failure remains in
scripts/run_eval.py, where it can afford a second model call).
"""

from __future__ import annotations

import copy
import uuid
from typing import Any, AsyncIterator, Optional

from ag_ui.core import (
    BaseEvent,
    EventType,
    RunAgentInput,
    RunErrorEvent,
    RunStartedEvent,
    StateSnapshotEvent,
)
from ag_ui.encoder import EventEncoder
from agno.agent import Agent
from agno.models.response import ToolExecution
from agno.os.interfaces.agui.handlers import is_completion_event, process_completion, process_event
from agno.os.interfaces.agui.input import (
    extract_context,
    extract_media,
    extract_tool_messages,
    extract_user_input,
    parse_client_tools,
    validate_state,
)
from agno.os.interfaces.agui.state import StreamState
from agno.os.middleware.user_scope import resolve_run_user_id
from agno.run.agent import RunCompletedEvent, RunEvent, RunOutput
from agno.run.base import RunContext
from agno.utils.log import log_error, log_warning
from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from src.agent import evidence
from src.agent.app import TOOL_CALL_LIMIT
from src.agent.verification import verify_citation

# Keys this router owns inside session_state. Everything else in there
# belongs to the client and is passed through untouched.
UI_STATE_KEYS = ("progress", "figures", "citation", "usage")


def _initial_turn_state() -> dict[str, Any]:
    """Per-turn keys, reset the moment a run starts.

    assistant-ui replays the last STATE_SNAPSHOT it saw as the next run's
    `state`, so without this reset the previous answer's figures and citation
    badge stay on screen for the whole of the next answer's streaming and
    then get replaced at the very end -- which reads as the new answer having
    produced them. `usage` is deliberately NOT reset: it is cumulative for
    the session and should not blink to zero between turns.
    """
    return {
        # `limit` rides along so the UI never has to hardcode it; it showed
        # "n/6" for a while after the agent moved to 12.
        "progress": {"phase": "thinking", "searches": 0, "query": None, "limit": TOOL_CALL_LIMIT},
        "figures": [],
        "citation": None,
    }


def _figures_payload(chunk: Any) -> list[dict[str, str]]:
    """RunCompletedEvent is emitted after post_hooks (agno/agent/_run.py), so
    these images are already deduped, grounding-filtered and carrying
    presigned MinIO URLs -- this router does no image logic of its own."""
    images = getattr(chunk, "images", None) or []
    return [{"id": img.id, "url": img.url} for img in images if img.id and img.url]


async def _usage_payload(agent: Agent, session_id: str) -> Optional[dict[str, Any]]:
    """Cumulative token/cost totals for the chat session.

    Safe to read at completion time: `acleanup_and_store` (which writes this
    run's metrics onto the session) runs *before* Agno yields
    RunCompletedEvent, so the run that just finished is already counted.

    `cost` is whatever OpenRouter reported for the run (enabled by
    `usage.include` in build_agent's extra_body) -- None when the gateway
    doesn't report it, in which case the UI shows tokens only rather than
    inventing a number from a price table that would go stale silently.
    """
    try:
        metrics = await agent.aget_session_metrics(session_id=session_id)
    except Exception as exc:
        log_warning(f"Could not read session metrics for {session_id}: {exc}")
        return None
    if metrics is None:
        return None
    return {
        "input_tokens": metrics.input_tokens,
        "output_tokens": metrics.output_tokens,
        "total_tokens": metrics.total_tokens,
        "reasoning_tokens": metrics.reasoning_tokens,
        "cost_usd": metrics.cost,
    }


def _as_run_output(chunk: Any, executed_tools: list[ToolExecution]) -> RunOutput:
    """verify_citation() reads `.content` and `.tools` off a RunOutput.
    RunCompletedEvent carries the content but has no `tools` field, so pair it
    with the tool executions collected off the stream."""
    return RunOutput(content=getattr(chunk, "content", None), tools=executed_tools or None)


def _tool_query(tool: ToolExecution) -> Optional[str]:
    args = tool.tool_args or {}
    return args.get("query") if isinstance(args, dict) else None


async def _run_agent(agent: Agent, run_input: RunAgentInput, user_id: Optional[str]) -> AsyncIterator[BaseEvent]:
    run_id = run_input.run_id or str(uuid.uuid4())
    thread_id = run_input.thread_id

    try:
        messages = run_input.messages or []
        user_input = extract_user_input(messages)
        images, audio, videos, files = extract_media(messages)
        tool_messages = extract_tool_messages(messages)
        client_tools = parse_client_tools(run_input.tools) or None

        yield RunStartedEvent(type=EventType.RUN_STARTED, thread_id=thread_id, run_id=run_id)

        session_state: dict[str, Any] = validate_state(run_input.state, thread_id) or {}
        session_state.update(_initial_turn_state())

        state = StreamState(thread_id=thread_id, run_id=run_id, run_state=session_state)

        def snapshot() -> StateSnapshotEvent:
            # Full snapshots rather than STATE_DELTA: the payload is four small
            # keys, and jsonpatch (which Agno's delta path needs) is an
            # optional dependency that silently degrades to no update at all.
            # Re-baselining here also makes Agno's own delta emission on the
            # next tool result a no-op instead of a duplicate.
            state.set_state_snapshot(session_state)
            return StateSnapshotEvent(type=EventType.STATE_SNAPSHOT, snapshot=copy.deepcopy(session_state))

        yield snapshot()

        run_context = RunContext(
            run_id=run_id,
            session_id=thread_id,
            user_id=user_id,
            client_tools=client_tools,
            dependencies=extract_context(run_input.context),
            session_state=session_state,
        )

        run_kwargs: dict = {}
        if run_context.dependencies:
            run_kwargs["add_dependencies_to_context"] = True

        if tool_messages:
            from agno.os.interfaces.agui.resume import resume_paused_run

            response_stream = await resume_paused_run(
                entity=agent,
                session_id=thread_id,
                tool_messages=tool_messages,
                run_context=run_context,
                run_kwargs=run_kwargs,
            )
        else:
            response_stream = agent.arun(
                input=user_input,
                stream=True,
                stream_events=True,
                session_id=thread_id,
                user_id=user_id,
                run_id=run_id,
                images=images or None,
                audio=audio or None,
                videos=videos or None,
                files=files or None,
                run_context=run_context,
                **run_kwargs,
            )

        completion_chunk = None
        # verify_citation() needs the run's tool results, and RunCompletedEvent
        # carries no `tools` field -- collect them off the stream instead.
        executed_tools: list[ToolExecution] = []

        async for chunk in response_stream:
            if is_completion_event(chunk):
                completion_chunk = chunk
                continue

            event_name = getattr(chunk, "event", None)
            progress = session_state["progress"]
            progress_before = dict(progress)

            if event_name == RunEvent.tool_call_started.value:
                tool = getattr(chunk, "tool", None)
                if tool is not None:
                    progress["phase"] = "searching"
                    progress["searches"] = progress.get("searches", 0) + 1
                    progress["query"] = _tool_query(tool)
            elif event_name == RunEvent.tool_call_completed.value:
                tool = getattr(chunk, "tool", None)
                if tool is not None:
                    executed_tools.append(tool)
                progress["phase"] = "reading"
                progress["query"] = None
            elif event_name == RunEvent.run_content.value:
                progress["phase"] = "writing"
            elif event_name == RunEvent.reasoning_content_delta.value:
                if progress.get("phase") == "thinking":
                    progress["phase"] = "reasoning"

            for event in process_event(chunk, state):
                yield event
            if progress != progress_before:
                yield snapshot()

        final_chunk = completion_chunk or RunCompletedEvent()

        session_state["progress"] = {
            "phase": "done",
            "searches": session_state["progress"].get("searches", 0),
            "query": None,
            "limit": TOOL_CALL_LIMIT,
        }
        session_state["figures"] = _figures_payload(final_chunk)

        verdict = verify_citation(_as_run_output(final_chunk, executed_tools))
        session_state["citation"] = {
            "verified": verdict.passed,
            "reason": verdict.reason,
            "quote": verdict.quote,
        }
        session_state["usage"] = await _usage_payload(agent, thread_id)

        # `session_state` is thread-scoped, so it only ever describes the newest
        # answer -- an earlier answer's figures vanish the moment the next
        # question starts. Persist per run so restored history (and the
        # frontend's per-message lookup) can show each answer's own evidence.
        await run_in_threadpool(
            evidence.save,
            run_id,
            thread_id,
            agent.id,
            session_state["figures"],
            session_state["citation"],
        )

        # on_run_completed prefers chunk.session_state over state.run_state for
        # its final snapshot (Agno treats the run's own state as
        # authoritative). Merge ours on top rather than letting the persisted
        # copy -- which predates everything computed above -- win.
        authoritative = getattr(final_chunk, "session_state", None) or {}
        merged = {**authoritative, **session_state}
        session_state.clear()
        session_state.update(merged)
        final_chunk.session_state = session_state
        state.run_state = session_state

        for event in process_completion(final_chunk, state):
            yield event

    except Exception as exc:
        log_error(f"Error running agent {agent.id!r}: {exc}")
        yield RunErrorEvent(type=EventType.RUN_ERROR, message=str(exc))


def build_agui_router(agent: Agent, prefix: str) -> APIRouter:
    """`POST {prefix}/agui` + `GET {prefix}/status`, same shape as Agno's own
    AGUI interface so any AG-UI client can talk to it unchanged."""
    router = APIRouter(prefix=prefix, tags=["AGUI"])
    encoder = EventEncoder()

    @router.post("/agui", name=f"run_agent_agui_{agent.id}")
    async def run_agent_agui(request: Request, run_input: RunAgentInput):
        client_user_id = run_input.forwarded_props.get("user_id") if run_input.forwarded_props else None
        user_id = resolve_run_user_id(request, client_user_id)

        async def event_generator():
            async for event in _run_agent(agent, run_input, user_id=user_id):
                yield encoder.encode(event)

        # No Access-Control-* headers here: AgentOS.get_app() installs its own
        # CORSMiddleware and strips any other, so hand-set headers are either
        # overwritten or contradictory. CORS is configured in src/main.py.
        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    @router.get("/status", name=f"agui_status_{agent.id}")
    async def get_status():
        return {"status": "available", "agent_id": agent.id}

    return router
