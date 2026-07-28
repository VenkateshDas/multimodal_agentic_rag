"""Regression tests for the four UI state keys src/agent/agui_router.py owns.

Named after the real failures they guard, per the repo convention: the
per-turn keys have to be reset the moment a run starts (assistant-ui replays
the last STATE_SNAPSHOT as the next run's input state), and the citation
verdict has to be computed from the run's own tool results.
"""

from __future__ import annotations

import asyncio

import pytest
from ag_ui.core import EventType, RunAgentInput
from agno.media import Image
from agno.models.response import ToolExecution
from agno.run.agent import RunCompletedEvent, RunContentEvent, RunEvent, ToolCallCompletedEvent

from src.agent import agui_router, evidence
from src.agent.agui_router import _run_agent


class _FakeAgent:
    """Only the surface `_run_agent` touches: an id, an async-iterating
    `arun`, and `aget_session_metrics`."""

    id = "fake-agent"

    def __init__(self, chunks, metrics=None):
        self._chunks = chunks
        self._metrics = metrics
        self.run_kwargs = None

    def arun(self, **kwargs):
        self.run_kwargs = kwargs

        async def _stream():
            for chunk in self._chunks:
                yield chunk

        return _stream()

    async def aget_session_metrics(self, session_id=None):
        return self._metrics


def _run_input(state=None) -> RunAgentInput:
    return RunAgentInput(
        thread_id="thread-1",
        run_id="run-1",
        state=state,
        messages=[{"id": "m1", "role": "user", "content": "how do I clear a paper jam?"}],
        tools=[],
        context=[],
        forwarded_props={},
    )


def _collect(agent, run_input):
    async def _drain():
        return [event async for event in _run_agent(agent, run_input, user_id=None)]

    return asyncio.run(_drain())


def _snapshots(events):
    return [e.snapshot for e in events if e.type == EventType.STATE_SNAPSHOT]


def test_agui_router_clears_figures_before_next_turn_streams():
    stale_state = {
        "figures": [{"id": "hp:fig-1-12", "url": "http://minio/old.png"}],
        "citation": {"verified": True, "reason": "quote matches retrieved text", "quote": "old quote"},
        "usage": {"total_tokens": 999, "cost_usd": 0.5},
    }

    events = _collect(_FakeAgent([RunCompletedEvent(content="new answer")]), _run_input(stale_state))
    snapshots = _snapshots(events)

    assert snapshots, "router must emit a STATE_SNAPSHOT before the run streams"
    first = snapshots[0]
    assert first["figures"] == []
    assert first["citation"] is None
    assert first["progress"]["phase"] == "thinking"
    # Session totals are cumulative, not per-turn -- resetting them would make
    # the footer blink to zero at the start of every question.
    assert first["usage"] == {"total_tokens": 999, "cost_usd": 0.5}


def test_agui_router_emits_run_started_before_the_first_state_snapshot():
    events = _collect(_FakeAgent([RunCompletedEvent(content="answer")]), _run_input({}))
    types = [e.type for e in events]
    assert types.index(EventType.RUN_STARTED) < types.index(EventType.STATE_SNAPSHOT)
    assert types[-1] == EventType.RUN_FINISHED


def test_agui_router_publishes_citation_verdict_from_the_runs_own_tool_results():
    quoted = "Rotate the two blue fuser handles toward the center."
    tool = ToolExecution(
        tool_call_id="call-1",
        tool_name="search_manual",
        tool_args={"query": "fuser"},
        result=f'[{{"content": "{quoted}", "meta_data": {{}}}}]',
    )
    chunks = [
        ToolCallCompletedEvent(tool=tool),
        RunCompletedEvent(content=f'Do this.\n\nVerbatim source: "{quoted}"'),
    ]

    final = _snapshots(_collect(_FakeAgent(chunks), _run_input({})))[-1]
    assert final["citation"]["verified"] is True
    assert final["citation"]["quote"] == quoted


def test_agui_router_reports_unverified_when_the_quote_is_not_in_the_retrieved_text():
    tool = ToolExecution(
        tool_call_id="call-1",
        tool_name="search_manual",
        tool_args={"query": "fuser"},
        result='[{"content": "Something else entirely.", "meta_data": {}}]',
    )
    chunks = [
        ToolCallCompletedEvent(tool=tool),
        RunCompletedEvent(content='Do this.\n\nVerbatim source: "A sentence that was never retrieved."'),
    ]

    final = _snapshots(_collect(_FakeAgent(chunks), _run_input({})))[-1]
    assert final["citation"]["verified"] is False
    assert final["citation"]["reason"]


def test_agui_router_publishes_only_grounded_images_that_carry_a_url():
    completed = RunCompletedEvent(
        content="answer [FIG:1-12]",
        images=[Image(url="http://minio/1-12.png", id="hp:fig-1-12"), Image(content=b"raw", id="hp:fig-9-9")],
    )

    final = _snapshots(_collect(_FakeAgent([completed]), _run_input({})))[-1]
    # post_hooks already deduped and grounding-filtered these; the router only
    # drops what the browser could not render anyway (bytes, no URL).
    assert final["figures"] == [{"id": "hp:fig-1-12", "url": "http://minio/1-12.png"}]


def test_agui_router_reports_session_usage_including_cost_when_openrouter_supplies_it():
    class _Metrics:
        input_tokens = 9102
        output_tokens = 3378
        total_tokens = 12480
        reasoning_tokens = 240
        cost = 0.0143

    agent = _FakeAgent([RunCompletedEvent(content="answer")], metrics=_Metrics())
    final = _snapshots(_collect(agent, _run_input({})))[-1]
    assert final["usage"] == {
        "input_tokens": 9102,
        "output_tokens": 3378,
        "total_tokens": 12480,
        "reasoning_tokens": 240,
        "cost_usd": 0.0143,
    }


def test_agui_router_leaves_cost_null_rather_than_inventing_one():
    class _Metrics:
        input_tokens = 10
        output_tokens = 5
        total_tokens = 15
        reasoning_tokens = 0
        cost = None

    agent = _FakeAgent([RunCompletedEvent(content="answer")], metrics=_Metrics())
    final = _snapshots(_collect(agent, _run_input({})))[-1]
    assert final["usage"]["cost_usd"] is None


def test_agui_router_tracks_search_progress_for_the_status_pill():
    tool = ToolExecution(tool_call_id="c1", tool_name="search_manual", tool_args={"query": "paper jam"}, result="[]")
    chunks = [
        ToolCallCompletedEvent(tool=tool),
        RunContentEvent(content="answering"),
        RunCompletedEvent(content="answer"),
    ]
    snapshots = _snapshots(_collect(_FakeAgent(chunks), _run_input({})))
    phases = [s["progress"]["phase"] for s in snapshots]
    assert phases[0] == "thinking"
    assert "writing" in phases
    assert phases[-1] == "done"
    assert snapshots[-1]["progress"]["searches"] == 0  # only tool_call_started increments


def test_agui_router_passes_the_session_id_through_as_the_agui_thread_id():
    agent = _FakeAgent([RunCompletedEvent(content="answer")])
    _collect(agent, _run_input({}))
    assert agent.run_kwargs["session_id"] == "thread-1"
    assert agent.run_kwargs["stream"] is True
    assert agent.run_kwargs["stream_events"] is True


@pytest.mark.parametrize("state", [None, {}, {"unrelated": "kept"}])
def test_agui_router_preserves_client_state_it_does_not_own(state):
    final = _snapshots(_collect(_FakeAgent([RunCompletedEvent(content="a")]), _run_input(state)))[-1]
    if state:
        assert final["unrelated"] == "kept"
    assert set(final) >= {"progress", "figures", "citation", "usage"}


def test_agui_router_reports_a_run_error_instead_of_dropping_the_stream():
    class _ExplodingAgent(_FakeAgent):
        def arun(self, **kwargs):
            async def _stream():
                raise RuntimeError("openrouter exploded")
                yield  # pragma: no cover

            return _stream()

    events = _collect(_ExplodingAgent([]), _run_input({}))
    assert events[-1].type == EventType.RUN_ERROR
    assert "openrouter exploded" in events[-1].message


def test_run_event_names_the_router_switches_on_still_exist():
    """The progress pill keys off Agno event name strings -- if an upgrade
    renames one, the pill silently stops updating rather than erroring."""
    for name in ("tool_call_started", "tool_call_completed", "run_content", "reasoning_content_delta"):
        assert hasattr(RunEvent, name)


def test_agui_router_persists_each_turns_evidence_so_earlier_answers_keep_their_figures(monkeypatch):
    """`session_state` is thread-scoped: it only ever describes the newest
    run, so the previous answer's figure cards vanished the moment the next
    question started. The per-run row is what lets each answer keep its own."""
    saved: list[tuple] = []
    monkeypatch.setattr(
        agui_router.evidence,
        "save",
        lambda run_id, session_id, agent_id, figures, citation: saved.append(
            (run_id, session_id, agent_id, figures, citation)
        ),
    )

    completed = RunCompletedEvent(
        content="answer [FIG:1-12]",
        images=[Image(url="http://minio/1-12.png", id="hp:fig-1-12")],
    )
    _collect(_FakeAgent([completed]), _run_input({}))

    assert len(saved) == 1
    run_id, session_id, agent_id, figures, citation = saved[0]
    assert (run_id, session_id, agent_id) == ("run-1", "thread-1", "fake-agent")
    assert figures == [{"id": "hp:fig-1-12", "url": "http://minio/1-12.png"}]
    assert citation is not None


def test_agui_router_still_answers_when_evidence_persistence_fails(monkeypatch):
    """The answer has already been streamed to the user by the time the
    evidence row is written. A Postgres hiccup there must not turn a delivered
    answer into a RUN_ERROR."""

    def _no_database():
        raise RuntimeError("postgres is down")

    monkeypatch.setattr(evidence, "get_connection", _no_database)
    monkeypatch.setattr(evidence, "_table_ready", True)

    events = _collect(_FakeAgent([RunCompletedEvent(content="answer")]), _run_input({}))
    assert events[-1].type == EventType.RUN_FINISHED


def test_progress_carries_the_tool_call_limit_so_the_ui_never_hardcodes_it():
    """The status pill read "n/6 searches" from a literal in StatusPill.tsx.
    When `tool_call_limit` went to 12 the pill kept counting against 6, so a
    run visibly ticked past its own stated maximum. The limit now travels with
    the progress state."""
    from src.agent.app import TOOL_CALL_LIMIT
    from src.agent.agui_router import _initial_turn_state

    assert _initial_turn_state()["progress"]["limit"] == TOOL_CALL_LIMIT
