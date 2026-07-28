"""Regression tests for the history budget in build_agent().

Measured over 508 stored runs before this was set: 20.8% of turn-2-and-later
runs made zero tool calls against 5.9% of first turns, and 18 of those quoted
replayed history in their "Verbatim source:" section. verify_citation() only
ever sees the current run's tool results, so each of those was a guaranteed
gate failure regardless of answer quality -- the model was answering from
~29,000 characters of previously retrieved text instead of searching again.

`max_tool_calls_from_history=0` removes that text. These tests pin both our
own configuration and the two pieces of Agno behaviour it depends on, so an
upgrade that changes either fails here instead of silently in production.
"""

from __future__ import annotations

from agno.models.message import Message
from agno.run.agent import RunOutput
from agno.models.response import ToolExecution
from agno.utils.message import filter_tool_calls

from src.agent.app import build_agent
from src.agent.verification import verify_citation

FAKE_DB_URL = "postgresql+psycopg://x:x@localhost:5432/x"


def _history_of_one_search_turn() -> list[Message]:
    """One stored turn's messages, in the shape Agno replays them: a question,
    an assistant message that only calls a tool, the tool's retrieved chunks,
    then the written answer."""
    return [
        Message(role="user", content="How do I remove the fuser?"),
        Message(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "search_manual"}}],
        ),
        Message(role="tool", tool_call_id="call_1", tool_name="search_manual", content="Step 2: Rotate the two blue fuser handles toward the center."),
        Message(role="assistant", content="Rotate the blue handles first. Verbatim source: ..."),
    ]


def test_build_agent_drops_retrieved_chunks_from_replayed_history():
    agent = build_agent(db_url=FAKE_DB_URL)
    assert agent.max_tool_calls_from_history == 0


def test_build_agent_keeps_ten_history_runs_by_run_count_not_message_count():
    # num_history_messages would be silently discarded if both were set
    # (agno/agent/agent.py:567), and one run is 3-30 messages depending on how
    # many times the model reformulated, so a message budget keeps a different
    # number of turns for every conversation.
    agent = build_agent(db_url=FAKE_DB_URL)
    assert agent.num_history_runs == 10
    assert agent.num_history_messages is None


def test_history_filter_drops_tool_results_but_keeps_the_previous_answer():
    """The point is dropping evidence, not amnesia -- the earlier question and
    the earlier answer must survive, or multi-turn conversation breaks."""
    messages = _history_of_one_search_turn()

    filter_tool_calls(messages, 0)

    assert not any(m.role == "tool" for m in messages)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[0].content == "How do I remove the fuser?"
    assert messages[1].content.startswith("Rotate the blue handles first.")


def test_history_filter_leaves_no_orphaned_tool_call_reference():
    """An assistant message whose tool results were dropped must not still
    advertise the tool calls -- the provider rejects a tool_calls entry with no
    matching tool result."""
    messages = _history_of_one_search_turn()

    filter_tool_calls(messages, 0)

    assert all(not m.tool_calls for m in messages)


def test_dropping_history_tool_results_does_not_affect_the_citation_gate():
    """The filter runs on the replayed history copy only, before the current
    turn's messages are appended, so run_output.tools is untouched and a quote
    from this turn's own retrieval still passes."""
    run_output = RunOutput(
        content='Rotate the handles.\n\nVerbatim source:\n"Rotate the two blue fuser handles toward the center."',
        tools=[
            ToolExecution(
                tool_name="search_manual",
                result='[{"content": "Step 2: Rotate the two blue fuser handles toward the center.", "meta_data": {}}]',
            )
        ],
    )

    result = verify_citation(run_output)

    assert result.passed, result.reason
