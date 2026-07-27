"""Regression test for the empty-content backstop (src/agent/app.py
`_fallback_when_content_is_empty`).

Found live: on the 3rd turn of a real conversation (accumulated
`num_history_runs` context, gemini-3.6-flash's mandatory reasoning), a run
with a large retrieved table chunk in its tool results came back with
`status == COMPLETED` and `content == ""` -- no error anywhere, so the Agent
UI just sat on its loading indicator forever with no feedback. This hook is
the last line of defense: whatever produces empty content, the user must see
something rather than a silent, permanent spinner.
"""

from __future__ import annotations

from agno.run.agent import RunOutput

from src.agent.app import EMPTY_CONTENT_FALLBACK, _fallback_when_content_is_empty


def test_empty_content_gets_replaced_with_a_visible_fallback_message():
    run_output = RunOutput(content="")

    _fallback_when_content_is_empty(run_output)

    assert run_output.content == EMPTY_CONTENT_FALLBACK


def test_whitespace_only_content_counts_as_empty():
    run_output = RunOutput(content="   \n  ")

    _fallback_when_content_is_empty(run_output)

    assert run_output.content == EMPTY_CONTENT_FALLBACK


def test_real_content_is_left_untouched():
    run_output = RunOutput(content="The printer has 5 trays.")

    _fallback_when_content_is_empty(run_output)

    assert run_output.content == "The printer has 5 trays."
