"""Unit tests for the citation verification gate (spec section 6.3) -- the
gate itself must be tested directly, per spec section 9 item 3 ("verify the
citation gate actually catches a deliberately-injected wrong quote").
"""

import json

from agno.models.response import ToolExecution
from agno.run.agent import RunOutput

from src.agent.verification import verify_citation

RETRIEVED_CHUNK_TEXT = (
    "Remove the fuser WARNING: The fuser might be hot. Step 2: Rotate the two blue "
    "fuser handles toward the center of the fuser."
)


def _run_with(content: str, tool_result: str | None = RETRIEVED_CHUNK_TEXT) -> RunOutput:
    tools = [ToolExecution(tool_name="search_knowledge_base", result=tool_result)] if tool_result is not None else []
    return RunOutput(content=content, tools=tools)


def test_verify_citation_passes_on_exact_verbatim_match():
    answer = (
        "Rotate the two blue fuser handles toward the center.\n\n"
        'Verbatim source: "Step 2: Rotate the two blue fuser handles toward the center of the fuser."'
    )
    result = verify_citation(_run_with(answer))
    assert result.passed is True


def test_verify_citation_rejects_deliberately_injected_wrong_quote():
    answer = (
        "You must remove four screws first.\n\n"
        'Verbatim source: "Step 2: Remove the four mounting screws before lifting the fuser."'
    )
    result = verify_citation(_run_with(answer))
    assert result.passed is False
    assert "appear verbatim" in result.reason


def test_verify_citation_handles_markdown_bold_blockquote_and_multiple_quotes():
    """Regression test: real GLM-5.2 output wraps the marker in markdown bold
    and each quote in a blockquote, and often gives multiple citation quotes
    in one answer. The gate must scan past that formatting and pass if ANY
    quote matches, not just the text immediately following the marker."""
    answer = (
        "The fuser might be hot, so wait before touching it.\n\n"
        "**Verbatim source:**\n\n"
        '> "WARNING! The fuser might be hot."\n'
        "> -- Manual: HP Printer Service Manual, Page 44.\n\n"
        '> "Turn the product off, wait 5 seconds, and then remove the power cord."\n'
        "> -- Manual: HP Printer Service Manual, Page 28."
    )
    result = verify_citation(_run_with(answer, tool_result=RETRIEVED_CHUNK_TEXT + " WARNING! The fuser might be hot."))
    assert result.passed is True


def test_verify_citation_fails_when_verbatim_section_is_empty():
    answer = "Rotate the handles toward the center.\n\nVerbatim source:"
    result = verify_citation(_run_with(answer))
    assert result.passed is False
    assert "no quoted text" in result.reason


def test_verify_citation_falls_back_to_unquoted_blockquote_lines():
    """Regression test: a model sometimes writes its verbatim citation as
    plain blockquote lines with no quote marks at all. The gate must still
    catch this and check the lines against retrieved text (or reject it if
    they're wrong), rather than treating "no quote marks" as automatic pass
    or an unconditional gate failure regardless of content."""
    answer = (
        "Rotate the two blue fuser handles toward the center.\n\n"
        "### Verbatim source:\n\n"
        "> Step 2: Rotate the two blue fuser handles toward the center of the fuser.\n\n"
        "**Manual:** HP Printer Service Manual, Page 44."
    )
    result = verify_citation(_run_with(answer))
    assert result.passed is True


def test_verify_citation_fails_when_no_verbatim_section_present():
    answer = "Rotate the two blue fuser handles toward the center."
    result = verify_citation(_run_with(answer))
    assert result.passed is False
    assert "no 'Verbatim source:'" in result.reason


def test_verify_citation_fails_when_no_tool_results_but_quote_present():
    answer = 'Verbatim source: "Step 2: Rotate the two blue fuser handles."'
    result = verify_citation(_run_with(answer, tool_result=None))
    assert result.passed is False
    assert "no knowledge-search tool results" in result.reason


def test_verify_citation_passes_on_explicit_decline():
    answer = "I couldn't find this in the manual."
    result = verify_citation(_run_with(answer, tool_result=None))
    assert result.passed is True


def test_verify_citation_parses_json_tool_result_and_ignores_escaped_newlines():
    """Regression test: Agno's search tool returns a JSON-serialized list of
    chunk dicts. When a model's quote (or the raw JSON text itself) carries a
    literal "\\n" escape sequence instead of a real newline, a naive raw-text
    substring match fails even though the underlying content is identical."""
    tool_result_json = json.dumps(
        [{"meta_data": {"figure_number": "1-12"}, "content": "WARNING! The fuser might be hot.\nStep 2: Rotate the two blue fuser handles."}]
    )
    answer = 'Verbatim source: "WARNING! The fuser might be hot.\\nStep 2: Rotate the two blue fuser handles."'
    result = verify_citation(_run_with(answer, tool_result=tool_result_json))
    assert result.passed is True


def test_verify_citation_strips_blockquote_markers_from_multiline_quote():
    """Regression test: a quote spanning multiple markdown blockquote lines
    (each continuation line prefixed "> ") should still match the underlying
    single-newline-separated chunk content."""
    tool_result_json = json.dumps(
        [{"meta_data": {}, "content": "Remove the HDD\nCAUTION: grasp the connector and pull upward.\nStep 1: Disconnect two connectors."}]
    )
    answer = (
        'Verbatim source: "Remove the HDD\n'
        "> CAUTION: grasp the connector and pull upward.\n"
        '> Step 1: Disconnect two connectors."'
    )
    result = verify_citation(_run_with(answer, tool_result=tool_result_json))
    assert result.passed is True
