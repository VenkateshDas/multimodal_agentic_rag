"""Regression tests for the structural-question tool.

The real failure: asked "what is the last chapter?" against the Tamil
textbook, the agent searched six times, found unit numbers scattered through
the results, answered "probably Unit 16", and flagged its own uncertainty.
The book runs to Unit 23. No chunk anywhere says which chapter is last, so no
amount of similarity search can find it -- the answer lives in
`sections.order_index`.
"""

from __future__ import annotations

from src.agent.structure import build_chapters


def _row(manual_id, title, level, order_index):
    return (manual_id, title, level, order_index)


def test_a_flat_document_recovers_its_chapters_from_numbered_titles():
    """The Tamil textbook has zero PDF bookmarks, so 1404 of its 1408 sections
    sit at heading_level 1. Its headings print the chapter number instead."""
    rows = [
        _row("part1", "1.1 அலகு", 1, 8),
        _row("part1", "1.2 அளவீடு", 1, 20),
        _row("part4", "21.7 இலையில் தெளிப்பு", 1, 200),
        _row("part4", "22.1 காடு அழிப்பு", 1, 225),
        _row("part4", "23.1 அட்டவணைச் செயலிகள்", 1, 307),
        _row("part4", "23.6.1 எண்கணிதச் செயற்குறிகள்", 1, 326),
    ]
    chapters = build_chapters(rows)

    assert [c.number for c in chapters] == [1, 21, 22, 23]
    assert chapters[-1].number == 23, "unit 23 is the last chapter; the agent guessed 16"
    # The first section seen for a chapter wins, not the last.
    assert chapters[-1].title == "23.1 அட்டவணைச் செயலிகள்"


def test_a_document_with_real_bookmarks_uses_its_heading_levels():
    """The HP manual has 586 PDF bookmarks, so its depth is real and the
    numbering heuristic must not be applied to it."""
    rows = [
        _row("hp", "Removal and replacement", 1, 0),
        _row("hp", "Customer-self repair assemblies", 2, 5),
        _row("hp", "Fuser", 3, 9),
        _row("hp", "Pickup, feed, and separation rollers and pads", 1, 40),
    ]
    chapters = build_chapters(rows)

    assert [c.title for c in chapters] == [
        "Removal and replacement",
        "Pickup, feed, and separation rollers and pads",
    ]
    assert all(c.number is None for c in chapters)


def test_a_step_number_is_not_mistaken_for_a_chapter():
    """"5 . Remove one screw." is a step Docling misread as a heading. Only
    the dotted form counts, or every procedure would invent chapters."""
    rows = [
        _row("part1", "5 . Remove one screw.", 1, 3),
        _row("part1", "7 Something", 1, 4),
        _row("part1", "3.1 ஆடிகள்", 1, 5),
    ]
    chapters = build_chapters(rows)
    assert [c.number for c in chapters] == [3]


def test_no_sections_yields_no_chapters_rather_than_an_error():
    assert build_chapters([]) == []


def test_the_outline_tool_is_not_named_search_so_the_citation_gate_ignores_it():
    """`verify_citation()` counts any tool whose name contains "search" as a
    source of quotable text. An outline is derived metadata -- an answer that
    uses it still has to search for the words it quotes."""
    from src.agent.structure import create_document_outline_tool
    from src.agent.verification import KNOWLEDGE_TOOL_NAME_HINTS

    tool = create_document_outline_tool("some_table", "Textbook")
    assert not any(hint in tool.__name__ for hint in KNOWLEDGE_TOOL_NAME_HINTS)


def test_the_outline_tool_describes_itself_in_the_collections_own_words():
    from src.agent.structure import create_document_outline_tool

    tool = create_document_outline_tool("t", "Textbook")
    assert "textbook" in tool.__doc__
    assert "chapter" in tool.__doc__
