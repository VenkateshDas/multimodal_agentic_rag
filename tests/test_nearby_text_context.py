"""Regression test for `_nearby_text_context_by_page` (src/ingestion/load.py).

Found live: the figure-understanding VLM prompt only ever received real
grounding context ("ADJACENT PROCEDURE STEPS") when a page had numbered
`list_item` steps -- every other page fell back to a fixed placeholder
string ("(no numbered steps on this page)"), which is the common case for
a textbook/reference document, not the exception. This starved the prompt
of any real subject-matter grounding for the majority of a non-procedural
document's figures. The fix: numbered steps still take priority when
present, but a page's own nearby prose is used as grounding context when
they aren't, instead of nothing.
"""

from __future__ import annotations

from src.ingestion.load import _nearby_text_context_by_page
from src.ingestion.parse import DocBlock


def test_numbered_steps_take_priority_when_present_on_the_page():
    blocks = [
        DocBlock(kind="paragraph", page_number=5, text="Some intro prose."),
        DocBlock(kind="list_item", page_number=5, text="Open the right door."),
        DocBlock(kind="list_item", page_number=5, text="Rotate the two blue handles."),
    ]

    context = _nearby_text_context_by_page(blocks)

    assert context[5] == "Step 1: Open the right door.\nStep 2: Rotate the two blue handles."


def test_falls_back_to_nearby_prose_when_page_has_no_numbered_steps():
    blocks = [
        DocBlock(kind="paragraph", page_number=41, text="Plants make their own food through photosynthesis."),
        DocBlock(kind="paragraph", page_number=41, text="This process happens mainly in the leaves."),
    ]

    context = _nearby_text_context_by_page(blocks)

    assert "photosynthesis" in context[41]
    assert "leaves" in context[41]


def test_page_with_neither_steps_nor_paragraphs_is_absent_from_the_map():
    blocks = [DocBlock(kind="heading", page_number=1, text="Chapter 3", heading_level=1)]

    context = _nearby_text_context_by_page(blocks)

    assert 1 not in context


def test_prose_fallback_is_capped_to_avoid_dumping_the_whole_page():
    blocks = [DocBlock(kind="paragraph", page_number=2, text=f"Paragraph {i}.") for i in range(10)]

    context = _nearby_text_context_by_page(blocks)

    assert context[2].count("Paragraph") <= 3
