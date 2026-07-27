"""Tests for the section builder (src/ingestion/chunking.py `SectionBuilder`)
and the Agno `ChunkingStrategy` regression guard against GitHub issue #3126
(a past Agno version silently ignored a custom `chunking_strategy` and fell
back to `FixedSizeChunking(chunk_size=5000)`).
"""

from agno.knowledge.document.base import Document
from PIL import Image

from src.ingestion.chunking import ProcedureChunkingStrategy, SectionBuilder, build_section_paths
from src.ingestion.parse import DocBlock, FigureCrop, TableBlock

SAMPLE_PROCEDURE_TEXT = """Remove the fuser
WARNING: The fuser might be hot.
Step 1: Open the right door.
Step 2: Rotate the two blue fuser handles toward the center of the fuser.
Step 3: Grasp the handles and slide the fuser toward the right door to remove it.
"""


def test_procedure_chunking_strategy_splits_on_steps_not_fixed_size():
    strategy = ProcedureChunkingStrategy()
    document = Document(id="sec-1-12", content=SAMPLE_PROCEDURE_TEXT, meta_data={"manual_id": "hp-test"})

    chunks = strategy.chunk(document)

    step_chunks = [c for c in chunks if c.meta_data.get("chunk_type") == "procedure_step"]
    assert len(step_chunks) == 3, f"expected 3 step chunks, got {len(step_chunks)}: {[c.content for c in chunks]}"

    assert "Step 1" in step_chunks[0].content
    assert "Open the right door" in step_chunks[0].content
    assert "Step 2" in step_chunks[1].content
    assert "Rotate the two blue fuser handles" in step_chunks[1].content
    assert "Step 3" in step_chunks[2].content

    # The failure mode from issue #3126 is a single 5000-char blob (or chunks
    # that don't align with step boundaries at all). Guard against both.
    for chunk in step_chunks:
        assert len(chunk.content) < 500, "chunk looks like a fixed-size split, not a step boundary"
        assert chunk.content.count("Step ") == 1, "chunk should contain exactly one step"


def test_procedure_chunking_strategy_handles_document_with_no_step_markers():
    strategy = ProcedureChunkingStrategy()
    document = Document(id="sec-untitled", content="Just some plain prose with no steps.", meta_data={})

    chunks = strategy.chunk(document)

    assert len(chunks) == 1
    assert chunks[0].meta_data["chunk_type"] == "section_body"


def _fig(number: str, page: int) -> DocBlock:
    return DocBlock(kind="figure", page_number=page, figure=FigureCrop(figure_number=number, page_number=page, caption="", image=Image.new("RGB", (2, 2))))


def _table(number: str, page: int) -> DocBlock:
    return DocBlock(kind="table", page_number=page, table=TableBlock(table_number=number, page_number=page, caption="", markdown="| a | b |\n|---|---|\n| 1 | 2 |"))


def _heading(text: str, level: int, page: int) -> DocBlock:
    return DocBlock(kind="heading", page_number=page, text=text, heading_level=level)


def _para(text: str, page: int) -> DocBlock:
    return DocBlock(kind="paragraph", page_number=page, text=text)


def _step(text: str, page: int) -> DocBlock:
    return DocBlock(kind="list_item", page_number=page, text=text)


def _warning(text: str, page: int) -> DocBlock:
    return DocBlock(kind="warning", page_number=page, text=text)


def test_section_builder_groups_steps_warnings_and_figures():
    blocks = [
        _heading("Remove the fuser", 1, 42),
        _warning("WARNING: The fuser might be hot.", 42),
        _step("Open the right door.", 42),
        _step("Rotate the two blue fuser handles toward the center.", 42),
        _step("Grasp the handles and slide the fuser out.", 42),
        _fig("1-12", 42),
        _fig("1-13", 42),
    ]

    sections = SectionBuilder().build(blocks)

    assert len(sections) == 1
    section = sections[0]
    assert section.title == "Remove the fuser"
    assert len(section.steps) == 3
    assert section.warnings == ["WARNING: The fuser might be hot."]
    assert section.figure_numbers == ["1-12", "1-13"]
    assert "Step 1: Open the right door." in section.full_text


def test_section_builder_keeps_prose_only_section_with_no_list_items():
    """Regression test for a real bug found against the manual: a section
    like "Supported paper types for the input trays and duplexer" has a
    heading followed ONLY by plain paragraphs, no list items at all. An
    earlier version dropped the entire section (heading included) because
    it only kept sections with at least one step, and ignored plain
    paragraph blocks outright -- so this real, page-located content was
    completely unindexed and unretrievable."""
    blocks = [
        _heading("Supported paper types for the input trays and duplexer", 1, 31),
        _para(
            "Tray 1, Tray 2, and the 3x500-sheet trays support several types of paper in the following weight range: 60-220 g/m2 (16-58 lb).",
            31,
        ),
        _para(
            "The 3,500-sheet high-capacity trays support cut-sheet paper in the following weight range: 60-120 g/m2 (16-32 lb).",
            31,
        ),
        _para("The automatic duplex printing unit supports paper in the following weight range: 60-220 g/m2 (16-58 lb).", 31),
    ]

    sections = SectionBuilder().build(blocks)

    assert len(sections) == 1
    section = sections[0]
    assert section.title == "Supported paper types for the input trays and duplexer"
    assert section.steps == []
    assert len(section.intro) == 3
    assert "Tray 1, Tray 2, and the 3x500-sheet trays support" in section.full_text
    assert "automatic duplex printing unit supports paper" in section.full_text
    assert section.has_own_content is True


def test_section_builder_attaches_explanatory_text_to_open_step():
    """A step (list_item) is often followed by an explanatory paragraph on
    the same conceptual step -- that prose must stay attached to the step
    it explains, not get dropped or float into section-level intro.

    (A WARNING/CAUTION/NOTE-prefixed line is intentionally NOT used here --
    those always go to the section-level `warnings` bucket regardless of
    which step they follow, per the always-surface-warnings design; this
    test covers plain explanatory prose that isn't a safety notice.)"""
    blocks = [
        _heading("Imaging drum", 1, 38),
        _step("Remove the imaging drum.", 38),
        _para("The imaging drum is a customer-replaceable unit located behind the front door.", 38),
    ]

    sections = SectionBuilder().build(blocks)

    assert len(sections) == 1
    section = sections[0]
    assert len(section.steps) == 1
    assert "Remove the imaging drum." in section.steps[0]
    assert "customer-replaceable unit located behind the front door" in section.steps[0]


def test_section_builder_builds_parent_child_hierarchy_from_heading_levels():
    """Docling exposes real heading depth (SectionHeaderItem.level). A
    level-2 heading nested under a level-1 heading must become a child
    section, and a sibling level-1 heading must close out the previous
    level-1's subtree rather than nesting under it."""
    blocks = [
        _heading("Removal and replacement", 1, 20),
        _heading("Supported paper sizes and types", 2, 28),
        _para("Intro to paper sizes and types.", 28),
        _heading("Supported paper types for the input trays and duplexer", 3, 31),
        _para("Tray 1, Tray 2, and the 3x500-sheet trays support several types of paper.", 31),
        _heading("Supported paper sizes for the finishing accessories", 3, 33),
        _para("Finishing accessory paper sizes described here.", 33),
        _heading("Fuser removal", 2, 44),
        _step("Open the right door.", 44),
    ]

    sections = SectionBuilder().build(blocks)
    paths = build_section_paths(sections)

    by_title = {s.title: s for s in sections}

    assert by_title["Removal and replacement"].parent_index is None
    assert sections[by_title["Supported paper sizes and types"].parent_index].title == "Removal and replacement"
    assert (
        sections[by_title["Supported paper types for the input trays and duplexer"].parent_index].title
        == "Supported paper sizes and types"
    )
    # A sibling level-3 heading must NOT nest under the previous level-3 --
    # both should share the same level-2 parent.
    assert (
        sections[by_title["Supported paper sizes for the finishing accessories"].parent_index].title
        == "Supported paper sizes and types"
    )
    # "Fuser removal" is a level-2 sibling of "Supported paper sizes and
    # types", so it must NOT be nested under it.
    assert sections[by_title["Fuser removal"].parent_index].title == "Removal and replacement"

    assert paths[by_title["Supported paper types for the input trays and duplexer"].index] == (
        "Removal and replacement > Supported paper sizes and types > "
        "Supported paper types for the input trays and duplexer"
    )


def test_section_builder_reparents_toc_bullet_children_when_heading_levels_are_flat():
    """Regression test for the real manual: every section_header comes back
    from Docling at heading_level=1 (no real depth exposed), but the parent
    section's bullet list repeats each subsection's exact title verbatim
    (a table-of-contents-style index). That's a reliable signal to reparent
    the later section under the one whose bullet named it, even though the
    stack-based level tracking alone would leave everything as flat
    siblings."""
    blocks = [
        _heading("Supported paper sizes and types", 1, 28),
        _para("If the product is experiencing assembly failure, use the tables in this section.", 28),
        _step("Supported paper sizes for the input trays and duplexer", 28),
        _step("Supported paper types for the input trays and duplexer", 28),
        _heading("Supported paper sizes for the input trays and duplexer", 1, 29),
        _table("1-1", 30),
        _heading("Supported paper types for the input trays and duplexer", 1, 31),
        _para("Tray 1, Tray 2, and the 3x500-sheet trays support several types of paper.", 31),
    ]

    sections = SectionBuilder().build(blocks)
    paths = build_section_paths(sections)
    by_title = {s.title: s for s in sections}

    parent = by_title["Supported paper sizes and types"]
    sizes_child = by_title["Supported paper sizes for the input trays and duplexer"]
    types_child = by_title["Supported paper types for the input trays and duplexer"]

    assert sizes_child.parent_index == parent.index
    assert types_child.parent_index == parent.index
    assert paths[types_child.index] == "Supported paper sizes and types > Supported paper types for the input trays and duplexer"


def test_section_builder_captures_tables():
    blocks = [
        _heading("Supported paper sizes for the input trays and duplexer", 1, 29),
        _table("1-1", 30),
    ]

    sections = SectionBuilder().build(blocks)

    assert len(sections) == 1
    assert sections[0].table_numbers == ["1-1"]
