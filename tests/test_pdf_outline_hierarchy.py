"""Regression tests for the PDF-outline hierarchy (src/ingestion/outline.py).

The real failure these guard: Docling reports `SectionHeaderItem.level` as 1
for every heading in both ingested documents, so `SectionBuilder` produced a
flat list -- 82 of the HP manual's 92 sections had a `section_path` that was
just their own title. The PDF's bookmark tree has the depth Docling doesn't.
"""

from __future__ import annotations

from src.ingestion.chunking import SectionBuilder, breadcrumb, build_section_paths
from src.ingestion.outline import OutlineEntry, apply_outline_levels, normalize_title
from src.ingestion.parse import DocBlock


def _heading(text: str, page: int) -> DocBlock:
    # Level 1 for every heading, which is what Docling actually reports here.
    return DocBlock(kind="heading", page_number=page, text=text, heading_level=1)


def _paragraph(text: str, page: int) -> DocBlock:
    return DocBlock(kind="paragraph", page_number=page, text=text)


def test_section_hierarchy_comes_from_pdf_bookmarks_when_docling_heading_levels_are_flat():
    blocks = [
        _heading("1 Removal and replacement", 25),
        _heading("Hard-disk drive (HDD) or solid-state memory (SSM)", 48),
        _heading("Remove the HDD", 49),
        _paragraph("Disconnect two connectors (callout 1).", 49),
    ]
    outline = [
        OutlineEntry(title="Removal and replacement", page_number=25, level=1),
        OutlineEntry(title="Hard-disk drive (HDD) or solid-state memory (SSM)", page_number=48, level=3),
        OutlineEntry(title="Remove the HDD", page_number=49, level=4),
    ]

    assert apply_outline_levels(blocks, outline) == 3

    sections = SectionBuilder().build(blocks)
    paths = build_section_paths(sections)
    deepest = next(s for s in sections if s.title == "Remove the HDD")

    assert paths[deepest.index] == (
        "1 Removal and replacement > Hard-disk drive (HDD) or solid-state memory (SSM) > Remove the HDD"
    )


def test_a_heading_missing_from_the_outline_nests_under_the_last_one_that_matched():
    """Docling reads "WARNING! The fuser might be hot." as a heading, and the
    front matter carries no bookmarks at all. Both belong under the section
    they interrupt, not alongside it."""
    blocks = [
        _heading("Fuser", 44),
        _heading("WARNING! The fuser might be hot.", 44),
    ]
    outline = [OutlineEntry(title="Fuser", page_number=44, level=2)]

    assert apply_outline_levels(blocks, outline) == 1
    assert [b.heading_level for b in blocks] == [2, 3]

    sections = SectionBuilder().build(blocks)
    assert sections[1].parent_index == sections[0].index


def test_a_document_with_no_bookmarks_keeps_doclings_own_heading_levels():
    """The Tamil textbook has zero bookmarks -- the outline pass has to be a
    no-op there, leaving the TOC-bullet heuristic as the only tier."""
    blocks = [_heading("ஒளி", 1), _heading("ஒளியின் தன்மை", 2)]

    assert apply_outline_levels(blocks, outline=[]) == 0
    assert [b.heading_level for b in blocks] == [1, 1]


def test_a_repeated_bookmark_title_resolves_to_the_one_on_this_page():
    """"Overview" appears at several depths in a long manual; the page is the
    only thing that says which one a given heading is."""
    blocks = [_heading("Overview", 120)]
    outline = [
        OutlineEntry(title="Overview", page_number=30, level=2),
        OutlineEntry(title="Overview", page_number=120, level=4),
    ]

    apply_outline_levels(blocks, outline)
    assert blocks[0].heading_level == 4


def test_the_toc_bullet_heuristic_still_runs_when_the_outline_gave_no_depth():
    """Tier three, guarding the Tamil-textbook path: gating it on "the outline
    produced real depth" must not turn it off for a document that has no
    outline at all."""
    blocks = [
        _heading("Supported paper sizes and types", 28),
        DocBlock(kind="list_item", page_number=28, text="Supported paper types for the input trays and duplexer"),
        _heading("Supported paper types for the input trays and duplexer", 31),
        _paragraph("Tray 1 supports the following paper types.", 31),
    ]

    sections = SectionBuilder().build(blocks)
    assert sections[1].parent_index == sections[0].index


def test_the_toc_bullet_heuristic_does_not_reparent_what_the_bookmark_tree_placed():
    """An exact title match is a weaker signal than the PDF's own tree, so
    once real depth exists the heuristic must stay out of the way -- it can
    only move a correctly-placed section somewhere worse."""
    blocks = [
        _heading("Parts removal order", 28),
        DocBlock(kind="list_item", page_number=28, text="Fuser"),
        _heading("Customer-self repair assemblies", 37),
        _heading("Fuser", 44),
        _paragraph("Rotate the blue handles.", 44),
    ]
    outline = [
        OutlineEntry(title="Parts removal order", page_number=28, level=2),
        OutlineEntry(title="Customer-self repair assemblies", page_number=37, level=1),
        OutlineEntry(title="Fuser", page_number=44, level=2),
    ]
    apply_outline_levels(blocks, outline)

    sections = SectionBuilder().build(blocks)
    fuser = next(s for s in sections if s.title == "Fuser")
    assert sections[fuser.parent_index].title == "Customer-self repair assemblies"


def test_a_docling_chapter_number_prefix_still_matches_its_bookmark():
    """Docling keeps the printed chapter number ("1 Removal and replacement"),
    the bookmark does not. Chapter headings are the top of the tree, so
    missing them would flatten everything beneath."""
    assert normalize_title("1 Removal and replacement") == normalize_title("Removal and replacement")


def test_chunk_text_leads_with_the_ancestor_breadcrumb_not_the_bare_section_title():
    """A step chunk shares no vocabulary with the question that should find
    it; the connecting words live in the section's ancestors."""
    sections = SectionBuilder().build(
        [
            DocBlock(kind="heading", page_number=44, text="Removal and replacement", heading_level=1),
            DocBlock(kind="heading", page_number=44, text="Fuser", heading_level=2),
            DocBlock(kind="list_item", page_number=44, text="Rotate the blue handles and pull the unit straight out."),
        ]
    )
    paths = build_section_paths(sections)
    fuser = next(s for s in sections if s.title == "Fuser")

    heading = breadcrumb("HP Color LaserJet M855 Repair Manual", paths[fuser.index])
    assert heading == "HP Color LaserJet M855 Repair Manual > Removal and replacement > Fuser"

    body = fuser.body_text(heading)
    assert body.startswith(heading)
    assert "Rotate the blue handles" in body
    # The citation-grade record keeps the plain title.
    assert fuser.full_text.startswith("Fuser")
