"""Real heading depth, read from the PDF's own bookmark tree.

Docling's `SectionHeaderItem.level` is uniformly 1 for both documents
ingested so far, so `SectionBuilder` had nothing to build a hierarchy out
of: measured against the HP manual's first 100 pages, 82 of 92 sections
resolved to a `section_path` that was just their own title, and
`max(heading_level)` was 1. The TOC-bullet heuristic in
`src/ingestion/chunking.py` recovered ten real parent/child pairs out of
ninety-two, which is real but nowhere near a tree.

A professionally produced manual carries that tree already, as PDF
bookmarks. The same manual exposes 586 of them, six levels deep, and every
one of the 57 that matches a Docling heading agrees with it on the page
number exactly. That is the hierarchy, for free, with no API calls and no
heuristics about font size.

This is best-effort by design. `pypdfium2` is already a dependency
(`count_pdf_pages`), a PDF with no outline returns nothing and leaves the
blocks exactly as Docling produced them -- which is not hypothetical, the
Tamil textbook has zero bookmarks -- and the TOC-bullet heuristic still runs
afterwards for whatever the outline did not reach.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from src.ingestion.parse import DocBlock

logger = logging.getLogger(__name__)

# "1 Removal and replacement" (Docling, which keeps the printed chapter
# number) against "Removal and replacement" (the bookmark, which does not).
# Stripped from both sides so chapter headings -- the top of the tree, and so
# the matches that decide the depth of everything under them -- still match.
_LEADING_NUMBER_RE = re.compile(r"^\d+(\.\d+)*[.)]?\s+")

# Every matched heading in the reference document agreed with its bookmark on
# the page exactly. One page of slack covers a heading Docling attributes to
# the page it continues onto; beyond that a same-titled heading elsewhere in
# the book is the likelier explanation than a mis-attributed one here.
PAGE_TOLERANCE = 1


@dataclass(frozen=True)
class OutlineEntry:
    title: str
    page_number: int  # 1-based, matching DocBlock.page_number
    level: int  # 1-based depth; pypdfium2's top-level bookmarks are 0


def normalize_title(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip().lower().strip(".").strip()
    return _LEADING_NUMBER_RE.sub("", collapsed).strip()


def read_pdf_outline(pdf_path: Path) -> list[OutlineEntry]:
    """The PDF's bookmark tree, flattened. Empty when the document has none,
    or when anything at all goes wrong -- an outline is an improvement to the
    hierarchy, never a reason to fail an ingestion."""
    try:
        import pypdfium2

        entries: list[OutlineEntry] = []
        with pypdfium2.PdfDocument(str(pdf_path)) as pdf:
            for bookmark in pdf.get_toc():
                destination = bookmark.get_dest()
                if destination is None:
                    continue
                title = bookmark.get_title()
                if not title or not title.strip():
                    continue
                entries.append(
                    OutlineEntry(
                        title=title.strip(),
                        page_number=destination.get_index() + 1,
                        level=bookmark.level + 1,
                    )
                )
        return entries
    except Exception:
        logger.warning("Could not read the PDF outline of %s; heading depth falls back to Docling's.", pdf_path, exc_info=True)
        return []


def apply_outline_levels(blocks: list[DocBlock], outline: list[OutlineEntry]) -> int:
    """Rewrite each heading block's `heading_level` from the bookmark tree,
    in place. Returns how many headings the outline actually accounted for.

    A heading the outline does not mention is nested one level under the last
    heading it did: in this manual those are the front matter (which carries
    no bookmarks at all) and Docling's occasional misreading of a `WARNING!`
    or `Before proceeding, remove the following assemblies:` line as a
    heading. Both belong under the section they interrupt rather than
    alongside it, which is where a flat level would put them.
    """
    if not outline:
        return 0

    by_title: dict[str, list[OutlineEntry]] = {}
    for entry in outline:
        by_title.setdefault(normalize_title(entry.title), []).append(entry)

    matched = 0
    # The document title (level 0) is the root and is never an outline entry.
    last_matched_level = 0

    for block in blocks:
        if block.kind != "heading" or block.heading_level == 0:
            continue

        candidates = by_title.get(normalize_title(block.text))
        entry = _closest_entry(candidates, block.page_number)
        if entry is None:
            block.heading_level = last_matched_level + 1
            continue

        block.heading_level = entry.level
        last_matched_level = entry.level
        matched += 1

    return matched


def _closest_entry(candidates: list[OutlineEntry] | None, page_number: int) -> OutlineEntry | None:
    """The same title appears at several depths in a long manual ("Overview",
    "Reinstall the ..."), so the page decides which one this heading is."""
    if not candidates:
        return None
    best = min(candidates, key=lambda entry: abs(entry.page_number - page_number))
    if abs(best.page_number - page_number) <= PAGE_TOLERANCE:
        return best
    # A title that occurs exactly once in the whole outline is still that
    # entry even if the pages disagree; there is nothing else it could be.
    return candidates[0] if len(candidates) == 1 else None
