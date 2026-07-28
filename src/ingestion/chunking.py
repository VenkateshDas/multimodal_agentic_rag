"""Section builder (spec section 5 step 6, generalized) and the corresponding
custom Agno `ChunkingStrategy` subclass (spec section 5 "Implementation
surface in Agno" + the day-one regression test against issue #3126).

A manual is not just a list of numbered repair procedures -- it mixes those
with prose reference sections (paper sizes, supported media, specs), tables,
and standalone figures, all organized in a real heading hierarchy (chapter >
section > subsection). `SectionBuilder` walks the flat, ordered `DocBlock`
list from `src/ingestion/parse.py` and reconstructs that hierarchy directly
from Docling's own heading depth (`SectionHeaderItem.level`), attaching every
piece of content -- warnings, numbered steps, prose paragraphs, table
references, figure references -- to the section that actually contains it.

This replaces an earlier "procedure-as-unit" version that only recognized
numbered-step content and silently dropped every prose-only section
(discovered against a real manual page: "Supported paper types for the
input trays and duplexer" has zero list items, only paragraphs, and was
being discarded entirely, heading included).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agno.knowledge.chunking.strategy import ChunkingStrategy
from agno.knowledge.document.base import Document

from src.ingestion.parse import DocBlock

STEP_MARKER_RE = re.compile(r"Step\s+\d+\s*:", re.IGNORECASE)


@dataclass
class Section:
    """One node in the manual's heading hierarchy (chapter/section/subsection)."""

    index: int  # position in the SectionBuilder's returned list == stable section ordinal
    title: str
    heading_level: int  # 0 = document/chapter title, 1+ = section_header depth
    parent_index: int | None
    warnings: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    intro: list[str] = field(default_factory=list)
    figure_numbers: list[str] = field(default_factory=list)
    table_numbers: list[str] = field(default_factory=list)
    page_start: int = 0
    page_end: int = 0

    @property
    def has_own_content(self) -> bool:
        """Whether this section has anything an agent could actually answer
        from, as opposed to being purely a structural heading whose real
        content lives entirely in child sections."""
        return bool(self.steps or self.intro or self.warnings or self.table_numbers)

    def body_text(self, heading: str | None = None) -> str:
        """`heading` replaces the section's own title at the top of the text.
        The chunks written for retrieval pass the full breadcrumb there (see
        `breadcrumb` and `src/ingestion/load.py`); `sections.full_text`, which
        is the citation-grade record, keeps the plain title."""
        parts = [self.title if heading is None else heading]
        parts.extend(self.intro)
        parts.extend(self.warnings)
        for i, step in enumerate(self.steps, start=1):
            parts.append(f"Step {i}: {step}")
        return "\n".join(p for p in parts if p)

    @property
    def full_text(self) -> str:
        return self.body_text()


def build_section_paths(sections: list[Section]) -> dict[int, str]:
    """Breadcrumb string per section, e.g. 'Removal and replacement > Supported
    paper sizes and types > Supported paper types for the input trays and
    duplexer' -- gives the agent (and citations) real document context
    beyond a bare title."""
    paths: dict[int, str] = {}

    def resolve(section: Section) -> str:
        if section.index in paths:
            return paths[section.index]
        if section.parent_index is None or not sections[section.parent_index].title:
            path = section.title
        else:
            parent_path = resolve(sections[section.parent_index])
            path = f"{parent_path} > {section.title}" if section.title else parent_path
        paths[section.index] = path
        return path

    for section in sections:
        resolve(section)
    return paths


def breadcrumb(document_title: str, section_path: str) -> str:
    """What a retrieval chunk leads with, instead of its bare section title.

    A step chunk reading "Rotate the blue handles and pull the unit straight
    out" shares almost no vocabulary with "how do I remove the fuser" -- the
    words that would connect them live in the ancestors of the section the
    step is in, and nowhere in the chunk. Prepending the breadcrumb puts them
    in the embedded text, and because retrieval here is hybrid, in the
    `to_tsvector` the BM25 arm searches as well.

    This is the deterministic part of Anthropic's contextual-retrieval
    result (contextual embeddings plus BM25 cut top-20 retrieval failures by
    49%) and it is free: `section_path` is already computed for every
    section. The LLM-written context sentence is the paid remainder and is
    deliberately not done here -- measure this first.
    """
    parts = [p for p in (document_title.strip(), section_path.strip()) if p]
    return " > ".join(parts)


def _normalize_title(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _reparent_table_of_contents_children(sections: list[Section]) -> None:
    """Docling's `SectionHeaderItem.level` is uniformly 1 for every heading
    in at least this manual -- it doesn't expose real visual heading depth,
    so the stack-based builder above produces an entirely flat structure.

    There's still a genuine, exploitable signal for real nesting though: this
    manual introduces a group of subsections with a bullet list whose items
    are the exact subsection titles verbatim (e.g. "Supported paper sizes and
    types" is followed by a bullet list including "Supported paper types for
    the input trays and duplexer", and a LATER heading repeats that exact
    text). A genuine procedure step essentially never exactly matches a
    later heading's title, so an exact match is a reliable enough signal to
    reparent that later section under the section whose bullet named it."""
    title_to_index = {_normalize_title(s.title): s.index for s in sections if s.title}

    for section in sections:
        for step_text in section.steps:
            child_index = title_to_index.get(_normalize_title(step_text))
            if child_index is not None and child_index > section.index:
                sections[child_index].parent_index = section.index


class SectionBuilder:
    """Reconstructs the manual's section/subsection hierarchy from a flat,
    ordered `DocBlock` list, using Docling's own heading depth where
    available, plus a table-of-contents-bullet heuristic (see
    `_reparent_table_of_contents_children`) for manuals where Docling
    doesn't expose real heading depth."""

    def build(self, blocks: list[DocBlock]) -> list[Section]:
        sections: list[Section] = []
        # stack of (heading_level, section_index), shallow-to-deep
        stack: list[tuple[int, int]] = []

        def current_section() -> Section | None:
            return sections[stack[-1][1]] if stack else None

        def open_section(title: str, level: int, page_number: int) -> Section:
            while stack and stack[-1][0] >= level:
                stack.pop()
            parent_index = stack[-1][1] if stack else None
            section = Section(
                index=len(sections),
                title=title,
                heading_level=level,
                parent_index=parent_index,
                page_start=page_number,
                page_end=page_number,
            )
            sections.append(section)
            stack.append((level, section.index))
            return section

        for block in blocks:
            section = current_section()

            if block.kind == "heading":
                section = open_section(block.text, block.heading_level or 1, block.page_number)
                continue

            if section is None:
                # Content before any heading at all (front matter) -- open an
                # untitled root section so it isn't silently dropped.
                section = open_section("", 0, block.page_number)

            section.page_end = block.page_number

            if block.kind == "warning":
                section.warnings.append(block.text)
            elif block.kind == "list_item":
                section.steps.append(block.text)
            elif block.kind == "paragraph":
                if section.steps:
                    # Explanatory prose right after a step almost always
                    # elaborates on that step -- keep it attached rather than
                    # letting it float as disconnected section-level intro.
                    section.steps[-1] += "\n" + block.text
                else:
                    section.intro.append(block.text)
            elif block.kind == "table":
                if block.table.table_number not in section.table_numbers:
                    section.table_numbers.append(block.table.table_number)
            elif block.kind == "figure":
                if block.figure.figure_number not in section.figure_numbers:
                    section.figure_numbers.append(block.figure.figure_number)

        # Tier three, and only when the tiers above it produced nothing. The
        # heuristic exists for the case where every heading level is 1
        # (src/ingestion/outline.py describes tiers one and two); once real
        # depth is present, letting an exact title match reparent a section
        # the PDF's own bookmark tree already placed can only move it
        # somewhere worse. Not hypothetical in either direction -- the HP
        # manual has 586 bookmarks and the Tamil textbook has none.
        if len({s.heading_level for s in sections if s.heading_level}) <= 1:
            _reparent_table_of_contents_children(sections)
        return sections


class ProcedureChunkingStrategy(ChunkingStrategy):
    """Agno `ChunkingStrategy` subclass, for use with Agno's own
    `Knowledge`/`Reader` machinery.

    This exists to satisfy the spec's explicit requirement (section 5) that
    ingestion have an Agno-native chunking surface, and to carry the day-one
    regression test guarding against Agno GitHub issue #3126 (a chunking_strategy
    silently ignored in favor of `FixedSizeChunking(chunk_size=5000)`). The main
    ingestion pipeline (src/ingestion/load.py) calls `SectionBuilder` directly
    against Docling's richer block-level output; this class re-derives step
    boundaries from a flattened text document by splitting on blank lines and
    "Step N:" markers, which is sufficient to prove chunk boundaries are NOT
    a fixed-size split.
    """

    def chunk(self, document: Document) -> list[Document]:
        if not document.content:
            return []

        content = self.clean_text(document.content)
        matches = list(STEP_MARKER_RE.finditer(content))

        if not matches:
            # No detected step markers -- treat the whole document as one
            # chunk rather than falling back to a fixed-size split.
            return [
                Document(
                    id=self._generate_chunk_id(document, 1),
                    content=content,
                    meta_data={**document.meta_data, "chunk_type": "section_body"},
                )
            ]

        chunks: list[Document] = []
        preamble = content[: matches[0].start()].strip()
        if preamble:
            chunks.append(
                Document(
                    id=self._generate_chunk_id(document, 0, prefix="preamble"),
                    content=preamble,
                    meta_data={**document.meta_data, "chunk_type": "section_preamble"},
                )
            )

        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            step_text = content[start:end].strip()
            chunks.append(
                Document(
                    id=self._generate_chunk_id(document, i + 1, prefix="step"),
                    content=step_text,
                    meta_data={**document.meta_data, "chunk_type": "procedure_step", "step_number": i + 1},
                )
            )

        return chunks
