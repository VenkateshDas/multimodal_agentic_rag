"""Docling parse (spec docs/mvp_product_spec.md section 5, steps 1-4), generalized.

Walks the whole DoclingDocument in true reading order and emits a single
flat, globally-ordered list of `DocBlock`s -- headings (with real depth),
paragraphs, list items, warnings, tables, and figures. This is deliberately
NOT scoped to "numbered procedure" content: a manual mixes numbered repair
procedures with prose reference sections (paper sizes, specs, supported
media, etc.), and every block type must survive parsing so the section
builder (src/ingestion/sectioning.py) can group them into a real
section/subsection hierarchy rather than assuming everything is a procedure.

No separate "is this page a figure/table page" model call is needed --
Docling's own detection output drives all of this.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling_core.types.doc import DocItemLabel, DoclingDocument, PictureItem, TableItem, TextItem
from PIL import Image

FIGURE_CAPTION_RE = re.compile(r"Figure\s+([0-9]+-[0-9]+)", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"Table\s+([0-9]+-[0-9]+)", re.IGNORECASE)
NUMBERED_REF_RE = re.compile(r"^([0-9]+)-([0-9]+)$")
WARNING_RE = re.compile(r"^\s*(WARNING|CAUTION|NOTE)\b", re.IGNORECASE)

# Docling labels that carry no indexable content of their own (running
# headers/footers, raw formula/code source, etc.) -- everything else that
# isn't a heading/list-item/caption is treated as indexable prose.
NON_CONTENT_TEXT_LABELS = {
    DocItemLabel.PAGE_HEADER.value,
    DocItemLabel.PAGE_FOOTER.value,
    DocItemLabel.CAPTION.value,  # consumed via figure/table caption_text() instead
}
HEADING_LABELS = {DocItemLabel.SECTION_HEADER.value, DocItemLabel.TITLE.value}


@dataclass
class FigureCrop:
    figure_number: str  # e.g. "1-12"
    page_number: int
    caption: str
    image: Image.Image


@dataclass
class TableBlock:
    table_number: str  # e.g. "1-1", or a "pPAGE-i" placeholder if uncaptioned
    page_number: int
    caption: str
    markdown: str


@dataclass
class DocBlock:
    """One unit of content in true document reading order."""

    kind: str  # "heading" | "paragraph" | "list_item" | "warning" | "table" | "figure"
    page_number: int
    text: str = ""
    heading_level: int | None = None  # only set when kind == "heading" (0 = document title)
    figure: FigureCrop | None = None  # only set when kind == "figure"
    table: TableBlock | None = None  # only set when kind == "table"


# A page carrying at least this many extractable characters is a page whose
# text Docling can read directly. Body pages of both ingested documents run
# 2500-3100; a chapter-opener plate or a full-page figure runs near zero,
# which is why the decision is made on an average over sampled pages rather
# than on any single one.
MIN_CHARS_PER_PAGE_FOR_TEXT_LAYER = 200
TEXT_LAYER_SAMPLE_PAGES = 20


def has_text_layer(pdf_path: Path) -> bool:
    """Whether the PDF carries extractable text, i.e. whether OCR has anything
    to add.

    OCR is not free and, on a document like the Tamil textbook, not useful:
    Docling's `auto` engine selects RapidOCR, which loads the `ch_PP-OCRv4_*`
    models -- Chinese and English, with no Tamil in the recognition dictionary
    -- so every Tamil region logs "RapidOCR returned empty result!" and returns
    nothing. Measured over the first 100 pages in the container, OCR produced
    *identical* Tamil character counts (195,504 either way) for 44% more parse
    time (348s against 196s).

    Best-effort: anything unreadable here means leaving OCR on, which is the
    behaviour this replaces.
    """
    try:
        import pypdfium2

        with pypdfium2.PdfDocument(str(pdf_path)) as pdf:
            page_count = len(pdf)
            if not page_count:
                return False
            step = max(1, page_count // TEXT_LAYER_SAMPLE_PAGES)
            sampled = range(0, page_count, step)
            total = sum(len(pdf[i].get_textpage().get_text_bounded()) for i in sampled)
            return total / len(list(sampled)) >= MIN_CHARS_PER_PAGE_FOR_TEXT_LAYER
    except Exception:
        return False


def build_converter(do_ocr: bool = True) -> DocumentConverter:
    pipeline_options = PdfPipelineOptions()
    pipeline_options.generate_picture_images = True
    pipeline_options.images_scale = 2.0  # ~144 DPI crops, sharp enough for the VLM prompt
    pipeline_options.do_table_structure = True
    # Docling defaults this to True and OCRs every bitmap region. It stays on
    # for a scan, where it is the only way to read the page at all.
    pipeline_options.do_ocr = do_ocr
    return DocumentConverter(
        format_options={
            # Docling's default (docling-parse) backend scrambles combining
            # vowel signs for complex-script text -- confirmed against the
            # Tamil manual, whose source PDF text layer is clean when read
            # directly via pypdfium2 but comes out with reordered matras and
            # stray control characters through docling-parse. The pypdfium2
            # backend reads the PDF's actual logical Unicode order and does
            # not have this bug. OCR (`do_ocr`, left at Docling's default) is
            # independent of the backend choice and still covers genuinely
            # image-only regions.
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options, backend=PyPdfiumDocumentBackend),
        }
    )


def _ref_number_from_caption(pattern: re.Pattern, caption: str, fallback_index: int, page_number: int) -> str:
    match = pattern.search(caption)
    if match:
        return match.group(1)
    return f"p{page_number}-{fallback_index}"


def count_pdf_pages(pdf_path: Path) -> int | None:
    """How many pages the source PDF actually has.

    Recorded so the UI can say "pages 1-30 of 30 indexed" rather than just
    "30 sections". Without it there is no way to tell a fully-indexed 30-page
    extract from a 865-page manual truncated by a page range -- which is
    exactly how a correctly-indexed 30-page file got reported as a retrieval
    bug. Best-effort: a page count is never worth failing an ingestion over.
    """
    try:
        import pypdfium2

        with pypdfium2.PdfDocument(str(pdf_path)) as pdf:
            return len(pdf)
    except Exception:
        return None


def parse_pdf(pdf_path: Path) -> DoclingDocument:
    converter = build_converter(do_ocr=not has_text_layer(pdf_path))
    result = converter.convert(str(pdf_path))
    return result.document


def extract_blocks(doc: DoclingDocument) -> list[DocBlock]:
    """Walk the DoclingDocument in true reading order, emitting one DocBlock
    per figure, table, heading, list item, warning, or paragraph -- every
    piece of indexable content, not just numbered-procedure steps."""
    blocks: list[DocBlock] = []
    figure_counter: dict[int, int] = {}
    table_counter: dict[int, int] = {}

    for item, _level in doc.iterate_items(with_groups=False, traverse_pictures=False):
        if not item.prov:
            continue
        page_no = item.prov[0].page_no

        if isinstance(item, PictureItem):
            caption = item.caption_text(doc) or ""
            figure_counter[page_no] = figure_counter.get(page_no, 0) + 1
            figure_number = _ref_number_from_caption(FIGURE_CAPTION_RE, caption, figure_counter[page_no], page_no)
            image = item.get_image(doc)
            if image is not None:
                blocks.append(
                    DocBlock(
                        kind="figure",
                        page_number=page_no,
                        figure=FigureCrop(figure_number=figure_number, page_number=page_no, caption=caption, image=image),
                    )
                )

        elif isinstance(item, TableItem):
            caption = item.caption_text(doc) or ""
            table_counter[page_no] = table_counter.get(page_no, 0) + 1
            table_number = _ref_number_from_caption(TABLE_CAPTION_RE, caption, table_counter[page_no], page_no)
            try:
                markdown = item.export_to_markdown(doc)
            except Exception:
                markdown = ""
            if markdown.strip():
                blocks.append(
                    DocBlock(
                        kind="table",
                        page_number=page_no,
                        table=TableBlock(table_number=table_number, page_number=page_no, caption=caption, markdown=markdown),
                    )
                )

        elif isinstance(item, TextItem):
            label = item.label.value if hasattr(item.label, "value") else str(item.label)
            text = item.text.strip()
            if not text or label in NON_CONTENT_TEXT_LABELS:
                continue

            if label == DocItemLabel.TITLE.value:
                blocks.append(DocBlock(kind="heading", page_number=page_no, text=text, heading_level=0))
            elif label == DocItemLabel.SECTION_HEADER.value:
                level = getattr(item, "level", 1) or 1
                blocks.append(DocBlock(kind="heading", page_number=page_no, text=text, heading_level=level))
            elif WARNING_RE.match(text):
                blocks.append(DocBlock(kind="warning", page_number=page_no, text=text))
            elif label == DocItemLabel.LIST_ITEM.value:
                blocks.append(DocBlock(kind="list_item", page_number=page_no, text=text))
            else:
                # Plain prose: body text, paragraphs, footnotes, etc. -- every
                # other label is still real, indexable manual content.
                blocks.append(DocBlock(kind="paragraph", page_number=page_no, text=text))

    _interpolate_missing_figure_numbers(blocks)
    return blocks


def _interpolate_missing_figure_numbers(blocks: list[DocBlock]) -> None:
    """Multi-panel sequential figures (e.g. a 3-step exploded-view sequence)
    sometimes share a page without Docling attaching a distinct "Figure N-M"
    caption to every panel -- one panel gets caption-matched, its neighbors
    fall back to a `pPAGE-i` placeholder name. When two matched figures with
    exactly one unmatched figure directly between them (in reading order)
    are numbered 2 apart, the placeholder is almost certainly the missing
    middle figure -- relabel it instead of losing the binding."""
    figure_blocks = [b for b in blocks if b.kind == "figure"]
    for i in range(len(figure_blocks) - 2):
        before, middle, after = figure_blocks[i].figure, figure_blocks[i + 1].figure, figure_blocks[i + 2].figure
        match_before = NUMBERED_REF_RE.match(before.figure_number)
        match_after = NUMBERED_REF_RE.match(after.figure_number)
        if not (match_before and match_after) or NUMBERED_REF_RE.match(middle.figure_number):
            continue
        chapter_before, num_before = match_before.groups()
        chapter_after, num_after = match_after.groups()
        if chapter_before == chapter_after and int(num_after) == int(num_before) + 2:
            middle.figure_number = f"{chapter_before}-{int(num_before) + 1}"


def compute_version_hash(pdf_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
