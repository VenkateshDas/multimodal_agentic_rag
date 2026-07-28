"""End-to-end ingestion pipeline (spec docs/mvp_product_spec.md section 5, generalized).

fetch & hash -> Docling parse (headings, prose, steps, warnings, tables,
figures) -> figure crop export -> Qwen3.5-9B figure understanding -> section
hierarchy building -> chunk assembly (steps, prose bodies, tables, standalone
figures) -> embed -> load into Postgres (source-of-truth tables) and into
Agno's PgVector (the live agent's search index).

This indexes every part of the manual -- not just numbered repair
procedures. A prose reference section with no steps still gets a body
chunk; every table gets its own chunk (markdown + caption); every figure
gets its own retrievable chunk even if no step's callouts claimed it.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict

from agno.knowledge.document.base import Document as AgnoDocument
from psycopg import Connection
from psycopg.types.json import Json

from src.agent.collections import DEFAULT_COLLECTION_ID, get_collection
from src.agent.knowledge import get_vector_db, optimize_indexes
from src.db import get_connection, init_schema
from src.ingestion.chunking import Section, SectionBuilder, breadcrumb, build_section_paths
from src.ingestion.figure_prompt import FigureUnderstanding, understand_figures_batch
from src.ingestion.image_embedder import embed_figure_images_batch
from src.ingestion.object_store import ensure_bucket_exists, get_object_store_client, upload_crop
from src.ingestion.parse import (
    DocBlock,
    FigureCrop,
    TableBlock,
    compute_version_hash,
    count_pdf_pages,
    extract_blocks,
    parse_pdf,
)
from src.ingestion.outline import apply_outline_levels, read_pdf_outline

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[Dict[str, Any]], None]


def _patch_agno_document_embed_to_respect_precomputed_embeddings() -> None:
    """Agno's `PgVector._get_document_record()` calls `doc.embed(embedder)`
    unconditionally for every document passed to `upsert()` -- confirmed live:
    even though `insert_chunk()` below attaches a batch-computed `embedding`
    to each `AgnoDocument`, `vector_db.upsert()` silently discarded every one
    of them and recomputed one chunk at a time via `get_embedding_and_usage`,
    turning what should have been ~60 batched calls back into ~6000
    sequential ones -- the exact bottleneck this whole batching pass was
    meant to remove, just hiding one layer deeper, inside the library. No
    public option in `upsert()`/`insert()` to opt out. Patched narrowly:
    skip re-embedding only when `self.embedding` is already set."""
    original_embed = AgnoDocument.embed

    def embed_unless_already_set(self: AgnoDocument, embedder=None) -> None:
        if self.embedding is not None:
            return
        original_embed(self, embedder)

    AgnoDocument.embed = embed_unless_already_set


_patch_agno_document_embed_to_respect_precomputed_embeddings()


def _merge_tables_by_number(blocks: list[DocBlock]) -> dict[str, TableBlock]:
    """A table that spans a page break gets emitted as multiple separate
    Docling `TableItem`s sharing the same caption/table number (e.g. "Table
    1-1" continuing from page 30 onto page 31). Keying a plain dict
    comprehension by table_number silently keeps only the LAST occurrence
    and discards every earlier page's rows -- found against the real manual
    while fixing the same class of missing-content bug at the figure level.
    This merges all occurrences in document order instead."""
    merged: dict[str, TableBlock] = {}
    for block in blocks:
        if block.kind != "table":
            continue
        table = block.table
        existing = merged.get(table.table_number)
        if existing is None:
            merged[table.table_number] = table
        else:
            existing.markdown = f"{existing.markdown}\n{table.markdown}"
            existing.caption = existing.caption or table.caption
    return merged

CROPS_DIR = Path("data/crops")


@dataclass
class _PendingChunk:
    """Holds a chunk's DB fields between the section-walking pass (which
    knows the content) and the embedding pass (batched separately, see
    `_batch_embed_texts`) -- embedding one chunk at a time serialized
    thousands of OpenRouter round-trips in a single ingestion run."""

    chunk_id: str
    section: Section
    chunk_type: str
    content: str
    step_number: int | None = None
    figure_number: str | None = None
    table_number: str | None = None
    step_range: str | None = None


def _batch_embed_texts(embedder, texts: list[str]) -> list[list[float] | None]:
    if not texts or embedder is None:
        return [None] * len(texts)
    embeddings, _usage = asyncio.run(embedder.async_get_embeddings_batch_and_usage(texts))
    return embeddings


class IngestionCancelled(RuntimeError):
    """Raised at a checkpoint when `should_cancel()` says to stop.

    Cancellation is cooperative and checked between steps -- Docling's
    `convert()` is one uninterruptible call, so a cancel requested during
    parsing takes effect when parsing finishes. Figure understanding is the
    exception and the one that matters: it is the longest step on a
    figure-heavy document, and it checks before starting each figure.
    """


# Named for the UI's progress list. Order matches run_ingestion() exactly; a
# step added there must be added here or the reported indices go wrong.
INGESTION_STEPS = (
    "Hashing the PDF",
    "Parsing pages",
    "Understanding figures",
    "Uploading figure crops",
    "Embedding figure images",
    "Building sections",
    "Writing sections, figures and tables",
    "Embedding chunk text",
    "Updating the search index",
    "Building search indexes",
)


@dataclass
class IngestConfig:
    pdf_path: Path
    manual_id: str
    vendor: str
    title: str
    source_url: str | None = None
    product_model: str | None = None
    page_range: tuple[int, int] | None = None
    collection_id: str = DEFAULT_COLLECTION_ID


def _manual_already_ingested(conn: Connection, version_hash: str) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM manuals WHERE version_hash = %s", (version_hash,))
        return cur.fetchone() is not None


def _nearby_text_context_by_page(blocks: list[DocBlock]) -> dict[int, str]:
    """Grounding text per page, passed to the VLM prompt (spec section 4:
    passing adjacent text measurably improves callout->step binding
    accuracy) -- generalized beyond procedure manuals.

    Numbered `list_item` steps take priority when present (the repair-manual
    shape this was originally built for). A page with no numbered steps --
    the common case for a textbook or reference document -- still has real
    grounding available in its own prose; falling back to "(no numbered
    steps on this page)" instead of that prose is what silently starved the
    figure-understanding prompt of context for every non-procedural figure,
    since the model was never given anything about the page's actual
    subject matter to ground its description in."""
    steps_by_page: dict[int, list[str]] = {}
    paragraphs_by_page: dict[int, list[str]] = {}
    for block in blocks:
        if block.kind == "list_item":
            steps_by_page.setdefault(block.page_number, []).append(block.text)
        elif block.kind == "paragraph":
            paragraphs_by_page.setdefault(block.page_number, []).append(block.text)

    context_by_page: dict[int, str] = {}
    for page in set(steps_by_page) | set(paragraphs_by_page):
        if page in steps_by_page:
            context_by_page[page] = "\n".join(
                f"Step {i}: {text}" for i, text in enumerate(steps_by_page[page], start=1)
            )
        else:
            # Capped -- this is grounding context for one figure-understanding
            # prompt, not a request to reproduce the whole page.
            context_by_page[page] = "\n".join(paragraphs_by_page[page][:3])
    return context_by_page


def _save_crop(manual_id: str, fig: FigureCrop) -> Path:
    out_dir = CROPS_DIR / manual_id
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", fig.figure_number)
    path = out_dir / f"{safe_name}.png"
    fig.image.save(path, format="PNG")
    return path


def _crop_png_bytes(fig: FigureCrop) -> bytes:
    buf = io.BytesIO()
    fig.image.save(buf, format="PNG")
    return buf.getvalue()


UPLOAD_CONCURRENCY = 16


def _upload_crops_concurrently(minio_client, manual_id: str, figures: list[FigureCrop]) -> list[str]:
    """MinIO upload has no batch API, but each upload is an independent
    network round-trip -- running them one at a time serialized thousands of
    figures' worth of latency in a single ingestion run. Ordering matches
    `figures` so callers can zip results back onto figure numbers."""
    with ThreadPoolExecutor(max_workers=UPLOAD_CONCURRENCY) as pool:
        return list(
            pool.map(
                lambda fig: upload_crop(minio_client, manual_id, fig.figure_number, _crop_png_bytes(fig)),
                figures,
            )
        )


async def _run_figure_understanding(
    blocks: list[DocBlock],
    on_done: Callable[[int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, tuple[FigureCrop, FigureUnderstanding]]:
    """Runs Qwen3.5-9B over every figure in the document, concurrency-limited.
    Returns figure_number -> (crop, understanding)."""
    context_by_page = _nearby_text_context_by_page(blocks)
    jobs: list[tuple[FigureCrop, str]] = []
    for block in blocks:
        if block.kind != "figure":
            continue
        context = context_by_page.get(block.page_number, "(no nearby text found on this page)")
        jobs.append((block.figure, context))

    if not jobs:
        return {}

    batch_input = [(fig.image, fig.caption, context) for fig, context in jobs]
    results = await understand_figures_batch(batch_input, on_done=on_done, should_cancel=should_cancel)

    return {fig.figure_number: (fig, understanding) for (fig, _ctx), understanding in zip(jobs, results)}


def _figure_number_for_step(section: Section, step_index: int, figure_understandings: dict) -> str | None:
    """Uses the Qwen callout_step_map to find which figure (if any) documents
    this specific step -- this is what solves the callout<->step binding
    problem in the stored data, per spec section 3.

    A stray callout can claim a step that isn't really its figure's primary
    subject (e.g. a fuser-handle figure's secondary callout mislabeled as
    matching the *next* step). Taking the first figure with ANY matching
    callout is fragile to that noise, so instead we score every candidate
    figure by how many of its own callouts point to this step and take the
    best-scoring one -- the figure that's actually *about* this step should
    have most or all of its callouts agree."""
    best_fig_number: str | None = None
    best_score = 0
    for fig_number in section.figure_numbers:
        entry = figure_understandings.get(fig_number)
        if entry is None:
            continue
        _crop, understanding = entry
        values = list(understanding.callout_step_map.values())
        score = values.count(str(step_index))
        if score > best_score:
            best_score = score
            best_fig_number = fig_number
    return best_fig_number


def run_ingestion(
    config: IngestConfig,
    on_progress: "ProgressCallback | None" = None,
    should_cancel: "Callable[[], bool] | None" = None,
) -> None:
    """`on_progress` and `should_cancel` are optional and default to the CLI's
    behaviour (report nothing, never cancel), so `python -m src.ingestion.load`
    is unaffected."""

    def report(step_index: int, current: int | None = None, total: int | None = None) -> None:
        if on_progress is None:
            return
        on_progress(
            {
                "step": INGESTION_STEPS[step_index],
                "step_index": step_index + 1,
                "step_count": len(INGESTION_STEPS),
                "current": current,
                "total": total,
            }
        )

    def checkpoint() -> None:
        if should_cancel is not None and should_cancel():
            raise IngestionCancelled(f"Ingestion of {config.manual_id!r} was cancelled.")

    init_schema()
    report(0)
    checkpoint()
    version_hash = compute_version_hash(config.pdf_path)

    with get_connection() as conn:
        if _manual_already_ingested(conn, version_hash):
            logger.info("Manual %s (hash %s) already ingested, skipping.", config.manual_id, version_hash[:12])
            return

    report(1)
    checkpoint()
    logger.info("Parsing %s with Docling...", config.pdf_path)
    if config.page_range:
        from src.ingestion.parse import build_converter, has_text_layer

        do_ocr = not has_text_layer(config.pdf_path)
        logger.info("OCR %s: the PDF %s an extractable text layer.", "on" if do_ocr else "off", "lacks" if do_ocr else "has")
        result = build_converter(do_ocr=do_ocr).convert(str(config.pdf_path), page_range=config.page_range)
        doc = result.document
    else:
        doc = parse_pdf(config.pdf_path)
    blocks = extract_blocks(doc)
    heading_count = sum(1 for b in blocks if b.kind == "heading")
    matched_headings = apply_outline_levels(blocks, read_pdf_outline(config.pdf_path))
    logger.info("PDF outline accounted for %d of %d headings.", matched_headings, heading_count)
    logger.info(
        "Parsed %d blocks (%d headings, %d paragraphs, %d list items, %d warnings, %d tables, %d figures).",
        len(blocks),
        sum(1 for b in blocks if b.kind == "heading"),
        sum(1 for b in blocks if b.kind == "paragraph"),
        sum(1 for b in blocks if b.kind == "list_item"),
        sum(1 for b in blocks if b.kind == "warning"),
        sum(1 for b in blocks if b.kind == "table"),
        sum(1 for b in blocks if b.kind == "figure"),
    )

    figure_count = sum(1 for b in blocks if b.kind == "figure")
    report(2, 0, figure_count)
    checkpoint()
    figure_understandings = asyncio.run(
        _run_figure_understanding(
            blocks,
            on_done=(lambda done: report(2, done, figure_count)) if on_progress else None,
            should_cancel=should_cancel,
        )
    )
    logger.info("Ran figure understanding on %d figures.", len(figure_understandings))

    report(3)
    checkpoint()
    minio_client = get_object_store_client()
    ensure_bucket_exists(minio_client)

    fig_numbers = list(figure_understandings.keys())
    crops = [figure_understandings[n][0] for n in fig_numbers]

    crop_paths = {n: _save_crop(config.manual_id, crop) for n, crop in zip(fig_numbers, crops)}
    uploaded_keys = _upload_crops_concurrently(minio_client, config.manual_id, crops)
    crop_object_keys = dict(zip(fig_numbers, uploaded_keys))
    report(4, 0, len(crops))
    checkpoint()
    embedded_vectors = embed_figure_images_batch([crop.image for crop in crops])
    figure_embeddings = dict(zip(fig_numbers, embedded_vectors))

    report(5)
    checkpoint()
    tables_by_number = _merge_tables_by_number(blocks)

    sections = SectionBuilder().build(blocks)
    section_paths = build_section_paths(sections)
    logger.info("Built %d sections.", len(sections))

    collection = get_collection(config.collection_id)
    vector_db = get_vector_db(table_name=collection.table_name, content_language=collection.content_language)
    vector_db.create()

    # Last checkpoint. Everything below happens inside one transaction that is
    # committed at the end, so cancelling here would leave nothing behind
    # anyway -- but it also means a cancel arriving now is honoured only after
    # the write finishes, which is fast compared to parsing and figure work.
    report(6, 0, len(sections))
    checkpoint()

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO manuals (manual_id, vendor, product_model, title, source_url, version_hash, page_count)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (manual_id) DO UPDATE SET page_count = EXCLUDED.page_count
                """,
                (
                    config.manual_id,
                    config.vendor,
                    config.product_model,
                    config.title,
                    config.source_url,
                    version_hash,
                    count_pdf_pages(config.pdf_path),
                ),
            )

            section_ids = {s.index: f"{config.manual_id}:sec-{s.index}" for s in sections}

            for section in sections:
                parent_id = section_ids[section.parent_index] if section.parent_index is not None else None
                cur.execute(
                    """
                    INSERT INTO sections
                        (section_id, manual_id, parent_section_id, heading_level, title,
                         section_path, full_text, figure_numbers, table_numbers, page_range, order_index)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, int4range(%s, %s, '[]'), %s)
                    ON CONFLICT (section_id) DO NOTHING
                    """,
                    (
                        section_ids[section.index],
                        config.manual_id,
                        parent_id,
                        section.heading_level,
                        section.title,
                        section_paths[section.index],
                        section.full_text,
                        section.figure_numbers,
                        section.table_numbers,
                        section.page_start,
                        section.page_end,
                        section.index,
                    ),
                )

            # Reverse-lookup: which section owns a given figure/table number,
            # for the figures/tables tables' section_id FK.
            figure_to_section: dict[str, str] = {}
            table_to_section: dict[str, str] = {}
            for section in sections:
                for fig_number in section.figure_numbers:
                    figure_to_section.setdefault(fig_number, section_ids[section.index])
                for table_number in section.table_numbers:
                    table_to_section.setdefault(table_number, section_ids[section.index])

            for fig_number, (crop, understanding) in figure_understandings.items():
                figure_id = f"{config.manual_id}:fig-{fig_number}"
                cur.execute(
                    """
                    INSERT INTO figures
                        (figure_id, manual_id, section_id, figure_number, page_number, crop_image_path,
                         crop_object_key, vlm_description, callout_step_map)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (figure_id) DO NOTHING
                    """,
                    (
                        figure_id,
                        config.manual_id,
                        figure_to_section.get(fig_number),
                        fig_number,
                        crop.page_number,
                        str(crop_paths[fig_number]),
                        crop_object_keys[fig_number],
                        understanding.as_vlm_description_text(),
                        Json(understanding.callout_step_map),
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO figure_embeddings (figure_id, manual_id, embedding)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (figure_id) DO NOTHING
                    """,
                    (figure_id, config.manual_id, figure_embeddings[fig_number]),
                )

            for table_number, table in tables_by_number.items():
                table_id = f"{config.manual_id}:table-{table_number}"
                cur.execute(
                    """
                    INSERT INTO tables
                        (table_id, manual_id, section_id, table_number, page_number, caption, markdown_content)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (table_id) DO NOTHING
                    """,
                    (
                        table_id,
                        config.manual_id,
                        table_to_section.get(table_number),
                        table_number,
                        table.page_number,
                        table.caption,
                        table.markdown,
                    ),
                )

            pending_chunks: list[_PendingChunk] = []

            def insert_chunk(chunk_id: str, section: Section, chunk_type: str, content: str, *, step_number=None, figure_number=None, table_number=None, step_range=None) -> None:
                pending_chunks.append(
                    _PendingChunk(chunk_id, section, chunk_type, content, step_number, figure_number, table_number, step_range)
                )

            for section in sections:
                section_id = section_ids[section.index]
                # Every chunk leads with the breadcrumb rather than the bare
                # section title -- see chunking.breadcrumb for why, and note
                # that `sections.full_text` above deliberately keeps the plain
                # title, since that column is the citation-grade record.
                heading = breadcrumb(config.title, section_paths[section.index])
                preamble = "\n".join([heading, *section.warnings]).strip()
                figures_bound_to_a_step: set[str] = set()

                if section.steps:
                    for step_index, step_text in enumerate(section.steps, start=1):
                        figure_number = _figure_number_for_step(section, step_index, figure_understandings)
                        if figure_number:
                            figures_bound_to_a_step.add(figure_number)
                        content = (
                            f"{preamble}\nStep {step_index}: {step_text}" if preamble else f"Step {step_index}: {step_text}"
                        )
                        insert_chunk(
                            f"{section_id}:step-{step_index}",
                            section,
                            "step",
                            content,
                            step_number=step_index,
                            figure_number=figure_number,
                            step_range=str(step_index),
                        )
                elif section.intro or section.warnings:
                    # Prose-only reference/spec section (no numbered steps) --
                    # without this branch these sections would have zero
                    # chunks, making them unsearchable even though the content
                    # was captured. This is exactly the bug found against the
                    # real manual's "Supported paper types for the input trays
                    # and duplexer" section (page 31): intro-only content with
                    # no list items was silently unindexed end-to-end.
                    insert_chunk(
                        f"{section_id}:body", section, "section_body", section.body_text(heading), step_range="body"
                    )

                for table_number in section.table_numbers:
                    table = tables_by_number.get(table_number)
                    if table is None:
                        continue
                    table_heading = f"{heading} -- Table {table.caption or table.table_number}".strip(" -")
                    content = f"{table_heading}\n{table.markdown}"
                    insert_chunk(f"{section_id}:table-{table_number}", section, "table", content, table_number=table_number)

                for fig_number in section.figure_numbers:
                    if fig_number in figures_bound_to_a_step:
                        continue
                    entry = figure_understandings.get(fig_number)
                    if entry is None:
                        continue
                    _crop, understanding = entry
                    # Standalone figure -- no step claimed it (a diagram in a
                    # prose section, or a figure whose callouts didn't match
                    # any step in this section). Without its own chunk it
                    # would exist in `figures` but never be retrievable.
                    insert_chunk(
                        f"{section_id}:figure-{fig_number}",
                        section,
                        "figure",
                        f"{heading}\n{understanding.as_vlm_description_text()}",
                        figure_number=fig_number,
                    )

            report(7, 0, len(pending_chunks))
            embeddings = _batch_embed_texts(vector_db.embedder, [c.content for c in pending_chunks])
            agno_documents: list[AgnoDocument] = []
            for chunk, embedding in zip(pending_chunks, embeddings):
                metadata = {
                    "manual_id": config.manual_id,
                    "vendor": config.vendor,
                    "section_id": section_ids[chunk.section.index],
                    "section_title": chunk.section.title,
                    "section_path": section_paths[chunk.section.index],
                    "chunk_type": chunk.chunk_type,
                    "figure_number": chunk.figure_number,
                    "table_number": chunk.table_number,
                    "page_number": chunk.section.page_start,
                    "step_range": chunk.step_range,
                }
                cur.execute(
                    """
                    INSERT INTO chunks
                        (chunk_id, section_id, manual_id, chunk_type, step_number, content,
                         figure_number, table_number, page_number, embedding, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO NOTHING
                    """,
                    (
                        chunk.chunk_id,
                        section_ids[chunk.section.index],
                        config.manual_id,
                        chunk.chunk_type,
                        chunk.step_number,
                        chunk.content,
                        chunk.figure_number,
                        chunk.table_number,
                        chunk.section.page_start,
                        embedding,
                        Json(metadata),
                    ),
                )
                agno_documents.append(AgnoDocument(id=chunk.chunk_id, content=chunk.content, meta_data=metadata, embedding=embedding))

        conn.commit()

    report(8, 0, len(agno_documents))
    if agno_documents:
        vector_db.upsert(content_hash=version_hash, documents=agno_documents)
        logger.info("Pushed %d chunks into Agno's PgVector search index.", len(agno_documents))

    # After the upsert, not before: building HNSW first would make the bulk
    # insert pay index maintenance per row. Idempotent (CREATE INDEX IF NOT
    # EXISTS), so every later incremental document is a cheap no-op -- only the
    # first run on a large table takes real time.
    report(9)
    try:
        optimize_indexes(collection.table_name, collection.content_language)
    except Exception:
        # The documents are committed by this point. An index that could not be
        # built means slow retrieval, not lost data, and is not worth failing a
        # 12-minute ingestion over.
        logger.warning(
            "Could not build the search indexes for %s -- the documents are indexed and searchable, "
            "but every search will run a sequential scan until this succeeds.",
            collection.table_name,
            exc_info=True,
        )

    logger.info("Ingestion complete for manual_id=%s", config.manual_id)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Ingest an HP printer manual PDF.")
    parser.add_argument("pdf_path", type=Path)
    parser.add_argument("--manual-id", default="hp-pdf_10111739_en-US-1")
    parser.add_argument("--vendor", default="HP")
    parser.add_argument("--title", default="HP Printer Service Manual (pdf_10111739_en-US-1)")
    parser.add_argument("--source-url", default="https://kaas.hpcloud.hp.com/pdf-public/pdf_10111739_en-US-1.pdf")
    parser.add_argument("--product-model", default=None)
    parser.add_argument("--page-start", type=int, default=None)
    parser.add_argument("--page-end", type=int, default=None)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_ID, help="collection_id from src/agent/collections.py")
    args = parser.parse_args()

    page_range = (args.page_start, args.page_end) if args.page_start and args.page_end else None

    from dotenv import load_dotenv

    load_dotenv()

    config = IngestConfig(
        pdf_path=args.pdf_path,
        manual_id=args.manual_id,
        vendor=args.vendor,
        title=args.title,
        source_url=args.source_url,
        product_model=args.product_model,
        page_range=page_range,
        collection_id=args.collection,
    )
    run_ingestion(config)


if __name__ == "__main__":
    main()
