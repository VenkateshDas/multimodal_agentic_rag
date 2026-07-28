"""Ingestion REST API backing the Knowledge Base page.

Full parity with `python -m src.ingestion.load`'s CLI: every field of
`IngestConfig` is accepted, nothing is inferred from the filename or the
collection id behind the user's back.

This module only enqueues, reports and cancels. The pipeline itself runs in a
separate process (`src/ingestion/job_runner.py`) -- see that module for why a
thread was not good enough. A large backfill still belongs in
`docker compose run --rm ingestion`.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.agent.collections import get_collection
from src.db import get_connection
from src.ingestion import jobs
from src.ingestion.parse import compute_version_hash, count_pdf_pages

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Ingestion"])

RAW_PDFS_DIR = Path("data/raw_pdfs")
UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")

# Live worker processes, by job id. Only meaningful for jobs started by *this*
# API process -- a container restart loses both the handle and the worker, and
# the cancel path falls back to marking the row directly.
_workers: dict[str, subprocess.Popen] = {}


def _safe_filename(name: str) -> str:
    return UNSAFE_FILENAME_CHARS.sub("_", Path(name).name) or "upload.pdf"


def _spawn_worker(job_id: str) -> None:
    """One job, one process. Inherits the API's environment (OpenRouter key,
    PG_URL, MinIO credentials) and working directory, so the worker resolves
    `data/...` paths exactly as the CLI does."""
    _workers[job_id] = subprocess.Popen([sys.executable, "-m", "src.ingestion.job_runner", job_id])


@router.post("/collections/{collection_id}/documents", status_code=202)
async def create_ingestion_job(
    collection_id: str,
    file: UploadFile = File(...),
    manual_id: str = Form(...),
    vendor: str = Form(...),
    title: str = Form(...),
    source_url: Optional[str] = Form(None),
    product_model: Optional[str] = Form(None),
    page_start: Optional[int] = Form(None),
    page_end: Optional[int] = Form(None),
) -> dict:
    try:
        get_collection(collection_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None

    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Only PDF files can be ingested.")

    # The CLI applies a page range only when BOTH bounds are truthy
    # (src/ingestion/load.py). Silently falling back to the whole document
    # when someone fills in just a start page is expensive in wall-clock and
    # OpenRouter spend, so reject it here instead of matching that fallback.
    if bool(page_start) != bool(page_end):
        raise HTTPException(
            status_code=422,
            detail="page_start and page_end must be given together (or both left empty for the whole document).",
        )
    if page_start and page_end and page_end < page_start:
        raise HTTPException(status_code=422, detail="page_end must be greater than or equal to page_start.")

    job_id = str(uuid.uuid4())
    RAW_PDFS_DIR.mkdir(parents=True, exist_ok=True)
    stored_path = RAW_PDFS_DIR / f"{job_id}_{_safe_filename(file.filename or 'upload.pdf')}"
    stored_path.write_bytes(await file.read())

    # Rejecting a range that runs past the end of the document is the cheapest
    # place to catch "I thought I indexed the whole book": the alternative is
    # a job that succeeds, indexes fewer pages than asked for, and looks like
    # broken retrieval days later.
    page_count = count_pdf_pages(stored_path)
    if page_count is not None and page_start and page_start > page_count:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail=f"This PDF has {page_count} pages; page_start={page_start} is past the end.",
        )

    params = {
        "manual_id": manual_id,
        "vendor": vendor,
        "title": title,
        "source_url": source_url,
        "product_model": product_model,
        "page_start": page_start,
        "page_end": page_end,
        "collection_id": collection_id,
        "stored_path": str(stored_path),
        "page_count": page_count,
    }
    jobs.insert(job_id, collection_id, manual_id, file.filename or stored_path.name, params)

    # run_ingestion() hashes the PDF's bytes and returns immediately if that
    # hash is already in `manuals` -- page range is not part of the hash, so
    # re-uploading the same file to widen a page range is a silent no-op.
    # Report that as its own status instead of a "done" that ingested nothing.
    version_hash = compute_version_hash(stored_path)
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT manual_id FROM manuals WHERE version_hash = %s", (version_hash,))
        existing = cur.fetchone()
    if existing:
        jobs.set_status(
            job_id,
            "skipped",
            f"This exact PDF is already ingested as manual_id={existing[0]!r}. The pipeline skips "
            "documents by content hash, and the page range is not part of that hash.",
        )
        return {"job_id": job_id, "status": "skipped"}

    _spawn_worker(job_id)
    return {"job_id": job_id, "status": "queued"}


@router.post("/collections/{collection_id}/documents/jobs/{job_id}/cancel")
def cancel_ingestion_job(collection_id: str, job_id: str) -> dict:
    """SIGTERM to the worker, which records `cancelled` and exits wherever it
    is -- including mid-parse, which the previous in-process cooperative check
    could never do."""
    try:
        get_collection(collection_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None

    job = jobs.load(job_id)
    if job is None or job["collection_id"] != collection_id:
        raise HTTPException(status_code=404, detail=f"No ingestion job {job_id!r} in this collection.")
    if job["status"] not in ("queued", "running"):
        raise HTTPException(status_code=409, detail=f"Job is already {job['status']}.")

    worker = _workers.get(job_id)
    if worker is not None and worker.poll() is None:
        worker.terminate()
        return {"job_id": job_id, "status": "cancelling"}

    # No live worker: either this API process restarted since the job started
    # (the worker died with it) or the worker exited without recording an
    # outcome. Either way the row is stale, not running -- and leaving it
    # `running` forever is what made a dead job look like a hung one.
    _workers.pop(job_id, None)
    jobs.set_status(job_id, "cancelled", "The worker process is no longer running.")
    return {"job_id": job_id, "status": "cancelled"}


@router.get("/collections/{collection_id}/documents")
def list_ingestion_jobs(collection_id: str, limit: int = 25) -> dict:
    try:
        get_collection(collection_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None

    jobs.ensure_table()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, manual_id, filename, params, status, error, created_at, updated_at, progress
            FROM ingestion_jobs WHERE collection_id = %s ORDER BY created_at DESC LIMIT %s
            """,
            (collection_id, limit),
        )
        rows = cur.fetchall()

    return {
        "jobs": [
            {
                "job_id": str(row[0]),
                "manual_id": row[1],
                "filename": row[2],
                "params": jobs.as_params(row[3]),
                "status": row[4],
                "error": row[5],
                "created_at": row[6].isoformat(),
                "updated_at": row[7].isoformat(),
                "progress": row[8] if isinstance(row[8], dict) else None,
            }
            for row in rows
        ]
    }


@router.delete("/collections/{collection_id}/documents/{manual_id}")
def delete_document(collection_id: str, manual_id: str) -> dict:
    try:
        get_collection(collection_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    if not jobs.manual_in_collection(collection_id, manual_id):
        raise HTTPException(
            status_code=404,
            detail=f"{manual_id!r} has no chunks in collection {collection_id!r}.",
        )
    return {"manual_id": manual_id, "deleted": jobs.delete_manual(collection_id, manual_id)}


def _reindex_params(collection_id: str, manual_id: str) -> dict:
    """The arguments a manual was ingested with.

    Only recorded for documents uploaded through this API. A manual ingested
    with `docker compose run --rm ingestion` left no such row, and guessing its
    page range would silently re-ingest the whole document.
    """
    jobs.ensure_table()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT params FROM ingestion_jobs
            WHERE collection_id = %s AND manual_id = %s AND status IN ('done', 'skipped')
            ORDER BY created_at DESC LIMIT 1
            """,
            (collection_id, manual_id),
        )
        row = cur.fetchone()

    if row is None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"No ingestion job recorded for {manual_id!r}, so its source PDF and original "
                "arguments are unknown. Re-ingest it by uploading the PDF again, or with "
                "`docker compose run --rm ingestion`."
            ),
        )

    params = jobs.as_params(row[0])
    stored_path = Path(params.get("stored_path") or "")
    if not stored_path.is_file():
        raise HTTPException(
            status_code=409,
            detail=f"The uploaded PDF for {manual_id!r} is no longer on disk ({stored_path}). Upload it again.",
        )
    return {**params, "reindex": True}


@router.post("/collections/{collection_id}/documents/{manual_id}/reindex", status_code=202)
def reindex_document(collection_id: str, manual_id: str) -> dict:
    try:
        get_collection(collection_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None

    params = _reindex_params(collection_id, manual_id)
    job_id = str(uuid.uuid4())
    jobs.insert(job_id, collection_id, manual_id, Path(params["stored_path"]).name, params)
    _spawn_worker(job_id)
    return {"job_id": job_id, "status": "queued", "manual_id": manual_id}
