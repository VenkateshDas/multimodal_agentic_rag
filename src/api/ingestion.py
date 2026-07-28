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
import os
import re
import signal
import subprocess
import sys
import threading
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

# Ingestion is the throughput bottleneck at the scale this is heading for --
# measured at 12 minutes per 100 pages, which extrapolates to over a week of
# continuous single-worker time for 200 documents. Each document's own pipeline
# is already internally concurrent (understand_figures_batch), so the remaining
# win comes from running different documents at once.
#
# It needs a ceiling rather than free rein: a worker is a Docling parse plus
# RapidOCR on CPU, so uploading a dozen documents at once used to start a dozen
# of them and leave every one of them slower than if they had been queued.
#
# Cores alone are the wrong ceiling, and picking them was a real bug: this
# machine reports 8 CPUs and gave Docker 3.83GB, so the cap came out at 4
# workers when memory has room for one. Measured on the 304-page Tamil
# textbook, a single Docling parse grows about 24MB per page on top of a
# ~150MB floor and the OOM killer took it at 2.8GB -- so the memory ceiling
# binds long before the core count does, and the failure it produces is a
# SIGKILL mid-parse rather than merely being slow.
# Measured, not guessed: 100 pages of the Tamil textbook peak at 3569MB with
# OCR off and 3800MB with it on, and the full 304 pages were OOM-killed at
# 5292MB. 4GB is the smallest budget that does not let two workers overcommit
# a machine this size -- an earlier 2GB guess allowed two, and two of these
# never fit.
WORKER_MEMORY_BUDGET_BYTES = int(os.environ.get("INGESTION_WORKER_MEMORY_BUDGET_BYTES") or 4 * 1024**3)


def _memory_ceiling_bytes() -> Optional[int]:
    """What the OOM killer is actually working against.

    The kill measured here was a `global_oom` -- no per-container limit was
    set, so the binding number was the whole VM's RAM. A cgroup limit, when
    one is set, is the tighter of the two and wins.
    """
    ceilings = []
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as handle:
                ceilings.append(int(handle.read().strip()))
        except (OSError, ValueError):
            continue
    try:
        ceilings.append(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, AttributeError):
        pass
    # cgroup v2 writes the literal "max" when unlimited, and v1 writes a
    # number so large it means the same thing; both are filtered by taking the
    # minimum against physical RAM.
    return min(ceilings) if ceilings else None


def _default_worker_count() -> int:
    by_cores = min(4, max(1, (os.cpu_count() or 2) // 2))
    ceiling = _memory_ceiling_bytes()
    if ceiling is None:
        return by_cores
    return max(1, min(by_cores, ceiling // WORKER_MEMORY_BUDGET_BYTES))


MAX_CONCURRENT_WORKERS = int(os.environ.get("MAX_CONCURRENT_INGESTION_WORKERS") or _default_worker_count())
_worker_slots = threading.BoundedSemaphore(MAX_CONCURRENT_WORKERS)


def _safe_filename(name: str) -> str:
    return UNSAFE_FILENAME_CHARS.sub("_", Path(name).name) or "upload.pdf"


def _spawn_worker(job_id: str) -> None:
    """One job, one process. Inherits the API's environment (OpenRouter key,
    PG_URL, MinIO credentials) and working directory, so the worker resolves
    `data/...` paths exactly as the CLI does.

    The waiting happens on a thread, not in the request: a job over the
    concurrency ceiling has to leave the endpoint immediately with its `queued`
    status, not hold the connection open until a slot frees. The thread does
    nothing but block on a semaphore and on `Popen.wait()`, so it never
    competes with the event loop for the GIL -- which is the whole reason the
    pipeline itself is a process and not a thread.
    """

    def _run_when_a_slot_frees() -> None:
        with _worker_slots:
            # Cancelling a job that never started leaves no process to signal,
            # so the cancel endpoint marks the row directly. Re-reading it here
            # is what stops the queue from launching it anyway, minutes later.
            if (jobs.load(job_id) or {}).get("status") != "queued":
                logger.info("Ingestion job %s was cancelled before a worker slot freed.", job_id)
                return
            worker = subprocess.Popen([sys.executable, "-m", "src.ingestion.job_runner", job_id])
            _workers[job_id] = worker
            try:
                exit_code = worker.wait()
            finally:
                _workers.pop(job_id, None)
        _record_worker_death(job_id, exit_code)

    threading.Thread(target=_run_when_a_slot_frees, name=f"ingestion-{job_id}", daemon=True).start()


def _record_worker_death(job_id: str, exit_code: int) -> None:
    """A worker that dies without writing its own terminal status.

    `run_ingestion()` records `done`/`error`/`cancelled` itself, so normally
    there is nothing to do here. But a worker killed by a signal never runs
    another line of Python: measured live, Docling's parse of a 304-page
    textbook reached 2.8GB RSS and the Docker VM's OOM killer took it
    (`Out of memory: Killed process ... (python)`, `global_oom`). The row was
    left `running` with no process behind it, and `reap_orphans()` only looks
    at startup, so the UI sat on "Parsing pages" indefinitely with a Cancel
    button that had nothing to signal.
    """
    status = (jobs.load(job_id) or {}).get("status")
    if status not in ("queued", "running"):
        return

    if exit_code == -signal.SIGKILL:
        # Nothing in this pipeline sends SIGKILL -- cancel uses SIGTERM, and
        # the worker records `cancelled` before exiting -- so on Linux this is
        # the OOM killer essentially every time.
        # Deliberately not "retry with a page range": `run_ingestion()` skips
        # by whole-PDF content hash, and the range is not part of that hash, so
        # a second range of the same file would be skipped rather than ingested.
        message = (
            "The worker ran out of memory and was killed while parsing. Raise Docker's memory "
            "limit, or split the PDF into smaller files and ingest them separately."
        )
    elif exit_code < 0:
        message = f"The worker was killed by signal {-exit_code} before it could record a result."
    else:
        message = f"The worker exited with code {exit_code} without recording a result."

    logger.error("Ingestion job %s: %s", job_id, message)
    jobs.set_status(job_id, "error", message)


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

    # No live worker. Either the job is still waiting for a slot and no process
    # exists yet -- `_spawn_worker` re-reads this status and will not start it
    # -- or this API process restarted since the job began (the worker died
    # with it) and the row is stale rather than running. Leaving it `running`
    # forever is what made a dead job look like a hung one.
    _workers.pop(job_id, None)
    jobs.set_status(
        job_id,
        "cancelled",
        "Cancelled before a worker slot was free."
        if job["status"] == "queued"
        else "The worker process is no longer running.",
    )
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
