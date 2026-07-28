"""Ingestion job records, shared by the HTTP API and the out-of-process worker.

Both `src/api/ingestion.py` (which enqueues and reports) and
`src/ingestion/job_runner.py` (which executes) read and write these rows, so
the SQL lives here once rather than being duplicated on either side of the
process boundary.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

from psycopg import errors, sql
from psycopg.types.json import Json

from src.agent.collections import get_collection
from src.db import get_connection

logger = logging.getLogger(__name__)

TABLE_DDL = """
CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    collection_id   TEXT NOT NULL,
    manual_id       TEXT NOT NULL,
    filename        TEXT NOT NULL,
    params          JSONB NOT NULL,
    status          TEXT NOT NULL DEFAULT 'queued',
    error           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ingestion_jobs_collection_idx ON ingestion_jobs (collection_id, created_at DESC);

-- ALTER, not inline columns above: a table of this name already exists in dev
-- databases from an earlier prototype, and CREATE TABLE IF NOT EXISTS is a
-- silent no-op against it -- the first job list then failed with "column
-- params does not exist" (confirmed live). Same class of migration as
-- figures.crop_object_key in schema.sql.
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS params JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS progress JSONB;
"""

_table_ready = False

# The worker reports progress far faster than the UI can consume it -- one
# write per figure on a 400-figure document is 400 pointless round trips.
MIN_PROGRESS_WRITE_INTERVAL_S = 1.0


def ensure_table() -> None:
    """Lazy and once per process, so neither the API nor the worker has to be
    started in a particular order relative to Postgres."""
    global _table_ready
    if _table_ready:
        return
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(TABLE_DDL)
        conn.commit()
    _table_ready = True


def reap_orphans() -> int:
    """Mark jobs left `running` by a previous process as failed.

    A worker dies with its container. Nothing else ever revisits its row, so it
    stays `running` forever -- indistinguishable from a job that is genuinely
    still working, and the UI has no way to offer anything but a Cancel that
    would find no process. Run once at API startup, when by definition no
    worker this process owns can be running yet.
    """
    ensure_table()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE ingestion_jobs
            SET status = 'error',
                error = 'The worker process did not survive a restart of the server. Start the ingestion again.',
                updated_at = now()
            WHERE status IN ('queued', 'running')
            """
        )
        reaped = cur.rowcount
        conn.commit()
    if reaped:
        logger.warning("Marked %d ingestion job(s) as failed: their worker did not survive a restart.", reaped)
    return reaped


def as_params(value: Any) -> dict:
    """Rows written before `params` existed carry the column default, and a job
    row is worth showing even when its parameters were never recorded."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {}
    return {}


def insert(job_id: str, collection_id: str, manual_id: str, filename: str, params: dict) -> None:
    ensure_table()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO ingestion_jobs (id, collection_id, manual_id, filename, params, status)
            VALUES (%s, %s, %s, %s, %s, 'queued')
            """,
            (job_id, collection_id, manual_id, filename, Json(params)),
        )
        conn.commit()


def load(job_id: str) -> Optional[dict]:
    ensure_table()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id, collection_id, manual_id, filename, params, status FROM ingestion_jobs WHERE id = %s",
            (job_id,),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return {
        "job_id": str(row[0]),
        "collection_id": row[1],
        "manual_id": row[2],
        "filename": row[3],
        "params": as_params(row[4]),
        "status": row[5],
    }


def set_status(job_id: str, status: str, error: Optional[str] = None) -> None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE ingestion_jobs SET status = %s, error = %s, updated_at = now() WHERE id = %s",
            (status, error, job_id),
        )
        conn.commit()


def write_progress(job_id: str, progress: dict) -> None:
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE ingestion_jobs SET progress = %s, updated_at = now() WHERE id = %s",
            (Json(progress), job_id),
        )
        conn.commit()


def progress_reporter(job_id: str):
    """Throttled `on_progress` callback for `run_ingestion`."""
    last_written = 0.0

    def report(progress: dict) -> None:
        nonlocal last_written
        now = time.monotonic()
        final_of_step = progress.get("current") is None or progress.get("current") == progress.get("total")
        if not final_of_step and now - last_written < MIN_PROGRESS_WRITE_INTERVAL_S:
            return
        last_written = now
        try:
            write_progress(job_id, progress)
        except Exception:
            # Progress is cosmetic; losing a frame must not kill the ingestion.
            logger.warning("Could not write progress for job %s", job_id, exc_info=True)

    return report


# --- Removing a document ---------------------------------------------------
#
# A manual's rows live in seven places: the six source-of-truth tables and the
# collection's own PgVector index. Deleting from only one leaves the agent
# either retrieving chunks whose parent section is gone, or answering from an
# index whose source rows no longer exist -- both silent. They go together, in
# one transaction, child tables first because of the foreign keys.
#
# MinIO crop objects are deliberately left in place: they are keyed by
# manual_id/figure_number, so a later re-ingest overwrites the same keys rather
# than accumulating, and an object-store failure has no business rolling back a
# database delete.
_DELETE_ORDER = ("chunks", "tables", "figure_embeddings", "figures", "sections", "manuals")


def delete_manual(collection_id: str, manual_id: str) -> dict:
    collection = get_collection(collection_id)
    vector_table = sql.Identifier("ai", collection.table_name)
    deleted: dict[str, int] = {}

    with get_connection() as conn, conn.cursor() as cur:
        try:
            cur.execute(
                sql.SQL("DELETE FROM {} WHERE meta_data->>'manual_id' = %s").format(vector_table),
                (manual_id,),
            )
            deleted["indexed_chunks"] = cur.rowcount
        except errors.UndefinedTable:
            conn.rollback()
            deleted["indexed_chunks"] = 0

        for table in _DELETE_ORDER:
            cur.execute(
                sql.SQL("DELETE FROM {} WHERE manual_id = %s").format(sql.Identifier(table)),
                (manual_id,),
            )
            deleted[table] = cur.rowcount
        conn.commit()

    return deleted


def manual_in_collection(collection_id: str, manual_id: str) -> bool:
    collection = get_collection(collection_id)
    with get_connection() as conn, conn.cursor() as cur:
        try:
            cur.execute(
                sql.SQL("SELECT 1 FROM {} WHERE meta_data->>'manual_id' = %s LIMIT 1").format(
                    sql.Identifier("ai", collection.table_name)
                ),
                (manual_id,),
            )
            return cur.fetchone() is not None
        except errors.UndefinedTable:
            conn.rollback()
            return False
