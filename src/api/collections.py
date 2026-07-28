"""Collection registry + per-collection corpus stats.

The frontend's agent switcher and the Knowledge Base page's collection
dropdown are both driven by this endpoint rather than a hardcoded TypeScript
copy of src/agent/collections.py -- adding a collection stays a one-line
change in one file.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from psycopg import errors, sql

from src.agent.collections import COLLECTIONS, DEFAULT_COLLECTION_ID, get_collection
from src.db import get_connection

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Collections"])


@router.get("/collections")
def list_collections() -> dict:
    return {
        "default_collection_id": DEFAULT_COLLECTION_ID,
        "collections": [
            {
                "collection_id": c.collection_id,
                "agent_id": c.agent_id,
                "agent_name": c.agent_name,
                "description": c.description,
                "citation_label": c.citation_label,
            }
            for c in COLLECTIONS.values()
        ],
    }


_page_count_column_ready = False


def _ensure_page_count_column() -> None:
    """`manuals.page_count` ships as an ALTER in schema.sql, which only runs
    inside `init_schema()` -- i.e. at ingestion time. A database whose last
    ingestion predates the column would 500 this read-only endpoint until
    someone happened to ingest something. One cheap idempotent statement,
    once per process, instead of running the whole schema on every poll."""
    global _page_count_column_ready
    if _page_count_column_ready:
        return
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("ALTER TABLE manuals ADD COLUMN IF NOT EXISTS page_count INT")
        conn.commit()
    _page_count_column_ready = True


@router.get("/collections/{collection_id}/stats")
def collection_stats(collection_id: str) -> dict:
    try:
        collection = get_collection(collection_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None

    empty = {
        "collection_id": collection_id,
        "manuals": [],
        "indexed_chunks": 0,
        "sections": 0,
        "figures": 0,
        "tables": 0,
    }

    # `manuals` has no collection_id column, and adding one would mean editing
    # a working ingestion pipeline for a read-only stats panel. The collection
    # membership is already recorded implicitly and reliably: each collection
    # owns its own PgVector table (src/agent/knowledge.py), and every row's
    # meta_data carries the manual_id it came from. Table name comes from the
    # registry, never from the request, and is still passed as a quoted
    # identifier rather than interpolated into the SQL string.
    vector_table = sql.Identifier("ai", collection.table_name)
    _ensure_page_count_column()

    with get_connection() as conn, conn.cursor() as cur:
        try:
            cur.execute(
                sql.SQL("SELECT DISTINCT meta_data->>'manual_id' FROM {}").format(vector_table)
            )
            manual_ids = [row[0] for row in cur.fetchall() if row[0]]
            cur.execute(sql.SQL("SELECT count(*) FROM {}").format(vector_table))
            indexed_chunks = cur.fetchone()[0]
        except errors.UndefinedTable:
            # Collection registered but never ingested into -- an empty
            # dashboard, not an error.
            conn.rollback()
            return empty

        if not manual_ids:
            return {**empty, "indexed_chunks": indexed_chunks}

        # `page_count` is the source PDF's real length; the indexed range comes
        # from the sections actually built. Reporting only the latter is what
        # made a fully-indexed 30-page extract indistinguishable from an
        # 865-page manual cut off at page 100 -- and the agent, asked for "the
        # last chapter", could only say it wasn't sure.
        cur.execute(
            """
            -- upper() - 1: sections.page_range is built with '[]' bounds but
            -- Postgres normalises every int4range to '[)', so upper() is the
            -- last page PLUS ONE. Reporting it raw claimed a 30-page PDF had
            -- 31 indexed pages.
            SELECT m.manual_id, m.title, m.vendor, m.product_model, m.ingested_at, m.page_count,
                   min(lower(s.page_range)), max(upper(s.page_range)) - 1
            FROM manuals m LEFT JOIN sections s ON s.manual_id = m.manual_id
            WHERE m.manual_id = ANY(%s)
            GROUP BY m.manual_id, m.title, m.vendor, m.product_model, m.ingested_at, m.page_count
            ORDER BY m.ingested_at DESC
            """,
            (manual_ids,),
        )
        manuals = [
            {
                "manual_id": row[0],
                "title": row[1],
                "vendor": row[2],
                "product_model": row[3],
                "ingested_at": row[4].isoformat() if row[4] else None,
                "page_count": row[5],
                "indexed_page_start": row[6],
                "indexed_page_end": row[7],
            }
            for row in cur.fetchall()
        ]

        counts = {}
        for table in ("sections", "figures", "tables"):
            cur.execute(
                sql.SQL("SELECT count(*) FROM {} WHERE manual_id = ANY(%s)").format(sql.Identifier(table)),
                (manual_ids,),
            )
            counts[table] = cur.fetchone()[0]

    return {
        "collection_id": collection_id,
        "manuals": manuals,
        "indexed_chunks": indexed_chunks,
        **counts,
    }
