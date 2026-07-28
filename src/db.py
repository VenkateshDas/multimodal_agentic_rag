"""Shared Postgres connection helpers for the source-of-truth schema."""

from __future__ import annotations

import os
import threading
from contextlib import AbstractContextManager
from pathlib import Path

import psycopg
from psycopg_pool import ConnectionPool

SCHEMA_SQL_PATH = Path(__file__).parent / "ingestion" / "schema.sql"

# A single answer opens roughly 15-20 of these: every search_manual call reads
# chunks and figures, and the AG-UI router writes evidence per run. Measured on
# this machine, a fresh connect costs 5.72 ms against 0.14 ms for a pooled one
# -- 41x, paid per statement, on the latency path of every turn.
#
# Kept deliberately small. Postgres here allows 100 connections and Agno builds
# its own SQLAlchemy engines per collection on top of this pool, so the ceiling
# is shared and over-provisioning here is what would actually exhaust it.
POOL_MIN_SIZE = int(os.environ.get("PG_POOL_MIN_SIZE", "1"))
POOL_MAX_SIZE = int(os.environ.get("PG_POOL_MAX_SIZE", "10"))

_pool: ConnectionPool | None = None
_pool_lock = threading.Lock()


def get_pg_url() -> str:
    pg_url = os.environ.get("PG_URL")
    if not pg_url:
        raise RuntimeError("PG_URL environment variable is not set. Check your .env file.")
    return pg_url


def _get_pool() -> ConnectionPool:
    """Built on first use, not at import: the ingestion worker, the API and the
    CLI all import this module, and only the ones that actually query should
    hold connections."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ConnectionPool(
                get_pg_url(),
                min_size=POOL_MIN_SIZE,
                max_size=POOL_MAX_SIZE,
                # A pooled connection can outlive a Postgres restart and be
                # handed out dead -- a failure mode connect-per-statement never
                # had. One cheap ping on checkout buys that back.
                check=ConnectionPool.check_connection,
                open=True,
            )
    return _pool


def get_connection() -> AbstractContextManager[psycopg.Connection]:
    """Callers use this as `with get_connection() as conn:`, unchanged from
    when it returned a fresh connection -- the context manager now returns the
    connection to the pool instead of closing it. It still commits on a clean
    exit and rolls back on an exception, so explicit `conn.commit()` calls stay
    correct."""
    return _get_pool().connection()


def get_sqlalchemy_url() -> str:
    """PG_URL is a plain libpq URL, consumed directly by psycopg above.
    Agno's PgVector and PostgresDb build their engine via SQLAlchemy, which
    needs the `+psycopg` dialect marker to pick the installed psycopg v3
    driver instead of the (not installed) psycopg2."""
    pg_url = get_pg_url()
    if pg_url.startswith("postgresql+"):
        return pg_url
    return pg_url.replace("postgresql://", "postgresql+psycopg://", 1)


def init_schema() -> None:
    """Create the manuals/figures/procedures/chunks tables if they don't exist."""
    sql = SCHEMA_SQL_PATH.read_text()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
