"""Shared Postgres connection helpers for the source-of-truth schema."""

from __future__ import annotations

import os
from pathlib import Path

import psycopg

SCHEMA_SQL_PATH = Path(__file__).parent / "ingestion" / "schema.sql"


def get_pg_url() -> str:
    pg_url = os.environ.get("PG_URL")
    if not pg_url:
        raise RuntimeError("PG_URL environment variable is not set. Check your .env file.")
    return pg_url


def get_connection() -> psycopg.Connection:
    return psycopg.connect(get_pg_url())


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
