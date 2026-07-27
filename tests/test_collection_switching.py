"""Regression test for multi-collection support (src/agent/collections.py,
src/agent/knowledge.py, src/agent/app.py).

Each collection must own a distinct PgVector table -- if build_agent() ever
fell back to a shared table name regardless of collection_id, one book's
retrieval would silently surface another book's chunks (e.g. an HP printer
question returning Tamil science-textbook content), which is much harder to
notice than an outright error.
"""

from __future__ import annotations

import os

from src.agent.app import build_agent
from src.agent.collections import COLLECTIONS, get_collection


def test_collections_registry_has_distinct_table_names():
    table_names = [c.table_name for c in COLLECTIONS.values()]
    assert len(table_names) == len(set(table_names))


def test_get_collection_raises_on_unknown_id():
    try:
        get_collection("does-not-exist")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_build_agent_uses_the_requested_collections_table(monkeypatch):
    monkeypatch.setenv("PG_URL", os.environ.get("PG_URL", "postgresql://x:x@localhost:5432/x"))

    hp_agent = build_agent(db_url="postgresql+psycopg://x:x@localhost:5432/x", collection_id="hp_printer_manual")
    tn_agent = build_agent(
        db_url="postgresql+psycopg://x:x@localhost:5432/x", collection_id="tn_grade8_science_tamil"
    )

    assert hp_agent.knowledge.vector_db.table_name == "manual_chunks"
    assert tn_agent.knowledge.vector_db.table_name == "tn_grade8_science_tamil_chunks"
    assert hp_agent.knowledge.vector_db.table_name != tn_agent.knowledge.vector_db.table_name
