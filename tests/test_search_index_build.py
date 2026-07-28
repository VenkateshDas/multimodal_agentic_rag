"""Regression tests for the ANN and full-text indexes hybrid search needs.

`ai.manual_chunks` shipped with neither, so every `search_manual` call ran a
sequential distance computation over the whole table plus an unindexed
full-text match -- measured at 1700 ms against 100k rows of `vector(1536)`
where the indexed path takes 5.3 ms.

Agno ships `PgVector.optimize()` for exactly this and it cannot be used: its
`_create_gin_index()` interpolates the text-search configuration into the DDL
unquoted, so Postgres reads it as a column reference. These tests pin the two
things that were wrong about the obvious fix -- the quoting, and the language
coming from the collection rather than a default.
"""

from __future__ import annotations

from psycopg import sql

from src.agent import knowledge
from src.agent.collections import COLLECTIONS


class _CapturingCursor:
    def __init__(self, statements: list[str]):
        self.statements = statements

    def execute(self, statement, params=None):
        self.statements.append(statement.as_string(None) if isinstance(statement, sql.Composed) else str(statement))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _CapturingConnection:
    def __init__(self, statements: list[str]):
        self.statements = statements

    def cursor(self):
        return _CapturingCursor(self.statements)

    def commit(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _statements_for(monkeypatch, table: str, language: str) -> list[str]:
    statements: list[str] = []
    monkeypatch.setattr(knowledge, "get_connection", lambda: _CapturingConnection(statements))
    knowledge.optimize_indexes(table, language)
    return statements


def test_the_gin_index_quotes_the_text_search_configuration(monkeypatch):
    """Agno's own version emits `to_tsvector(english, content)`, which fails
    live with `ERROR: column "english" does not exist` -- and because it runs
    after the vector index, calling optimize() would raise on a job whose
    documents were already committed."""
    gin = [s for s in _statements_for(monkeypatch, "manual_chunks", "english") if "GIN" in s]

    assert len(gin) == 1
    assert "to_tsvector('english', content)" in gin[0]
    assert "to_tsvector(english" not in gin[0]


def test_the_language_is_a_literal_not_a_bound_parameter(monkeypatch):
    """An index expression has to be immutable, which only the two-argument
    to_tsvector(regconfig, text) is. Binding the language as a parameter
    selects the one-argument form and Postgres refuses to index it."""
    gin = [s for s in _statements_for(monkeypatch, "manual_chunks", "tamil") if "GIN" in s]

    assert "to_tsvector('tamil', content)" in gin[0]
    assert "%s" not in gin[0]


def test_both_indexes_are_idempotent_so_every_later_document_is_a_cheap_no_op(monkeypatch):
    """This runs at the end of every ingestion, not once. Without IF NOT EXISTS
    the second document into a collection fails the step."""
    statements = _statements_for(monkeypatch, "manual_chunks", "english")
    created = [s for s in statements if "CREATE INDEX" in s]

    assert len(created) == 2
    assert all("IF NOT EXISTS" in s for s in created)


def test_index_names_match_the_ones_agno_generates(monkeypatch):
    """Agno's `_index_exists()` looks for `{table}_hnsw_index` and
    `{table}_content_gin_index`. Building the same indexes under different
    names would leave anything that does call optimize() rebuilding them."""
    statements = _statements_for(monkeypatch, "manual_chunks", "english")
    joined = "\n".join(statements)

    assert '"manual_chunks_hnsw_index"' in joined
    assert '"manual_chunks_content_gin_index"' in joined


def test_a_non_english_collection_declares_its_own_text_search_configuration():
    """`english` neither stems nor removes stopwords in Tamil, so the BM25 half
    of hybrid search degrades to exact-surface-form matching on an
    agglutinative language. Measured: to_tsvector('tamil', ...) reduces
    "ஒளியின்" to "ஒளி" and drops the stopword "மற்றும்"; to_tsvector('english',
    ...) leaves both untouched."""
    assert COLLECTIONS["tn_grade8_science_tamil"].content_language == "tamil"
    assert COLLECTIONS["hp_printer_manual"].content_language == "english"
