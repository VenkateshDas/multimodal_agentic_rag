"""Regression tests for hybrid search that can reach its own indexes.

`optimize_indexes()` builds an HNSW index and a GIN index, and Agno 2.8.3's
`PgVector.hybrid_search()` can use neither: it orders by an arithmetic
combination of a vector distance and a `ts_rank_cd` (HNSW only answers
`ORDER BY embedding <=> $1 LIMIT n`), and its full-text predicate is commented
out in Agno's source, so there is no `@@` for GIN to serve. Verified by
EXPLAIN ANALYZE against the live table with both indexes present: Agno's query
plans as `Seq Scan` + top-N heapsort; the two arms here plan as
`Index Scan using manual_chunks_hnsw_index` and
`Bitmap Index Scan on manual_chunks_content_gin_index`.

Both properties are invisible in the returned documents -- a regression would
show up only as a slow query on a big table, long after the change that caused
it. These assert the SQL shape directly.
"""

from __future__ import annotations

import pytest
from agno.knowledge.document import Document

from src.agent.hybrid import RRF_K, IndexedHybridPgVector


class _FakeEmbedder:
    dimensions = 4

    def get_embedding(self, _query):
        return [0.1, 0.2, 0.3, 0.4]


class _Row:
    def __init__(self, row_id: str):
        self.id = row_id
        self.name = row_id
        self.meta_data = {"manual_id": "m1"}
        self.content = f"content of {row_id}"
        self.embedding = None
        self.usage = None


def _db(**kwargs) -> IndexedHybridPgVector:
    return IndexedHybridPgVector(
        table_name="manual_chunks",
        db_url="postgresql+psycopg://user:pw@localhost:5432/db",
        embedder=_FakeEmbedder(),
        **kwargs,
    )


def _compiled(stmt) -> str:
    return str(stmt.compile(compile_kwargs={"literal_binds": False}))


def test_the_vector_arm_orders_by_the_bare_distance_operator_so_hnsw_can_serve_it():
    """pgvector's HNSW index only answers `ORDER BY embedding <=> $1 LIMIT n`.
    Ordering by any arithmetic combination -- which is exactly what Agno's
    weighted hybrid score is -- forces a sequential scan and a sort."""
    vector_stmt, _ = _db().build_statements("fuser", [0.1, 0.2, 0.3, 0.4], limit=25)
    sql = _compiled(vector_stmt)

    order_by = sql.split("ORDER BY", 1)[1]
    assert "<=>" in order_by
    assert "ts_rank_cd" not in order_by, "a combined score in ORDER BY makes the HNSW index unusable"


def test_the_text_arm_has_the_full_text_predicate_agno_commented_out():
    """Without a `@@` predicate there is nothing for the GIN index to serve,
    no matter that the index exists."""
    _, text_stmt = _db().build_statements("fuser", [0.1, 0.2, 0.3, 0.4], limit=25)
    sql = _compiled(text_stmt)

    assert "@@" in sql
    assert "websearch_to_tsquery" in sql


def test_the_text_arm_matches_the_gin_index_expression_exactly():
    """The GIN index is built on `to_tsvector('english'::regconfig, content)`.
    An expression index only serves a query whose expression matches it, and a
    bound parameter selects the one-argument `to_tsvector(text)` instead -- so
    the language has to render as a literal here and in optimize_indexes()."""
    _, text_stmt = _db(content_language="tamil").build_statements("ஒளி", [0.1, 0.2, 0.3, 0.4], limit=25)
    sql = _compiled(text_stmt)

    assert "to_tsvector('tamil'::regconfig, ai.manual_chunks.content)" in sql


def test_an_unknown_text_search_configuration_is_refused_not_interpolated():
    """The language reaches SQL as a literal because it has to; that makes
    validating it the price of admission."""
    with pytest.raises(ValueError):
        _db(content_language="english'; DROP TABLE manual_chunks; --").build_statements(
            "x", [0.1, 0.2, 0.3, 0.4], limit=5
        )


def test_reciprocal_rank_fusion_ranks_a_document_both_arms_found_above_either_arms_best(monkeypatch):
    """The point of fusing ranks rather than scores: a cosine distance and a
    ts_rank_cd are not commensurable, so no weighting between them is
    principled. A chunk both arms agree on should win."""
    db = _db()
    db.reranker = None

    vector_rows = [_Row("only-vector"), _Row("both")]
    text_rows = [_Row("only-text"), _Row("both")]
    monkeypatch.setattr(
        IndexedHybridPgVector, "_run_statements", lambda _self, _v, _t: (vector_rows, text_rows), raising=False
    )

    results = db.hybrid_search("fuser", limit=3)

    assert [d.id for d in results][0] == "both"
    assert {d.id for d in results} == {"both", "only-vector", "only-text"}
    assert all(isinstance(d, Document) for d in results)


def test_rrf_constant_matches_the_one_the_figure_index_fusion_already_uses():
    """`src/agent/fusion.py` fuses text results with the figure index using the
    same constant. Two different k values in one retrieval path would be a
    silent inconsistency, not a bug anything would report."""
    from src.agent.fusion import rrf_fuse

    assert RRF_K == rrf_fuse.__defaults__[0]
