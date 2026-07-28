"""Hybrid search that can actually use the indexes it was given.

Agno 2.8.3's `PgVector.hybrid_search()` computes a weighted score for every
row and orders by it:

    hybrid_score = w * (1 - (embedding <=> $1)) + (1 - w) * ts_rank_cd(...)
    ... ORDER BY hybrid_score DESC LIMIT n

Neither index in `src/agent/knowledge.py:optimize_indexes()` can serve that.
pgvector's HNSW only answers `ORDER BY embedding <=> $1 LIMIT n` -- an
arithmetic combination is not an operator the index knows. And the full-text
predicate that would let the GIN index contribute is commented out in Agno's
own source:

    # Add the full-text search condition
    # stmt = stmt.where(ts_vector.op("@@")(ts_query))

so there is no `@@` for GIN to serve either. Confirmed by EXPLAIN ANALYZE on
the live table with both indexes present: Agno's query plans as a sequential
scan plus a top-N heapsort, while `ORDER BY embedding <=> $1 LIMIT 25` on the
same table plans as `Index Scan using manual_chunks_hnsw_index`.

This runs the two halves as two separately-indexed queries and fuses them with
reciprocal rank fusion, which is the standard pgvector hybrid recipe and the
shape both indexes were built for. RRF also removes the arbitrary
`vector_score_weight`: it combines ranks rather than scores, so a cosine
distance and a `ts_rank_cd` never have to be made commensurable -- which they
are not, and which is why the weight had to be guessed in the first place.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Union

from agno.knowledge.document import Document
from agno.vectordb.pgvector import PgVector
from agno.vectordb.pgvector.index import HNSW
from sqlalchemy import and_, func, literal_column, select, text
from sqlalchemy.sql.expression import bindparam

logger = logging.getLogger(__name__)

# The standard constant from the original RRF paper, and the same one
# src/agent/fusion.py already uses to fuse text results with the figure index.
RRF_K = 60

# Postgres text-search configuration names. Validated rather than trusted
# because the language is interpolated as a SQL literal below -- it has to be,
# since a bound parameter selects the one-argument `to_tsvector(text)`, which
# is not the expression the GIN index is built on and so cannot use it.
_SAFE_LANGUAGE = re.compile(r"^[a-z_]+$")


class IndexedHybridPgVector(PgVector):
    """`PgVector` with `hybrid_search()` replaced by an indexed two-query RRF.

    Everything else -- upsert, create, the embedder, the reranker, the
    `Document` shape -- is Agno's, unchanged.
    """

    def _regconfig(self):
        if not _SAFE_LANGUAGE.match(self.content_language or ""):
            raise ValueError(f"Unsupported content_language {self.content_language!r}")
        return literal_column(f"'{self.content_language}'::regconfig")

    def _apply_filters(self, stmt, filters: Optional[Union[Dict[str, Any], List[Any]]]):
        if filters is None:
            return stmt
        if isinstance(filters, dict):
            return stmt.where(self.table.c.meta_data.contains(filters))
        return stmt.where(
            and_(*[self._dsl_to_sqlalchemy(f.to_dict() if hasattr(f, "to_dict") else f, self.table) for f in filters])
        )

    def _columns(self):
        return [
            self.table.c.id,
            self.table.c.name,
            self.table.c.meta_data,
            self.table.c.content,
            self.table.c.embedding,
            self.table.c.usage,
        ]

    def build_statements(self, query: str, query_embedding: List[float], limit: int, filters=None):
        """The two arms, as separate statements. Split out from
        `hybrid_search()` so the SQL shape can be asserted on without a
        database -- the two properties that make the indexes reachable (a bare
        distance `ORDER BY`, and an `@@` predicate whose left side matches the
        GIN index expression exactly) are invisible in the results and easy to
        lose in a later edit."""
        distance = self.table.c.embedding.cosine_distance(query_embedding)
        vector_stmt = self._apply_filters(select(*self._columns()), filters).order_by(distance).limit(limit)

        regconfig = self._regconfig()
        ts_vector = func.to_tsvector(regconfig, self.table.c.content)
        ts_query = func.websearch_to_tsquery(regconfig, bindparam("ts_query_text", value=query))
        text_stmt = (
            self._apply_filters(select(*self._columns()), filters)
            .where(ts_vector.op("@@")(ts_query))
            .order_by(func.ts_rank_cd(ts_vector, ts_query).desc())
            .limit(limit)
        )
        return vector_stmt, text_stmt

    def _run_statements(self, vector_stmt, text_stmt):
        """Both arms in one transaction, so `SET LOCAL hnsw.ef_search` applies
        to the vector arm the same way Agno's own searches set it."""
        with self.Session() as sess, sess.begin():
            if isinstance(self.vector_index, HNSW):
                sess.execute(text(f"SET LOCAL hnsw.ef_search = {self.vector_index.ef_search}"))
            return sess.execute(vector_stmt).fetchall(), sess.execute(text_stmt).fetchall()

    def hybrid_search(
        self, query: str, limit: int = 5, filters: Optional[Union[Dict[str, Any], List[Any]]] = None
    ) -> List[Document]:
        try:
            query_embedding = self.embedder.get_embedding(query)
            # Agno's OpenAIEmbedder returns `[]`, not None, when the call
            # fails (a missing API key, a gateway error). Empty reaches
            # Postgres as `'[]'` and comes back as "vector must have at least
            # 1 dimension" wrapped in a SQLAlchemy traceback, which says
            # nothing about the actual cause.
            if not query_embedding:
                logger.error("Could not embed query: %r", query)
                return []

            vector_stmt, text_stmt = self.build_statements(query, query_embedding, limit, filters)
            vector_rows, text_rows = self._run_statements(vector_stmt, text_stmt)
        except Exception:
            logger.exception("Hybrid search failed for query %r", query)
            return []

        scores: dict[str, float] = {}
        rows_by_id: dict[str, Any] = {}
        for rows in (vector_rows, text_rows):
            for rank, row in enumerate(rows):
                scores[row.id] = scores.get(row.id, 0.0) + 1 / (RRF_K + rank + 1)
                rows_by_id.setdefault(row.id, row)

        ranked_ids = sorted(scores, key=lambda row_id: scores[row_id], reverse=True)[:limit]
        results = [
            Document(
                id=rows_by_id[row_id].id,
                name=rows_by_id[row_id].name,
                meta_data=dict(rows_by_id[row_id].meta_data) if rows_by_id[row_id].meta_data else {},
                content=rows_by_id[row_id].content,
                embedder=self.embedder,
                embedding=rows_by_id[row_id].embedding,
                usage=rows_by_id[row_id].usage,
            )
            for row_id in ranked_ids
        ]

        if self.reranker:
            results = self.reranker.rerank(query=query, documents=results)

        logger.info("Found %d documents", len(results))
        return results
