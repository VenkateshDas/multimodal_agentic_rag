"""Regression test for the Agno `Document.embed()` patch in
src/ingestion/load.py.

Found live: `PgVector._get_document_record()` (called from
`vector_db.upsert()`) calls `doc.embed(embedder)` unconditionally for every
document, ignoring any embedding already attached to it -- so batching every
chunk's embedding upfront (`_batch_embed_texts`) still resulted in ~6000
individual embedding calls during the final `upsert()`, because Agno
recomputed each one anyway. Importing `src.ingestion.load` must make
`Document.embed()` a no-op when `document.embedding` is already set, without
touching documents that still need a real embedder call.
"""

from __future__ import annotations

from agno.knowledge.document.base import Document

import src.ingestion.load  # noqa: F401 -- import applies the patch as a side effect


def test_embed_is_a_noop_when_embedding_already_set():
    doc = Document(content="already embedded", embedding=[0.1, 0.2, 0.3])

    class _ExplodingEmbedder:
        def get_embedding_and_usage(self, content):
            raise AssertionError("should not recompute an embedding that's already set")

    doc.embed(embedder=_ExplodingEmbedder())

    assert doc.embedding == [0.1, 0.2, 0.3]


def test_embed_still_computes_when_no_embedding_present():
    doc = Document(content="needs embedding")

    class _FakeEmbedder:
        def get_embedding_and_usage(self, content):
            return [9.0], {"tokens": 1}

    doc.embed(embedder=_FakeEmbedder())

    assert doc.embedding == [9.0]
