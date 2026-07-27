"""Regression test for `_batch_embed_texts` (src/ingestion/load.py).

Found against the real ingestion run: embedding one chunk's content at a
time via `embedder.get_embedding(content)` inside the per-chunk insert loop
serialized ~6000 OpenRouter round-trips for a 304-page book, most of the
run's wall time. `_batch_embed_texts` must call the embedder's batch method
once (not once per chunk) and preserve the input order in its output.
"""

from __future__ import annotations

import asyncio

from src.ingestion.load import _batch_embed_texts


class _FakeEmbedder:
    def __init__(self):
        self.calls: list[list[str]] = []

    async def async_get_embeddings_batch_and_usage(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t))] for t in texts], [None] * len(texts)


def test_batch_embed_texts_calls_embedder_once_for_the_whole_batch():
    embedder = _FakeEmbedder()
    texts = ["a", "bb", "ccc"]

    embeddings = _batch_embed_texts(embedder, texts)

    assert len(embedder.calls) == 1
    assert embedder.calls[0] == texts
    assert embeddings == [[1.0], [2.0], [3.0]]


def test_batch_embed_texts_returns_none_list_for_no_embedder():
    assert _batch_embed_texts(None, ["a", "b"]) == [None, None]


def test_batch_embed_texts_handles_empty_input():
    embedder = _FakeEmbedder()
    assert _batch_embed_texts(embedder, []) == []
    assert embedder.calls == []
