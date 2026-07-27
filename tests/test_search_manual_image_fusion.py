"""Regression test for image-fusion fallback wiring in `search_manual`
(src/agent/tools.py).

`src/agent/fusion.py` (rrf_fuse, should_fuse_image_index,
search_figure_embeddings) was built for exactly this case -- text search
ranking the wrong chunk above the figure that actually illustrates the
answer, which measurably happens more on a school textbook's activity prose
than a repair manual's numbered steps -- but was never actually called from
`search_manual`, so it never ran. This guards that the fallback fires when
the top reranked result is low-confidence and that it attaches the
image-similarity index's top figure even though no retrieved text chunk
referenced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.agent.tools import FigureRecord, create_search_manual_tool


@dataclass
class _FakeDoc:
    content: str
    meta_data: dict = field(default_factory=dict)
    reranking_score: float | None = None


class _FakeKnowledge:
    def __init__(self, docs):
        self._docs = docs

    def search(self, query: str):
        return self._docs


def test_low_confidence_text_match_falls_back_to_image_similarity_index(monkeypatch):
    # Text search's only hit is a low-confidence body chunk with no figure_number --
    # exactly the shape that left a real figure unattached in production.
    docs = [_FakeDoc(content="body prose", meta_data={"manual_id": "m1"}, reranking_score=0.1)]

    def fake_get_figure(manual_id, figure_number):
        assert (manual_id, figure_number) == ("m1", "p41-5")
        return FigureRecord(figure_id="m1:fig-p41-5", crop_object_key="crops/m1/p41-5.png")

    monkeypatch.setattr("src.agent.tools.get_figure", fake_get_figure)
    monkeypatch.setattr("src.agent.tools.get_crop_bytes", lambda key: b"fake-png-bytes")
    monkeypatch.setattr("src.agent.tools.embed_query_text", lambda query: [0.1, 0.2])
    monkeypatch.setattr("src.agent.tools.get_connection", lambda: _FakeConnCtx())
    monkeypatch.setattr("src.agent.tools.search_figure_embeddings", lambda conn, manual_id, emb: ["m1:fig-p41-5"])

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="where is the image")

    assert result.images is not None
    assert [img.id for img in result.images] == ["m1:fig-p41-5"]


def test_high_confidence_text_match_does_not_trigger_fusion(monkeypatch):
    docs = [_FakeDoc(content="exact match text", meta_data={"manual_id": "m1"}, reranking_score=0.9)]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("fusion should not run when the top match is high-confidence")

    monkeypatch.setattr("src.agent.tools.embed_query_text", fail_if_called)

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="a well matched query")

    assert result.images is None


def test_fusion_failure_does_not_break_the_text_answer(monkeypatch):
    docs = [_FakeDoc(content="body prose", meta_data={"manual_id": "m1"}, reranking_score=0.0)]

    def fake_embed_query_text(query):
        raise RuntimeError("OpenRouter is down")

    monkeypatch.setattr("src.agent.tools.embed_query_text", fake_embed_query_text)

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="query")

    assert result.images is None
    assert result.content is not None


class _FakeConnCtx:
    def __enter__(self):
        return object()

    def __exit__(self, *args):
        return False
