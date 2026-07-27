"""Regression tests for the custom grounding tool (src/agent/tools.py, spec
docs/phase2_reranking_and_grounded_images_spec.md section 7.1/12)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from agno.run import RunContext

from src.agent.tools import FigureRecord, create_search_manual_tool


def _run_ctx(run_id: str = "test-run") -> RunContext:
    return RunContext(run_id=run_id, session_id="test-session")


@dataclass
class _FakeDoc:
    content: str
    meta_data: dict
    reranking_score: float | None = None


class _FakeKnowledge:
    def __init__(self, docs):
        self._docs = docs

    def search(self, query: str):
        return self._docs


class _FakeConnCtx:
    def __enter__(self):
        return object()

    def __exit__(self, *args):
        return False


def _disable_fusion_lookup(monkeypatch) -> None:
    """The top result in most of these fixtures has no figure_number (or no
    confident reranking_score), which now correctly triggers the
    image-similarity fusion fallback (src/agent/fusion.py) -- tests that
    aren't exercising fusion itself stub it out to an empty result so they
    stay deterministic and don't make a real OpenRouter call."""
    monkeypatch.setattr("src.agent.tools.embed_query_text", lambda query: [0.0])
    monkeypatch.setattr("src.agent.tools.get_connection", lambda: _FakeConnCtx())
    monkeypatch.setattr("src.agent.tools.search_figure_embeddings", lambda conn, manual_id, emb: [])


def test_search_manual_tool_attaches_image_only_for_chunks_with_figure_number(monkeypatch):
    docs = [
        _FakeDoc(content="Step 1: Remove the fuser cover.", meta_data={"manual_id": "m1"}),
        _FakeDoc(
            content="Step 2: Rotate the two blue fuser handles.",
            meta_data={"manual_id": "m1", "figure_number": "1-12"},
        ),
    ]

    def fake_get_figure(manual_id, figure_number):
        assert (manual_id, figure_number) == ("m1", "1-12")
        return FigureRecord(figure_id="m1:fig-1-12", crop_object_key="crops/m1/1-12.png")

    def fake_get_crop_bytes(key):
        assert key == "crops/m1/1-12.png"
        return b"fake-png-bytes"

    monkeypatch.setattr("src.agent.tools.get_figure", fake_get_figure)
    monkeypatch.setattr("src.agent.tools.get_crop_bytes", fake_get_crop_bytes)
    _disable_fusion_lookup(monkeypatch)

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="fuser removal", run_context=_run_ctx())

    assert result.images is not None
    assert len(result.images) == 1
    assert result.images[0].id == "m1:fig-1-12"
    # Raw bytes, not a URL -- an external model provider fetches image URLs
    # server-side and can't reach a localhost-only presigned MinIO URL
    # (src/agent/app.py's _attach_ui_image_urls swaps this for a real URL
    # later, only for what the Agent UI receives).
    assert result.images[0].content == b"fake-png-bytes"

    parsed_content = json.loads(result.content)
    # 2 retrieved chunks + 1 appended system-note nudging the model to emit
    # the [FIG:1-12] citation marker for the image it just received (see
    # tools.py: this is what makes verify_image_grounding() actually see
    # the marker instead of silently stripping a correctly-attached image).
    assert len(parsed_content) == 3
    assert "[FIG:1-12]" in parsed_content[-1]["content"]


def test_search_manual_tool_attaches_no_images_when_no_figure_referenced(monkeypatch):
    docs = [_FakeDoc(content="Prose-only section body.", meta_data={"manual_id": "m1"})]
    _disable_fusion_lookup(monkeypatch)
    tool = create_search_manual_tool(_FakeKnowledge(docs))

    result = tool(query="paper sizes", run_context=_run_ctx())

    assert result.images is None


def test_search_manual_tool_skips_image_when_figure_has_no_crop_object_key(monkeypatch):
    # High reranking_score + its own figure_number -- the top match already
    # confidently resolved to a figure, so fusion is skipped (see
    # fusion.should_fuse_image_index); this test is specifically about the
    # direct-match path failing gracefully when the crop itself is missing.
    docs = [
        _FakeDoc(
            content="Step 3.",
            meta_data={"manual_id": "m1", "figure_number": "1-13"},
            reranking_score=0.9,
        )
    ]

    monkeypatch.setattr(
        "src.agent.tools.get_figure",
        lambda manual_id, figure_number: FigureRecord(figure_id="m1:fig-1-13", crop_object_key=None),
    )

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="query", run_context=_run_ctx())

    assert result.images is None
