"""Regression tests for the custom grounding tool (src/agent/tools.py, spec
docs/phase2_reranking_and_grounded_images_spec.md section 7.1/12)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from src.agent.tools import FigureRecord, create_search_manual_tool


@dataclass
class _FakeDoc:
    content: str
    meta_data: dict


class _FakeKnowledge:
    def __init__(self, docs):
        self._docs = docs

    def search(self, query: str):
        return self._docs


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

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="fuser removal")

    assert result.images is not None
    assert len(result.images) == 1
    assert result.images[0].id == "m1:fig-1-12"
    # Raw bytes, not a URL -- an external model provider fetches image URLs
    # server-side and can't reach a localhost-only presigned MinIO URL
    # (src/agent/app.py's _attach_ui_image_urls swaps this for a real URL
    # later, only for what the Agent UI receives).
    assert result.images[0].content == b"fake-png-bytes"

    parsed_content = json.loads(result.content)
    assert len(parsed_content) == 2


def test_search_manual_tool_attaches_no_images_when_no_figure_referenced(monkeypatch):
    docs = [_FakeDoc(content="Prose-only section body.", meta_data={"manual_id": "m1"})]
    tool = create_search_manual_tool(_FakeKnowledge(docs))

    result = tool(query="paper sizes")

    assert result.images is None


def test_search_manual_tool_skips_image_when_figure_has_no_crop_object_key(monkeypatch):
    docs = [_FakeDoc(content="Step 3.", meta_data={"manual_id": "m1", "figure_number": "1-13"})]

    monkeypatch.setattr(
        "src.agent.tools.get_figure",
        lambda manual_id, figure_number: FigureRecord(figure_id="m1:fig-1-13", crop_object_key=None),
    )

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="query")

    assert result.images is None
