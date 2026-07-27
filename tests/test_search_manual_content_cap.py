"""Regression test for the per-chunk content cap in search_manual
(src/agent/tools.py `_cap_content_length`).

Found live: a single large table chunk (a multi-page spec table, thousands
of characters) fed into a later conversation turn -- stacked on top of
`num_history_runs` context and gemini-3.6-flash's mandatory reasoning --
exhausted the whole shared max_tokens budget on reasoning alone, leaving
zero tokens for the visible answer. The run reported COMPLETED with empty
content and the UI just hung with no feedback. Every chunk's content must be
capped before it enters the model's context, regardless of chunk_type.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from agno.run import RunContext

from src.agent.tools import MAX_CHUNK_CONTENT_CHARS, _cap_content_length, create_search_manual_tool


def test_short_content_is_left_untouched():
    text = "a short chunk"
    assert _cap_content_length(text) == text


def test_long_content_is_truncated_with_a_note():
    text = "x" * (MAX_CHUNK_CONTENT_CHARS + 500)

    result = _cap_content_length(text)

    assert len(result) < len(text)
    assert result.startswith("x" * MAX_CHUNK_CONTENT_CHARS)
    assert "500 more characters omitted" in result


@dataclass
class _FakeDoc:
    content: str
    meta_data: dict = field(default_factory=dict)
    reranking_score: float | None = 0.9


class _FakeKnowledge:
    def __init__(self, docs):
        self._docs = docs

    def search(self, query: str):
        return self._docs


def test_search_manual_caps_oversized_chunk_content_before_returning_it(monkeypatch):
    huge_table = "| col |\n" + ("| data |\n" * 2000)
    docs = [_FakeDoc(content=huge_table, meta_data={"manual_id": "m1"})]

    # No figure_number on the top (only) doc -- correctly triggers the
    # image-similarity fusion fallback (fusion.should_fuse_image_index).
    # Stub it out to an empty result so this content-cap test stays
    # deterministic and doesn't make a real OpenRouter call.
    class _FakeConnCtx:
        def __enter__(self):
            return object()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("src.agent.tools.embed_query_text", lambda query: [0.0])
    monkeypatch.setattr("src.agent.tools.get_connection", lambda: _FakeConnCtx())
    monkeypatch.setattr("src.agent.tools.search_figure_embeddings", lambda conn, manual_id, emb: [])

    tool = create_search_manual_tool(_FakeKnowledge(docs))
    result = tool(query="paper sizes", run_context=RunContext(run_id="test-run", session_id="test-session"))

    parsed = json.loads(result.content)
    assert len(parsed[0]["content"]) < len(huge_table)
    assert "omitted" in parsed[0]["content"]
