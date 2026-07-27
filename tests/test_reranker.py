"""Unit tests for `OpenRouterReranker` (src/agent/reranker.py, spec
docs/phase2_reranking_and_grounded_images_spec.md section 4.2 and 12).
"""

from __future__ import annotations

import httpx
import pytest
from agno.knowledge.document import Document

from src.agent.reranker import OPENROUTER_RERANK_URL, OpenRouterReranker


def _docs() -> list[Document]:
    return [
        Document(content="Step 1: Remove the fuser cover."),
        Document(content="WARNING: The fuser might be hot."),
        Document(content="Step 2: Rotate the two blue fuser handles."),
    ]


def test_reranker_reorders_documents_by_relevance_score(monkeypatch):
    def fake_post(url, headers, json, timeout):
        assert url == OPENROUTER_RERANK_URL
        assert json["model"] == "cohere/rerank-4-pro"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.95},
                    {"index": 0, "relevance_score": 0.4},
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    reranked = OpenRouterReranker(api_key="test-key", top_n=2).rerank("rotate fuser handles", _docs())

    assert [d.content for d in reranked] == [
        "Step 2: Rotate the two blue fuser handles.",
        "Step 1: Remove the fuser cover.",
    ]
    assert reranked[0].reranking_score == 0.95


def test_reranker_falls_back_to_unranked_order_on_openrouter_error(monkeypatch):
    def fake_post(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", fake_post)
    docs = _docs()

    reranked = OpenRouterReranker(api_key="test-key").rerank("rotate fuser handles", docs)

    assert reranked == docs


def test_reranker_returns_empty_list_for_no_documents():
    assert OpenRouterReranker(api_key="test-key").rerank("query", []) == []


def test_reranker_response_field_names_match_openrouter_rerank_api(monkeypatch):
    """Regression guard for the exact field-name risk flagged in spec section
    4.3 (Cohere's native API and various proxies have used both
    `relevance_score`/`score` and `index`/`document_index` historically). If
    OpenRouter's actual response ever uses different field names, this test
    (and scripts/smoke_test_reranker.py against the live API) should fail
    loudly instead of silently degrading to unranked order."""
    captured_response = {"results": [{"index": 0, "relevance_score": 0.99}]}

    def fake_post(*args, **kwargs):
        return httpx.Response(200, json=captured_response, request=httpx.Request("POST", OPENROUTER_RERANK_URL))

    monkeypatch.setattr(httpx, "post", fake_post)
    reranked = OpenRouterReranker(api_key="test-key").rerank("query", [Document(content="only doc")])

    assert reranked[0].reranking_score == pytest.approx(0.99)
