"""Cross-encoder reranking via OpenRouter (spec docs/phase2_reranking_and_grounded_images_spec.md
section 4.2).

Agno's built-in `CohereReranker` instantiates the native `cohere.Client`
directly with no `base_url` override, so it can't be routed through
OpenRouter -- incompatible with this project's OpenRouter-only key policy
(see CLAUDE.md). This is a thin subclass of the same `Reranker` interface
Agno itself defines, using our own HTTP call instead.
"""

from __future__ import annotations

import os

import httpx
from agno.knowledge.document import Document
from agno.knowledge.reranker.base import Reranker

OPENROUTER_RERANK_URL = "https://openrouter.ai/api/v1/rerank"
RERANK_MODEL_ID = "cohere/rerank-4-pro"


class OpenRouterReranker(Reranker):
    model: str = RERANK_MODEL_ID
    api_key: str | None = None
    top_n: int | None = None

    def rerank(self, query: str, documents: list[Document]) -> list[Document]:
        if not documents:
            return []
        try:
            response = httpx.post(
                OPENROUTER_RERANK_URL,
                headers={"Authorization": f"Bearer {self.api_key or os.environ['OPENROUTER_API_KEY']}"},
                json={
                    "model": self.model,
                    "query": query,
                    "documents": [doc.content for doc in documents],
                    "top_n": self.top_n,
                },
                timeout=15.0,
            )
            response.raise_for_status()
            results = response.json()["results"]
        except Exception:
            # Reranking is a precision improvement, not a correctness
            # requirement -- degrade to the unreranked ANN order rather than
            # failing the whole query on a rerank-provider hiccup.
            return documents

        reranked = []
        for r in results:
            doc = documents[r["index"]]
            doc.reranking_score = r["relevance_score"]
            reranked.append(doc)
        return reranked
