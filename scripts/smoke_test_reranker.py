"""One real call against OpenRouter's /rerank endpoint to confirm the actual
response field names (`relevance_score`/`index`) before relying on them in
production (spec docs/phase2_reranking_and_grounded_images_spec.md section
4.3 -- don't trust a new API's field names from docs alone).

Usage: uv run python -m scripts.smoke_test_reranker
"""

from __future__ import annotations

import json

import httpx
from dotenv import load_dotenv

load_dotenv()

from src.agent.reranker import OPENROUTER_RERANK_URL, RERANK_MODEL_ID  # noqa: E402
from src.db import get_pg_url  # noqa: E402,F401 -- unused, forces .env load errors early if PG_URL missing too


def main() -> None:
    import os

    response = httpx.post(
        OPENROUTER_RERANK_URL,
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json={
            "model": RERANK_MODEL_ID,
            "query": "how do I remove the fuser",
            "documents": [
                "Step 2: Rotate the two blue fuser handles toward the center.",
                "The printer's paper tray supports Letter and Legal sizes.",
            ],
            "top_n": 2,
        },
        timeout=15.0,
    )
    response.raise_for_status()
    body = response.json()
    print(json.dumps(body, indent=2))

    assert "results" in body, f"expected top-level 'results' key, got keys: {list(body.keys())}"
    first = body["results"][0]
    assert "index" in first, f"expected 'index' field, got keys: {list(first.keys())}"
    assert "relevance_score" in first, f"expected 'relevance_score' field, got keys: {list(first.keys())}"
    print("\nOK: response shape matches OpenRouterReranker's assumptions.")


if __name__ == "__main__":
    main()
