"""google/gemini-embedding-2 (via OpenRouter) for the figure-crop
visual-similarity index (spec docs/phase2_reranking_and_grounded_images_spec.md
section 5.1, 6.1). Same "everything through OpenRouter" policy as
figure_prompt.py and knowledge.py -- no direct Google/Cohere key.

The spec originally called for cohere/embed-v4, but that model (under every
naming variant tried: embed-v4, embed-4, embed-4-pro, embed-image-4, ...)
does not exist on OpenRouter as of 2026-07-26 -- confirmed live against
GET /api/v1/models (zero Cohere embed entries) and against POST /embeddings
(400 "Model does not exist" for every variant). google/gemini-embedding-2
was confirmed live instead: both a text-only call and an image_url call
return 200 with a 3072-dim vector (see EMBEDDING_DIM below and
scripts/smoke_test_image_embedder.py). gemini-embedding-2 puts text and
images in the same vector space by design, so the same model embeds figure
crops at ingestion time (image mode) and the user's question at query time
(text mode, src/agent/fusion.py) for the fused image-recall fallback path.
"""

from __future__ import annotations

import base64
import io
import os

import httpx
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
IMAGE_EMBEDDING_MODEL_ID = "google/gemini-embedding-2"
# Confirmed live 2026-07-26 (both image-mode and text-mode calls) -- must
# match figure_embeddings.embedding's declared width in schema.sql.
EMBEDDING_DIM = 3072


def _api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set. Check your .env file.")
    return api_key


def _image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=20))
def embed_figure_image(image: Image.Image) -> list[float]:
    """Embeds a figure crop for storage in figure_embeddings.embedding."""
    return embed_figure_images_batch([image])[0]


IMAGE_EMBEDDING_BATCH_SIZE = 20


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=20))
def _embed_images_request(images: list[Image.Image]) -> list[list[float]]:
    response = httpx.post(
        OPENROUTER_EMBEDDINGS_URL,
        headers={"Authorization": f"Bearer {_api_key()}"},
        json={
            "model": IMAGE_EMBEDDING_MODEL_ID,
            "input": [
                {"content": [{"type": "image_url", "image_url": {"url": _image_to_data_url(image)}}]}
                for image in images
            ],
        },
        timeout=60.0,
    )
    response.raise_for_status()
    return [item["embedding"] for item in response.json()["data"]]


def embed_figure_images_batch(images: list[Image.Image], batch_size: int = IMAGE_EMBEDDING_BATCH_SIZE) -> list[list[float]]:
    """Batches figure crops into one request per `batch_size` images instead of
    one HTTP round-trip per image -- an ingestion run with thousands of
    figures spent most of its wall time on this latency, not on compute."""
    embeddings: list[list[float]] = []
    for i in range(0, len(images), batch_size):
        embeddings.extend(_embed_images_request(images[i : i + batch_size]))
    return embeddings


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=20))
def embed_query_text(text: str) -> list[float]:
    """Embeds a user question in gemini-embedding-2's text mode, for
    querying figure_embeddings (gemini-embedding-2 shares one vector space
    across text/image input, unlike the separate OpenAI
    text-embedding-3-small used for chunks.embedding -- do not compare
    vectors across the two models)."""
    response = httpx.post(
        OPENROUTER_EMBEDDINGS_URL,
        headers={"Authorization": f"Bearer {_api_key()}"},
        json={"model": IMAGE_EMBEDDING_MODEL_ID, "input": text},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()["data"][0]["embedding"]
