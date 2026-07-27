"""One real call against OpenRouter's /embeddings endpoint with an image
input, to confirm google/gemini-embedding-2's actual returned vector width
before trusting the `vector(3072)` column in figure_embeddings (spec
docs/phase2_reranking_and_grounded_images_spec.md section 5.1 -- don't
assert an unverified dependency default, the exact class of bug that caused
this project's max_tokens=1024 truncation incident).

The spec originally called for cohere/embed-v4, which doesn't exist on
OpenRouter (confirmed 2026-07-26 -- 400 "Model does not exist" under every
naming variant tried, and absent from GET /api/v1/models entirely).
google/gemini-embedding-2 was confirmed live instead.

Usage: uv run python -m scripts.smoke_test_image_embedder
"""

from __future__ import annotations

from dotenv import load_dotenv
from PIL import Image

load_dotenv()

from src.ingestion.image_embedder import EMBEDDING_DIM, embed_figure_image, embed_query_text  # noqa: E402


def main() -> None:
    test_image = Image.new("RGB", (64, 64), color=(200, 30, 30))
    image_embedding = embed_figure_image(test_image)
    text_embedding = embed_query_text("how do I remove the fuser")

    print(f"Image embedding dim: {len(image_embedding)}")
    print(f"Text embedding dim: {len(text_embedding)}")

    assert len(image_embedding) == len(text_embedding), (
        "image-mode and text-mode embeddings came back with different widths -- "
        "gemini-embedding-2 is supposed to share one vector space across both."
    )

    if len(image_embedding) != EMBEDDING_DIM:
        print(
            f"\nWARNING: figure_embeddings.embedding is declared vector({EMBEDDING_DIM}) in "
            f"schema.sql, but the live response is {len(image_embedding)}-dimensional. "
            f"Update EMBEDDING_DIM in src/ingestion/image_embedder.py and the column "
            f"width in src/ingestion/schema.sql before ingesting."
        )
    else:
        print(f"\nOK: {EMBEDDING_DIM} dims confirmed live, matches figure_embeddings.embedding's declared width.")


if __name__ == "__main__":
    main()
