"""Reciprocal rank fusion between text-chunk search and the parallel
figure_embeddings visual-similarity index (spec
docs/phase2_reranking_and_grounded_images_spec.md section 7.2).

Genuinely optional (rollout order item 5) -- only worth triggering when the
primary text search's top reranked result is low-confidence, since it costs
a second embedding call. Not wired into `search_manual` by default; call
`should_fuse_image_index()` first and only reach for this when it's True.
"""

from __future__ import annotations

from agno.knowledge.document import Document
from psycopg import Connection

# Below this, the reranker itself is signaling a weak match (spec section
# 7.2 -- this threshold only means something once the reranker is in place
# and actually setting reranking_score, i.e. after Workstream A ships).
LOW_CONFIDENCE_RERANK_SCORE = 0.3


def should_fuse_image_index(text_docs: list[Document]) -> bool:
    """Whether to run the parallel image-similarity lookup on top of text
    search.

    Originally gated purely on `reranking_score` -- but a high-scoring text
    match says nothing about whether the BEST-matching figure was found; a
    confidently-ranked prose chunk with no `figure_number` at all used to
    block this fallback even when a real figure existed and text search
    simply never surfaced it (found live: this is the common shape for a
    textbook's conceptual figures, whose VLM description shares less
    vocabulary with surrounding prose than a repair manual's numbered
    steps do -- see docs on the figure-understanding prompt generalization).
    The one case that legitimately doesn't need a second lookup is when the
    top text result has ALREADY confidently resolved to a figure of its
    own -- anything else is worth the one extra, cheap embedding call."""
    if not text_docs:
        return True
    top = text_docs[0]
    if not (top.meta_data or {}).get("figure_number"):
        return True
    return top.reranking_score is None or top.reranking_score < LOW_CONFIDENCE_RERANK_SCORE


def rrf_fuse(text_docs: list[Document], image_figure_ids: list[str], k: int = 60) -> list[str]:
    """Returns figure_numbers ranked by fused text-relevance + image-similarity
    signal.

    Chunk IDs (e.g. "{section_id}:step-2") and figure IDs (e.g.
    "{manual_id}:fig-1-12") are different entities in different tables --
    fusing them directly would almost never collide. Both result lists are
    projected onto a shared key, figure_number, before scoring."""
    scores: dict[str, float] = {}

    text_figure_numbers = [d.meta_data["figure_number"] for d in text_docs if d.meta_data.get("figure_number")]
    for rank, figure_number in enumerate(text_figure_numbers):
        scores[figure_number] = scores.get(figure_number, 0) + 1 / (k + rank + 1)

    for rank, figure_id in enumerate(image_figure_ids):
        figure_number = figure_id.split(":fig-", 1)[1]
        scores[figure_number] = scores.get(figure_number, 0) + 1 / (k + rank + 1)

    return sorted(scores, key=scores.get, reverse=True)


def search_figure_embeddings(conn: Connection, manual_id: str, query_embedding: list[float], limit: int = 10) -> list[str]:
    """Nearest figures to `query_embedding` (gemini-embedding-2 text-mode embedding of
    the user's question, see embed_query_text) by cosine distance. Returns
    figure_ids (e.g. "{manual_id}:fig-1-12"), the shape rrf_fuse() expects.

    Both sides are cast to `halfvec` to match `figure_embeddings_hnsw_idx`
    (schema.sql) -- an expression index is only usable by a query whose
    expression matches it exactly, so dropping the cast here silently reverts
    this to a sequential scan. Half precision shifts distances slightly; it
    does not change what `should_fuse_image_index()` decides, which reads the
    reranker's score and the top result's figure_number, never these
    distances."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT figure_id FROM figure_embeddings
            WHERE manual_id = %s
            ORDER BY embedding::halfvec(3072) <=> %s::halfvec(3072)
            LIMIT %s
            """,
            (manual_id, query_embedding, limit),
        )
        return [row[0] for row in cur.fetchall()]
