"""Agno `Knowledge` + `PgVector` wiring (spec section 6.1).

Agno 2.8.3's `PgVector` owns its own table (schema `ai`, auto-created) with
its own `content`/`meta_data`/`embedding` columns -- it does not read our
source-of-truth `chunks` table directly (see src/ingestion/schema.sql for
why we keep both). This module is the single place that constructs the
`PgVector` instance and embedder, shared by both the ingestion pipeline
(which populates the vector index) and the live agent (which searches it),
so the two never drift out of sync.

Embeddings are routed through OpenRouter (model id "openai/text-embedding-3-small"),
not a direct OpenAI key -- OpenRouter proxies the OpenAI-compatible /embeddings
endpoint, so `OpenAIEmbedder` works unmodified with `base_url` pointed at it.
"""

from __future__ import annotations

import os

from agno.knowledge import Knowledge
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.vectordb.pgvector import PgVector, SearchType

from src.agent.reranker import OpenRouterReranker
from src.db import get_sqlalchemy_url

VECTOR_TABLE_NAME = "manual_chunks"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
EMBEDDING_MODEL_ID = "openai/text-embedding-3-small"

# Recall/precision split (spec section 4.2): ANN search widened to 20-25
# candidates so the reranker has enough to work with, reranker top_n trims
# to what actually reaches the agent. Verified against Agno's own source
# (knowledge.py -> pgvector.py) that max_results gates the SQL LIMIT BEFORE
# the reranker ever runs -- leaving this at the old value of 10 would waste
# half the reranker's value.
KNOWLEDGE_MAX_RESULTS = 25
RERANK_TOP_N = 5


def get_embedder() -> OpenAIEmbedder:
    return OpenAIEmbedder(
        id=EMBEDDING_MODEL_ID,
        api_key=os.environ.get("OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL,
        dimensions=1536,
    )


def get_vector_db(table_name: str = VECTOR_TABLE_NAME) -> PgVector:
    """`table_name` selects which collection's PgVector index to talk to --
    each collection (src/agent/collections.py) owns a separate table so one
    book's retrieval never surfaces another book's chunks."""
    return PgVector(
        table_name=table_name,
        db_url=get_sqlalchemy_url(),
        search_type=SearchType.hybrid,
        embedder=get_embedder(),
        reranker=OpenRouterReranker(top_n=RERANK_TOP_N),
    )


def get_knowledge(table_name: str = VECTOR_TABLE_NAME) -> Knowledge:
    return Knowledge(
        vector_db=get_vector_db(table_name=table_name),
        max_results=KNOWLEDGE_MAX_RESULTS,
    )
