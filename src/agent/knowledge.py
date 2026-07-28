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
from psycopg import sql

from src.agent.hybrid import IndexedHybridPgVector
from src.agent.reranker import OpenRouterReranker
from src.db import get_connection, get_sqlalchemy_url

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

# Agno's own PgVector defaults, restated because optimize_indexes() builds the
# index itself (see there for why) and a differently-tuned index under the name
# Agno expects would be confusing rather than clever.
DEFAULT_CONTENT_LANGUAGE = "english"
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200

# Agno sets 2GB here. That is unusable in this deployment and fails in a way
# worth knowing about: Postgres backs a *parallel* index build with a shared
# memory segment sized from maintenance_work_mem, and Docker gives a container
# 64MB of /dev/shm by default. Measured in this container:
#
#   ERROR:  could not resize shared memory segment "/PostgreSQL.3800531206"
#           to 533761504 bytes: No space left on device
#
# ...at 512MB, and again at 2GB. It does not fail on a small table, because
# Postgres only picks a parallel build once the table is big enough -- so this
# would have passed every test and then failed on the first corpus large enough
# to need the index. docker-compose.yml raises the postgres service's shm_size
# to 1gb to match this value.
HNSW_BUILD_MAINTENANCE_WORK_MEM = os.environ.get("HNSW_BUILD_MAINTENANCE_WORK_MEM", "512MB")


def get_embedder() -> OpenAIEmbedder:
    return OpenAIEmbedder(
        id=EMBEDDING_MODEL_ID,
        api_key=os.environ.get("OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL,
        dimensions=1536,
    )


def get_vector_db(table_name: str = VECTOR_TABLE_NAME, content_language: str = DEFAULT_CONTENT_LANGUAGE) -> PgVector:
    """`table_name` selects which collection's PgVector index to talk to --
    each collection (src/agent/collections.py) owns a separate table so one
    book's retrieval never surfaces another book's chunks.

    `content_language` is the Postgres text-search configuration used by the
    BM25 half of hybrid search, and it is not cosmetic: `english` neither
    stems nor removes stopwords in Tamil, so an agglutinative language
    matches only on exact surface form and the keyword signal is effectively
    dead. It also has to be decided before `optimize_indexes()` runs -- the
    GIN index bakes the configuration into its expression, and an index built
    for the wrong language is never used by a query asking for the right one.
    """
    return IndexedHybridPgVector(
        table_name=table_name,
        db_url=get_sqlalchemy_url(),
        search_type=SearchType.hybrid,
        embedder=get_embedder(),
        reranker=OpenRouterReranker(top_n=RERANK_TOP_N),
        content_language=content_language,
    )


def optimize_indexes(table_name: str, content_language: str = DEFAULT_CONTENT_LANGUAGE) -> None:
    """Build the ANN and full-text indexes hybrid search needs.

    Agno owns this table and ships `PgVector.optimize()` for exactly this, but
    it cannot be used: `_create_gin_index()` interpolates the language into
    the DDL unquoted, producing `to_tsvector(english, content)`, which
    Postgres reads as a column reference. Confirmed live against this
    database:

        ERROR:  column "english" does not exist

    `optimize()` creates the vector index first and then raises on the GIN
    one, so calling it would leave the job reporting a failure after a
    successful 12-minute ingestion. The two statements are issued here
    instead, under the index names Agno generates, so its own
    `_index_exists()` still short-circuits if anything ever does call it.

    Without these, every `search_manual` call is a sequential scan over the
    whole table: measured at 1700 ms against 100k rows of `vector(1536)`
    versus 5.3 ms with HNSW.
    """
    vector_index = sql.Identifier(f"{table_name}_hnsw_index")
    gin_index = sql.Identifier(f"{table_name}_content_gin_index")
    table = sql.Identifier("ai", table_name)

    with get_connection() as conn, conn.cursor() as cur:
        # Agno sets the same thing before its own build. The default 64MB makes
        # an HNSW build over a large table spill to disk repeatedly; this is a
        # per-transaction ceiling, not an allocation.
        cur.execute(sql.SQL("SET LOCAL maintenance_work_mem = {}").format(sql.Literal(HNSW_BUILD_MAINTENANCE_WORK_MEM)))
        cur.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops) "
                "WITH (m = {}, ef_construction = {})"
            ).format(vector_index, table, sql.Literal(HNSW_M), sql.Literal(HNSW_EF_CONSTRUCTION))
        )
        # The language must be a literal, not a bound parameter: an index
        # expression has to be immutable, which only the two-argument
        # to_tsvector(regconfig, text) is.
        cur.execute(
            sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} USING GIN (to_tsvector({}, content))").format(
                gin_index, table, sql.Literal(content_language)
            )
        )
        conn.commit()


def get_knowledge(table_name: str = VECTOR_TABLE_NAME, content_language: str = DEFAULT_CONTENT_LANGUAGE) -> Knowledge:
    return Knowledge(
        vector_db=get_vector_db(table_name=table_name, content_language=content_language),
        max_results=KNOWLEDGE_MAX_RESULTS,
    )
