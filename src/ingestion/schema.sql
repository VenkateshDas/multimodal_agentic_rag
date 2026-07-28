-- Source-of-truth relational schema (spec docs/mvp_product_spec.md section 3,
-- generalized from a procedure-only model to a full section/subsection
-- hierarchy covering headings, prose, tables, and figures).
--
-- This schema is the citation-grade record: full section text (procedural
-- or prose), figure crops, callout->step bindings, table markdown, and
-- chunk-level text. It is populated by the ingestion pipeline
-- (src/ingestion/load.py) directly via psycopg.
--
-- The actual vector *search index* used by the live agent lives in a separate
-- table owned by Agno's PgVector class (schema "ai", auto-created on first
-- run -- see src/agent/knowledge.py). Agno 2.8.3's PgVector manages its own
-- table shape and does not read this schema directly, so `chunks.embedding`
-- here is a redundant copy kept for direct-SQL debugging/audits, not the
-- retrieval path itself. The two stores share primary keys (chunk_id) so
-- results can always be joined back to this schema for full parent context.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS manuals (
    manual_id       TEXT PRIMARY KEY,
    vendor          TEXT NOT NULL,
    product_model   TEXT,
    title           TEXT NOT NULL,
    source_url      TEXT,
    version_hash    TEXT NOT NULL,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per heading in the manual's real structure (chapter > section >
-- subsection), self-referential via parent_section_id. A section may be a
-- numbered repair procedure, a prose reference section, or a purely
-- structural heading whose content lives entirely in its children.
CREATE TABLE IF NOT EXISTS sections (
    section_id          TEXT PRIMARY KEY,
    manual_id            TEXT NOT NULL REFERENCES manuals(manual_id),
    parent_section_id    TEXT REFERENCES sections(section_id),
    heading_level        INT NOT NULL,   -- 0 = document/chapter title, 1+ = section_header depth
    title                TEXT NOT NULL,
    section_path         TEXT NOT NULL,  -- breadcrumb, e.g. "Removal and replacement > Supported paper sizes and types > ..."
    full_text            TEXT NOT NULL,
    figure_numbers       TEXT[],
    table_numbers        TEXT[],
    page_range           INT4RANGE NOT NULL,
    order_index          INT NOT NULL,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS figures (
    figure_id           TEXT PRIMARY KEY,
    manual_id           TEXT NOT NULL REFERENCES manuals(manual_id),
    section_id          TEXT REFERENCES sections(section_id),
    figure_number       TEXT NOT NULL,
    page_number         INT NOT NULL,
    crop_image_path     TEXT NOT NULL,
    vlm_description     TEXT NOT NULL,
    callout_step_map    JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- MinIO object key, e.g. "crops/hp-pdf_10111739_en-US-1/1-12.png"
-- (phase2_reranking_and_grounded_images_spec.md section 5.2). ALTER, not an
-- inline column on the CREATE TABLE above -- that table already exists from
-- phase 1 ingestion runs, and CREATE TABLE IF NOT EXISTS is a no-op against
-- an existing table, so an inline column would silently never get added.
-- NULL for rows ingested before this phase shipped; crop_image_path is kept
-- alongside it during migration, dropped once every row is re-ingested.
ALTER TABLE figures ADD COLUMN IF NOT EXISTS crop_object_key TEXT;

-- Total pages in the source PDF, as distinct from how many were indexed.
-- ALTER for the same reason as crop_object_key above: the table predates the
-- column. NULL for anything ingested before this shipped.
ALTER TABLE manuals ADD COLUMN IF NOT EXISTS page_count INT;

-- Parallel visual-similarity index over figure crops (spec section 5.1) --
-- deliberately separate from chunks/manual_chunks, a different embedding
-- space (google/gemini-embedding-2, 3072-dim, confirmed live -- the spec's
-- original cohere/embed-v4 doesn't exist on OpenRouter, see
-- src/ingestion/image_embedder.py) not comparable to chunks.embedding's
-- OpenAI text-embedding-3-small vectors. Fusion with text search happens at
-- the rank level (src/agent/fusion.py), never by comparing raw vectors
-- across the two tables.
CREATE TABLE IF NOT EXISTS figure_embeddings (
    figure_id        TEXT PRIMARY KEY REFERENCES figures(figure_id),
    manual_id        TEXT NOT NULL REFERENCES manuals(manual_id),
    embedding        vector(3072) NOT NULL,
    embedding_model  TEXT NOT NULL DEFAULT 'google/gemini-embedding-2',
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS figure_embeddings_manual_id_idx ON figure_embeddings (manual_id);

-- The 2000-dimension HNSW cap applies to `vector`, not to `halfvec`, which
-- pgvector supports to 4000 dimensions -- so gemini-embedding-2's 3072 dims
-- are indexable after all, by indexing the cast rather than the column.
-- src/agent/fusion.py's query must cast the same way or the planner cannot
-- use this index. Half precision is also worth it on its own: the same
-- 144-row scan measured 79 ms in full vector(3072) precision and 1.4 ms cast
-- to halfvec. The planner will still (correctly) pick a sequential scan
-- while the table is small; this exists for the 200-document target, where
-- the measured 2.4 figures/page projects to figure counts in the hundreds of
-- thousands.
CREATE INDEX IF NOT EXISTS figure_embeddings_hnsw_idx
    ON figure_embeddings USING hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops);

CREATE TABLE IF NOT EXISTS tables (
    table_id            TEXT PRIMARY KEY,
    manual_id           TEXT NOT NULL REFERENCES manuals(manual_id),
    section_id          TEXT REFERENCES sections(section_id),
    table_number        TEXT NOT NULL,
    page_number         INT NOT NULL,
    caption             TEXT,
    markdown_content    TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       TEXT PRIMARY KEY,
    section_id     TEXT NOT NULL REFERENCES sections(section_id),
    manual_id      TEXT NOT NULL REFERENCES manuals(manual_id),
    chunk_type     TEXT NOT NULL,   -- 'step' | 'section_body' | 'table' | 'figure'
    step_number    INT,
    content        TEXT NOT NULL,
    figure_number  TEXT,
    table_number   TEXT,
    page_number    INT NOT NULL,
    embedding      vector(1536),
    metadata       JSONB NOT NULL
);

-- The `ingestion_jobs` table is deliberately NOT here: it is an audit record
-- for the Knowledge Base page, not part of the citation-grade corpus, and the
-- pipeline neither reads nor needs it. It is created lazily by
-- src/api/ingestion.py so that ingesting via `docker compose run --rm
-- ingestion ...` stays completely independent of the HTTP API.

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_manual_id_idx ON chunks (manual_id);
CREATE INDEX IF NOT EXISTS chunks_section_id_idx ON chunks (section_id);
CREATE INDEX IF NOT EXISTS chunks_metadata_gin ON chunks USING gin (metadata);
