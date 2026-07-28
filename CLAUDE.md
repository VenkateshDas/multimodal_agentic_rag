# CLAUDE.md

DocuAssist -- agentic RAG over PDFs (an HP printer service manual and a
Tamil-medium school textbook, so far). Full design in
[docs/mvp_product_spec.md](docs/mvp_product_spec.md); real bugs and why fixes
look the way they do in [docs/design_decisions_and_lessons_learned.md](docs/design_decisions_and_lessons_learned.md).

## Stack

Python 3.10+, `uv`, Docling (PDF parsing), Agno + AgentOS (agent framework),
Postgres + pgvector, and a Next.js frontend built on `assistant-ui` talking
AG-UI (`ag-ui-protocol` on the server, `@assistant-ui/react-ag-ui` +
`@ag-ui/client` in the browser). All model calls (GLM-5.2 for agent
reasoning, Qwen3.5-9B for figure understanding, `text-embedding-3-small` for
embeddings) go through OpenRouter — there is no direct OpenAI key in use.

## Commands

```bash
docker compose up -d --build              # postgres + agentos (7777) + agent-ui (3000)
docker compose run --rm ingestion data/raw_pdfs/hp-printer-manual.pdf --page-start 1 --page-end 60
uv run pytest                             # whole suite, run before every commit
npm run build --prefix agent-ui           # `next build` type-checks far harder than `next dev`
uv run pytest tests/test_chunking_strategy.py -k some_test   # single test, prefer this while iterating
uv run python -m scripts.run_eval         # 5 hand-verified scenarios against the live agent
```

Local (non-Docker) dev: `uv sync`, `uv run python -m src.ingestion.load ...`,
`uv run python -m src.main`, `npm run dev --prefix agent-ui`.

`scripts/run_eval.py` and any ad-hoc script need `PG_URL` pointed at
`localhost` (not the `postgres` hostname used inside Docker) — set it inline
or export before running, since `.env`'s `PG_URL` is written for Docker's
internal network by default.

## Architecture

- `src/ingestion/parse.py` — Docling walks the whole PDF in one pass
  (`iterate_items()`, not page-grouped) into flat `DocBlock`s: heading,
  paragraph, list_item, warning, table, figure.
- `src/ingestion/outline.py` — real heading depth, read from the PDF's own
  bookmark tree with `pypdfium2` and matched onto Docling's heading blocks by
  normalized title plus page. Docling's own `heading_level` is uniformly 1
  for both documents here, so this is where the hierarchy actually comes
  from. Best-effort by design: a PDF with no outline (the Tamil textbook has
  zero bookmarks) leaves the blocks untouched.
- `src/ingestion/chunking.py` — `SectionBuilder` turns the flat blocks into a
  real section/subsection hierarchy (`Section.parent_index`,
  `section_path`). This is a **section-first** model, not a
  procedure-first one — see decision #1 in the lessons-learned doc before
  "simplifying" it back to procedures-only. `breadcrumb()` here is what every
  retrieval chunk leads with instead of its bare section title.
- `src/ingestion/load.py` — writes to *two* places every ingestion run:
  the source-of-truth `manuals/sections/tables/figures/chunks` tables
  (`src/ingestion/schema.sql`) AND Agno's own PgVector index (schema `ai`,
  table `manual_chunks`, via `src/agent/knowledge.py`). Both are keyed by the
  same `chunk_id`. If you change one, check whether the other needs the same
  change.
- `src/agent/hybrid.py` — `IndexedHybridPgVector`, the `PgVector` subclass
  that replaces Agno's `hybrid_search()` with a two-arm indexed RRF (HNSW
  arm + GIN arm). This is the only retrieval path the agent uses; see the
  gotcha below before changing the shape of either statement.
- `src/agent/collections.py` — registry mapping a `collection_id` to its
  PgVector table, agent identity, and persona/citation wording
  (`build_citation_system_prompt` in `instructions.py` is templated per
  collection). Each collection gets its own PgVector table, not a shared
  one filtered by `manual_id` — one book's retrieval can never surface
  another's chunks. Adding a document family is one entry here plus one
  `ingestion` run with `--collection <id>`; `src/main.py` builds one agent
  per entry. Don't assume single-document, HP-manual-shaped behavior
  anywhere in `src/ingestion/` or `src/agent/` — this project ingests more
  than one document family (currently also a Tamil-medium school textbook)
  through the same pipeline. The frontend never hardcodes this registry; it
  reads `GET /collections` (`src/api/collections.py`).
- `src/agent/agui_router.py` — the chat transport: `POST
  /{collection_id}/agui`, an adaptation of
  `agno.os.interfaces.agui.router` that reuses Agno's own
  handlers/StreamState for event mapping and adds four keys to
  `session_state` (`progress`, `figures`, `citation`, `usage`). It does not
  buffer or retry — it *reports* the citation verdict after the run. See
  the AG-UI gotchas below before adding a fifth key or a new event type.
- `src/api/` — the non-agent HTTP surface mounted on the same FastAPI app
  (`src/main.py` passes it to `AgentOS(base_app=...)`): `collections.py`
  (registry + per-collection corpus stats), `ingestion.py` (upload, job list,
  delete/reindex a document) and `sessions.py` (chat history list, restore,
  rename, delete). `ingestion.py` calls `run_ingestion()` exactly as the CLI does;
  it is a second front door onto the pipeline, never a second implementation.
- `agent-ui/` — Next.js + `assistant-ui`. `components/chat/` is the thread
  (tool trace, reasoning, citation card, figure cards, usage footer,
  retrieval slide-over); `app/knowledge/` is the ingestion page.
  `lib/searchManual.ts` and `lib/citation.ts` hold the two parsers that
  must not be duplicated per component.
- `src/agent/tools.py` — `create_search_manual_tool()`: the custom
  `search_manual` tool, the only path that attaches figure images to an
  answer. Falls back to the parallel `figure_embeddings` visual-similarity
  index (`src/agent/fusion.py`) when the top text result doesn't already
  carry a confident figure reference of its own. Per-run state (image
  dedup, fusion budget) is keyed by Agno's injected `run_context.run_id` —
  see the gotcha below before changing this.
- `src/agent/app.py` — `build_agent()` + `ask_with_citation_gate()`:
  `verify_citation()` asks whether the "Verbatim source:" quote actually
  appears in this turn's own tool-call results. `ask_with_citation_gate()`
  retries once and then degrades to a raw-chunk dump, but it is used only by
  `scripts/run_eval.py` and tests — the live serving path
  (`agui_router.py`) streams unbuffered and surfaces the verdict as a
  verified/unverified badge instead. Wiring the retry into the live path
  would add a full second model call to the latency of every failed answer;
  that was considered and deliberately not done.
- `src/agent/instructions.py` — the citation-discipline system prompt. Any
  change here needs to be checked against what `verify_citation()` actually
  enforces (see "gate vs. prompt" gotcha below) — they were written
  separately once already and silently drifted out of sync.

## Gotchas (each cost real debugging time — see lessons-learned doc for full detail)

- **OpenRouter's `max_tokens` default is 1024**, set explicitly in
  `build_agent()` instead — a large retrieved table chunk plus prose plus
  citation easily exceeds that and gets cut off mid-answer with no error.
- **Reasoning models burn hidden tokens against the same budget.** Both
  GLM-5.2 (`src/agent/app.py`) and Qwen3.5-9B (`src/ingestion/figure_prompt.py`)
  need `extra_body={"reasoning": {"enabled": False}}` or the visible answer
  can come back empty even with a generous `max_tokens`.
- **OpenRouter only reports `usage.cost` when the request asks for it.**
  `extra_body={"usage": {"include": True}}` in `build_agent()` is what makes
  `metrics.cost` non-null and the UI's session cost footer show a number.
  When a model/gateway still reports nothing, the footer shows tokens only —
  do not add a hardcoded per-model price table as a fallback, a silently
  stale number is worse than a missing one.
- **The citation gate only ever checks the current turn's tool results.**
  Don't add instruction text telling the agent it may skip searching and
  reuse conversation history — it will occasionally do so, and `verify_citation`
  has no way to see last turn's search, so a correct answer fails the gate
  for a reason unrelated to its correctness.
- **`AgentOS.serve()` defaults to binding `localhost`**, unreachable through
  Docker's port mapping even though `docker exec` curl succeeds (same network
  namespace). `AGENT_OS_HOST=0.0.0.0` is set in `docker-compose.yml` — don't
  remove it.
- **`AgentOS.get_app()` strips any `CORSMiddleware` already on `base_app`**
  and reinstalls its own. Set browser origins with
  `AgentOS(cors_allowed_origins=[...])` (`FRONTEND_ORIGIN` in
  `docker-compose.yml`) — hand-set `Access-Control-*` headers on a
  `StreamingResponse` are silently overwritten.
- **AG-UI `CustomEvent` never reaches a React component.**
  `@assistant-ui/react-ag-ui` (0.0.46) parses `CUSTOM` but no hook exposes
  it. Anything structured the UI needs has to go through `session_state` →
  `STATE_SNAPSHOT` → `useAgUiState()`. Don't add a custom event and expect
  to read it.
- **assistant-ui replays the last `STATE_SNAPSHOT` as the next run's input
  state.** Per-turn keys (`figures`, `citation`, `progress`) must be reset
  immediately after `RUN_STARTED` or the previous answer's evidence stays on
  screen for the whole of the next answer's streaming. `usage` is cumulative
  and deliberately not reset.
  (`test_agui_router_clears_figures_before_next_turn_streams`.)
- **`useAgUiState()` is thread-scoped, so it can only describe the newest
  answer.** Reading `figures`/`citation` straight from it made every earlier
  answer's figure cards and verdict badge vanish the moment the next question
  started. Each answer captures its own into a message-id-keyed map
  (`agent-ui/src/components/chat/TurnEvidence.tsx`), and the same values are
  persisted per run in `run_ui_evidence` (`src/agent/evidence.py`) so restored
  sessions can seed that map.
- **Nothing Agno persists can reconstruct that evidence.**
  `store_media=False` scrubs images out of the stored run, and the
  `session_state` Agno saves alongside a run is snapshotted *before*
  `agui_router.py` computes figures/verdict — a restored run reads
  `{"phase": "writing", "figures": []}`. Rebuilding figures from the
  `[FIG:<n>]` markers in the answer text is the tempting shortcut and is
  wrong: markers are what the model claims, `run_output.images` is what the
  grounding gate approved.
- **`HttpAgent({initialMessages})` does not seed the UI.** It only sets what
  the agent sends upstream; the runtime's message repository is untouched, so
  a restored thread renders empty. `adapters.history.load()` is the supported
  hydration path, and the `state` it returns is what `useAgUiState()` reads —
  one call restores both messages and the usage footer.
- **A stored run's question is `input.input_content`, not `run_input`.**
  `run_input` is `RunSchema`'s flattening for Agno's own `/sessions` API and
  does not exist on the raw `ai.agno_sessions` row. Reading it gave every
  restored thread the title "New chat" and dropped every user turn.
- **The AG-UI runtime keeps its message repository across an `agent` prop
  swap.** The runtime provider is mounted with `key={collectionId}`
  (`agent-ui/src/app/page.tsx`); without it the previous collection's
  answers stay on screen after switching, looking like the new agent
  produced them.
- **`CREATE TABLE IF NOT EXISTS` is a silent no-op against an existing table
  of a different shape.** `ingestion_jobs` already existed in dev databases
  from an earlier prototype without a `params` column, so the job list
  failed with "column params does not exist"; the fix is an
  `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` next to the CREATE, same as
  `figures.crop_object_key` in `schema.sql`.
- **"Retrieval can't see the rest of the book" is usually a page-range or a
  short PDF, not a retrieval bug.** Reported once as broken retrieval; the
  source PDF was a 30-page extract, fully indexed. Check
  `select manual_id, page_count from manuals` against
  `min(lower(page_range)), max(upper(page_range)) - 1 from sections` before
  looking anywhere else. `manuals.page_count` (recorded by
  `count_pdf_pages()`) and the `/stats` coverage line exist so this is visible
  in the UI instead of being diagnosed by SQL.
- **`sections.page_range` is written with `'[]'` bounds but Postgres
  normalises every `int4range` to `'[)'`.** `upper()` is therefore the last
  page PLUS ONE — claimed a 30-page PDF had 31 indexed pages until
  `upper() - 1`.
- **Ingestion progress and cancellation are cooperative and step-scoped.**
  `run_ingestion(config, on_progress=..., should_cancel=...)` reports each of
  the ten `INGESTION_STEPS` and checks for a cancel between them; the CLI
  passes neither and is unaffected. Docling's `convert()` is one
  uninterruptible call, so a cancel during parsing lands when parsing ends.
  Figure understanding is the exception and the one that matters — on a
  figure-heavy document it dominates the runtime, so it reports per figure and
  checks before starting each one. If you add a pipeline step, add it to
  `INGESTION_STEPS` too or the reported "step 4 of 10" describes the wrong work
  (`test_every_declared_step_is_reported_in_order`).
- **`get_connection()` hands out a pooled connection, not a fresh one.**
  Same `with get_connection() as conn:` call shape, but the context manager
  returns the connection to a `psycopg_pool.ConnectionPool` instead of
  closing it. Measured on this machine: 7.92 ms per connect-per-statement
  against 0.64 ms pooled, at roughly 18 statements per turn. The pool is
  built lazily on first use (the CLI, the API and each ingestion worker each
  import `src.db` and only the ones that query should hold connections), and
  sized small on purpose — Postgres allows 100 connections here and Agno
  builds its own SQLAlchemy engines per collection on top of the same
  ceiling. `check=ConnectionPool.check_connection` costs one round trip per
  checkout and buys back the one failure mode pooling introduces: a
  connection handed out dead after a Postgres restart.
- **Ingestion workers are capped, and the wait happens on a thread.**
  `MAX_CONCURRENT_INGESTION_WORKERS` (default: half the cores, never more
  than four) bounds how many Docling parses run at once; uploading a batch
  used to start every one of them and leave all of them slower than if they
  had queued. `_spawn_worker` returns immediately and a daemon thread blocks
  on the semaphore, so a queued job does not hold the request open. That
  thread re-reads the job status before spawning: cancelling a job that has
  no process yet marks the row directly, and without the re-check the queue
  would launch it anyway once a slot freed.
- **Ingestion runs in its own process, never in the API's.** It used to be
  `BackgroundTasks -> run_in_threadpool`. Docling's parse (plus RapidOCR on
  CPU) is heavy Python that holds the GIL, so a 304-page document starved the
  event loop completely: every endpoint including `/health` and the cancel
  endpoint timed out for the whole parse, and the UI sat on "Loading…".
  `src/api/ingestion.py` now spawns `python -m src.ingestion.job_runner
  <job_id>` and keeps the `Popen` handle; measured after the change, the API
  answered in 14-200ms while the same parse ran at 125% CPU. Do not move this
  back in-process to "avoid a subprocess".
- **Cancel is SIGTERM to that process.** The worker records `cancelled` and
  `os._exit`s wherever it is, including mid-`convert()` — which the previous
  cooperative between-steps check could never interrupt, on the longest step of
  the biggest documents. Nothing is half-written: every Postgres write happens
  in one transaction near the end of `run_ingestion()`.
- **A job left `running` belongs to a dead worker.** Workers do not survive a
  restart, and nothing else revisits the row, so it stays `running` forever and
  looks exactly like a hung job. `jobs.reap_orphans()` runs once at API startup
  (`src/main.py`) and marks them failed with a message saying so. That covers
  the restart case only — for a worker that dies while the server keeps
  running, `_record_worker_death()` checks `Popen.wait()`'s exit code and
  marks the row failed. Discarding that exit code is what made an OOM kill
  present as "Parsing pages" forever, with a Cancel button that had no process
  to signal.
- **"RapidOCR returned empty result!" on the Tamil textbook is RapidOCR having
  no Tamil model, and OCR was pointless on that document anyway.** Docling's
  `auto` engine selects RapidOCR, which loads `ch_PP-OCRv4_det_mobile.pth` /
  `ch_ptocr_mobile_v2.0_cls_mobile.pth` / `ch_PP-OCRv4_rec_mobile.pth` — the
  Chinese/English set, whose recognition dictionary contains no Tamil, so it
  returns nothing for every Tamil region. The text was coming from the
  pypdfium2 text layer the whole time (that backend is pinned for a separate
  reason, see the note above about scrambled vowel signs). Measured over the
  first 100 pages in the container: **identical** Tamil character counts
  (195,504 with OCR and without), 234,268 against 233,025 total characters,
  for 348s against 196s — 44% of parse time to recover 0.5% of the characters,
  Latin and digits inside figure bitmaps that the VLM figure step describes
  anyway. `has_text_layer()` in `parse.py` now samples 20 pages and turns OCR
  off when the document averages 200+ extractable characters per page. It is
  **not** a memory fix — peak RSS only moved 3800MB to 3569MB.
- **Docling's parse needs ~2.8GB in this container and gets OOM-killed at
  Docker's default memory.** Measured on the 304-page Tamil textbook: it dies
  at `peak_rss=2822MB, exit=137` against a 3.83GB VM already carrying ~610MB
  of postgres/minio/agent-ui. `dmesg` confirms `global_oom`, not a cgroup
  limit. Things that were tested and are **not** the cause, so don't re-try
  them: page count (the full 304 pages peaks no higher than 50 — memory is
  bounded, not proportional, and the same parse completes at **1374MB** on the
  macOS host), `generate_picture_images` (100 pages: 1145MB on, 1238MB off),
  thread count (`OMP/MKL_NUM_THREADS=2` gives 2835MB against 8 threads'
  2822MB), and x86 emulation (host and image are both arm64). The remaining
  gap is a macOS/Linux platform difference that was not isolated. The remedy
  is more memory for Docker, or a smaller PDF — **not** a page range, since
  `run_ingestion()` skips by whole-PDF content hash and the range is not part
  of it, so the second range is skipped rather than ingested.
- **The worker cap has to account for memory, not just cores.**
  `min(4, cpu_count // 2)` returned 4 on a machine with 8 CPUs and 3.83GB
  given to Docker, where one parse peaks near 3GB — four of those could never
  fit, and the failure mode is a SIGKILL mid-parse rather than merely being
  slow. `_default_worker_count()` divides the real ceiling (cgroup limit, or
  physical RAM when there is none — the kill here was a `global_oom`) by
  `WORKER_MEMORY_BUDGET_BYTES` and takes the lower of that and the core cap.
- **`AgentOS.serve(reload=True)` is expensive here and now dangerous.**
  uvicorn's StatReload polls every file under `/app`, which includes uploaded
  PDFs and exported figure crops in `data/` — measured at ~65% of a core
  continuously while the server itself used 0.3%. It also orphans ingestion
  workers when it restarts the server. Reload is opt-in via
  `AGENT_OS_RELOAD=true`; the container runs without it.
- **`run_ingestion()` skips by PDF content hash, and the page range is not
  part of that hash.** Re-uploading the same file to widen a page range
  ingests nothing and returns silently. `src/api/ingestion.py` checks the
  hash up front and reports the job as `skipped` rather than `done`.
- **Docling's `SectionHeaderItem.level` is flat (`1`) for both documents
  here, and the hierarchy comes from the PDF's bookmarks instead.** Measured
  before `src/ingestion/outline.py` existed: 82 of 92 sections had a
  `section_path` that was just their own title. Heading depth is resolved in
  three tiers — the PDF outline (`apply_outline_levels`), then "a heading the
  outline doesn't mention nests one level under the last one it did", then
  `_reparent_table_of_contents_children()`'s TOC-bullet heuristic. That third
  tier now runs **only when every heading level is still 1**: an exact title
  match is a weaker signal than the PDF's own tree and can only move a
  correctly-placed section somewhere worse. Don't ungate it — and don't
  delete it either, the Tamil textbook has zero bookmarks and it is the only
  tier that fires there.
- **Docling numbers pages absolutely even under `page_range`** —
  `Page(page_no=i + 1)` over the whole document
  (`docling/pipeline/base_pipeline.py`). That is what lets `outline.py` match
  a bookmark's page against a `DocBlock.page_number` directly for any
  `--page-start`, and every one of the 57 headings matched in the HP manual
  agreed on the page exactly.
- **A chunk's text leads with the breadcrumb; `sections.full_text` does
  not.** `Section.body_text(heading)` takes the heading to lead with, so the
  retrieval chunk gets `Manual > Chapter > Section > Subsection` and the
  `sections` row — the citation-grade record — keeps the plain title. The
  breadcrumb goes in `content` rather than into the embedding alone on
  purpose: retrieval is hybrid, and the GIN index is built on `content`, so
  that is the only place it also reaches the BM25 arm. **It has been measured
  and it does not currently help retrieval** — A/B'd against a shadow table
  with the same chunks and the same hierarchy but bare leaf titles, over 36
  questions: recall@25 34/36 either way, hit@1 27 against 26. On a
  single-document corpus the ancestors are shared by every sibling, so they
  dilute as often as they disambiguate. It is kept as a phase-2 prerequisite,
  not because it is earning anything today. Do not spend an LLM call per
  chunk writing a richer context sentence on the strength of it.
- **Agno's `OpenAIEmbedder.get_embedding()` returns `[]`, not `None`, when
  the call fails.** An empty list is falsy but not `None`, so a `is None`
  guard passes it straight through to Postgres, which answers `vector must
  have at least 1 dimension` wrapped in a SQLAlchemy traceback that says
  nothing about the missing API key that actually caused it
  (`src/agent/hybrid.py`).
- **Multi-page tables arrive as multiple `TableItem`s sharing a table
  number.** Never key them into a plain dict comprehension — that's a silent
  last-page-wins bug that already happened once (`_merge_tables_by_number()`
  in `load.py` is the fix).
- **`next build` type-checks far more strictly than `next dev`** in
  `agent-ui` — a change that only ever ran in dev mode may fail the Docker
  build for a TypeScript reason `npm run dev` never surfaced.
- **A tool function's local variables reset on every call, not every run.**
  `search_manual` (`src/agent/tools.py`) used to build its figure-dedup set
  fresh inside the function body — harmless-looking, but a model that
  reformulates the same query several times in one turn (normal behavior,
  see `_dedupe_images` in `app.py`) called it repeatedly, and the same
  figure's image bytes got re-fetched and re-sent to the model on every
  call. State that must persist across multiple tool calls within one turn
  has to be keyed by Agno's injected `run_context: RunContext` parameter
  (`run_context.run_id`) — a reserved parameter name Agno auto-injects and
  excludes from the tool's exposed schema, same mechanism as `agent`/
  `session_state`/`images`. Don't add a bare `set()`/`list()` inside a tool
  function body expecting it to survive more than one call.
- **`PgVector.optimize()` cannot be called — its GIN DDL is invalid.**
  Agno 2.8.3's `_create_gin_index()` interpolates the language unquoted,
  `f"USING GIN (to_tsvector({self.content_language}, content));"`, so
  Postgres reads `english` as a column: `ERROR: column "english" does not
  exist` (confirmed live). It creates the vector index first and then
  raises, so calling it would fail an ingestion job at the last step with
  its documents already committed.
  `src/agent/knowledge.py:optimize_indexes()` issues both `CREATE INDEX IF
  NOT EXISTS` statements directly, quoting the language as a literal (an
  index expression must be immutable, which only the two-argument
  `to_tsvector(regconfig, text)` is), under the index names Agno's own
  `_index_exists()` looks for.
- **Agno's `SearchType.hybrid` can reach neither index — hence
  `src/agent/hybrid.py`.** `PgVector.hybrid_search()` has its full-text
  predicate commented out (`# stmt = stmt.where(ts_vector.op("@@")(ts_query))`),
  so there is nothing for GIN to serve, and it orders by an arithmetic
  combination of vector distance and `ts_rank_cd`, which HNSW cannot serve —
  HNSW only answers `ORDER BY embedding <=> $1 LIMIT n`.
  `IndexedHybridPgVector` overrides `hybrid_search()` to run the two arms as
  two separately-indexed queries fused by RRF; everything else (upsert,
  `create()`, embedder, reranker, `Document` shape) is still Agno's.
  Measured at 50k rows: Agno's shape 2271 ms (Parallel Seq Scan), vector arm
  3.5 ms (`Index Scan using bench_hnsw`), text arm 1.3 ms on a selective
  query (`Bitmap Index Scan on bench_gin`). Two properties are load-bearing
  and invisible in the results — the vector arm must `ORDER BY` the bare
  `<=>` operator (any arithmetic combination loses the index), and the text
  arm's `to_tsvector` must render the language as a **literal** so it matches
  the GIN index expression exactly. `build_statements()` is split out so
  `tests/test_indexed_hybrid_search.py` can assert both without a database.
  The text arm only uses GIN when the query is selective; on an unselective
  one the planner correctly reverts to a scan, which is fine — selective
  queries (part numbers, error codes) are where the keyword arm earns its
  place.
- **Agno's HNSW build config (`maintenance_work_mem = 2GB`) fails in
  Docker.** Postgres backs a *parallel* index build with a shared memory
  segment sized from that value, and Docker's default `/dev/shm` is 64MB:
  `could not resize shared memory segment ... No space left on device`
  (measured at both 512MB and 2GB). It does not fail on a small table —
  Postgres only picks a parallel build once the table is big enough — so it
  passes every test and then fails on the first corpus that actually needs
  the index, silently, because the index build is deliberately non-fatal.
  `docker-compose.yml` sets `shm_size: 1gb` on postgres and
  `HNSW_BUILD_MAINTENANCE_WORK_MEM` defaults to `512MB`; keep shm at or above
  it.
- **`content_language` is baked into the GIN index expression**, so a
  collection's language has to be right *before* its index is built —
  changing it later means dropping and rebuilding. It is not cosmetic:
  `to_tsvector('tamil', ...)` stems `ஒளியின்` to `ஒளி` and drops the
  stopword `மற்றும்`, `to_tsvector('english', ...)` does neither, so the
  BM25 half of hybrid search degrades to exact-surface-form matching on an
  agglutinative language. Lives on `CollectionConfig`
  (`src/agent/collections.py`), passed through `get_vector_db()`.
- **A hardcoded similarity/distance threshold is not automatically a
  "proper" fix.** Before gating `fusion.should_fuse_image_index` (or
  anything similar) on a cosine-distance cutoff, measure real distances for
  a known-relevant and a known-irrelevant query against the actual
  `figure_embeddings` data first — at this corpus size, relevant (0.566)
  and irrelevant (0.583–0.593) matches were not reliably separable, so the
  fix that shipped bounds *volume* (`MAX_FUSED_FIGURES_PER_RUN`,
  `tool_call_limit`) instead of trying to threshold relevance.

## Testing

Every bug fix in this codebase has a regression test named after the real
scenario it guards (e.g.
`test_section_builder_reparents_toc_bullet_children_when_heading_levels_are_flat`).
Follow that convention — the test name should describe the real failure, not
the function under test. Run the eval scenarios (`scripts/run_eval.py`) after
any change to `src/agent/`, not just the unit tests — the citation gate is
much easier to break in ways unit tests with synthetic `RunOutput`s won't
catch than to break in ways they will.

`tests/test_agui_router_state.py` drives `_run_agent` with a fake agent and
asserts on the emitted AG-UI events, so the four `session_state` keys are
covered without a live model. `agent-ui/` has **no** JS test runner — the
frontend is verified by `npm run build` (strict type-check) plus running it;
`lib/citation.ts` and `lib/searchManual.ts` are the two places where that
gap actually costs something, so change them carefully.

## Conventions

- No comments explaining *what* code does; comments only for non-obvious
  *why* (a workaround, a real bug a piece of code guards against, a library
  quirk). Existing files are full of examples of the right density.
- Don't reintroduce the `procedure`-only chunking model — it was replaced on
  purpose (see decision #1 in the lessons-learned doc) after a real prose
  section silently lost all its content under it.
- **A structural question has no answer in the text, so search cannot find
  it.** Asked "what is the last chapter?", the agent searched six times, found
  unit numbers scattered through the results, and answered "probably Unit 16".
  The Tamil textbook runs to Unit 23. No chunk anywhere says which chapter is
  last, so no number of tool calls fixes it -- `src/agent/structure.py`'s
  `document_outline` reads `sections.order_index` instead. It is deliberately
  **not** named `*search*`: `verify_citation()` treats any tool whose name
  contains "search" as a source of quotable text, and an outline is derived
  metadata, so an answer leaning on it still has to search for the words it
  quotes.
- **`document_outline` needs two tiers, and each ingested document exercises
  only one.** The HP manual has 586 bookmarks, so its `heading_level` is real
  and top-level headings are its chapters. The Tamil textbook has none, so
  1404 of its 1408 sections sit at level 1 and the chapter number has to come
  from the title text (`21.7 ...`, `23.6.1 ...`), which recovers units 1-23
  contiguously. Only the dotted form counts -- a bare `5 . Remove one screw.`
  is a step Docling misread as a heading, and would otherwise invent chapters.
- **`tool_call_limit` is 12, and 20 is not better.** The limit exists because
  retrieved text accumulates across calls while the model's mandatory
  reasoning is billed against the same `max_tokens` as the visible answer, so
  the run completes empty and the UI waits forever. At the 3000-char chunk cap
  and 5 results a call, 12 is ~180k characters in one turn and 20 is ~300k,
  back inside the range that produced the empty answers. Measured after
  `document_outline` shipped: the same "last chapter, summarise it completely"
  question went from 11 tool calls to 8, because one deterministic lookup
  replaces a run of reformulations.
- **A model will quietly normalise a quote in an inflected language.** The
  Tamil answer quoted `கோப்புகள்` where the corpus has `கோப்புகளை` -- one
  dropped case ending, which reads better and fails the gate, correctly.
  Rule 3 in `instructions.py` now says explicitly not to change inflections,
  fix apparent spelling, or tidy spacing. That closed it: gate `passed=False`
  to `passed=True` on the same question.
