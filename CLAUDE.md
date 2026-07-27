# CLAUDE.md

Agentic RAG over an HP printer service manual. Full design in
[docs/mvp_product_spec.md](docs/mvp_product_spec.md); real bugs and why fixes
look the way they do in [docs/design_decisions_and_lessons_learned.md](docs/design_decisions_and_lessons_learned.md).

## Stack

Python 3.10+, `uv`, Docling (PDF parsing), Agno + AgentOS (agent framework),
Postgres + pgvector, Next.js Agent UI. All model calls (GLM-5.2 for agent
reasoning, Qwen3.5-9B for figure understanding, `text-embedding-3-small` for
embeddings) go through OpenRouter — there is no direct OpenAI key in use.

## Commands

```bash
docker compose up -d --build              # postgres + agentos (7777) + agent-ui (3000)
docker compose run --rm ingestion data/raw_pdfs/hp-printer-manual.pdf --page-start 1 --page-end 60
uv run pytest                             # whole suite, ~24 tests, run before every commit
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
- `src/ingestion/chunking.py` — `SectionBuilder` turns the flat blocks into a
  real section/subsection hierarchy (`Section.parent_index`,
  `section_path`). This is a **section-first** model, not a
  procedure-first one — see decision #1 in the lessons-learned doc before
  "simplifying" it back to procedures-only.
- `src/ingestion/load.py` — writes to *two* places every ingestion run:
  the source-of-truth `manuals/sections/tables/figures/chunks` tables
  (`src/ingestion/schema.sql`) AND Agno's own PgVector index (schema `ai`,
  table `manual_chunks`, via `src/agent/knowledge.py`). Both are keyed by the
  same `chunk_id`. If you change one, check whether the other needs the same
  change.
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
  through the same pipeline.
- `src/agent/tools.py` — `create_search_manual_tool()`: the custom
  `search_manual` tool, the only path that attaches figure images to an
  answer. Falls back to the parallel `figure_embeddings` visual-similarity
  index (`src/agent/fusion.py`) when the top text result doesn't already
  carry a confident figure reference of its own. Per-run state (image
  dedup, fusion budget) is keyed by Agno's injected `run_context.run_id` —
  see the gotcha below before changing this.
- `src/agent/app.py` — `build_agent()` + `ask_with_citation_gate()`: every
  answer must pass `verify_citation()` (does the "Verbatim source:" quote
  actually appear in this turn's own tool-call results?) or it retries once,
  then degrades to a raw-chunk dump rather than presenting an unverified
  answer as confident.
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
- **The citation gate only ever checks the current turn's tool results.**
  Don't add instruction text telling the agent it may skip searching and
  reuse conversation history — it will occasionally do so, and `verify_citation`
  has no way to see last turn's search, so a correct answer fails the gate
  for a reason unrelated to its correctness.
- **`AgentOS.serve()` defaults to binding `localhost`**, unreachable through
  Docker's port mapping even though `docker exec` curl succeeds (same network
  namespace). `AGENT_OS_HOST=0.0.0.0` is set in `docker-compose.yml` — don't
  remove it.
- **Docling's `SectionHeaderItem.level` is flat (`1`) for this manual.**
  `_reparent_table_of_contents_children()` in `chunking.py` recovers real
  hierarchy from a TOC-bullet heuristic. Don't assume `heading_level` alone
  is reliable for a different source manual without re-checking.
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

## Conventions

- No comments explaining *what* code does; comments only for non-obvious
  *why* (a workaround, a real bug a piece of code guards against, a library
  quirk). Existing files are full of examples of the right density.
- Don't reintroduce the `procedure`-only chunking model — it was replaced on
  purpose (see decision #1 in the lessons-learned doc) after a real prose
  section silently lost all its content under it.
