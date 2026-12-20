# DocuAssist

Agentic RAG over PDFs that answers with **verified citations and real
figure images**, not just text. Point it at a repair manual, a textbook,
or any other PDF with headings, prose, tables, and diagrams — each one
becomes its own isolated, switchable **collection**.

Built on [Docling](https://github.com/docling-project/docling) for PDF
parsing, [Agno](https://github.com/agno-agi/agno) for the agent framework,
Postgres + pgvector for storage, and a purpose-built
[assistant-ui](https://github.com/assistant-ui/assistant-ui) frontend
speaking the [AG-UI protocol](https://github.com/ag-ui-protocol/ag-ui), so
any AG-UI client can drive the same agents. Every model call (agent reasoning, figure understanding,
text/image embeddings) is routed through [OpenRouter](https://openrouter.ai) —
one API key, no direct OpenAI/Google key required.

## What makes this different from basic RAG

- **Section-first chunking, not just procedures.** Docling output is walked
  into a real heading hierarchy (chapter → section → subsection). Prose
  reference sections, tables, and standalone figures all get their own
  retrievable chunks — not only numbered step-by-step procedures.
- **Figures are understood, not just embedded.** A vision-language model
  extracts each diagram's callouts and binds them to the procedure step or
  activity they illustrate, so the agent can answer "what does callout 2
  point to" instead of guessing.
- **Every answer is programmatically verified before it's shown.** A
  citation gate checks that the "Verbatim source" quote in the model's
  answer actually appears in that turn's own retrieved chunks. On failure it
  retries once, then degrades to a raw-chunk dump rather than presenting an
  unverified answer as confident. A separate image-grounding gate strips any
  attached figure that doesn't match what was actually cited.
- **Multi-collection, switchable in one click.** Each ingested document
  gets its own Postgres vector table, its own agent, and its own AG-UI
  endpoint (`POST /{collection_id}/agui`), all registered from one entry in
  `src/agent/collections.py`.
- **The UI shows the work, not just the answer.** Collapsible per-answer
  tool trace (every search, its query, the passages it returned), collapsible
  reasoning, the verbatim-quote card with the citation gate's own
  verified/unverified verdict, grounded figure crops, and live session token
  and cost totals under the composer.
- **Fast, batched ingestion.** Figure understanding, image embedding, and
  text embedding all run concurrently/batched rather than one blocking
  network call per chunk — a several-hundred-page PDF ingests in minutes,
  not hours.

## Architecture

```mermaid
flowchart LR
    PDF["PDF Document"] --> Parse["Docling Parser\n(OCR skipped if text layer exists)"]
    Parse --> Outline["Bookmark-Tree Section Hierarchy\n+ Prose, Table & Figure Chunks"]
    Outline --> Vision["Batched VLM Figure Understanding\n+ Text & Image Embeddings"]
    Vision --> DB["Postgres + pgvector\n(Post-Ingest Hybrid Indexes)"]
    DB --> Agent["Agno Agent + Document Outline Tool\n(Per-Collection Endpoint)"]
    Agent --> Gate["Citation Gate &\nImage-Grounding Gate"]
    Gate --> UI["Next.js / assistant-ui\n(AG-UI Protocol)"]
```

## Design Decisions

- **Skip OCR on extractable PDFs:** Text-layer PDFs bypass OCR during ingestion (`src/ingestion/parse.py`), avoiding unnecessary compute and OCR artifacts.
- **Bookmark-tree section hierarchy:** Section structure is built directly from the PDF outline tree (`src/ingestion/outline.py`) and exposed via a `document_outline` tool for structural questions.
- **Post-ingest hybrid index build:** Vector and full-text hybrid indexes are constructed after bulk ingestion completes so retrieval hits the indexes efficiently.
- **Programmatic citation and image gates:** Every turn verifies verbatim quotes against retrieved chunks and strips ungrounded figure attachments before rendering (`src/agent/verification.py`).
- **Measured worker budgets and dead-worker recovery:** Ingestion concurrency is sized from measurement rather than guesswork, and crashed workers transition jobs out of `running` state instead of hanging indefinitely.
- **Run-scoped tool state and history hygiene:** Per-turn tool state prevents cross-turn leakage, and replayed conversation history is shaped so the agent continues searching instead of relying on stale turns.

## Quick start

```bash
git clone https://github.com/VenkateshDas/multimodal_agentic_rag.git
cd multimodal_agentic_rag
cp .env.example .env   # fill in OPENROUTER_API_KEY
docker compose up -d --build
```

This starts three services:

| Service | URL | What it is |
|---|---|---|
| `postgres` | `localhost:5432` | `pgvector/pgvector:pg16` — source-of-truth tables + Agno's vector index |
| `agentos` | `localhost:7777` | FastAPI agent server (one agent per collection) |
| `agent-ui` | `localhost:3000` | Chat UI, pre-configured to talk to `agentos` |

## Ingest a document

Ingestion is a one-off job, run explicitly per document:

```bash
docker compose run --rm ingestion data/raw_pdfs/your-document.pdf \
  --manual-id my-document \
  --vendor "Publisher name" \
  --title "Document Title" \
  --collection my_collection_id
```

Omit `--page-start`/`--page-end` to parse the entire PDF. Add a page range
(`--page-start 1 --page-end 50`) for a fast smoke test before committing to
a full run.

Each `--collection` must first be registered in
[`src/agent/collections.py`](src/agent/collections.py) — a `CollectionConfig`
entry mapping the collection id to its own Postgres vector table and agent
persona/citation style. Two examples ship in the repo: `hp_printer_manual`
(a technical repair-manual persona) and `tn_grade8_science_tamil` (a
tutor persona for a school textbook) — copy whichever is closer to your
use case as a starting point for a new one.

## Switch collections

Open `http://localhost:3000` and pick a collection from the switcher in the
top bar. The list comes from `GET /collections`, which serves
`src/agent/collections.py` directly — registering a collection is all it
takes to make it appear.

## Ingest from the browser

`http://localhost:3000/knowledge` runs the same pipeline as the CLI, with
the same arguments (manual id, vendor, title, source URL, product model,
page range), plus job status and per-collection corpus counts. A large
backfill still belongs in `docker compose run --rm ingestion` — the page is
a front door onto the pipeline, not a replacement for it.

## Local (non-Docker) development

Useful for iterating on ingestion/agent code without a full image rebuild.

```bash
uv sync
uv run python -m src.ingestion.load data/raw_pdfs/your-document.pdf --page-start 1 --page-end 50
uv run python -m src.main   # AgentOS on localhost:7777 -- still needs `docker compose up -d postgres`
```

For the frontend in dev mode: `npm run dev --prefix agent-ui` (localhost:3000,
hot reload). Note that `next build` type-checks far more strictly than
`next dev`.

`PG_URL` in `.env` is written for Docker's internal network by default —
point it at `localhost` instead when running ingestion or scripts outside
Docker.

## Tests

```bash
uv run pytest
```

## Project layout

```
src/
  ingestion/   Docling parse -> section/chunk building -> figure understanding -> embed -> load
  agent/       Agent construction, collection registry, citation/image-grounding gates, search tool, AG-UI transport
  api/         Collection registry + ingestion REST routes (mounted on the same FastAPI app)
  db.py        Postgres connection helpers
agent-ui/      assistant-ui frontend (Next.js): chat + knowledge base pages
scripts/       One-off eval/smoke-test scripts
tests/         Unit + regression tests
```
