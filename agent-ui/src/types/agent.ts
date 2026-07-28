/**
 * The four keys src/agent/agui_router.py writes into AG-UI `session_state`.
 * They arrive as STATE_SNAPSHOT frames and are read with `useAgUiState()` --
 * AG-UI CUSTOM events are parsed by @assistant-ui/react-ag-ui but never
 * surfaced to a component, so this is the only structured side-channel.
 */
export type ProgressPhase =
  | 'thinking'
  | 'reasoning'
  | 'searching'
  | 'reading'
  | 'writing'
  | 'done'

export interface Progress {
  phase: ProgressPhase
  searches: number
  query: string | null
  /** Sent by the server (src/agent/app.py TOOL_CALL_LIMIT). Optional because a
   *  restored session snapshot predating it will not carry one. */
  limit?: number
}

export interface FigureRef {
  id: string
  url: string
}

export interface CitationVerdict {
  verified: boolean
  reason: string
  quote: string | null
}

export interface SessionUsage {
  input_tokens: number
  output_tokens: number
  total_tokens: number
  reasoning_tokens: number
  /** null whenever OpenRouter did not report a cost for the model in use. */
  cost_usd: number | null
}

export interface AgentState {
  progress?: Progress
  figures?: FigureRef[]
  citation?: CitationVerdict | null
  usage?: SessionUsage | null
}

/** Figures + citation verdict for one answer, keyed by its message id
 *  (== the run id). `session_state` is thread-scoped and only ever describes
 *  the newest answer, so every earlier answer reads from here instead. */
export interface TurnEvidence {
  figures: FigureRef[]
  citation: CitationVerdict | null
}

export interface SessionSummary {
  session_id: string
  title: string
  run_count: number
  created_at: number
  updated_at: number
}

export interface AgUiMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
}

export interface SessionDetail {
  session_id: string
  messages: AgUiMessage[]
  evidence: Record<string, TurnEvidence>
  state: AgentState
}

export interface Collection {
  collection_id: string
  agent_id: string
  agent_name: string
  description: string
  citation_label: string
}

export interface CollectionsResponse {
  default_collection_id: string
  collections: Collection[]
}

export interface ManualSummary {
  manual_id: string
  title: string
  vendor: string
  product_model: string | null
  ingested_at: string | null
  /** Pages in the source PDF. Null for documents ingested before this was
   *  recorded -- the UI then shows the indexed range without a denominator. */
  page_count: number | null
  indexed_page_start: number | null
  indexed_page_end: number | null
}

export interface CollectionStats {
  collection_id: string
  manuals: ManualSummary[]
  indexed_chunks: number
  sections: number
  figures: number
  tables: number
}

export type JobStatus =
  | 'queued'
  | 'running'
  | 'done'
  | 'skipped'
  | 'cancelled'
  | 'error'

/** Emitted by src/ingestion/load.py at each pipeline step. `current`/`total`
 *  are set only for steps that have a countable unit (figures, chunks). */
export interface JobProgress {
  step: string
  step_index: number
  step_count: number
  current: number | null
  total: number | null
}

export interface IngestionJob {
  job_id: string
  manual_id: string
  filename: string
  params: {
    vendor?: string
    title?: string
    source_url?: string | null
    product_model?: string | null
    page_start?: number | null
    page_end?: number | null
    page_count?: number | null
  }
  status: JobStatus
  progress: JobProgress | null
  error: string | null
  created_at: string
  updated_at: string
}
