'use client'

import { useAgUiState } from '@assistant-ui/react-ag-ui'
import type { AgentState } from '@/types/agent'

const formatTokens = (value: number) => value.toLocaleString('en-US')

/**
 * Counts the agent's own LLM calls only. Embeddings, the reranker and
 * ingestion-time figure understanding go through separate clients Agno never
 * sees, so they are not in SessionMetrics -- hence "session", never "total
 * cost".
 */
export function UsageFooter() {
  const usage = useAgUiState<AgentState>()?.usage

  if (!usage || usage.total_tokens === 0) {
    return (
      <p className="text-[11px] text-muted">
        Token and cost totals appear after the first answer.
      </p>
    )
  }

  return (
    <p className="text-[11px] tabular-nums text-muted">
      {formatTokens(usage.total_tokens)} tokens
      <span className="text-border"> (</span>
      {formatTokens(usage.input_tokens)} in
      <span className="text-border"> · </span>
      {formatTokens(usage.output_tokens)} out
      {usage.reasoning_tokens > 0 && (
        <>
          <span className="text-border"> · </span>
          {formatTokens(usage.reasoning_tokens)} reasoning
        </>
      )}
      <span className="text-border">)</span>
      {/* Rendered only when OpenRouter actually reported a cost -- a wrong
          number from a hardcoded price table is worse than a missing one. */}
      {usage.cost_usd !== null && usage.cost_usd !== undefined && (
        <>
          <span className="text-border"> · </span>
          <span className="text-primary">${usage.cost_usd.toFixed(4)}</span>
        </>
      )}
      <span className="text-border"> · </span>
      this chat session
    </p>
  )
}
