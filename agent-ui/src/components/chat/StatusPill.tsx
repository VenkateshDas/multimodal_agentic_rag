'use client'

import { useAuiState } from '@assistant-ui/react'
import { useAgUiState } from '@assistant-ui/react-ag-ui'
import type { AgentState, ProgressPhase } from '@/types/agent'

const LABELS: Record<ProgressPhase, string> = {
  thinking: 'Thinking',
  reasoning: 'Reasoning',
  searching: 'Searching the manual',
  reading: 'Reading passages',
  writing: 'Writing the answer',
  done: 'Done'
}

export function StatusPill() {
  const isRunning = useAuiState((state) => state.thread.isRunning)
  const progress = useAgUiState<AgentState>()?.progress

  if (!isRunning || !progress || progress.phase === 'done') return null

  return (
    <div className="flex items-center gap-2 rounded-full border border-border bg-background-secondary px-3 py-1 text-[11px] text-muted">
      <span className="size-1.5 animate-pulse rounded-full bg-brand" aria-hidden />
      <span className="text-primary">{LABELS[progress.phase]}</span>
      {progress.query && (
        <span className="max-w-[22rem] truncate">“{progress.query}”</span>
      )}
      {progress.searches > 0 && (
        <span className="tabular-nums">
          {progress.searches}
          {progress.limit ? `/${progress.limit}` : ''} searches
        </span>
      )}
    </div>
  )
}
