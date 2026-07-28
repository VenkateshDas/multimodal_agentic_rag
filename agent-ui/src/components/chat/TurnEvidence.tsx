'use client'

import { createContext, useCallback, useContext, useMemo, useState } from 'react'
import type { TurnEvidence } from '@/types/agent'

interface TurnEvidenceContextValue {
  evidence: Record<string, TurnEvidence>
  capture: (messageId: string, value: TurnEvidence) => void
}

const TurnEvidenceContext = createContext<TurnEvidenceContextValue | null>(null)

/**
 * Per-answer figures and citation verdict, keyed by message id.
 *
 * `useAgUiState()` is thread-scoped: it always describes the newest run, so
 * reading figures straight from it made every earlier answer's figure cards
 * disappear the moment the next question was asked. Each answer captures its
 * own evidence when it stops streaming, and restored sessions seed the same
 * map from `GET /collections/{id}/sessions/{sid}` (keyed by run id, which is
 * also the restored assistant message's id).
 */
export function TurnEvidenceProvider({
  initial,
  children
}: {
  initial: Record<string, TurnEvidence>
  children: React.ReactNode
}) {
  const [captured, setCaptured] = useState<Record<string, TurnEvidence>>({})

  const capture = useCallback((messageId: string, value: TurnEvidence) => {
    setCaptured((current) =>
      current[messageId] ? current : { ...current, [messageId]: value }
    )
  }, [])

  const value = useMemo(
    () => ({ evidence: { ...initial, ...captured }, capture }),
    [initial, captured, capture]
  )

  return (
    <TurnEvidenceContext.Provider value={value}>
      {children}
    </TurnEvidenceContext.Provider>
  )
}

export function useTurnEvidence() {
  const context = useContext(TurnEvidenceContext)
  if (!context) {
    throw new Error('useTurnEvidence must be used inside TurnEvidenceProvider')
  }
  return context
}
