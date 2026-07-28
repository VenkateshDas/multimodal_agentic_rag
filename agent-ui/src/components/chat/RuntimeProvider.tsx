'use client'

import { useEffect, useMemo, useRef } from 'react'
import { HttpAgent } from '@ag-ui/client'
import {
  AssistantRuntimeProvider,
  fromThreadMessageLike,
  generateId,
  useAuiState
} from '@assistant-ui/react'
import type {
  ExportedMessageRepositoryItem,
  ThreadHistoryAdapter
} from '@assistant-ui/react'
import { fromAgUiMessages, useAgUiRuntime } from '@assistant-ui/react-ag-ui'
import { toast } from 'sonner'
import { aguiEndpoint } from '@/lib/api'
import type { AgUiMessage, AgentState } from '@/types/agent'

/**
 * Fires once each time a run finishes, so the session list can pick up a
 * thread that only came into existence when its first answer was persisted.
 */
function RunWatcher({ onRunFinished }: { onRunFinished: () => void }) {
  const isRunning = useAuiState((state) => state.thread.isRunning)
  const wasRunning = useRef(isRunning)

  useEffect(() => {
    if (wasRunning.current && !isRunning) onRunFinished()
    wasRunning.current = isRunning
  }, [isRunning, onRunFinished])

  return null
}

/**
 * Mount this with `key={`${collectionId}:${sessionId}`}` (see ChatPage). The
 * runtime reuses its message repository when only the `agent` prop changes,
 * so without a key the previous thread's answers stay on screen after
 * switching collection or session.
 */
export function ChatRuntimeProvider({
  collectionId,
  sessionId,
  initialMessages,
  initialState,
  onRunFinished,
  children
}: {
  collectionId: string
  sessionId: string
  initialMessages: AgUiMessage[]
  initialState: AgentState
  onRunFinished: () => void
  children: React.ReactNode
}) {
  const agent = useMemo(
    () =>
      new HttpAgent({
        url: aguiEndpoint(collectionId),
        // The AG-UI thread id *is* the Agno session id, which is what makes a
        // restored thread continue the same conversation rather than fork a
        // new one.
        threadId: sessionId
      }),
    [collectionId, sessionId]
  )

  // `HttpAgent({initialMessages})` seeds what the *agent* sends upstream; it
  // never reaches the runtime's message repository, so a restored thread
  // rendered empty. `adapters.history.load()` is the supported way in: the
  // runtime applies the returned repository, and its `state` field is what
  // `useAgUiState()` reads, so the usage footer is correct on restore too.
  const history = useMemo<ThreadHistoryAdapter>(() => {
    let parentId: string | null = null
    const messages: ExportedMessageRepositoryItem[] = fromAgUiMessages(
      initialMessages
    ).map((like) => {
      const message = fromThreadMessageLike(like, generateId(), {
        type: 'complete',
        reason: 'unknown'
      })
      const item = { parentId, message }
      parentId = message.id
      return item
    })

    return {
      load: async () => ({
        messages,
        headId: parentId,
        // `state` is typed as ReadonlyJSONValue; AgentState is exactly that
        // shape but declared as an interface, which has no index signature.
        state: initialState as unknown as Record<string, never>
      }),
      // Persistence is Agno's job (every run is written to ai.agno_sessions);
      // this adapter is read-only hydration.
      append: async () => {}
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [collectionId, sessionId])

  const runtime = useAgUiRuntime({
    agent,
    adapters: { history },
    onError: (error) =>
      toast.error(error.message || 'The agent stopped responding.')
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <RunWatcher onRunFinished={onRunFinished} />
      {children}
    </AssistantRuntimeProvider>
  )
}
