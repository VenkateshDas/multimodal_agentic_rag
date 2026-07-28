'use client'

import { useCallback, useEffect, useState } from 'react'
import { toast } from 'sonner'
import { useCollections } from '@/components/CollectionsProvider'
import { ChatRuntimeProvider } from '@/components/chat/RuntimeProvider'
import { SessionSidebar } from '@/components/chat/SessionSidebar'
import { Thread } from '@/components/chat/Thread'
import { TurnEvidenceProvider } from '@/components/chat/TurnEvidence'
import { fetchSession, fetchSessions } from '@/lib/api'
import type { SessionDetail, SessionSummary } from '@/types/agent'

const newSessionId = () =>
  typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `session-${Date.now()}`

const EMPTY_STATE = {
  progress: { phase: 'thinking' as const, searches: 0, query: null, limit: undefined },
  figures: [],
  citation: null,
  usage: null
}

export default function ChatPage() {
  const { collection, loading, error } = useCollections()
  const collectionId = collection?.collection_id

  const [sessions, setSessions] = useState<SessionSummary[]>([])
  const [sessionId, setSessionId] = useState(newSessionId)
  const [detail, setDetail] = useState<SessionDetail | null>(null)

  const refreshSessions = useCallback(() => {
    if (!collectionId) return
    fetchSessions(collectionId)
      .then((data) => setSessions(data.sessions))
      .catch(() => {
        // A failed list refresh must not interrupt an answer that just landed.
      })
  }, [collectionId])

  // A fresh thread per collection: an Agno session belongs to one agent, so
  // carrying a session id across collections would point at the wrong agent's
  // history.
  useEffect(() => {
    setSessions([])
    setDetail(null)
    setSessionId(newSessionId())
    refreshSessions()
  }, [collectionId, refreshSessions])

  const startNewChat = useCallback(() => {
    setDetail(null)
    setSessionId(newSessionId())
  }, [])

  const openSession = useCallback(
    async (id: string) => {
      if (!collectionId || id === sessionId) return
      try {
        const loaded = await fetchSession(collectionId, id)
        setDetail(loaded)
        setSessionId(id)
      } catch (e) {
        toast.error((e as Error).message)
      }
    },
    [collectionId, sessionId]
  )

  if (error) {
    return (
      <div className="flex h-full items-center justify-center px-6 text-center">
        <p className="max-w-md text-sm text-destructive">
          Could not reach the agent backend ({error}). Check that AgentOS is
          running and that NEXT_PUBLIC_AGENTOS_URL points at a URL this browser
          can reach.
        </p>
      </div>
    )
  }

  if (loading || !collection || !collectionId) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-muted">
        Loading collections…
      </div>
    )
  }

  return (
    <div className="flex h-full">
      <SessionSidebar
        collectionId={collectionId}
        sessions={sessions}
        activeSessionId={sessionId}
        onSelect={(id) => void openSession(id)}
        onNewChat={startNewChat}
        onChanged={refreshSessions}
      />
      <div className="min-w-0 flex-1">
        <ChatRuntimeProvider
          key={`${collectionId}:${sessionId}`}
          collectionId={collectionId}
          sessionId={sessionId}
          initialMessages={detail?.messages ?? []}
          initialState={detail?.state ?? EMPTY_STATE}
          onRunFinished={refreshSessions}
        >
          <TurnEvidenceProvider initial={detail?.evidence ?? {}}>
            <Thread
              agentName={collection.agent_name}
              description={collection.description}
              citationLabel={collection.citation_label}
            />
          </TurnEvidenceProvider>
        </ChatRuntimeProvider>
      </div>
    </div>
  )
}
