'use client'

import { useState } from 'react'
import { Check, Pencil, Plus, Trash2, X } from 'lucide-react'
import { toast } from 'sonner'
import { deleteSession, renameSession } from '@/lib/api'
import { cn } from '@/lib/utils'
import type { SessionSummary } from '@/types/agent'

const relative = (epochSeconds: number) => {
  const seconds = Math.max(0, Date.now() / 1000 - epochSeconds)
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`
  return `${Math.floor(seconds / 86400)}d ago`
}

export function SessionSidebar({
  collectionId,
  sessions,
  activeSessionId,
  onSelect,
  onNewChat,
  onChanged
}: {
  collectionId: string
  sessions: SessionSummary[]
  activeSessionId: string
  onSelect: (sessionId: string) => void
  onNewChat: () => void
  onChanged: () => void
}) {
  const [editing, setEditing] = useState<string | null>(null)
  const [draft, setDraft] = useState('')

  const commitRename = async (sessionId: string) => {
    const title = draft.trim()
    setEditing(null)
    if (!title) return
    try {
      await renameSession(collectionId, sessionId, title)
      onChanged()
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  const remove = async (session: SessionSummary) => {
    // Irreversible: the session's runs and their stored figures/verdicts go
    // with it, so this asks before doing it rather than offering an undo it
    // cannot honour.
    if (
      !window.confirm(
        `Delete “${session.title}”? Its messages cannot be recovered.`
      )
    ) {
      return
    }
    try {
      await deleteSession(collectionId, session.session_id)
      if (session.session_id === activeSessionId) onNewChat()
      onChanged()
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-border">
      <div className="p-2">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center gap-2 rounded-lg border border-border px-3 py-2 text-sm text-muted transition-colors hover:border-brand hover:text-primary"
        >
          <Plus className="size-4" aria-hidden />
          New chat
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-2 pb-2">
        {sessions.length === 0 && (
          <p className="px-2 py-3 text-xs text-muted">
            No saved chats for this collection yet.
          </p>
        )}
        <ul className="flex flex-col gap-0.5">
          {sessions.map((session) => (
            <li key={session.session_id}>
              {editing === session.session_id ? (
                <div className="flex items-center gap-1 px-1 py-1">
                  <input
                    autoFocus
                    value={draft}
                    onChange={(event) => setDraft(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter') void commitRename(session.session_id)
                      if (event.key === 'Escape') setEditing(null)
                    }}
                    className="min-w-0 flex-1 rounded border border-border bg-background-secondary px-2 py-1 text-xs text-primary outline-none focus:border-brand"
                  />
                  <button
                    type="button"
                    aria-label="Save name"
                    onClick={() => void commitRename(session.session_id)}
                    className="text-muted hover:text-positive"
                  >
                    <Check className="size-3.5" aria-hidden />
                  </button>
                  <button
                    type="button"
                    aria-label="Cancel rename"
                    onClick={() => setEditing(null)}
                    className="text-muted hover:text-primary"
                  >
                    <X className="size-3.5" aria-hidden />
                  </button>
                </div>
              ) : (
                <div
                  className={cn(
                    'group flex items-center gap-1 rounded-lg px-2 py-1.5 transition-colors',
                    session.session_id === activeSessionId
                      ? 'bg-background-secondary'
                      : 'hover:bg-background-secondary/50'
                  )}
                >
                  <button
                    type="button"
                    onClick={() => onSelect(session.session_id)}
                    className="min-w-0 flex-1 text-left"
                  >
                    <span className="block truncate text-xs text-primary">
                      {session.title}
                    </span>
                    <span className="block text-[10px] text-muted">
                      {session.run_count}{' '}
                      {session.run_count === 1 ? 'question' : 'questions'} ·{' '}
                      {relative(session.updated_at)}
                    </span>
                  </button>
                  <button
                    type="button"
                    aria-label="Rename chat"
                    onClick={() => {
                      setDraft(session.title)
                      setEditing(session.session_id)
                    }}
                    className="text-muted opacity-0 transition-opacity hover:text-primary group-hover:opacity-100"
                  >
                    <Pencil className="size-3.5" aria-hidden />
                  </button>
                  <button
                    type="button"
                    aria-label="Delete chat"
                    onClick={() => void remove(session)}
                    className="text-muted opacity-0 transition-opacity hover:text-destructive group-hover:opacity-100"
                  >
                    <Trash2 className="size-3.5" aria-hidden />
                  </button>
                </div>
              )}
            </li>
          ))}
        </ul>
      </nav>
    </aside>
  )
}
