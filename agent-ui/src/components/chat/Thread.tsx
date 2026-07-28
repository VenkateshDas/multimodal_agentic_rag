'use client'

import { ArrowDown, ArrowUp, Square } from 'lucide-react'
import {
  ComposerPrimitive,
  ThreadPrimitive,
  useAuiState
} from '@assistant-ui/react'
import type { MessageState, TextMessagePart } from '@assistant-ui/react'
import { AssistantMessage } from '@/components/chat/AssistantMessage'
import { StatusPill } from '@/components/chat/StatusPill'
import { UsageFooter } from '@/components/chat/UsageFooter'

function UserMessage({ message }: { message: MessageState }) {
  const text = (message.content as readonly TextMessagePart[])
    .filter((part) => part.type === 'text')
    .map((part) => part.text)
    .join('')

  return (
    <div className="flex justify-end">
      <p className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-background-secondary px-4 py-2.5 text-sm text-primary">
        {text}
      </p>
    </div>
  )
}

function EmptyState({ agentName, description }: { agentName: string; description: string }) {
  return (
    <div className="flex flex-col items-center gap-2 py-24 text-center">
      <h1 className="text-lg font-semibold text-primary">{agentName}</h1>
      <p className="max-w-md text-sm text-muted">{description}</p>
      <p className="max-w-md text-xs text-muted">
        Every answer quotes the source verbatim and is checked against the
        passages actually retrieved for it.
      </p>
    </div>
  )
}

function SendButton() {
  const isRunning = useAuiState((state) => state.thread.isRunning)

  if (isRunning) {
    return (
      <ComposerPrimitive.Cancel
        className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-background-secondary text-primary transition-colors hover:bg-accent"
        aria-label="Stop generating"
      >
        <Square className="size-3.5 fill-current" aria-hidden />
      </ComposerPrimitive.Cancel>
    )
  }

  return (
    <ComposerPrimitive.Send
      className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-brand text-white transition-opacity hover:opacity-90 disabled:opacity-40"
      aria-label="Send message"
    >
      <ArrowUp className="size-4" aria-hidden />
    </ComposerPrimitive.Send>
  )
}

export function Thread({
  agentName,
  description,
  citationLabel
}: {
  agentName: string
  description: string
  citationLabel: string
}) {
  return (
    <ThreadPrimitive.Root className="flex h-full flex-col">
      <ThreadPrimitive.Viewport className="relative flex-1 overflow-y-auto">
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-6 px-4 py-6">
          <ThreadPrimitive.Empty>
            <EmptyState agentName={agentName} description={description} />
          </ThreadPrimitive.Empty>
          <ThreadPrimitive.Messages>
            {({ message }) =>
              message.role === 'user' ? (
                <UserMessage message={message} />
              ) : (
                <AssistantMessage
                  message={message}
                  citationLabel={citationLabel}
                />
              )
            }
          </ThreadPrimitive.Messages>
        </div>
        <ThreadPrimitive.ScrollToBottom
          className="sticky bottom-2 left-1/2 flex size-8 -translate-x-1/2 items-center justify-center rounded-full border border-border bg-background-secondary text-muted hover:text-primary disabled:invisible"
          aria-label="Scroll to bottom"
        >
          <ArrowDown className="size-4" aria-hidden />
        </ThreadPrimitive.ScrollToBottom>
      </ThreadPrimitive.Viewport>

      <div className="shrink-0 border-t border-border bg-background px-4 py-3">
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-2">
          <StatusPill />
          <ComposerPrimitive.Root className="flex items-end gap-2 rounded-2xl border border-border bg-background-secondary/50 p-2 focus-within:border-brand">
            <ComposerPrimitive.Input
              rows={1}
              maxRows={8}
              placeholder={`Ask ${agentName} a question…`}
              className="max-h-48 flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-primary outline-none placeholder:text-muted"
            />
            <SendButton />
          </ComposerPrimitive.Root>
          <UsageFooter />
        </div>
      </div>
    </ThreadPrimitive.Root>
  )
}
