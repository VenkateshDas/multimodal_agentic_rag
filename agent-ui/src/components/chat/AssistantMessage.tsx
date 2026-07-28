'use client'

import { useEffect, useMemo, useRef, useState } from 'react'
import { ListTree } from 'lucide-react'
import type {
  MessageState,
  ThreadAssistantMessagePart,
  ReasoningMessagePart,
  TextMessagePart,
  ToolCallMessagePart
} from '@assistant-ui/react'
import { useAgUiState } from '@assistant-ui/react-ag-ui'
import { Collapsible } from '@/components/chat/Collapsible'
import { CitationCard } from '@/components/chat/CitationCard'
import { FigureCards } from '@/components/chat/FigureCards'
import { Inspector } from '@/components/chat/Inspector'
import { Markdown } from '@/components/chat/Markdown'
import { ToolTrace } from '@/components/chat/ToolTrace'
import { useTurnEvidence } from '@/components/chat/TurnEvidence'
import { splitAnswer } from '@/lib/citation'
import { parseSearchManualResult } from '@/lib/searchManual'
import type { AgentState } from '@/types/agent'

export function AssistantMessage({
  message,
  citationLabel
}: {
  message: MessageState
  citationLabel: string
}) {
  const state = useAgUiState<AgentState>()
  const [inspecting, setInspecting] = useState(false)

  const streaming = message.status?.type === 'running'
  const parts = message.content as readonly ThreadAssistantMessagePart[]

  const reasoning = parts
    .filter((part): part is ReasoningMessagePart => part.type === 'reasoning')
    .map((part) => part.text)
    .join('\n')
  const toolParts = parts.filter(
    (part): part is ToolCallMessagePart => part.type === 'tool-call'
  )
  const text = parts
    .filter((part): part is TextMessagePart => part.type === 'text')
    .map((part) => part.text)
    .join('')

  const answer = useMemo(
    () => splitAnswer(text, citationLabel),
    [text, citationLabel]
  )
  const passages = useMemo(
    () => toolParts.flatMap((part) => parseSearchManualResult(part.result)),
    [toolParts]
  )

  // `useAgUiState()` is thread-scoped -- it describes the newest run only.
  // Each answer therefore captures its own figures and verdict the moment it
  // stops streaming; restored answers read the same map, seeded from the
  // server. Reading the live state directly is what made an earlier answer's
  // figures vanish as soon as the next question was asked.
  const { evidence, capture } = useTurnEvidence()
  const wasStreaming = useRef(streaming)
  useEffect(() => {
    if (wasStreaming.current && !streaming) {
      capture(message.id, {
        figures: state?.figures ?? [],
        citation: state?.citation ?? null
      })
    }
    wasStreaming.current = streaming
  }, [streaming, state, message.id, capture])

  const stored = evidence[message.id]
  const figures = stored?.figures ?? (streaming && message.isLast ? (state?.figures ?? []) : [])
  const verdict = stored?.citation ?? null

  return (
    <div className="flex flex-col gap-3">
      {reasoning && (
        <Collapsible summary="Thinking" meta="reasoning" openWhile={streaming}>
          <p className="whitespace-pre-wrap leading-relaxed text-secondary/80">
            {reasoning}
          </p>
        </Collapsible>
      )}

      <ToolTrace parts={toolParts} streaming={streaming} />

      {answer.prose && <Markdown>{answer.prose}</Markdown>}

      <CitationCard
        quote={answer.verbatim}
        citation={answer.citation}
        verdict={verdict}
        citationLabel={citationLabel}
      />

      <FigureCards figures={figures} />

      {passages.length > 0 && (
        <button
          type="button"
          onClick={() => setInspecting(true)}
          className="flex w-fit items-center gap-1.5 rounded-lg border border-border px-2.5 py-1 text-[11px] text-muted transition-colors hover:border-brand hover:text-primary"
        >
          <ListTree className="size-3.5" aria-hidden />
          View {passages.length} retrieved {passages.length === 1 ? 'passage' : 'passages'}
        </button>
      )}

      {inspecting && (
        <Inspector
          passages={passages}
          figures={figures}
          onClose={() => setInspecting(false)}
        />
      )}
    </div>
  )
}
