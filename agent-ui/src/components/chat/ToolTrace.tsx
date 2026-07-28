'use client'

import type { ToolCallMessagePart } from '@assistant-ui/react'
import { Collapsible } from '@/components/chat/Collapsible'
import { parseSearchManualResult, searchQueryOf } from '@/lib/searchManual'

/**
 * Reads the *message's own* tool-call parts, never the thread-scoped
 * `progress` state -- scrolling back must show what each answer actually did,
 * not what the newest run is doing.
 */
export function ToolTrace({
  parts,
  streaming
}: {
  parts: ToolCallMessagePart[]
  streaming: boolean
}) {
  if (parts.length === 0) return null

  const calls = parts.map((part) => ({
    id: part.toolCallId,
    name: part.toolName,
    query: searchQueryOf(part.args),
    passages: parseSearchManualResult(part.result),
    pending: part.result === undefined
  }))
  const passageCount = calls.reduce((sum, call) => sum + call.passages.length, 0)

  return (
    <Collapsible
      openWhile={streaming}
      summary={
        <>
          {calls.length} {calls.length === 1 ? 'search' : 'searches'}
          <span className="text-muted"> · </span>
          {passageCount} {passageCount === 1 ? 'passage' : 'passages'}
        </>
      }
      meta="retrieval"
    >
      <ol className="flex flex-col gap-2">
        {calls.map((call, index) => (
          <li key={call.id}>
            <div className="flex items-baseline gap-2">
              <span className="text-muted">{index + 1}.</span>
              <code className="text-brand">{call.name}</code>
              {call.query && (
                <span className="truncate text-primary">“{call.query}”</span>
              )}
              <span className="ml-auto shrink-0 text-muted">
                {call.pending ? 'running…' : `${call.passages.length} passages`}
              </span>
            </div>
            {call.passages.length > 0 && (
              <ul className="mt-1 flex flex-col gap-1 pl-5">
                {call.passages.map((passage, passageIndex) => (
                  <li key={passageIndex}>
                    <details className="group">
                      <summary className="cursor-pointer truncate text-muted marker:text-border hover:text-primary">
                        {passage.sectionPath ??
                          passage.sectionTitle ??
                          'untitled section'}
                        {passage.pageNumber ? ` · p.${passage.pageNumber}` : ''}
                        {passage.figureNumber
                          ? ` · fig ${passage.figureNumber}`
                          : ''}
                        {passage.tableNumber
                          ? ` · table ${passage.tableNumber}`
                          : ''}
                      </summary>
                      <p className="mt-1 whitespace-pre-wrap rounded-lg bg-background p-2 font-dmmono text-[11px] leading-relaxed text-secondary/80">
                        {passage.content}
                      </p>
                    </details>
                  </li>
                ))}
              </ul>
            )}
          </li>
        ))}
      </ol>
    </Collapsible>
  )
}
