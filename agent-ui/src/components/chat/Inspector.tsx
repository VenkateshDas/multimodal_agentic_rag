'use client'

import { useEffect } from 'react'
import { X } from 'lucide-react'
import type { Passage } from '@/lib/searchManual'
import type { FigureRef } from '@/types/agent'
import { FigureCards } from '@/components/chat/FigureCards'

/**
 * A slide-over, not permanent chrome: retrieval detail is what you reach for
 * when you doubt an answer, not what you read while asking one.
 */
export function Inspector({
  passages,
  figures,
  onClose
}: {
  passages: Passage[]
  figures: FigureRef[]
  onClose: () => void
}) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <div
        className="flex-1 bg-black/50"
        onClick={onClose}
        aria-hidden
      />
      <aside
        role="dialog"
        aria-label="Retrieved passages"
        className="flex w-full max-w-md flex-col border-l border-border bg-background"
      >
        <header className="flex shrink-0 items-center justify-between border-b border-border px-4 py-3">
          <h2 className="text-sm font-semibold">
            Retrieved passages{' '}
            <span className="text-muted">({passages.length})</span>
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-muted hover:bg-background-secondary hover:text-primary"
            aria-label="Close"
          >
            <X className="size-4" aria-hidden />
          </button>
        </header>
        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          {figures.length > 0 && (
            <section className="space-y-2">
              <h3 className="text-[11px] uppercase tracking-wide text-muted">
                Grounded figures
              </h3>
              <FigureCards figures={figures} />
            </section>
          )}
          <section className="space-y-3">
            {passages.length === 0 && (
              <p className="text-xs text-muted">
                This answer used no retrieval results.
              </p>
            )}
            {passages.map((passage, index) => (
              <article
                key={index}
                className="rounded-xl border border-border bg-background-secondary/40"
              >
                <header className="border-b border-border px-3 py-1.5 text-[11px] text-muted">
                  {passage.sectionPath ?? passage.sectionTitle ?? 'untitled section'}
                  {passage.pageNumber ? ` · p.${passage.pageNumber}` : ''}
                </header>
                <p className="whitespace-pre-wrap px-3 py-2 font-dmmono text-[11px] leading-relaxed text-secondary/80">
                  {passage.content}
                </p>
              </article>
            ))}
          </section>
        </div>
      </aside>
    </div>
  )
}
