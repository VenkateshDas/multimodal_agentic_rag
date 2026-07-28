'use client'

import { BadgeCheck, TriangleAlert } from 'lucide-react'
import type { CitationVerdict } from '@/types/agent'

/**
 * The citation gate (src/agent/verification.py) checks that the quoted span
 * really appears in this turn's own retrieval results. It has always run;
 * until now its verdict never reached the screen. `verdict` is null while the
 * answer is still streaming -- the check needs the finished text.
 */
export function CitationCard({
  quote,
  citation,
  verdict,
  citationLabel
}: {
  quote: string | null
  citation: string | null
  verdict: CitationVerdict | null | undefined
  citationLabel: string
}) {
  if (!quote && !citation) return null

  const verified = verdict?.verified
  return (
    <figure className="overflow-hidden rounded-xl border border-border bg-background-secondary/40">
      <figcaption className="flex items-center gap-2 border-b border-border px-3 py-1.5 text-[11px] uppercase tracking-wide text-muted">
        Verbatim source
        {verdict && (
          <span
            className={
              verified
                ? 'ml-auto flex items-center gap-1 text-positive'
                : 'ml-auto flex items-center gap-1 text-destructive'
            }
            title={verdict.reason}
          >
            {verified ? (
              <BadgeCheck className="size-3.5" aria-hidden />
            ) : (
              <TriangleAlert className="size-3.5" aria-hidden />
            )}
            {verified ? 'verified' : 'unverified'}
          </span>
        )}
      </figcaption>
      {quote && (
        <blockquote className="whitespace-pre-wrap px-3 py-2 font-dmmono text-xs leading-relaxed text-secondary/90">
          {quote}
        </blockquote>
      )}
      {citation && (
        <p className="border-t border-border px-3 py-1.5 text-[11px] text-muted">
          <span className="text-primary">{citationLabel}:</span> {citation}
        </p>
      )}
      {verdict && !verified && (
        <p className="border-t border-border bg-destructive/10 px-3 py-1.5 text-[11px] text-destructive">
          {verdict.reason} — check this against the source before relying on it.
        </p>
      )}
    </figure>
  )
}
