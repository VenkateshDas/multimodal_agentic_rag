'use client'

import { useEffect, useState } from 'react'
import { ChevronRight } from 'lucide-react'
import { cn } from '@/lib/utils'

/**
 * Both "show your work" surfaces (reasoning and the tool trace) are collapsed
 * by default and open while their content is still streaming -- so you can
 * watch it happen without having to scroll past it once the answer arrives.
 */
export function Collapsible({
  summary,
  meta,
  openWhile = false,
  children
}: {
  summary: React.ReactNode
  meta?: React.ReactNode
  openWhile?: boolean
  children: React.ReactNode
}) {
  const [open, setOpen] = useState(openWhile)
  const [pinned, setPinned] = useState(false)

  useEffect(() => {
    if (!pinned) setOpen(openWhile)
  }, [openWhile, pinned])

  return (
    <div className="rounded-xl border border-border bg-background-secondary/40">
      <button
        type="button"
        onClick={() => {
          setPinned(true)
          setOpen((value) => !value)
        }}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs text-muted transition-colors hover:text-primary"
        aria-expanded={open}
      >
        <ChevronRight
          className={cn('size-3.5 shrink-0 transition-transform', open && 'rotate-90')}
          aria-hidden
        />
        <span className="flex-1 truncate">{summary}</span>
        {meta && <span className="shrink-0 tabular-nums">{meta}</span>}
      </button>
      {open && (
        <div className="border-t border-border px-3 py-2 text-xs">{children}</div>
      )}
    </div>
  )
}
