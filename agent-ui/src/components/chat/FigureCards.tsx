'use client'

import { useState } from 'react'
import { X } from 'lucide-react'
import type { FigureRef } from '@/types/agent'

const figureLabel = (id: string) => id.split(':fig-').at(-1) ?? id

/**
 * Only figures that survived the image-grounding gate reach here (the router
 * publishes post-`post_hooks` images), so every card shown is one the answer
 * actually cited.
 */
export function FigureCards({ figures }: { figures: FigureRef[] }) {
  const [zoomed, setZoomed] = useState<FigureRef | null>(null)
  if (figures.length === 0) return null

  return (
    <>
      <div className="flex flex-wrap gap-2">
        {figures.map((figure) => (
          <button
            key={figure.id}
            type="button"
            onClick={() => setZoomed(figure)}
            className="group w-40 overflow-hidden rounded-xl border border-border bg-background-secondary/40 text-left transition-colors hover:border-brand"
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={figure.url}
              alt={`Figure ${figureLabel(figure.id)}`}
              className="h-24 w-full bg-white object-contain"
              loading="lazy"
            />
            <span className="block px-2 py-1 text-[11px] text-muted group-hover:text-primary">
              Figure {figureLabel(figure.id)}
            </span>
          </button>
        ))}
      </div>

      {zoomed && (
        <div
          role="dialog"
          aria-modal
          aria-label={`Figure ${figureLabel(zoomed.id)}`}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-6"
          onClick={() => setZoomed(null)}
        >
          <button
            type="button"
            className="absolute right-4 top-4 rounded-lg p-2 text-primary hover:bg-background-secondary"
            onClick={() => setZoomed(null)}
            aria-label="Close figure"
          >
            <X className="size-5" aria-hidden />
          </button>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={zoomed.url}
            alt={`Figure ${figureLabel(zoomed.id)}`}
            className="max-h-full max-w-full rounded-xl bg-white object-contain"
          />
        </div>
      )}
    </>
  )
}
