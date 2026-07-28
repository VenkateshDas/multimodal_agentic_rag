'use client'

import { useState } from 'react'
import { RotateCcw, Trash2 } from 'lucide-react'
import { toast } from 'sonner'
import { deleteDocument, reindexDocument } from '@/lib/api'
import type { CollectionStats, ManualSummary } from '@/types/agent'

/**
 * How much of the source PDF actually made it into the index.
 *
 * Without this, a fully-indexed 30-page extract and an 865-page manual
 * truncated at page 100 look identical here — both just say "N sections". The
 * agent then gets asked for "the last chapter", finds nothing past what was
 * indexed, and the gap reads as broken retrieval instead of a page range.
 */
function Coverage({ manual }: { manual: ManualSummary }) {
  const { page_count: total, indexed_page_start: from, indexed_page_end: to } =
    manual
  if (!from || !to) return null

  const partial = total != null && to - from + 1 < total
  return (
    <span
      className={
        partial ? 'block text-[11px] text-destructive' : 'block text-[11px] text-muted'
      }
    >
      Indexed pages {from}–{to}
      {total != null && ` of ${total}`}
      {partial && ` — ${total! - (to - from + 1)} pages are not in the index`}
    </span>
  )
}

/**
 * Answers "did it actually land" without psql. Counts come from the
 * source-of-truth tables plus the collection's own PgVector index -- the two
 * places src/ingestion/load.py writes to.
 */
export function StatsPanel({
  stats,
  collectionId,
  onChanged
}: {
  stats: CollectionStats | null
  collectionId?: string
  onChanged: () => void
}) {
  const [busy, setBusy] = useState<string | null>(null)

  const remove = async (manualId: string, title: string) => {
    // Irreversible and expensive to undo: re-ingesting means paying for
    // parsing, figure understanding and embeddings again. Confirm, and say
    // what actually goes.
    if (
      !window.confirm(
        `Delete “${title}” from this collection?\n\nIts chunks, sections, figures and tables are removed from both the search index and the source-of-truth tables. Re-adding it means a full re-ingest.`
      )
    ) {
      return
    }
    setBusy(manualId)
    try {
      await deleteDocument(collectionId!, manualId)
      toast.success(`Removed ${manualId} from the index.`)
      onChanged()
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setBusy(null)
    }
  }

  const reindex = async (manualId: string) => {
    setBusy(manualId)
    try {
      await reindexDocument(collectionId!, manualId)
      toast.success('Reindex started. Watch the job list.')
      onChanged()
    } catch (error) {
      // The common failure is a manual ingested via the CLI, whose source PDF
      // and arguments were never recorded -- the message says so.
      toast.error((error as Error).message)
    } finally {
      setBusy(null)
    }
  }

  if (!stats) {
    return (
      <p className="rounded-xl border border-border p-4 text-xs text-muted">
        Loading collection stats…
      </p>
    )
  }

  const counts = [
    { label: 'Indexed chunks', value: stats.indexed_chunks },
    { label: 'Sections', value: stats.sections },
    { label: 'Figures', value: stats.figures },
    { label: 'Tables', value: stats.tables }
  ]

  return (
    <div className="rounded-xl border border-border">
      <dl className="grid grid-cols-2 divide-x divide-y divide-border sm:grid-cols-4 sm:divide-y-0">
        {counts.map((count) => (
          <div key={count.label} className="p-3">
            <dt className="text-[11px] text-muted">{count.label}</dt>
            <dd className="text-lg tabular-nums text-primary">
              {count.value.toLocaleString('en-US')}
            </dd>
          </div>
        ))}
      </dl>
      <div className="border-t border-border p-3">
        <p className="mb-1 text-[11px] uppercase tracking-wide text-muted">
          Documents
        </p>
        {stats.manuals.length === 0 ? (
          <p className="text-xs text-muted">
            Nothing ingested into this collection yet.
          </p>
        ) : (
          <ul className="flex flex-col gap-1">
            {stats.manuals.map((manual) => (
              <li
                key={manual.manual_id}
                className="flex items-center gap-2 rounded-lg py-1 text-xs"
              >
                <div className="min-w-0 flex-1">
                  <span className="text-primary">{manual.title}</span>
                  <span className="text-muted">
                    {' '}
                    · {manual.vendor}
                    {manual.product_model ? ` · ${manual.product_model}` : ''} ·{' '}
                    <code className="font-dmmono">{manual.manual_id}</code>
                  </span>
                  <Coverage manual={manual} />
                </div>
                <button
                  type="button"
                  disabled={busy === manual.manual_id || !collectionId}
                  onClick={() => void reindex(manual.manual_id)}
                  title="Delete and ingest again from the uploaded PDF"
                  className="flex shrink-0 items-center gap-1 rounded-lg border border-border px-2 py-1 text-[11px] text-muted transition-colors hover:border-brand hover:text-primary disabled:opacity-40"
                >
                  <RotateCcw className="size-3" aria-hidden />
                  Reindex
                </button>
                <button
                  type="button"
                  disabled={busy === manual.manual_id || !collectionId}
                  onClick={() => void remove(manual.manual_id, manual.title)}
                  title="Remove from the index and the source tables"
                  className="flex shrink-0 items-center gap-1 rounded-lg border border-border px-2 py-1 text-[11px] text-muted transition-colors hover:border-destructive hover:text-destructive disabled:opacity-40"
                >
                  <Trash2 className="size-3" aria-hidden />
                  Delete
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}
