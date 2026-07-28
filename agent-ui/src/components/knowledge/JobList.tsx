'use client'

import { useState } from 'react'
import { Ban } from 'lucide-react'
import { toast } from 'sonner'
import { cancelIngestionJob } from '@/lib/api'
import { cn } from '@/lib/utils'
import type { IngestionJob, JobStatus } from '@/types/agent'

const STATUS_STYLES: Record<JobStatus, string> = {
  queued: 'border-border text-muted',
  running: 'border-brand text-brand',
  done: 'border-positive text-positive',
  skipped: 'border-muted text-muted',
  cancelled: 'border-muted text-muted',
  error: 'border-destructive text-destructive'
}

/** A long ingestion dies with its container, leaving the row `running`
 *  forever. Say so in copy rather than building a supervisor for it. */
const STALE_AFTER_MS = 6 * 60 * 60 * 1000

const isLive = (job: IngestionJob) =>
  job.status === 'queued' || job.status === 'running'

const elapsed = (job: IngestionJob) => {
  const start = new Date(job.created_at).getTime()
  const end = isLive(job) ? Date.now() : new Date(job.updated_at).getTime()
  const seconds = Math.max(0, Math.round((end - start) / 1000))
  if (seconds < 60) return `${seconds}s`
  const minutes = Math.floor(seconds / 60)
  return minutes < 60 ? `${minutes}m ${seconds % 60}s` : `${Math.floor(minutes / 60)}h ${minutes % 60}m`
}

const pageRange = (job: IngestionJob) => {
  const total = job.params.page_count
  const suffix = total ? ` of ${total}` : ''
  return job.params.page_start && job.params.page_end
    ? `pages ${job.params.page_start}–${job.params.page_end}${suffix}`
    : total
      ? `whole document (${total} pages)`
      : 'whole document'
}

function ProgressBar({ job }: { job: IngestionJob }) {
  const progress = job.progress
  if (!progress) {
    return (
      <p className="mt-2 text-[11px] text-muted">
        Waiting for the first step…
      </p>
    )
  }

  // Two scales in one bar: whole-pipeline position from the step index, and
  // within-step position from current/total when the step counts something.
  const stepFraction =
    progress.total && progress.total > 0
      ? (progress.current ?? 0) / progress.total
      : 0
  const percent = Math.min(
    100,
    ((progress.step_index - 1 + stepFraction) / progress.step_count) * 100
  )

  return (
    <div className="mt-2">
      <div className="flex items-baseline justify-between gap-2 text-[11px]">
        <span className="truncate text-primary">
          <span className="text-muted">
            {progress.step_index}/{progress.step_count}
          </span>{' '}
          {progress.step}
          {progress.total ? (
            <span className="text-muted">
              {' '}
              — {(progress.current ?? 0).toLocaleString('en-US')} of{' '}
              {progress.total.toLocaleString('en-US')}
            </span>
          ) : null}
        </span>
        <span className="shrink-0 tabular-nums text-muted">
          {Math.round(percent)}%
        </span>
      </div>
      <div className="mt-1 h-1 overflow-hidden rounded-full bg-background">
        <div
          className="h-full rounded-full bg-brand transition-[width] duration-500"
          style={{ width: `${percent}%` }}
        />
      </div>
    </div>
  )
}

export function JobList({
  jobs,
  collectionId,
  onChanged
}: {
  jobs: IngestionJob[]
  collectionId?: string
  onChanged: () => void
}) {
  const [cancelling, setCancelling] = useState<string | null>(null)

  const cancel = async (job: IngestionJob) => {
    setCancelling(job.job_id)
    try {
      await cancelIngestionJob(collectionId!, job.job_id)
      // Cooperative: the worker checks between steps, and between figures
      // during the long one. Parsing is a single Docling call and cannot be
      // interrupted partway, so say when it will actually stop.
      toast.success('Cancelling — the job stops at the end of the current step.')
      onChanged()
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setCancelling(null)
    }
  }

  if (jobs.length === 0) {
    return (
      <p className="rounded-xl border border-border p-4 text-xs text-muted">
        No ingestion jobs yet. Documents ingested with{' '}
        <code className="font-dmmono">docker compose run --rm ingestion</code>{' '}
        do not appear here, but their contents do show up above.
      </p>
    )
  }

  return (
    <ul className="flex flex-col gap-2">
      {jobs.map((job) => {
        const stale =
          job.status === 'running' &&
          Date.now() - new Date(job.updated_at).getTime() > STALE_AFTER_MS

        return (
          <li
            key={job.job_id}
            className="rounded-xl border border-border bg-background-secondary/40 p-3"
          >
            <div className="flex items-center gap-2">
              <span className="flex-1 truncate text-sm text-primary">
                {job.filename}
              </span>
              {isLive(job) && collectionId && (
                <button
                  type="button"
                  disabled={cancelling === job.job_id}
                  onClick={() => void cancel(job)}
                  className="flex shrink-0 items-center gap-1 rounded-lg border border-border px-2 py-0.5 text-[11px] text-muted transition-colors hover:border-destructive hover:text-destructive disabled:opacity-40"
                >
                  <Ban className="size-3" aria-hidden />
                  Cancel
                </button>
              )}
              <span
                className={cn(
                  'shrink-0 rounded-full border px-2 py-0.5 text-[11px]',
                  STATUS_STYLES[job.status]
                )}
              >
                {job.status}
              </span>
            </div>
            <p className="mt-1 text-[11px] text-muted">
              <code className="font-dmmono">{job.manual_id}</code> ·{' '}
              {pageRange(job)} · {elapsed(job)}
              {stale && ' · no update in hours, the worker may have died'}
            </p>
            {isLive(job) && <ProgressBar job={job} />}
            {job.error && (
              <details className="mt-2">
                <summary className="cursor-pointer text-[11px] text-destructive">
                  {job.status === 'skipped'
                    ? 'Why it was skipped'
                    : job.status === 'cancelled'
                      ? 'What was left behind'
                      : 'Failure detail'}
                </summary>
                <pre className="mt-1 max-h-64 overflow-auto whitespace-pre-wrap rounded-lg bg-background p-2 font-dmmono text-[10px] leading-relaxed text-secondary/70">
                  {job.error}
                </pre>
              </details>
            )}
          </li>
        )
      })}
    </ul>
  )
}
