'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { FileUp, RefreshCw } from 'lucide-react'
import { toast } from 'sonner'
import { useCollections } from '@/components/CollectionsProvider'
import { JobList } from '@/components/knowledge/JobList'
import { StatsPanel } from '@/components/knowledge/StatsPanel'
import { fetchJobs, fetchStats, submitIngestion } from '@/lib/api'
import { cn } from '@/lib/utils'
import type { CollectionStats, IngestionJob } from '@/types/agent'

const IDLE_POLL_MS = 4000
const LIVE_POLL_MS = 1500

const slugFromFilename = (filename: string) =>
  filename
    .replace(/\.pdf$/i, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 64)

interface FormFields {
  manual_id: string
  vendor: string
  title: string
  source_url: string
  product_model: string
  page_start: string
  page_end: string
}

const EMPTY_FORM: FormFields = {
  manual_id: '',
  vendor: '',
  title: '',
  source_url: '',
  product_model: '',
  page_start: '',
  page_end: ''
}

function Field({
  label,
  hint,
  required,
  ...props
}: React.InputHTMLAttributes<HTMLInputElement> & {
  label: string
  hint?: string
  required?: boolean
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-xs text-muted">
        {label}
        {required && <span className="text-brand"> *</span>}
        {hint && <span className="text-border"> — {hint}</span>}
      </span>
      <input
        {...props}
        className="rounded-lg border border-border bg-background-secondary/50 px-3 py-2 text-sm text-primary outline-none placeholder:text-muted/60 focus:border-brand"
      />
    </label>
  )
}

export default function KnowledgePage() {
  const { collection, collectionId } = useCollections()
  const [file, setFile] = useState<File | null>(null)
  const [form, setForm] = useState<FormFields>(EMPTY_FORM)
  const [submitting, setSubmitting] = useState(false)
  const [jobs, setJobs] = useState<IngestionJob[]>([])
  const [stats, setStats] = useState<CollectionStats | null>(null)
  const [dragging, setDragging] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)

  const refresh = useCallback(async () => {
    if (!collectionId) return
    try {
      const [jobsResponse, statsResponse] = await Promise.all([
        fetchJobs(collectionId),
        fetchStats(collectionId)
      ])
      setJobs(jobsResponse.jobs)
      setStats(statsResponse)
    } catch {
      // A failed poll is not worth a toast every 4 seconds; the panels keep
      // showing the last good values.
    }
  }, [collectionId])

  useEffect(() => {
    setJobs([])
    setStats(null)
    void refresh()
    // A fixed short poll is indistinguishable from push for a pipeline that
    // takes minutes, and "poll only while a job is live" reads stale state
    // from inside setInterval and never actually skips anything.
    const timer = setInterval(() => void refresh(), IDLE_POLL_MS)
    return () => clearInterval(timer)
  }, [refresh])

  const busy = jobs.some(
    (job) => job.status === 'queued' || job.status === 'running'
  )

  // A second, faster timer only while something is actually running: a
  // nine-step readout that moves every 4s reads as stuck. Keyed on the
  // boolean, not on `jobs`, so it is not torn down and rebuilt by every poll.
  useEffect(() => {
    if (!busy) return
    const timer = setInterval(() => void refresh(), LIVE_POLL_MS)
    return () => clearInterval(timer)
  }, [busy, refresh])

  const pageStart = Number(form.page_start)
  const pageEnd = Number(form.page_end)
  const rangeHalfFilled =
    Boolean(form.page_start) !== Boolean(form.page_end)
  const rangeInverted =
    Boolean(form.page_start) &&
    Boolean(form.page_end) &&
    pageEnd < pageStart

  const estimate = useMemo(() => {
    if (rangeHalfFilled || rangeInverted) return null
    if (form.page_start && form.page_end) {
      return `${pageEnd - pageStart + 1} pages will be parsed.`
    }
    return 'The whole document will be parsed.'
  }, [form.page_start, form.page_end, pageStart, pageEnd, rangeHalfFilled, rangeInverted])

  const canSubmit =
    !!file &&
    !!collectionId &&
    !!form.manual_id &&
    !!form.vendor &&
    !!form.title &&
    !rangeHalfFilled &&
    !rangeInverted &&
    !submitting &&
    !busy

  const acceptFile = (next: File | null) => {
    if (!next) return
    if (!next.name.toLowerCase().endsWith('.pdf')) {
      toast.error('Only PDF files can be ingested.')
      return
    }
    setFile(next)
    setForm((current) => ({
      ...current,
      manual_id: current.manual_id || slugFromFilename(next.name),
      title: current.title || next.name.replace(/\.pdf$/i, '')
    }))
  }

  const onSubmit = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!canSubmit || !file || !collectionId) return

    const body = new FormData()
    body.append('file', file)
    body.append('manual_id', form.manual_id)
    body.append('vendor', form.vendor)
    body.append('title', form.title)
    if (form.source_url) body.append('source_url', form.source_url)
    if (form.product_model) body.append('product_model', form.product_model)
    if (form.page_start) body.append('page_start', form.page_start)
    if (form.page_end) body.append('page_end', form.page_end)

    setSubmitting(true)
    try {
      const result = await submitIngestion(collectionId, body)
      toast[result.status === 'skipped' ? 'warning' : 'success'](
        result.status === 'skipped'
          ? 'Already ingested — see the job list for why.'
          : 'Ingestion started. This takes minutes.'
      )
      setFile(null)
      setForm(EMPTY_FORM)
      if (fileInput.current) fileInput.current.value = ''
      await refresh()
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto grid w-full max-w-6xl gap-6 p-6 lg:grid-cols-2">
        <section>
          <h1 className="text-base font-semibold text-primary">
            Ingest a document
          </h1>
          <p className="mt-1 text-xs text-muted">
            Into <span className="text-primary">{collection?.agent_name ?? '…'}</span>.
            Parsing, figure understanding and embedding all run server-side and
            take minutes — the job list on the right is the source of truth.
          </p>

          <form onSubmit={onSubmit} className="mt-4 flex flex-col gap-3">
            <div
              onDragOver={(event) => {
                event.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault()
                setDragging(false)
                acceptFile(event.dataTransfer.files?.[0] ?? null)
              }}
              onClick={() => fileInput.current?.click()}
              className={cn(
                'flex cursor-pointer flex-col items-center gap-1 rounded-xl border border-dashed px-4 py-8 text-center transition-colors',
                dragging ? 'border-brand bg-brand/5' : 'border-border hover:border-muted'
              )}
            >
              <FileUp className="size-5 text-muted" aria-hidden />
              <span className="text-sm text-primary">
                {file ? file.name : 'Drop a PDF here, or click to choose'}
              </span>
              {file && (
                <span className="text-xs text-muted">
                  {(file.size / 1_048_576).toFixed(1)} MB
                </span>
              )}
              <input
                ref={fileInput}
                type="file"
                accept="application/pdf,.pdf"
                className="hidden"
                onChange={(event) => acceptFile(event.target.files?.[0] ?? null)}
              />
            </div>

            <Field
              label="Manual id"
              hint="primary key in the manuals table"
              required
              value={form.manual_id}
              onChange={(e) => setForm({ ...form, manual_id: e.target.value })}
              placeholder="hp-pdf_10111739_en-US-1"
            />
            <div className="grid gap-3 sm:grid-cols-2">
              <Field
                label="Vendor"
                required
                value={form.vendor}
                onChange={(e) => setForm({ ...form, vendor: e.target.value })}
                placeholder="HP"
              />
              <Field
                label="Product model"
                value={form.product_model}
                onChange={(e) =>
                  setForm({ ...form, product_model: e.target.value })
                }
                placeholder="optional"
              />
            </div>
            <Field
              label="Title"
              required
              value={form.title}
              onChange={(e) => setForm({ ...form, title: e.target.value })}
              placeholder="HP Printer Service Manual"
            />
            <Field
              label="Source URL"
              value={form.source_url}
              onChange={(e) => setForm({ ...form, source_url: e.target.value })}
              placeholder="optional"
            />
            <div className="grid gap-3 sm:grid-cols-2">
              <Field
                label="Page start"
                type="number"
                min={1}
                value={form.page_start}
                onChange={(e) =>
                  setForm({ ...form, page_start: e.target.value })
                }
                placeholder="1"
              />
              <Field
                label="Page end"
                type="number"
                min={1}
                value={form.page_end}
                onChange={(e) => setForm({ ...form, page_end: e.target.value })}
                placeholder="60"
              />
            </div>

            {/* Both bounds or neither -- matching the CLI exactly. Silently
                ingesting an 800-page document because only a start page was
                typed is expensive in wall-clock and OpenRouter spend. */}
            {rangeHalfFilled && (
              <p className="text-xs text-destructive">
                Give both page bounds, or leave both empty for the whole
                document.
              </p>
            )}
            {rangeInverted && (
              <p className="text-xs text-destructive">
                Page end must not be before page start.
              </p>
            )}
            {estimate && <p className="text-xs text-muted">{estimate} Every figure found costs one figure-understanding call and one image embedding.</p>}
            {busy && (
              <p className="text-xs text-muted">
                A job is already running for this collection — wait for it to
                finish.
              </p>
            )}

            <button
              type="submit"
              disabled={!canSubmit}
              className="mt-1 w-fit rounded-lg bg-brand px-4 py-2 text-sm font-medium text-white transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {submitting ? 'Uploading…' : 'Start ingestion'}
            </button>
          </form>
        </section>

        <section className="flex flex-col gap-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-primary">
              Collection contents
            </h2>
            <button
              type="button"
              onClick={() => void refresh()}
              className="flex items-center gap-1.5 rounded-lg border border-border px-2.5 py-1 text-xs text-muted hover:text-primary"
            >
              <RefreshCw className="size-3.5" aria-hidden />
              Refresh
            </button>
          </div>
          <StatsPanel
            stats={stats}
            collectionId={collectionId}
            onChanged={() => void refresh()}
          />
          <h2 className="text-base font-semibold text-primary">
            Ingestion jobs
          </h2>
          <JobList
            jobs={jobs}
            collectionId={collectionId}
            onChanged={() => void refresh()}
          />
        </section>
      </div>
    </div>
  )
}
