import type {
  CollectionStats,
  CollectionsResponse,
  IngestionJob,
  SessionDetail,
  SessionSummary
} from '@/types/agent'

/**
 * Must be reachable from the *browser*, not from inside the compose network --
 * a compose-internal hostname here produces requests the user's machine cannot
 * resolve, which looks identical to the backend being down.
 */
export const AGENTOS_URL = (
  process.env.NEXT_PUBLIC_AGENTOS_URL ?? 'http://localhost:7777'
).replace(/\/$/, '')

export const aguiEndpoint = (collectionId: string) =>
  `${AGENTOS_URL}/${collectionId}/agui`

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${AGENTOS_URL}${path}`, { cache: 'no-store' })
  if (!response.ok) {
    throw new Error(`${path} responded ${response.status}`)
  }
  return (await response.json()) as T
}

export const fetchCollections = () =>
  getJson<CollectionsResponse>('/collections')

export const fetchStats = (collectionId: string) =>
  getJson<CollectionStats>(`/collections/${collectionId}/stats`)

export const fetchJobs = (collectionId: string) =>
  getJson<{ jobs: IngestionJob[] }>(`/collections/${collectionId}/documents`)

export async function submitIngestion(
  collectionId: string,
  form: FormData
): Promise<{ job_id: string; status: string }> {
  const response = await fetch(
    `${AGENTOS_URL}/collections/${collectionId}/documents`,
    { method: 'POST', body: form }
  )
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    // FastAPI puts a plain string in `detail` for HTTPException and an array
    // of field errors for a validation failure -- both reach the user here.
    const detail = body?.detail
    throw new Error(
      typeof detail === 'string'
        ? detail
        : Array.isArray(detail)
          ? detail.map((d: { msg?: string }) => d.msg ?? '').join('; ')
          : `Upload failed (${response.status})`
    )
  }
  return body
}

async function send(path: string, init: RequestInit) {
  const response = await fetch(`${AGENTOS_URL}${path}`, init)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(
      typeof body?.detail === 'string'
        ? body.detail
        : `Request failed (${response.status})`
    )
  }
  return response.status === 204 ? null : response.json()
}

export const fetchSessions = (collectionId: string) =>
  getJson<{ sessions: SessionSummary[] }>(
    `/collections/${collectionId}/sessions`
  )

export const fetchSession = (collectionId: string, sessionId: string) =>
  getJson<SessionDetail>(`/collections/${collectionId}/sessions/${sessionId}`)

export const deleteSession = (collectionId: string, sessionId: string) =>
  send(`/collections/${collectionId}/sessions/${sessionId}`, {
    method: 'DELETE'
  })

export const renameSession = (
  collectionId: string,
  sessionId: string,
  title: string
) =>
  send(`/collections/${collectionId}/sessions/${sessionId}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title })
  })

export const deleteDocument = (collectionId: string, manualId: string) =>
  send(
    `/collections/${collectionId}/documents/${encodeURIComponent(manualId)}`,
    { method: 'DELETE' }
  )

export const reindexDocument = (collectionId: string, manualId: string) =>
  send(
    `/collections/${collectionId}/documents/${encodeURIComponent(manualId)}/reindex`,
    { method: 'POST' }
  )

export const cancelIngestionJob = (collectionId: string, jobId: string) =>
  send(`/collections/${collectionId}/documents/jobs/${jobId}/cancel`, {
    method: 'POST'
  })
