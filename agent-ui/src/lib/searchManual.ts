/**
 * Parsing of the `search_manual` tool result, in one place -- the collapsed
 * tool trace and the retrieval inspector both render the same passages and
 * must not drift.
 *
 * The tool returns a JSON array of `{content, meta_data}` (src/agent/tools.py).
 * One entry is not a retrieved passage at all: when a call attaches figure
 * images it appends a `chunk_type: "system_note"` nudge aimed at the model.
 * Showing that to a user as "a passage from the manual" is a lie, so it is
 * dropped here rather than at each call site.
 */
export interface Passage {
  content: string
  sectionPath?: string
  sectionTitle?: string
  pageNumber?: number
  figureNumber?: string
  tableNumber?: string
  chunkType?: string
}

interface RawPassage {
  content?: unknown
  meta_data?: Record<string, unknown> | null
}

const asString = (value: unknown) =>
  typeof value === 'string' && value.length > 0 ? value : undefined

const asNumber = (value: unknown) =>
  typeof value === 'number' ? value : undefined

export function parseSearchManualResult(result: unknown): Passage[] {
  let parsed: unknown = result
  if (typeof parsed === 'string') {
    try {
      parsed = JSON.parse(parsed)
    } catch {
      return []
    }
  }
  if (!Array.isArray(parsed)) return []

  return (parsed as RawPassage[])
    .map((entry) => {
      const meta = entry?.meta_data ?? {}
      return {
        content: typeof entry?.content === 'string' ? entry.content : '',
        sectionPath: asString(meta.section_path),
        sectionTitle: asString(meta.section_title),
        pageNumber: asNumber(meta.page_number),
        figureNumber: asString(meta.figure_number),
        tableNumber: asString(meta.table_number),
        chunkType: asString(meta.chunk_type)
      }
    })
    .filter((p) => p.content && p.chunkType !== 'system_note')
}

export function searchQueryOf(args: unknown): string | undefined {
  if (args && typeof args === 'object' && 'query' in args) {
    const query = (args as { query?: unknown }).query
    if (typeof query === 'string') return query
  }
  return undefined
}
