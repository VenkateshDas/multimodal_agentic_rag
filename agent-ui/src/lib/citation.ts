/**
 * Splits an answer into prose, the "Verbatim source:" quote, and the
 * collection's citation line (`Manual: ...` / `Textbook: ...`).
 *
 * The two sections appear in either order in real output, so each is located
 * independently rather than assumed adjacent. `citationLabel` is
 * collection-defined text (src/agent/collections.py) and is escaped before it
 * goes into a RegExp.
 */
// Closing bracket optional, matching FIGURE_CITATION_PATTERN in
// src/agent/verification.py -- a model that ends its answer on the marker
// often omits the "]". Without the same tolerance here the truncated marker
// survives stripping and renders as literal "[FIG:p1-2" in the citation line.
const FIGURE_MARKER_RE = /\[FIG:[\w-]+\]?/g

export interface SplitAnswer {
  prose: string
  verbatim: string | null
  citation: string | null
  figureIds: string[]
}

const escapeRegExp = (value: string) =>
  value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/** Leading markdown decoration a model puts on a section heading. */
const DECORATION = '[\\s>*#_-]*'

export function splitAnswer(
  text: string,
  citationLabel: string
): SplitAnswer {
  const figureIds = Array.from(text.matchAll(/\[FIG:([\w-]+)\]?/g)).map(
    (m) => m[1]
  )
  const clean = (value: string) =>
    value.replace(FIGURE_MARKER_RE, '').replace(/^[\s>*#_-]+|\s+$/g, '')

  const verbatimMatch = new RegExp(
    `(^|\\n)${DECORATION}verbatim source${DECORATION}:?[ \\t]*`,
    'i'
  ).exec(text)
  const citationMatch = new RegExp(
    `(^|\\n)${DECORATION}${escapeRegExp(citationLabel)}${DECORATION}:[ \\t]*`,
    'i'
  ).exec(text)

  const cuts = [
    verbatimMatch && {
      kind: 'verbatim' as const,
      start: verbatimMatch.index,
      bodyStart: verbatimMatch.index + verbatimMatch[0].length
    },
    citationMatch && {
      kind: 'citation' as const,
      start: citationMatch.index,
      bodyStart: citationMatch.index + citationMatch[0].length
    }
  ]
    .filter((cut): cut is NonNullable<typeof cut> => cut !== null)
    .sort((a, b) => a.start - b.start)

  if (cuts.length === 0) {
    return { prose: clean(text), verbatim: null, citation: null, figureIds }
  }

  const sections: Partial<Record<'verbatim' | 'citation', string>> = {}
  const trailing: string[] = []

  cuts.forEach((cut, index) => {
    const end = cuts[index + 1]?.start ?? text.length
    let body = text.slice(cut.bodyStart, end)

    // Found live: a model followed the quote with its own "## Recommendation"
    // prose and no citation line, so the section ran to the end of the answer
    // and several paragraphs of ordinary advice were presented as if quoted
    // from the manual. A new markdown heading ends the quote; whatever follows
    // is the model talking again, and belongs in the prose.
    if (cut.kind === 'verbatim') {
      const heading = /\n[ \t]*#{1,6}[ \t]/.exec(body)
      if (heading) {
        trailing.push(body.slice(heading.index))
        body = body.slice(0, heading.index)
      }
      // Multi-line quotes routinely arrive as markdown blockquotes; the ">"
      // is formatting, not part of the manual's text.
      body = body.replace(/^[ \t]*>[ \t]?/gm, '')
    }

    sections[cut.kind] = clean(body)
  })

  return {
    prose: clean([text.slice(0, cuts[0].start), ...trailing].join('\n\n')),
    verbatim: sections.verbatim ?? null,
    citation: sections.citation ?? null,
    figureIds
  }
}
