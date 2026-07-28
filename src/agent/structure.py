"""The `document_outline` tool: structural questions, answered structurally.

"What is the last chapter?" cannot be answered by similarity search. No chunk
in the corpus says "I am the final chapter", so there is nothing for either
retrieval arm to match on. Asked exactly that against the Tamil textbook, the
agent searched six times, found unit numbers scattered across the results,
guessed "probably Unit 16", and was wrong -- the book runs to Unit 23. Raising
the tool-call limit only buys more guesses; the information is in
`sections.order_index`, and it takes one query to read it.

Two tiers, matching the ones in `src/ingestion/outline.py`:

* a document with real heading depth (the HP manual, which has 586 PDF
  bookmarks) uses its top-level headings.
* a document that came out flat uses the chapter numbers printed in the
  section titles themselves. The Tamil textbook has no bookmarks at all, so
  1404 of its 1408 sections sit at `heading_level` 1 -- but its headings are
  written "21.7 இலையில் தெளிப்பு" and "23.6.1 எண்கணிதச் செயற்குறிகள்", which
  recovers units 1 through 23 contiguously with no gaps.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from psycopg import sql

from src.db import get_connection

logger = logging.getLogger(__name__)

# "21.7 ...", "23.6.1 ..." -- a numbered subsection, whose leading integer is
# the chapter it belongs to. Requires the dotted form: a bare "7 Something"
# is far more often a step number than a chapter.
NUMBERED_SUBSECTION_RE = re.compile(r"^\s*(\d{1,2})\.(\d{1,2})(\.\d+)?\s*\S")

MAX_SECTIONS_LISTED = 60


@dataclass(frozen=True)
class Chapter:
    number: int | None
    title: str
    document: str
    order_index: int


def _manual_ids(table_name: str) -> list[str]:
    """Which documents this collection actually holds.

    Read from the collection's own PgVector table rather than
    `ingestion_jobs`, which has no row for anything ingested through the CLI.
    """
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            sql.SQL("SELECT DISTINCT meta_data->>'manual_id' FROM {} WHERE meta_data ? 'manual_id'").format(
                sql.Identifier("ai", table_name)
            )
        )
        return sorted(row[0] for row in cur.fetchall() if row[0])


def _sections(manual_ids: list[str]) -> list[tuple[str, str, int, int]]:
    if not manual_ids:
        return []
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT manual_id, title, heading_level, order_index
            FROM sections
            WHERE manual_id = ANY(%s)
            ORDER BY manual_id, order_index
            """,
            (manual_ids,),
        )
        return cur.fetchall()


def build_chapters(rows: list[tuple[str, str, int, int]]) -> list[Chapter]:
    """Split out from the tool so the tiering can be tested without a
    database -- which matters, because the two documents ingested so far
    exercise different tiers and neither one exercises both."""
    if not rows:
        return []

    has_real_depth = len({level for _m, _t, level, _o in rows if level}) > 1
    if has_real_depth:
        return [
            Chapter(number=None, title=title, document=manual_id, order_index=order_index)
            for manual_id, title, level, order_index in rows
            if level == 1
        ]

    # Flat document: the chapter number is printed in the title. Take the
    # first section seen for each number, in document order.
    chapters: dict[int, Chapter] = {}
    for manual_id, title, _level, order_index in rows:
        match = NUMBERED_SUBSECTION_RE.match(title)
        if not match:
            continue
        number = int(match.group(1))
        chapters.setdefault(number, Chapter(number=number, title=title, document=manual_id, order_index=order_index))
    return [chapters[n] for n in sorted(chapters)]


def create_document_outline_tool(table_name: str, citation_label: str):
    """Deliberately not named `*search*`: `verify_citation()` treats any tool
    whose name contains "search" as a source of quotable text, and an outline
    is derived metadata, not something the document says. An answer that
    leans on it still has to search for the words it quotes."""

    def document_outline(chapter: int | None = None) -> str:
        """Look up the structure of the {label}: its chapters in order, or the
        sections inside one chapter. Use this for questions about the
        document's organisation -- which chapter is first or last, how many
        there are, what a chapter covers -- because ordinary content search
        cannot answer them. Then use search_manual to read the actual text.

        Args:
            chapter: A chapter number to list the sections of. Omit to list every chapter.
        """
        try:
            manual_ids = _manual_ids(table_name)
            rows = _sections(manual_ids)
            chapters = build_chapters(rows)
        except Exception:
            logger.exception("document_outline failed for table %r", table_name)
            return json.dumps({"error": "The document outline could not be read."})

        if not chapters:
            return json.dumps({"error": "No structural outline is available for this document."})

        if chapter is None:
            return json.dumps(
                {
                    "documents": manual_ids,
                    "chapter_count": len(chapters),
                    "first_chapter": chapters[0].title,
                    "last_chapter": chapters[-1].title,
                    "chapters": [{"number": c.number, "title": c.title} for c in chapters],
                },
                ensure_ascii=False,
            )

        wanted = next((c for c in chapters if c.number == chapter), None)
        if wanted is None:
            return json.dumps(
                {"error": f"No chapter {chapter}.", "available": [c.number for c in chapters]}, ensure_ascii=False
            )

        following = next((c for c in chapters if c.number and chapter and c.number > chapter), None)
        titles = [
            title
            for manual_id, title, _level, order_index in rows
            if manual_id == wanted.document
            and order_index >= wanted.order_index
            and (following is None or manual_id != following.document or order_index < following.order_index)
        ][:MAX_SECTIONS_LISTED]

        return json.dumps(
            {"chapter": chapter, "title": wanted.title, "section_count": len(titles), "sections": titles},
            ensure_ascii=False,
        )

    document_outline.__doc__ = document_outline.__doc__.format(label=citation_label.lower())
    return document_outline
