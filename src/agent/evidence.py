"""Per-run UI evidence: the grounded figures and the citation verdict.

Neither survives in Agno's own persistence. `store_media=False`
(src/agent/app.py) scrubs images out of the copy written to
`ai.agno_sessions`, and the `session_state` Agno stores alongside a run is
snapshotted *before* `src/agent/agui_router.py` computes the verdict, so a
restored run carries `{"phase": "writing", "figures": []}` rather than the
final values (confirmed against a live row).

Reconstructing figures from the `[FIG:<n>]` markers in the answer text would
be the cheap alternative and is wrong: those markers are what the model
*claims*, while `run_output.images` is what the image-grounding gate actually
approved after `post_hooks`. Showing a figure the retrieval never surfaced is
the exact failure that gate exists to prevent, so what the gate approved is
what gets stored here.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from src.db import get_connection

logger = logging.getLogger(__name__)

TABLE_DDL = """
CREATE TABLE IF NOT EXISTS run_ui_evidence (
    run_id      TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    agent_id    TEXT,
    figures     JSONB NOT NULL DEFAULT '[]'::jsonb,
    citation    JSONB,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS run_ui_evidence_session_idx ON run_ui_evidence (session_id);
"""

_table_ready = False


def ensure_table() -> None:
    global _table_ready
    if _table_ready:
        return
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(TABLE_DDL)
        conn.commit()
    _table_ready = True


def save(
    run_id: str,
    session_id: str,
    agent_id: Optional[str],
    figures: list[dict[str, str]],
    citation: Optional[dict[str, Any]],
) -> None:
    """Best-effort. A bookkeeping failure must never break the answer that was
    already streamed to the user."""
    try:
        ensure_table()
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO run_ui_evidence (run_id, session_id, agent_id, figures, citation)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (run_id) DO UPDATE
                SET figures = EXCLUDED.figures, citation = EXCLUDED.citation
                """,
                (run_id, session_id, agent_id, json.dumps(figures), json.dumps(citation) if citation else None),
            )
            conn.commit()
    except Exception:
        logger.warning("Could not persist UI evidence for run %s", run_id, exc_info=True)


def load_for_session(session_id: str) -> dict[str, dict[str, Any]]:
    ensure_table()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT run_id, figures, citation FROM run_ui_evidence WHERE session_id = %s",
            (session_id,),
        )
        return {
            row[0]: {"figures": row[1] or [], "citation": row[2]}
            for row in cur.fetchall()
        }
