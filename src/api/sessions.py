"""Chat session list + restore, per collection.

AgentOS already exposes generic `/sessions` routes, but the frontend needs
three things they don't give in one place: sessions filtered to one
collection's agent, runs converted to AG-UI messages (so
`HttpAgent({initialMessages})` can rehydrate a thread), and the per-run UI
evidence Agno does not persist (see src/agent/evidence.py). That is what this
module assembles.

Message ids are deliberately derived from `run_id`: the assistant message for
a run *is* `run_id`, so the frontend can look its figures and citation verdict
up by message id with no second mapping to keep in sync.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.agent import evidence
from src.agent.collections import get_collection
from src.db import get_connection

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Sessions"])

TITLE_MAX_CHARS = 80


class RenameSession(BaseModel):
    title: str


def _collection_agent_id(collection_id: str) -> str:
    try:
        return get_collection(collection_id).agent_id
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


def _question(run: dict[str, Any]) -> str:
    """The user's question as Agno stores it.

    `RunOutput.input` is a `RunInput` object, persisted as
    `{"input_content": "..."}` -- NOT the flat `run_input` string that
    `RunSchema` exposes over Agno's own `/sessions` API. Reading `run_input`
    off the raw row silently yields an empty question, which showed up as
    every restored thread being titled "New chat" with its user turns missing.
    """
    raw = run.get("input")
    if isinstance(raw, dict):
        content = raw.get("input_content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return " ".join(str(part) for part in content).strip()
    if isinstance(raw, str):
        return raw.strip()
    return (run.get("run_input") or "").strip()


def _title_from_runs(runs: list[dict[str, Any]]) -> str:
    for run in runs:
        text = _question(run)
        if text:
            return text[:TITLE_MAX_CHARS] + ("…" if len(text) > TITLE_MAX_CHARS else "")
    return "New chat"


@router.get("/collections/{collection_id}/sessions")
def list_sessions(collection_id: str, limit: int = 50) -> dict:
    agent_id = _collection_agent_id(collection_id)
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT session_id,
                   session_data->>'session_name',
                   jsonb_array_length(coalesce(runs, '[]'::jsonb)),
                   created_at, updated_at,
                   coalesce(runs, '[]'::jsonb)
            FROM ai.agno_sessions
            WHERE agent_id = %s AND session_type = 'agent'
              AND jsonb_array_length(coalesce(runs, '[]'::jsonb)) > 0
            ORDER BY coalesce(updated_at, created_at) DESC
            LIMIT %s
            """,
            (agent_id, limit),
        )
        rows = cur.fetchall()

    return {
        "sessions": [
            {
                "session_id": row[0],
                # A session only gets a stored name if someone renamed it; the
                # first question is a better default label than a UUID.
                "title": row[1] or _title_from_runs(row[5]),
                "run_count": row[2],
                "created_at": row[3],
                "updated_at": row[4] or row[3],
            }
            for row in rows
        ]
    }


def _agui_messages(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs -> AG-UI message list. Only the user's question and the final
    answer are replayed: tool calls and reasoning are not persisted in a form
    the AG-UI tool-call lifecycle could be reconstructed from, and a
    half-reconstructed tool trace would claim more than it knows."""
    messages: list[dict[str, Any]] = []
    for run in runs:
        run_id = run.get("run_id")
        if not run_id:
            continue
        question = _question(run)
        if question:
            messages.append({"id": f"{run_id}-user", "role": "user", "content": question})
        content = run.get("content")
        if isinstance(content, str) and content.strip():
            messages.append({"id": run_id, "role": "assistant", "content": content})
    return messages


def _session_row(session_id: str, agent_id: str):
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT coalesce(runs, '[]'::jsonb), session_data
            FROM ai.agno_sessions
            WHERE session_id = %s AND agent_id = %s
            """,
            (session_id, agent_id),
        )
        return cur.fetchone()


@router.get("/collections/{collection_id}/sessions/{session_id}")
def get_session(collection_id: str, session_id: str) -> dict:
    agent_id = _collection_agent_id(collection_id)
    row = _session_row(session_id, agent_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No session {session_id!r} for this collection.")

    runs, session_data = row[0], row[1] or {}
    metrics = session_data.get("session_metrics") or {}
    usage: Optional[dict[str, Any]] = (
        {
            "input_tokens": metrics.get("input_tokens", 0),
            "output_tokens": metrics.get("output_tokens", 0),
            "total_tokens": metrics.get("total_tokens", 0),
            "reasoning_tokens": metrics.get("reasoning_tokens", 0),
            "cost_usd": metrics.get("cost"),
        }
        if metrics
        else None
    )

    stored = evidence.load_for_session(session_id)
    last_run_id = next((r.get("run_id") for r in reversed(runs) if r.get("run_id")), None)
    last = stored.get(last_run_id or "", {})

    return {
        "session_id": session_id,
        "messages": _agui_messages(runs),
        # Keyed by assistant message id (== run_id).
        "evidence": stored,
        # Seeds `useAgUiState()` so the usage footer is right immediately on
        # restore instead of blank until the next answer.
        "state": {
            "usage": usage,
            "figures": last.get("figures", []),
            "citation": last.get("citation"),
            "progress": {"phase": "done", "searches": 0, "query": None},
        },
    }


@router.delete("/collections/{collection_id}/sessions/{session_id}", status_code=204)
def delete_session(collection_id: str, session_id: str) -> None:
    agent_id = _collection_agent_id(collection_id)
    evidence.ensure_table()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM ai.agno_sessions WHERE session_id = %s AND agent_id = %s",
            (session_id, agent_id),
        )
        deleted = cur.rowcount
        cur.execute("DELETE FROM run_ui_evidence WHERE session_id = %s", (session_id,))
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail=f"No session {session_id!r} for this collection.")


@router.patch("/collections/{collection_id}/sessions/{session_id}")
def rename_session(collection_id: str, session_id: str, body: RenameSession) -> dict:
    agent_id = _collection_agent_id(collection_id)
    title = body.title.strip()
    if not title:
        raise HTTPException(status_code=422, detail="Title cannot be empty.")
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE ai.agno_sessions
            SET session_data = coalesce(session_data, '{}'::jsonb) || jsonb_build_object('session_name', %s::text)
            WHERE session_id = %s AND agent_id = %s
            """,
            (title, session_id, agent_id),
        )
        renamed = cur.rowcount
        conn.commit()
    if not renamed:
        raise HTTPException(status_code=404, detail=f"No session {session_id!r} for this collection.")
    return {"session_id": session_id, "title": title}
