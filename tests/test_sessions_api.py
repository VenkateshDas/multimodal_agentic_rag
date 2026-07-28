"""Regression tests for chat-session restore (src/api/sessions.py).

The one thing that has to hold for the UI: a restored answer's message id is
its run id, because that is the key the per-run figures and citation verdict
are stored under. If those two ever drift, every restored answer silently
loses its figure cards -- the same symptom the thread-scoped state had.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import sessions


class _FakeCursor:
    def __init__(self, result):
        self.result = result

    def execute(self, statement, params=None):
        pass

    def fetchone(self):
        return self.result

    def fetchall(self):
        return self.result or []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeConnection:
    def __init__(self, result):
        self.result = result

    def cursor(self):
        return _FakeCursor(self.result)

    def commit(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# Shaped exactly as Agno persists a run: the question lives in
# `input.input_content`, not in the flat `run_input` that RunSchema exposes.
RUNS = [
    {
        "run_id": "run-a",
        "input": {"input_content": "How do I clear a jam?"},
        "content": "Open the door. [FIG:1-12]",
    },
    {
        "run_id": "run-b",
        "input": {"input_content": "And the fuser?"},
        "content": "Wait for it to cool.",
    },
]


@pytest.fixture
def client(monkeypatch):
    def _build(row, evidence=None):
        monkeypatch.setattr(sessions, "get_connection", lambda: _FakeConnection(row))
        monkeypatch.setattr(sessions.evidence, "load_for_session", lambda _sid: evidence or {})
        monkeypatch.setattr(sessions.evidence, "ensure_table", lambda: None)
        app = FastAPI()
        app.include_router(sessions.router)
        return TestClient(app)

    return _build


def test_restored_assistant_message_id_is_the_run_id_its_evidence_is_stored_under(client):
    stored = {"run-a": {"figures": [{"id": "hp:fig-1-12", "url": "http://minio/1-12.png"}], "citation": None}}
    response = client([RUNS, {}], stored).get(
        "/collections/hp_printer_manual/sessions/s1"
    )
    assert response.status_code == 200
    body = response.json()

    assistant_ids = [m["id"] for m in body["messages"] if m["role"] == "assistant"]
    assert assistant_ids == ["run-a", "run-b"]
    assert set(body["evidence"]) <= set(assistant_ids)
    assert body["evidence"]["run-a"]["figures"][0]["id"] == "hp:fig-1-12"


def test_restored_thread_alternates_user_and_assistant_messages_in_run_order(client):
    body = client([RUNS, {}]).get("/collections/hp_printer_manual/sessions/s1").json()
    assert [(m["role"], m["content"]) for m in body["messages"]] == [
        ("user", "How do I clear a jam?"),
        ("assistant", "Open the door. [FIG:1-12]"),
        ("user", "And the fuser?"),
        ("assistant", "Wait for it to cool."),
    ]


def test_restored_state_seeds_the_usage_footer_from_stored_session_metrics(client):
    session_data = {"session_metrics": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120, "cost": 0.004}}
    body = client([RUNS, session_data]).get("/collections/hp_printer_manual/sessions/s1").json()
    assert body["state"]["usage"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
        "reasoning_tokens": 0,
        "cost_usd": 0.004,
    }


def test_restored_state_carries_the_last_answers_figures_not_the_first(client):
    stored = {
        "run-a": {"figures": [{"id": "a", "url": "http://minio/a.png"}], "citation": None},
        "run-b": {"figures": [{"id": "b", "url": "http://minio/b.png"}], "citation": None},
    }
    body = client([RUNS, {}], stored).get("/collections/hp_printer_manual/sessions/s1").json()
    assert body["state"]["figures"] == [{"id": "b", "url": "http://minio/b.png"}]


def test_session_endpoints_reject_an_unknown_collection(client):
    test_client = client([RUNS, {}])
    assert test_client.get("/collections/nope/sessions").status_code == 404
    assert test_client.get("/collections/nope/sessions/s1").status_code == 404


def test_missing_session_is_a_404_not_an_empty_thread(client):
    assert client(None).get("/collections/hp_printer_manual/sessions/s1").status_code == 404


def test_session_title_falls_back_to_the_first_question_when_never_renamed():
    assert sessions._title_from_runs(RUNS) == "How do I clear a jam?"
    assert sessions._title_from_runs([{"run_id": "r", "content": "x"}]) == "New chat"


def test_session_title_is_not_read_from_the_run_schema_only_run_input_field():
    """`run_input` is RunSchema's flattening, absent from the stored row --
    reading it gave every restored thread the title "New chat" and dropped
    every user turn."""
    assert sessions._question({"input": {"input_content": "real question"}}) == "real question"
