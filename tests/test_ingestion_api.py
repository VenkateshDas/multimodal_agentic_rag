"""Regression tests for the Knowledge Base page's ingestion endpoint.

The CLI (`python -m src.ingestion.load`) is the reference behavior. These
guard the ways an HTTP front door silently diverges from it: dropping fields
the CLI accepts, quietly ingesting a whole 800-page document when only half a
page range was filled in, and -- the one that took the whole API down --
running the pipeline inside the API process.
"""

from __future__ import annotations

import io

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import ingestion
from src.ingestion import job_runner


class _FakeCursor:
    def __init__(self, fetchone_result=None):
        self.fetchone_result = fetchone_result
        self.executed: list[tuple] = []

    def execute(self, statement, params=None):
        self.executed.append((str(statement), params))

    def fetchone(self):
        return self.fetchone_result

    def fetchall(self):
        return []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeConnection:
    def __init__(self, fetchone_result=None):
        self.fetchone_result = fetchone_result

    def cursor(self):
        return _FakeCursor(self.fetchone_result)

    def commit(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeWorker:
    """Stands in for `subprocess.Popen`."""

    def __init__(self, alive=True):
        self._alive = alive
        self.terminated = False

    def poll(self):
        return None if self._alive else 0

    def terminate(self):
        self.terminated = True
        self._alive = False


@pytest.fixture
def client(tmp_path, monkeypatch):
    spawned: list[str] = []
    inserted: list[dict] = []
    statuses: list[tuple] = []

    monkeypatch.setattr(ingestion, "RAW_PDFS_DIR", tmp_path / "raw_pdfs")
    monkeypatch.setattr(ingestion, "get_connection", lambda: _FakeConnection())
    monkeypatch.setattr(ingestion, "compute_version_hash", lambda path: "hash-not-seen-before")
    monkeypatch.setattr(ingestion, "count_pdf_pages", lambda path: 120)
    monkeypatch.setattr(ingestion.jobs, "ensure_table", lambda: None)
    monkeypatch.setattr(
        ingestion.jobs,
        "insert",
        lambda job_id, collection_id, manual_id, filename, params: inserted.append(
            {"job_id": job_id, "collection_id": collection_id, "manual_id": manual_id, "params": params}
        ),
    )
    monkeypatch.setattr(
        ingestion.jobs, "set_status", lambda job_id, status, error=None: statuses.append((job_id, status))
    )
    monkeypatch.setattr(ingestion, "_spawn_worker", lambda job_id: spawned.append(job_id))
    ingestion._workers.clear()

    app = FastAPI()
    app.include_router(ingestion.router)
    test_client = TestClient(app)
    test_client.spawned = spawned
    test_client.inserted = inserted
    test_client.statuses = statuses
    return test_client


def _pdf_file():
    return {"file": ("service-manual.pdf", io.BytesIO(b"%PDF-1.7 fake"), "application/pdf")}


REQUIRED_FIELDS = {"manual_id": "hp-manual", "vendor": "HP", "title": "HP Printer Service Manual"}


def test_ingest_api_rejects_half_specified_page_range(client):
    response = client.post(
        "/collections/hp_printer_manual/documents",
        files=_pdf_file(),
        data={**REQUIRED_FIELDS, "page_start": 1},
    )
    assert response.status_code == 422
    assert "together" in response.json()["detail"]
    assert client.spawned == []


def test_ingest_api_passes_every_cli_field_through_to_the_worker(client):
    response = client.post(
        "/collections/tn_grade8_science_tamil/documents",
        files=_pdf_file(),
        data={
            "manual_id": "tn-grade8-science",
            "vendor": "Tamil Nadu Textbook Corporation",
            "title": "TN Grade 8 Science (Tamil Medium)",
            "source_url": "https://example.org/book.pdf",
            "product_model": "2024 edition",
            "page_start": 10,
            "page_end": 60,
        },
    )
    assert response.status_code == 202

    params = client.inserted[0]["params"]
    assert params["manual_id"] == "tn-grade8-science"
    assert params["vendor"] == "Tamil Nadu Textbook Corporation"
    assert params["title"] == "TN Grade 8 Science (Tamil Medium)"
    assert params["source_url"] == "https://example.org/book.pdf"
    assert params["product_model"] == "2024 edition"
    assert (params["page_start"], params["page_end"]) == (10, 60)
    assert params["collection_id"] == "tn_grade8_science_tamil"
    assert client.spawned == [client.inserted[0]["job_id"]]


def test_worker_rebuilds_the_same_ingest_config_the_cli_would_have(client):
    """The API records params; the worker turns them back into an
    `IngestConfig`. Parity has to survive that round trip, not just the form."""
    client.post(
        "/collections/tn_grade8_science_tamil/documents",
        files=_pdf_file(),
        data={**REQUIRED_FIELDS, "source_url": "https://example.org/b.pdf", "page_start": 10, "page_end": 60},
    )
    job = client.inserted[0]
    config = job_runner._config_from(
        {"manual_id": job["manual_id"], "collection_id": job["collection_id"], "params": job["params"]}
    )

    assert config.manual_id == "hp-manual"
    assert config.vendor == "HP"
    assert config.title == "HP Printer Service Manual"
    assert config.source_url == "https://example.org/b.pdf"
    assert config.page_range == (10, 60)
    assert config.collection_id == "tn_grade8_science_tamil"
    assert config.pdf_path.read_bytes() == b"%PDF-1.7 fake"


def test_ingest_api_ingests_the_whole_document_when_no_page_range_is_given(client):
    response = client.post(
        "/collections/hp_printer_manual/documents",
        files=_pdf_file(),
        data=REQUIRED_FIELDS,
    )
    assert response.status_code == 202
    params = client.inserted[0]["params"]
    assert (params["page_start"], params["page_end"]) == (None, None)
    rebuilt = job_runner._config_from(
        {"manual_id": "hp-manual", "collection_id": "hp_printer_manual", "params": params}
    )
    assert rebuilt.page_range is None


def test_ingest_api_rejects_an_inverted_page_range(client):
    response = client.post(
        "/collections/hp_printer_manual/documents",
        files=_pdf_file(),
        data={**REQUIRED_FIELDS, "page_start": 60, "page_end": 10},
    )
    assert response.status_code == 422
    assert client.spawned == []


def test_ingest_api_rejects_a_page_start_past_the_end_of_the_document(client):
    """Otherwise the job succeeds having indexed fewer pages than asked for,
    and turns up days later looking like broken retrieval."""
    response = client.post(
        "/collections/hp_printer_manual/documents",
        files=_pdf_file(),
        data={**REQUIRED_FIELDS, "page_start": 500, "page_end": 600},
    )
    assert response.status_code == 422
    assert "120 pages" in response.json()["detail"]
    assert client.spawned == []


def test_ingest_api_rejects_an_unknown_collection(client):
    response = client.post(
        "/collections/not_a_collection/documents",
        files=_pdf_file(),
        data=REQUIRED_FIELDS,
    )
    assert response.status_code == 404


def test_ingest_api_rejects_a_non_pdf_upload(client):
    response = client.post(
        "/collections/hp_printer_manual/documents",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        data=REQUIRED_FIELDS,
    )
    assert response.status_code == 422


def test_ingest_api_requires_the_fields_the_cli_makes_mandatory(client):
    response = client.post(
        "/collections/hp_printer_manual/documents",
        files=_pdf_file(),
        data={"manual_id": "hp-manual"},
    )
    assert response.status_code == 422


def test_ingest_api_reports_a_content_hash_duplicate_as_skipped_not_done(tmp_path, monkeypatch):
    """run_ingestion() returns silently when the PDF's content hash is already
    in `manuals`, and the page range is not part of that hash -- so
    re-uploading the same file to widen a range ingests nothing. Reporting
    that as a successful job is what makes it invisible."""
    spawned: list[str] = []
    statuses: list[tuple] = []
    monkeypatch.setattr(ingestion, "RAW_PDFS_DIR", tmp_path / "raw_pdfs")
    monkeypatch.setattr(ingestion, "get_connection", lambda: _FakeConnection(fetchone_result=("hp-manual",)))
    monkeypatch.setattr(ingestion, "compute_version_hash", lambda path: "already-ingested")
    monkeypatch.setattr(ingestion, "count_pdf_pages", lambda path: 120)
    monkeypatch.setattr(ingestion.jobs, "ensure_table", lambda: None)
    monkeypatch.setattr(ingestion.jobs, "insert", lambda *_a, **_k: None)
    monkeypatch.setattr(
        ingestion.jobs, "set_status", lambda job_id, status, error=None: statuses.append((job_id, status))
    )
    monkeypatch.setattr(ingestion, "_spawn_worker", lambda job_id: spawned.append(job_id))

    app = FastAPI()
    app.include_router(ingestion.router)
    response = TestClient(app).post(
        "/collections/hp_printer_manual/documents",
        files=_pdf_file(),
        data=REQUIRED_FIELDS,
    )

    assert response.status_code == 202
    assert response.json()["status"] == "skipped"
    assert spawned == [], "a skipped job must not start a worker"
    assert statuses[0][1] == "skipped"


def test_ingest_api_stores_uploads_under_distinct_names(client):
    for _ in range(2):
        client.post("/collections/hp_printer_manual/documents", files=_pdf_file(), data=REQUIRED_FIELDS)
    stored = list(ingestion.RAW_PDFS_DIR.iterdir())
    assert len(stored) == 2, "a second upload of the same filename must not overwrite the first"


def test_ingestion_runs_in_its_own_process_not_the_api_process():
    """The reason this endpoint has this shape. Docling's parse holds the GIL,
    so running it in the API's threadpool starved the event loop and every
    endpoint -- including /health and cancel itself -- timed out for the whole
    parse of a 304-page document."""
    import inspect

    source = inspect.getsource(ingestion._spawn_worker)
    assert "subprocess.Popen" in source
    assert "src.ingestion.job_runner" in source


def test_only_max_concurrent_workers_run_at_once(monkeypatch):
    """A worker is a Docling parse plus RapidOCR on CPU. Uploading a batch of
    documents used to start every one of them immediately and leave all of them
    slower than if they had been queued."""
    import threading

    running = threading.Semaphore(0)
    release = threading.Event()
    started: list[str] = []

    class _BlockingPopen:
        def __init__(self, _argv):
            started.append(_argv[-1])
            running.release()

        def wait(self):
            release.wait(timeout=5)
            return 0

        def poll(self):
            return None if not release.is_set() else 0

    monkeypatch.setattr(ingestion, "MAX_CONCURRENT_WORKERS", 2)
    monkeypatch.setattr(ingestion, "_worker_slots", threading.BoundedSemaphore(2))
    monkeypatch.setattr(ingestion.subprocess, "Popen", _BlockingPopen)
    monkeypatch.setattr(ingestion.jobs, "load", lambda job_id: {"status": "queued"})
    monkeypatch.setattr(ingestion.jobs, "set_status", lambda *a, **k: None)

    for i in range(5):
        ingestion._spawn_worker(f"job-{i}")

    # Two get in; the rest must be waiting, not running.
    assert running.acquire(timeout=5)
    assert running.acquire(timeout=5)
    assert not running.acquire(timeout=0.3), "a third worker started while two were already running"
    assert len(started) == 2

    release.set()
    # The three queued threads have to finish while the fakes above are still
    # installed. Left to drain after teardown they call the real jobs.load(),
    # reach the live database, and have deadlocked against each other there.
    for thread in threading.enumerate():
        if thread.name.startswith("ingestion-job-"):
            thread.join(timeout=5)


def test_a_job_cancelled_while_queued_never_starts_its_worker(monkeypatch):
    """Cancelling a job that has no process yet marks the row directly, since
    there is nothing to signal. Without re-reading that status the queue would
    happily launch it minutes later, once a slot freed."""
    import threading

    spawned: list[str] = []
    monkeypatch.setattr(ingestion.subprocess, "Popen", lambda argv: spawned.append(argv[-1]))
    monkeypatch.setattr(ingestion.jobs, "load", lambda job_id: {"status": "cancelled"})

    ingestion._spawn_worker("job-gone")
    for thread in threading.enumerate():
        if thread.name == "ingestion-job-gone":
            thread.join(timeout=5)

    assert spawned == []


def test_cancel_terminates_the_worker_process(client, monkeypatch):
    worker = _FakeWorker()
    ingestion._workers["job-1"] = worker
    monkeypatch.setattr(
        ingestion.jobs,
        "load",
        lambda job_id: {"collection_id": "hp_printer_manual", "status": "running"},
    )

    response = client.post("/collections/hp_printer_manual/documents/jobs/job-1/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == "cancelling"
    assert worker.terminated


def test_cancelling_a_job_whose_worker_is_gone_clears_the_row_instead_of_leaving_it_running(
    client, monkeypatch
):
    """A container restart takes the worker with it but leaves the row saying
    `running` forever, which is exactly what a hung job looks like."""
    monkeypatch.setattr(
        ingestion.jobs,
        "load",
        lambda job_id: {"collection_id": "hp_printer_manual", "status": "running"},
    )

    response = client.post("/collections/hp_printer_manual/documents/jobs/ghost/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"
    assert ("ghost", "cancelled") in client.statuses


def test_cancel_rejects_a_job_that_already_finished(client, monkeypatch):
    monkeypatch.setattr(
        ingestion.jobs,
        "load",
        lambda job_id: {"collection_id": "hp_printer_manual", "status": "done"},
    )
    assert client.post("/collections/hp_printer_manual/documents/jobs/j/cancel").status_code == 409


def test_reindex_refuses_a_manual_that_was_ingested_outside_the_api(client):
    """`run_ingestion()` skips by content hash, so a reindex that cannot find
    the original PDF and arguments would either do nothing or silently
    re-ingest the whole document instead of the page range it was built with.
    A CLI-ingested manual has no ingestion_jobs row, so say so."""
    response = client.post("/collections/hp_printer_manual/documents/hp-manual/reindex")
    assert response.status_code == 409
    assert "no ingestion job recorded" in response.json()["detail"].lower()
    assert client.spawned == []


def test_delete_document_rejects_a_manual_that_is_not_in_this_collection(client, monkeypatch):
    monkeypatch.setattr(ingestion.jobs, "manual_in_collection", lambda _c, _m: False)
    response = client.delete("/collections/hp_printer_manual/documents/not-here")
    assert response.status_code == 404


def test_delete_and_reindex_reject_an_unknown_collection(client):
    assert client.delete("/collections/nope/documents/x").status_code == 404
    assert client.post("/collections/nope/documents/x/reindex").status_code == 404


def test_a_worker_killed_mid_parse_marks_its_job_failed_instead_of_leaving_it_running(monkeypatch):
    """Found live on the 304-page Tamil textbook: Docling's parse reached
    2.8GB RSS and the Docker VM's OOM killer SIGKILLed the worker. A signalled
    process never runs another line of Python, so it wrote no terminal status,
    and `worker.wait()`'s exit code was being discarded -- the row stayed
    `running` with nothing behind it, `reap_orphans()` only looks at startup,
    and the UI sat on "Parsing pages" forever offering a Cancel with no process
    to signal."""
    import signal
    import threading

    recorded: list[tuple] = []

    class _KilledPopen:
        def __init__(self, _argv):
            pass

        def wait(self):
            return -signal.SIGKILL

    done = threading.Event()

    def _set_status(job_id, status, error=None):
        recorded.append((job_id, status, error))
        done.set()

    # `queued` when the queue checks whether to launch, `running` afterwards --
    # the worker marks itself running as its first act.
    statuses = iter(["queued", "running"])

    monkeypatch.setattr(ingestion.subprocess, "Popen", _KilledPopen)
    monkeypatch.setattr(ingestion.jobs, "load", lambda job_id: {"status": next(statuses, "running")})
    monkeypatch.setattr(ingestion.jobs, "set_status", _set_status)

    ingestion._spawn_worker("job-oom")

    assert done.wait(timeout=5)
    job_id, status, error = recorded[0]
    assert (job_id, status) == ("job-oom", "error")
    assert "ran out of memory" in error


def test_a_worker_that_recorded_its_own_result_is_not_overwritten_when_it_exits(monkeypatch):
    """`run_ingestion()` writes `done`/`error`/`cancelled` itself, and a cancel
    is a SIGTERM the worker handles before exiting -- neither may be clobbered
    by the exit-code check above."""
    import signal
    import threading

    recorded: list[tuple] = []

    class _CancelledPopen:
        def __init__(self, _argv):
            pass

        def wait(self):
            return -signal.SIGTERM

    statuses = iter(["queued", "cancelled"])

    monkeypatch.setattr(ingestion.subprocess, "Popen", _CancelledPopen)
    monkeypatch.setattr(ingestion.jobs, "load", lambda job_id: {"status": next(statuses, "cancelled")})
    monkeypatch.setattr(ingestion.jobs, "set_status", lambda *a: recorded.append(a))

    ingestion._spawn_worker("job-cancelled")

    for thread in threading.enumerate():
        if thread.name == "ingestion-job-cancelled":
            thread.join(timeout=5)
    assert recorded == []


def test_the_worker_cap_accounts_for_memory_not_just_cores(monkeypatch):
    """The cap was derived from `cpu_count() // 2` alone. Measured on the real
    machine that broke: 8 CPUs and 3.83GB given to Docker produced a cap of 4,
    while a single Docling parse of the 304-page textbook grew past 2.8GB and
    was OOM-killed. Four of those never fit."""
    monkeypatch.setattr(ingestion.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(ingestion, "WORKER_MEMORY_BUDGET_BYTES", 2 * 1024**3)

    monkeypatch.setattr(ingestion, "_memory_ceiling_bytes", lambda: int(3.83 * 1024**3))
    assert ingestion._default_worker_count() == 1

    monkeypatch.setattr(ingestion, "_memory_ceiling_bytes", lambda: 32 * 1024**3)
    assert ingestion._default_worker_count() == 4, "memory should never raise the cap above the core limit"

    monkeypatch.setattr(ingestion, "_memory_ceiling_bytes", lambda: 512 * 1024**2)
    assert ingestion._default_worker_count() == 1, "a machine below one budget still has to run one worker"


def test_an_unreadable_memory_ceiling_falls_back_to_the_core_count(monkeypatch):
    monkeypatch.setattr(ingestion.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(ingestion, "_memory_ceiling_bytes", lambda: None)
    assert ingestion._default_worker_count() == 4
