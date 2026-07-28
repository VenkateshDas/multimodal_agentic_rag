"""Regression tests for ingestion progress reporting and cancellation.

A 100-page document takes ~12 minutes, which is long enough that "is it stuck
or is it working" is a real question and "I picked the wrong page range" is an
expensive mistake. These guard the two things that make either answerable:
every step reports itself, and a cancel is actually observed.
"""

from __future__ import annotations

import asyncio

import pytest

from src.ingestion import figure_prompt
from src.ingestion.load import INGESTION_STEPS, IngestionCancelled, run_ingestion


def test_every_declared_step_is_reported_in_order(monkeypatch, tmp_path):
    """`INGESTION_STEPS` is what the UI renders as "step 4 of 10". If a step is
    added to the pipeline and not to the tuple (or vice versa) the reported
    position silently describes the wrong work."""
    seen: list[dict] = []
    _stub_pipeline(monkeypatch, tmp_path)

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    run_ingestion(_config(pdf), on_progress=seen.append)

    reported = [frame["step"] for frame in seen]
    assert reported[0] == INGESTION_STEPS[0]
    # Every step appears, and never out of order.
    indices = [frame["step_index"] for frame in seen]
    assert indices == sorted(indices)
    assert set(reported) == set(INGESTION_STEPS)
    assert {frame["step_count"] for frame in seen} == {len(INGESTION_STEPS)}


def test_cancel_stops_the_pipeline_instead_of_finishing_the_document(monkeypatch, tmp_path):
    _stub_pipeline(monkeypatch, tmp_path)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7")

    seen: list[dict] = []

    with pytest.raises(IngestionCancelled):
        run_ingestion(
            _config(pdf),
            on_progress=seen.append,
            # Cancel as soon as parsing is announced.
            should_cancel=lambda: any(f["step"] == INGESTION_STEPS[1] for f in seen),
        )

    assert [f["step"] for f in seen] == list(INGESTION_STEPS[:2])


def test_cli_still_runs_without_progress_or_cancel_callbacks(monkeypatch, tmp_path):
    """`python -m src.ingestion.load` passes neither -- the defaults must keep
    the CLI's behaviour exactly."""
    _stub_pipeline(monkeypatch, tmp_path)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    run_ingestion(_config(pdf))


def test_figure_understanding_reports_each_figure_as_it_completes(monkeypatch):
    """The longest step on a figure-heavy document. Without per-figure
    reporting the UI sits on "step 3 of 10" for most of the run."""
    _stub_vlm(monkeypatch)
    done: list[int] = []
    results = asyncio.run(
        figure_prompt.understand_figures_batch(
            [(None, "a", "x"), (None, "b", "y"), (None, "c", "z")],
            on_done=done.append,
        )
    )
    assert len(results) == 3
    assert done == [1, 2, 3]


def test_figure_understanding_stops_starting_new_figures_once_cancelled(monkeypatch):
    started = _stub_vlm(monkeypatch)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            figure_prompt.understand_figures_batch(
                [(None, f"fig-{i}", "") for i in range(20)],
                should_cancel=lambda: True,
            )
        )

    assert started == [], "no figure should be paid for after a cancel"


# --- helpers ---------------------------------------------------------------


def _stub_vlm(monkeypatch) -> list[str]:
    """No OpenRouter client, no network. Returns the captions actually sent."""
    started: list[str] = []

    async def _fake_understand(_client, _image, caption, _step_text):
        started.append(caption)
        return figure_prompt._fallback_understanding()

    monkeypatch.setattr(figure_prompt, "_client", lambda: object())
    monkeypatch.setattr(figure_prompt, "understand_figure", _fake_understand)
    return started


def _config(pdf, collection_id: str = "hp_printer_manual"):
    from src.ingestion.load import IngestConfig

    return IngestConfig(pdf_path=pdf, manual_id="m1", vendor="v", title="t", collection_id=collection_id)


class _FakeCursor:
    def execute(self, *_args, **_kwargs):
        pass

    def fetchone(self):
        return None

    def fetchall(self):
        return []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeConnection:
    def cursor(self):
        return _FakeCursor()

    def commit(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeVectorDb:
    embedder = None

    def create(self):
        pass

    def upsert(self, **_kwargs):
        pass


def _stub_pipeline(monkeypatch, tmp_path):
    """Everything that talks to Docling, OpenRouter, MinIO or Postgres."""
    from src.ingestion import load

    monkeypatch.setattr(load, "init_schema", lambda: None)
    monkeypatch.setattr(load, "get_connection", lambda: _FakeConnection())
    monkeypatch.setattr(load, "compute_version_hash", lambda _p: "hash")
    monkeypatch.setattr(load, "_manual_already_ingested", lambda _c, _h: False)
    monkeypatch.setattr(load, "parse_pdf", lambda _p: object())
    monkeypatch.setattr(load, "extract_blocks", lambda _d: [])
    monkeypatch.setattr(load, "get_object_store_client", lambda: object())
    monkeypatch.setattr(load, "ensure_bucket_exists", lambda _c: None)
    monkeypatch.setattr(load, "_upload_crops_concurrently", lambda *_a: [])
    monkeypatch.setattr(load, "embed_figure_images_batch", lambda _i: [])
    monkeypatch.setattr(load, "get_vector_db", lambda **_k: _FakeVectorDb())
    monkeypatch.setattr(load, "_batch_embed_texts", lambda _e, texts: [None] * len(texts))
    monkeypatch.setattr(load, "optimize_indexes", lambda *_a: None)
    monkeypatch.setattr(load, "CROPS_DIR", tmp_path / "crops")


def test_ingestion_builds_the_search_indexes_for_the_collections_own_language(monkeypatch, tmp_path):
    """Without this call `ai.manual_chunks` has no HNSW and no GIN index, and
    every search is a sequential scan -- measured at 1700 ms against 100k rows
    versus 5.3 ms indexed. The language has to be the collection's own, because
    the GIN index bakes it into its expression and a query asking for `tamil`
    cannot use an index built for `english`."""
    from src.ingestion import load

    _stub_pipeline(monkeypatch, tmp_path)
    built: list[tuple] = []
    monkeypatch.setattr(load, "optimize_indexes", lambda table, language: built.append((table, language)))

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    run_ingestion(_config(pdf, collection_id="tn_grade8_science_tamil"))

    assert built == [("tn_grade8_science_tamil_chunks", "tamil")]


def test_a_failed_index_build_does_not_fail_an_otherwise_complete_ingestion(monkeypatch, tmp_path):
    """The documents are committed before the indexes are built. An index that
    cannot be built means slow retrieval, not lost data, and reporting a
    12-minute ingestion as failed over it would send the user round again."""
    from src.ingestion import load

    _stub_pipeline(monkeypatch, tmp_path)

    def _explode(*_args):
        raise RuntimeError("could not obtain a lock")

    monkeypatch.setattr(load, "optimize_indexes", _explode)

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    run_ingestion(_config(pdf))


def test_page_count_is_recorded_so_partial_indexing_is_visible(monkeypatch, tmp_path):
    """A 30-page extract fully indexed and an 865-page manual cut off at page
    100 both produce "N sections". Recording the source PDF's real length is
    what lets the UI (and the user) tell them apart -- reported as a retrieval
    bug once already."""
    from src.ingestion import load

    _stub_pipeline(monkeypatch, tmp_path)
    monkeypatch.setattr(load, "count_pdf_pages", lambda _p: 865)

    inserted: list[tuple] = []

    class _RecordingCursor(_FakeCursor):
        def execute(self, statement, params=None):
            if "INSERT INTO manuals" in str(statement):
                inserted.append(params)

    class _RecordingConnection(_FakeConnection):
        def cursor(self):
            return _RecordingCursor()

    monkeypatch.setattr(load, "get_connection", lambda: _RecordingConnection())

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.7")
    run_ingestion(_config(pdf))

    assert inserted, "the manuals row must be written"
    assert inserted[0][-1] == 865, "page_count is the last INSERT parameter"


def test_page_count_failure_never_fails_an_ingestion(tmp_path):
    """Best-effort by design: a page count is not worth losing a 12-minute
    parse over."""
    from src.ingestion.parse import count_pdf_pages

    assert count_pdf_pages(tmp_path / "does-not-exist.pdf") is None
    not_a_pdf = tmp_path / "notes.txt"
    not_a_pdf.write_text("hello")
    assert count_pdf_pages(not_a_pdf) is None
