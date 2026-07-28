"""Runs one ingestion job, in its own process.

    python -m src.ingestion.job_runner <job_id>

**Why a process and not a thread.** This used to run via
`BackgroundTasks -> run_in_threadpool` inside the API process. Docling's parse
(plus RapidOCR on CPU) is heavy Python work that holds the GIL, so a
304-page document starved the event loop completely: every endpoint, including
`/health` and the cancel endpoint itself, timed out for the whole parse. The
UI showed "Loading…" and the cancel button could not even be served. A
separate process has its own GIL, so the API stays responsive no matter how
large the document is.

It also makes cancellation real. Cancellation used to be cooperative and
checked between pipeline steps, which cannot interrupt `convert()` -- the
single longest step, and exactly the one you want to escape from on a big
document. SIGTERM stops this process wherever it is.

Killing mid-run leaves nothing half-written: every Postgres write happens in
one transaction near the end of `run_ingestion()`, so a job that dies before
that point simply never existed. Figure crops already uploaded to MinIO stay,
keyed by manual_id/figure_number, so a later run overwrites them.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import traceback
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from src.ingestion import jobs  # noqa: E402  (must load .env first)
from src.ingestion.load import IngestConfig, run_ingestion  # noqa: E402

logger = logging.getLogger(__name__)


def _install_cancel_handler(job_id: str) -> None:
    def _on_sigterm(_signum, _frame):
        # Record the outcome, then leave immediately. `os._exit` skips
        # interpreter cleanup on purpose: there is nothing to flush (the status
        # write below has already committed) and atexit handlers inside
        # Docling/torch can take seconds we have just been asked not to spend.
        try:
            jobs.set_status(job_id, "cancelled", "Cancelled before the document was written.")
        finally:
            os._exit(143)

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)


def _config_from(job: dict) -> IngestConfig:
    params = job["params"]
    page_start, page_end = params.get("page_start"), params.get("page_end")
    return IngestConfig(
        pdf_path=Path(params["stored_path"]),
        manual_id=job["manual_id"],
        vendor=params.get("vendor") or "",
        title=params.get("title") or job["manual_id"],
        source_url=params.get("source_url"),
        product_model=params.get("product_model"),
        page_range=(page_start, page_end) if page_start and page_end else None,
        collection_id=job["collection_id"],
    )


def main(job_id: str) -> int:
    logging.basicConfig(level=logging.INFO)
    job = jobs.load(job_id)
    if job is None:
        logger.error("No ingestion job %s", job_id)
        return 1

    _install_cancel_handler(job_id)
    jobs.set_status(job_id, "running")

    try:
        config = _config_from(job)
        if job["params"].get("reindex"):
            # Must happen here rather than when the job was enqueued:
            # `run_ingestion()` returns immediately when the PDF's content hash
            # is still in `manuals`, so a reindex that had not cleared the old
            # rows first would report success having done nothing.
            jobs.delete_manual(job["collection_id"], job["manual_id"])
        run_ingestion(config, on_progress=jobs.progress_reporter(job_id))
    except Exception:
        # The whole traceback, not just str(exc): a Docling/OpenRouter failure
        # halfway through an 800-page parse is not diagnosable from its message
        # alone, and the alternative is asking the user to read container logs.
        logger.exception("Ingestion job %s failed", job_id)
        jobs.set_status(job_id, "error", traceback.format_exc())
        return 1

    jobs.set_status(job_id, "done")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m src.ingestion.job_runner <job_id>", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
