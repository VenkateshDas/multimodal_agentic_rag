"""AgentOS entrypoint. Run with: uv run python -m src.main

One FastAPI app on port 7777 carries three things: an AG-UI endpoint per
collection (the chat transport, protocol-standard so any AG-UI client works),
the ingestion/collection REST routes the Knowledge Base page needs, and
AgentOS's own routes. Mounting the extra routers via `base_app` rather than
running a second service keeps the browser talking to a single origin.
"""

from __future__ import annotations

import logging
import os

from agno.os import AgentOS
from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()

from src.agent.agui_router import build_agui_router  # noqa: E402  (must load .env first)
from src.agent.app import build_agent  # noqa: E402
from src.agent.collections import COLLECTIONS  # noqa: E402
from src.api.collections import router as collections_router  # noqa: E402
from src.api.ingestion import router as ingestion_router  # noqa: E402
from src.api.sessions import router as sessions_router  # noqa: E402
from src.ingestion.jobs import reap_orphans as reap_orphaned_ingestion_jobs  # noqa: E402
from src.db import get_sqlalchemy_url  # noqa: E402

# Any ingestion job still marked running belongs to a process that no longer
# exists -- workers do not survive a restart. Left alone the row says "running"
# forever, which is exactly what a hung job looks like.
try:
    reap_orphaned_ingestion_jobs()
except Exception:  # pragma: no cover - a cold database must not block startup
    logging.getLogger(__name__).warning("Could not reconcile ingestion jobs at startup", exc_info=True)

# One agent per registered collection (src/agent/collections.py) -- each only
# ever searches its own PgVector table, and the frontend's collection switcher
# is just a choice of which /{collection_id}/agui endpoint to POST to.
db_url = get_sqlalchemy_url()
agents = [build_agent(db_url=db_url, collection_id=cid) for cid in COLLECTIONS]

base_app = FastAPI(title="DocuAssist")
base_app.include_router(collections_router)
base_app.include_router(ingestion_router)
base_app.include_router(sessions_router)
for agent, collection_id in zip(agents, COLLECTIONS):
    base_app.include_router(build_agui_router(agent, prefix=f"/{collection_id}"))

# CORS must be configured here and nowhere else: AgentOS.get_app() calls
# update_cors_middleware(), which strips any CORSMiddleware already installed
# on base_app and reinstalls its own.
_frontend_origins = [o.strip() for o in os.environ.get("FRONTEND_ORIGIN", "http://localhost:3000").split(",") if o.strip()]

os_app = AgentOS(agents=agents, base_app=base_app, cors_allowed_origins=_frontend_origins)
app = os_app.get_app()

if __name__ == "__main__":
    # Reload is opt-in, not the default. This module is the container's CMD, and
    # uvicorn's StatReload polls every file under /app -- which includes the
    # uploaded PDFs and exported figure crops in data/. Measured in the running
    # container: the reloader process burned ~65% of a core continuously while
    # the server itself used 0.3%. It is also a hazard now that ingestion runs
    # in child processes: a reload replaces the server and orphans its workers,
    # leaving jobs running with nothing left holding their handles.
    reload = os.environ.get("AGENT_OS_RELOAD", "false").strip().lower() in {"1", "true", "yes"}
    os_app.serve(app="src.main:app", reload=reload)
