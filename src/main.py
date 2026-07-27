"""AgentOS entrypoint (spec section 7). Run with: uv run python -m src.main"""

from __future__ import annotations

from agno.os import AgentOS
from dotenv import load_dotenv

load_dotenv()

from src.agent.app import build_agent  # noqa: E402  (must load .env first)
from src.agent.collections import COLLECTIONS  # noqa: E402
from src.db import get_sqlalchemy_url  # noqa: E402

# One agent per registered collection (src/agent/collections.py) -- each
# only ever searches its own PgVector table, and switching collections in
# the Agent UI is just picking the corresponding agent from its existing
# agent picker, no separate switcher UI needed.
db_url = get_sqlalchemy_url()
agents = [build_agent(db_url=db_url, collection_id=cid) for cid in COLLECTIONS]
os_app = AgentOS(agents=agents)
app = os_app.get_app()

if __name__ == "__main__":
    os_app.serve(app="src.main:app", reload=True)
