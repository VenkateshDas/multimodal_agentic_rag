"""HTTP routes that are not the agent itself: the collection registry and the
ingestion pipeline. Mounted onto the same FastAPI app AgentOS serves
(src/main.py), so the browser only ever talks to one origin/port."""
