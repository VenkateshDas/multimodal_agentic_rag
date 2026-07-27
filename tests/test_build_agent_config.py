"""Regression test for build_agent()'s send_media_to_model wiring, which
must track whether REASONING_MODEL_ID actually has a vision endpoint.

GLM-5.2 (the original reasoning model here) had no vision endpoint on
OpenRouter, and Agno's default send_media_to_model=True re-injects any
tool-returned image as a follow-up multimodal user message -- which failed
the whole run with "No endpoints found that support image input" the
moment `search_manual` attached a figure crop (found live running the phase
2 eval scenarios). That forced send_media_to_model=False.

Switched to google/gemini-3.6-flash, which does have a vision endpoint on
OpenRouter (confirmed live), so send_media_to_model=True again -- the
reasoning model can now actually see the grounded figure images, not just
cite them. If REASONING_MODEL_ID ever changes to another vision-incapable
model, this flag needs to flip back to False.
"""

from __future__ import annotations

from src.agent.app import build_agent


def test_build_agent_sends_media_to_vision_capable_reasoning_model():
    agent = build_agent(db_url="postgresql+psycopg://x:x@localhost:5432/x")
    assert agent.send_media_to_model is True
