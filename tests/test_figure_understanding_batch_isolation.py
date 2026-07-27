"""Regression test for `understand_figures_batch` (src/ingestion/figure_prompt.py).

Found against a real ingestion run: a 304-page textbook with hundreds of
decorative icon "figures" (bullet-point icons, QR codes) made it near
certain that at least one image would get an unparseable/empty VLM
response even after retries. Before this fix, `asyncio.gather()` let that
one failure raise past every other in-flight call, discarding hours of
already-successful figure understanding along with it. Each figure's
failure must be isolated to just that figure.
"""

from __future__ import annotations

from PIL import Image

from src.ingestion.figure_prompt import FALLBACK_DESCRIPTION, understand_figures_batch


def test_one_unparseable_figure_does_not_discard_the_others_results(monkeypatch):
    async def fake_understand_figure(client, image, caption, step_text):
        if caption == "bad":
            raise ValueError("Empty completion content")
        return f"ok:{caption}"

    monkeypatch.setattr("src.ingestion.figure_prompt.understand_figure", fake_understand_figure)
    monkeypatch.setattr("src.ingestion.figure_prompt._client", lambda: object())

    blank = Image.new("RGB", (2, 2))
    results = __import__("asyncio").run(
        understand_figures_batch([(blank, "good-1", ""), (blank, "bad", ""), (blank, "good-2", "")])
    )

    assert results[0] == "ok:good-1"
    assert results[1].overall_description == FALLBACK_DESCRIPTION
    assert results[2] == "ok:good-2"
