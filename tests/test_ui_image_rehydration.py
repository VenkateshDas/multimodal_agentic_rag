"""Regression test for `_attach_ui_image_urls` (src/agent/app.py).

search_manual attaches images as raw bytes (Image.content), not a URL, so
they can be sent inline to the vision-capable reasoning model without an
external provider having to fetch a localhost-only MinIO URL server-side
(found live: Google AI Studio's "Cannot fetch from private/localhost URLs").
Before the run output reaches the Agent UI, which needs a real fetchable
`url` (Images.tsx), `_attach_ui_image_urls` must swap each content-bytes
image for a freshly presigned MinIO URL.
"""

from __future__ import annotations

from agno.media import Image
from agno.run.agent import RunOutput

from src.agent.app import _attach_ui_image_urls
from src.agent.tools import FigureRecord


def test_attach_ui_image_urls_replaces_content_bytes_with_presigned_url(monkeypatch):
    run_output = RunOutput(content="answer", images=[Image(content=b"raw-bytes", id="m1:fig-1-12")])

    monkeypatch.setattr(
        "src.agent.app.get_figure_by_id",
        lambda figure_id: FigureRecord(figure_id=figure_id, crop_object_key="crops/m1/1-12.png"),
    )
    monkeypatch.setattr(
        "src.agent.app.presign_crop_url",
        lambda key, expires_in=3600: f"http://localhost:9000/{key}?signed=1",
    )

    _attach_ui_image_urls(run_output)

    assert len(run_output.images) == 1
    img = run_output.images[0]
    assert img.id == "m1:fig-1-12"
    assert img.url == "http://localhost:9000/crops/m1/1-12.png?signed=1"
    assert img.content is None


def test_attach_ui_image_urls_drops_image_when_figure_lookup_fails(monkeypatch):
    run_output = RunOutput(content="answer", images=[Image(content=b"raw-bytes", id="m1:fig-missing")])
    monkeypatch.setattr("src.agent.app.get_figure_by_id", lambda figure_id: None)

    _attach_ui_image_urls(run_output)

    assert run_output.images is None


def test_attach_ui_image_urls_is_a_noop_when_no_images_attached():
    run_output = RunOutput(content="answer", images=None)
    _attach_ui_image_urls(run_output)
    assert run_output.images is None
