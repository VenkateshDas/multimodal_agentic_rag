"""Regression test: found live running the phase 2 eval scenarios --
`search_manual` is often called multiple times in one agent run (once per
retrieval the model performs), and Agno concatenates every call's
ToolResult.images onto RunOutput.images with no cross-call dedup. A 3-step
procedure citing 3 figures across 6 searches ended up attaching the same 3
images up to 6 times each. `_dedupe_images` (src/agent/app.py) must collapse
to one image per figure id, preserving first-seen order.
"""

from __future__ import annotations

from agno.media import Image
from agno.run.agent import RunOutput

from src.agent.app import _dedupe_images


def test_dedupe_images_collapses_repeated_figure_ids_across_tool_calls():
    images = [
        Image(url="http://x/1-12.png", id="m1:fig-1-12"),
        Image(url="http://x/1-13.png", id="m1:fig-1-13"),
        Image(url="http://x/1-12.png", id="m1:fig-1-12"),
        Image(url="http://x/1-14.png", id="m1:fig-1-14"),
        Image(url="http://x/1-12.png", id="m1:fig-1-12"),
    ]
    run_output = RunOutput(content="answer", images=images)

    _dedupe_images(run_output)

    assert [img.id for img in run_output.images] == ["m1:fig-1-12", "m1:fig-1-13", "m1:fig-1-14"]


def test_dedupe_images_is_a_noop_when_no_images_attached():
    run_output = RunOutput(content="answer", images=None)
    _dedupe_images(run_output)
    assert run_output.images is None
