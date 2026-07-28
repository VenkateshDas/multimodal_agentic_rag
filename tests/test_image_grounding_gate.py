"""Regression tests for the image-grounding gate (src/agent/verification.py
`verify_image_grounding`, spec docs/phase2_reranking_and_grounded_images_spec.md
section 7.3/12) -- the image-answer equivalent of `test_citation_gate.py`."""

from __future__ import annotations

from agno.media import Image
from agno.run.agent import RunOutput

from src.agent.verification import extract_figure_numbers_from_citation_block, verify_image_grounding


def _run_with(content: str, images=None) -> RunOutput:
    return RunOutput(content=content, images=images)


def test_verify_image_grounding_passes_when_no_images_attached():
    assert verify_image_grounding(_run_with("Some answer with no images.")) is True


def test_verify_image_grounding_passes_when_attached_image_matches_cited_figure():
    answer = "Rotate the handles.\n\nManual: HP Printer Service Manual, Steps 1-3. [FIG:1-12]"
    images = [Image(url="http://localhost:9000/crops/m1/1-12.png", id="m1:fig-1-12")]
    assert verify_image_grounding(_run_with(answer, images)) is True


def test_verify_image_grounding_rejects_image_not_matching_cited_figure_number():
    """The core anti-hallucination check: an image for a DIFFERENT figure
    than the one actually cited must fail the gate."""
    answer = "Rotate the handles.\n\nManual: HP Printer Service Manual, Steps 1-3. [FIG:1-14]"
    images = [Image(url="http://localhost:9000/crops/m1/1-12.png", id="m1:fig-1-12")]
    assert verify_image_grounding(_run_with(answer, images)) is False


def test_verify_image_grounding_passes_for_a_non_english_answer():
    """The whole point of `[FIG:<id>]` over the word "Figure": a model
    answering in Tamil (or any other language) has no reason to translate a
    bracket marker it was told never to translate, unlike an English word
    embedded in prose."""
    answer = "விரிவடைதல் பற்றிய விளக்கம்.\n\nபாடநூல்: 8ஆம் வகுப்பு அறிவியல், பக்கம் 41. [FIG:p41-5]"
    images = [Image(url="http://localhost:9000/crops/m1/p41-5.png", id="m1:fig-p41-5")]
    assert verify_image_grounding(_run_with(answer, images)) is True


def test_verify_image_grounding_accepts_a_marker_whose_closing_bracket_the_model_dropped():
    """Found live: when the marker is the last thing in the answer the model
    often stops without writing "]" (32 of 174 stored answers containing a
    marker). The figure was retrieved correctly and cited correctly, and the
    grounding gate stripped it anyway -- the answer rendered with no image."""
    answer = (
        "The M855 has four stacked trays.\n\n"
        "Manual: HP Printer Service Manual, page 1, Repair Manual overview. [FIG:p1-2"
    )
    images = [Image(url="http://localhost:9000/crops/m1/p1-2.png", id="m1:fig-p1-2")]
    assert verify_image_grounding(_run_with(answer, images)) is True


def test_extract_figure_numbers_from_citation_block_ignores_step_and_page_numbers():
    content = "Manual: HP Printer Service Manual, Page 44, Steps 1-3. [FIG:1-12]"
    assert extract_figure_numbers_from_citation_block(content) == {"1-12"}


def test_extract_figure_numbers_still_rejects_a_different_figure_when_the_bracket_is_missing():
    """Tolerating the missing bracket must not tolerate the wrong figure."""
    content = "Manual: HP Printer Service Manual, page 1. [FIG:p1-2"
    assert extract_figure_numbers_from_citation_block(content) == {"p1-2"}
    images = [Image(url="http://localhost:9000/crops/m1/p9-9.png", id="m1:fig-p9-9")]
    assert verify_image_grounding(_run_with(content, images)) is False
