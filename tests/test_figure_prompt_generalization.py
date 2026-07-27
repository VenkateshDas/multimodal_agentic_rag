"""Regression tests for the figure-understanding prompt/schema generalization
(src/ingestion/figure_prompt.py).

Found live against a real Tamil-medium Grade-8 science textbook: the prompt
was written entirely around HP-manual-shaped callout diagrams ("numbered
circular callout markers... handles, screws, connectors") tied to adjacent
numbered procedure steps. A textbook figure (a labeled diagram, a chart, a
photograph) has neither, so the model correctly returned empty callouts --
but `overall_description`, the only text that gets embedded/searched for
that figure, came out thin because the prompt never asked for anything else.
These tests guard the fix: the prompt must not assume a callout diagram by
default, and the schema/rendering must carry real content (transcribed
labels) for non-procedural figure types too.
"""

from __future__ import annotations

from src.ingestion.figure_prompt import PROMPT_TEMPLATE, FigureUnderstanding, _parse_response


def test_prompt_does_not_assume_the_figure_is_a_callout_procedure_diagram():
    assert "conceptual" in PROMPT_TEMPLATE.lower() or "conceptual_diagram" in PROMPT_TEMPLATE
    assert "chart_or_graph" in PROMPT_TEMPLATE
    assert "do not assume it is a callout" in PROMPT_TEMPLATE.lower()


def test_prompt_allows_empty_callouts_and_null_matches_step_explicitly():
    # The original prompt only said "only report callouts you can see" --
    # correct but not explicit that a figure with none is expected/normal,
    # which matters because "matches_step" was previously framed as if a
    # numbered-step context always exists.
    assert "empty callouts list is correct and expected" in PROMPT_TEMPLATE.lower()
    assert "no numbered steps at all" in PROMPT_TEMPLATE.lower()


def test_parse_response_reads_labels_transcribed_field():
    raw = """
    {
      "diagram_type": "conceptual_diagram",
      "callouts": [],
      "labels_transcribed": ["Xylem", "Phloem", "Cell wall"],
      "overall_description": "A labeled cross-section of a plant stem showing xylem and phloem tissue.",
      "warnings_depicted": null
    }
    """
    understanding = _parse_response(raw)
    assert understanding.labels_transcribed == ["Xylem", "Phloem", "Cell wall"]


def test_parse_response_defaults_labels_transcribed_to_empty_list_when_absent():
    raw = '{"diagram_type": "photograph", "callouts": [], "overall_description": "x", "warnings_depicted": null}'
    understanding = _parse_response(raw)
    assert understanding.labels_transcribed == []


def test_vlm_description_text_includes_transcribed_labels_for_a_non_callout_figure():
    # This is the exact failure mode: a conceptual diagram with real
    # in-image text but zero callout markers used to render down to just
    # `overall_description`, discarding the labels entirely from what gets
    # embedded/searched.
    understanding = FigureUnderstanding(
        diagram_type="chart_or_graph",
        callouts=[],
        overall_description="A bar graph comparing average rainfall across four seasons.",
        warnings_depicted=None,
        labels_transcribed=["Rainfall (mm)", "Winter", "Summer", "Monsoon", "Autumn"],
    )

    text = understanding.as_vlm_description_text()

    assert "average rainfall across four seasons" in text
    assert "Rainfall (mm)" in text
    assert "Monsoon" in text


def test_vlm_description_text_still_renders_callouts_for_a_procedure_diagram():
    # Non-regression: the original callout-diagram rendering path must be
    # untouched by the generalization.
    understanding = FigureUnderstanding(
        diagram_type="step_illustration",
        callouts=[{"callout_number": "1", "points_to": "left fuser handle", "action_shown": "rotate inward", "matches_step": "2"}],
        overall_description="The fuser assembly with two release handles.",
        warnings_depicted=None,
    )

    text = understanding.as_vlm_description_text()

    assert "Callout 1: points to left fuser handle, action: rotate inward (matches step 2)." in text
