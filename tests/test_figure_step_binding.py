"""Regression test for `_figure_number_for_step` (src/ingestion/load.py).

Found against the real manual: the fuser-removal sequence has figures
1-12/1-13/1-14 across 3 steps. Figure 1-12 had one stray callout whose
`matches_step` pointed at step 3 (not its own step), which used to make a
naive "first figure with any matching callout" search wrongly bind step 3
to figure 1-12 instead of 1-14 (which has both its callouts agreeing on
step 3). The scored/best-match version must resolve this correctly.
"""

from PIL import Image

from src.ingestion.chunking import Section
from src.ingestion.figure_prompt import FigureUnderstanding
from src.ingestion.load import _figure_number_for_step
from src.ingestion.parse import FigureCrop


def _understanding(callouts: list[dict]) -> FigureUnderstanding:
    return FigureUnderstanding(
        diagram_type="step_illustration",
        callouts=callouts,
        overall_description="",
        warnings_depicted=None,
    )


def test_prefers_figure_with_more_agreeing_callouts_over_first_match():
    section = Section(index=0, title="Remove the fuser", heading_level=1, parent_index=None, figure_numbers=["1-12", "1-13", "1-14"])
    blank = FigureCrop(figure_number="x", page_number=44, caption="", image=Image.new("RGB", (2, 2)))

    figure_understandings = {
        "1-12": (blank, _understanding([{"callout_number": "1", "matches_step": "2"}, {"callout_number": "2", "matches_step": "3"}])),
        "1-13": (blank, _understanding([{"callout_number": "1", "matches_step": "2"}, {"callout_number": "2", "matches_step": "2"}])),
        "1-14": (blank, _understanding([{"callout_number": "1", "matches_step": "3"}, {"callout_number": "2", "matches_step": "3"}])),
    }

    assert _figure_number_for_step(section, 2, figure_understandings) == "1-13"
    assert _figure_number_for_step(section, 3, figure_understandings) == "1-14"


def test_returns_none_when_no_figure_matches():
    section = Section(index=1, title="Some other procedure", heading_level=1, parent_index=None, figure_numbers=["9-1"])
    blank = FigureCrop(figure_number="x", page_number=1, caption="", image=Image.new("RGB", (2, 2)))
    figure_understandings = {
        "9-1": (blank, _understanding([{"callout_number": "1", "matches_step": None}])),
    }

    assert _figure_number_for_step(section, 1, figure_understandings) is None
