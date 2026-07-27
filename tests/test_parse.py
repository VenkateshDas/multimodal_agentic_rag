"""Regression test for the missing-middle-figure interpolation heuristic
(src/ingestion/parse.py `_interpolate_missing_figure_numbers`).

Found against the real manual: page 44 has the 3-panel fuser-removal
sequence (Figures 1-12, 1-13, 1-14), but Docling only attached distinct
"Figure N-M" captions to the first and third panel -- the middle panel
(the "rotate the two blue handles" step) fell back to a placeholder name
and its correct callout->step binding would otherwise be silently lost.
"""

from PIL import Image

from src.ingestion.parse import DocBlock, FigureCrop, _interpolate_missing_figure_numbers


def _fig_block(number: str, page: int = 44) -> DocBlock:
    return DocBlock(
        kind="figure",
        page_number=page,
        figure=FigureCrop(figure_number=number, page_number=page, caption="", image=Image.new("RGB", (4, 4))),
    )


def test_interpolates_missing_middle_figure_number():
    blocks = [_fig_block("p44-1"), _fig_block("1-12"), _fig_block("p44-3"), _fig_block("1-14")]

    _interpolate_missing_figure_numbers(blocks)

    assert [b.figure.figure_number for b in blocks] == ["p44-1", "1-12", "1-13", "1-14"]


def test_does_not_touch_non_adjacent_or_non_sequential_placeholders():
    blocks = [_fig_block("1-1", page=10), _fig_block("p10-2", page=10), _fig_block("2-5", page=10)]  # different chapter, gap != 2

    _interpolate_missing_figure_numbers(blocks)

    assert [b.figure.figure_number for b in blocks] == ["1-1", "p10-2", "2-5"]
