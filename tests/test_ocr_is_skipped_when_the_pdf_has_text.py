"""Regression tests for skipping OCR on a PDF that already carries text.

The real failure: ingesting the 304-page Tamil textbook logged "RapidOCR
returned empty result!" once per bitmap region for the whole document.
Docling's `auto` OCR engine selects RapidOCR, which loads the `ch_PP-OCRv4_*`
models -- Chinese and English, no Tamil in the recognition dictionary -- so it
could never read a Tamil glyph. Meanwhile the text was coming from the
pypdfium2 text layer all along. Measured over the first 100 pages in the
container: identical Tamil character counts (195,504 with OCR and without) for
44% more parse time (348s against 196s).
"""

from __future__ import annotations

from src.ingestion import parse


class _FakePage:
    def __init__(self, text: str):
        self._text = text

    def get_textpage(self):
        return self

    def get_text_bounded(self) -> str:
        return self._text


class _FakePdf:
    def __init__(self, pages):
        self._pages = pages

    def __len__(self):
        return len(self._pages)

    def __getitem__(self, index):
        return self._pages[index]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_pdf(monkeypatch, pages):
    import sys
    import types

    module = types.ModuleType("pypdfium2")
    module.PdfDocument = lambda _path: _FakePdf(pages)
    monkeypatch.setitem(sys.modules, "pypdfium2", module)


def test_a_born_digital_tamil_pdf_turns_ocr_off(monkeypatch, tmp_path):
    """Body pages of this textbook carry 2500-3100 extractable characters."""
    _patch_pdf(monkeypatch, [_FakePage("அ" * 2800) for _ in range(304)])
    assert parse.has_text_layer(tmp_path / "book.pdf") is True


def test_a_scanned_pdf_leaves_ocr_on(monkeypatch, tmp_path):
    """No text layer means OCR is the only way to read the page at all, so the
    saving must never be taken there."""
    _patch_pdf(monkeypatch, [_FakePage("") for _ in range(50)])
    assert parse.has_text_layer(tmp_path / "scan.pdf") is False


def test_a_few_full_page_figures_do_not_turn_ocr_back_on(monkeypatch, tmp_path):
    """Chapter-opener plates extract near zero characters. The decision is an
    average over sampled pages precisely so a handful of them cannot flip a
    born-digital document back to OCR."""
    pages = [_FakePage("அ" * 2800) for _ in range(90)] + [_FakePage("") for _ in range(10)]
    _patch_pdf(monkeypatch, pages)
    assert parse.has_text_layer(tmp_path / "book.pdf") is True


def test_an_unreadable_pdf_keeps_the_old_behaviour_of_running_ocr(monkeypatch, tmp_path):
    import sys
    import types

    module = types.ModuleType("pypdfium2")

    def _boom(_path):
        raise RuntimeError("cannot open")

    module.PdfDocument = _boom
    monkeypatch.setitem(sys.modules, "pypdfium2", module)
    assert parse.has_text_layer(tmp_path / "broken.pdf") is False


def test_build_converter_passes_the_ocr_decision_through_to_docling():
    """The decision is worthless if it stops at this function's signature."""
    from docling.datamodel.base_models import InputFormat

    for do_ocr in (True, False):
        converter = parse.build_converter(do_ocr=do_ocr)
        assert converter.format_to_options[InputFormat.PDF].pipeline_options.do_ocr is do_ocr
