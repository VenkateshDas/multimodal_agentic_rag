"""Regression test for `_merge_tables_by_number` (src/ingestion/load.py).

Found against the real manual: "Table 1-1 Supported paper sizes for the
input trays and duplexer" spans a page break and is emitted by Docling as
two separate TableItems sharing the same caption/table number (page 30 and
page 31 "(continued)"). A plain dict comprehension keyed by table_number
silently kept only the last occurrence, discarding page 30's rows entirely
-- the same class of bug as the missing-figure-caption case, just at the
table level.
"""

from src.ingestion.load import _merge_tables_by_number
from src.ingestion.parse import DocBlock, TableBlock


def _table_block(number: str, page: int, markdown: str, caption: str = "") -> DocBlock:
    return DocBlock(kind="table", page_number=page, table=TableBlock(table_number=number, page_number=page, caption=caption, markdown=markdown))


def test_merges_table_continuation_across_pages_instead_of_discarding_earlier_rows():
    blocks = [
        _table_block("1-1", 30, "| Letter | 279 x 216 mm |", caption="Table 1-1 Supported paper sizes"),
        _table_block("1-1", 31, "| Legal | 356 x 216 mm |", caption="Table 1-1 Supported paper sizes (continued)"),
    ]

    merged = _merge_tables_by_number(blocks)

    assert set(merged.keys()) == {"1-1"}
    assert "Letter" in merged["1-1"].markdown
    assert "Legal" in merged["1-1"].markdown
    assert merged["1-1"].caption == "Table 1-1 Supported paper sizes"


def test_leaves_distinct_table_numbers_untouched():
    blocks = [
        _table_block("1-1", 30, "| Letter |"),
        _table_block("1-2", 32, "| Cardstock |"),
    ]

    merged = _merge_tables_by_number(blocks)

    assert merged["1-1"].markdown == "| Letter |"
    assert merged["1-2"].markdown == "| Cardstock |"
