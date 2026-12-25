"""Table captions may be emitted as headings by an extraction provider."""
import pytest

from phase1.repair.markdown_patterns import _TABLE_CAPTION
from phase1.repair.structure.layout import PageLayout, SourceText
from phase1.repair.structure.positioned_tables import extraction_table_end, table_from_caption


@pytest.mark.parametrize("label", ["Table 7: Measurements.", "Table 7. Measurements."])
@pytest.mark.parametrize("prefix", ["", "#### "])
def test_source_caption_recovers_grid_after_exact_extraction_binding(label, prefix):
    def row(y, *values):
        return tuple(SourceText(value, [80, 205, 305][i], y, 20, 9)
                     for i, value in enumerate(values))

    layout = PageLayout(792, (
        (SourceText(label, 80, 90, 180, 9),),
        row(108, "Model", "2023", "2024"),
        row(124, "Alpha", "91.2", "94.5"),
        row(135, "Beta", "88.0", "89.1"),
        row(146, "Gamma", "87.0", "89.2"),
    ), ((74, 102, 336), (74, 120, 336), (74, 156, 336)))
    assert _TABLE_CAPTION.match(prefix + label)
    table = table_from_caption(layout, [74, 672, 336, 706])
    assert table is not None
    assert table.headers == ("Model", "2023", "2024")
    assert [[c.text for c in row] for row in table.rows] == [
        ["Alpha", "91.2", "94.5"], ["Beta", "88.0", "89.1"], ["Gamma", "87.0", "89.2"],
    ]
    lines = [prefix + label, "Model 2023 2024", "Alpha 91.2 94.5",
             "Beta 88.0 89.1", "Gamma 87.0 89.2", "Unrelated prose"]
    assert extraction_table_end(lines, 0, table) == 5
    lines[2] = "Alpha 91.2 94.6"
    assert extraction_table_end(lines, 0, table) is None


def test_reference_sentence_is_not_a_table_caption():
    assert not _TABLE_CAPTION.match("Table 7 shows the results.")
    assert not _TABLE_CAPTION.match("#### Table 7.2 explains the results")


def test_unrecoverable_ruled_table_region_is_independently_bounded():
    from phase1.repair.structure.positioned_tables import unresolved_ruled_table_bbox

    def row(y, *values):
        return tuple(SourceText(value, [80, 205, 305][i], y, 20, 9)
                     for i, value in enumerate(values))
    layout = PageLayout(792, (
        (SourceText("Table 7. Grouped measures", 80, 90, 180, 9),),
        row(117, "Model", "Current", "Prior"),
        row(137, "Alpha", "91.2", "94.5"),
        row(148, "Beta", "88.0", "89.1"),
        row(185, "Narrative", "not numeric", "outside"),
    ), ((74, 110, 336), (74, 130, 336), (74, 165, 336)))
    box = (80, 692, 260, 702)
    assert unresolved_ruled_table_bbox(layout, box) == (74, 627, 336, 682)
    # With only one data baseline, no defensible table extent can be claimed.
    ambiguous = PageLayout(792, layout.rows[:3], layout.horizontal_rules)
    assert unresolved_ruled_table_bbox(ambiguous, box) is None
