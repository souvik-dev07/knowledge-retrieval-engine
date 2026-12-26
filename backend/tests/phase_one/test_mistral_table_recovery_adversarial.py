"""Adversarial & positive-control tests for dense numeric and 2-col multiline text table recovery."""

from phase1.repair.contracts import RepairPatch
from phase1.repair.structure.caption_tables import (
    _dense_aligned_table_above_caption,
    _multiline_text_table_above_caption,
)
from phase1.repair.structure.layout import PageLayout, SourceText
from phase1.repair.verification import verify_source_patch


def _row(y: float, spans: list[tuple[float, str, float]]) -> tuple[SourceText, ...]:
    return tuple(SourceText(text, x, y, w, 10.0) for x, text, w in spans)


def _layout(rows: list[tuple[SourceText, ...]], height: float = 792.0) -> PageLayout:
    return PageLayout(height=height, rows=tuple(rows))


def test_dense_numeric_table_recovers_exact_columns_and_associations():
    layout = _layout([
        _row(100, [(100, "Model Modality MMLU HellaSwag GSM8K", 360)]),
        _row(114, [(100, "Alpha Pretrained 44.4% 77.1% 16.0%", 360)]),
        _row(128, [(100, "Beta Finetuned 55.6% 80.7% 34.3%", 360)]),
        _row(150, [(100, "Table 2: Dense results.", 150)]),
    ])
    bbox = (95.0, 792.0 - 160.0, 480.0, 792.0 - 148.0)
    grid = _dense_aligned_table_above_caption(layout, bbox)
    assert grid is not None
    assert grid.headers == ("Model", "Modality", "MMLU", "HellaSwag", "GSM8K")
    assert len(grid.rows) == 2
    assert tuple(c.text for c in grid.rows[0]) == ("Alpha", "Pretrained", "44.4%", "77.1%", "16.0%")
    assert tuple(c.text for c in grid.rows[1]) == ("Beta", "Finetuned", "55.6%", "80.7%", "34.3%")


def test_dense_numeric_table_rejects_missing_cell_row():
    layout = _layout([
        _row(100, [(100, "Model Modality MMLU HellaSwag GSM8K", 360)]),
        _row(114, [(100, "Alpha Pretrained 44.4% 77.1%", 300)]),  # Missing GSM8K!
        _row(128, [(100, "Beta Finetuned 55.6% 80.7% 34.3%", 360)]),
        _row(150, [(100, "Table 2: Missing cell.", 150)]),
    ])
    bbox = (95.0, 792.0 - 160.0, 480.0, 792.0 - 148.0)
    assert _dense_aligned_table_above_caption(layout, bbox) is None


def test_dense_table_swapped_numeric_cells_rejected_by_verifier():
    src = "| Model | MMLU | GSM8K |\n| --- | --- | --- |\n| Alpha | 44.4% | 16.0% |"
    swapped = "| Model | MMLU | GSM8K |\n| --- | --- | --- |\n| Alpha | 16.0% | 44.4% |"
    ok, reason = verify_source_patch(
        RepairPatch("t2", "ws", "v1", "table", swapped),
        "Alpha 44.4% 16.0%",
        expected_target_id="t2",
        expected_workspace_id="ws",
        expected_source_version="v1",
        source_table_markdown=src,
    )
    assert not ok
    assert reason == "table_cell_position_mismatch"


def test_multiline_text_table_rejects_two_column_prose():
    layout = _layout([
        _row(100, [(40, "First column starts a long narrative sentence here.", 200), (320, "Second column also starts a long narrative sentence.", 210)]),
        _row(114, [(40, "More prose continues inside the left column.", 200), (320, "More prose continues inside the right column.", 210)]),
        _row(128, [(40, "Even more prose sits directly below.", 200), (320, "And concludes the paragraph right here.", 210)]),
        _row(142, [(40, "Final line of ordinary two-column prose.", 200), (320, "Never treat this as a table.", 210)]),
        _row(165, [(40, "Table 5: Caption below prose.", 180)]),
    ])
    bbox = (35.0, 792.0 - 175.0, 540.0, 792.0 - 163.0)
    assert _multiline_text_table_above_caption(layout, bbox) is None


def test_multiline_text_table_rejects_span_crossing_gutter():
    layout = _layout([
        _row(100, [(100, "Model", 40), (240, "Answer", 45)]),
        _row(114, [(100, "Mistral", 45), (240, "First response line.", 120)]),
        _row(128, [(110, "This wide span crosses right across the gutter!", 260)]),
        _row(142, [(100, "Llama", 40), (240, "Second response line.", 120)]),
        _row(165, [(100, "Table 5: Gutter violation.", 160)]),
    ])
    bbox = (95.0, 792.0 - 175.0, 500.0, 792.0 - 163.0)
    assert _multiline_text_table_above_caption(layout, bbox) is None
