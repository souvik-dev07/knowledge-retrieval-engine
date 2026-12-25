"""Regression and adversarial tests for layout segmentation, gridless tables, and crop coverage."""

from pathlib import Path
from PIL import Image

from phase1.extraction.odl import ODLExtractionResult
from phase1.repair.contracts import RepairPatch
from phase1.repair.plan import RepairChanges, RepairPlan
from phase1.repair.region_detection import detect_regions
from phase1.repair.source import read_source
from phase1.repair.structure.layout import PageLayout, SourceText
from phase1.repair.structure.region_segmenter import RegionKind, segment_page_regions
from phase1.repair.verification import verify_source_patch


def _row(y: float, cells: list[tuple[float, str, float]]) -> tuple[SourceText, ...]:
    return tuple(SourceText(text, x, y, w, 10.0) for x, text, w in cells)


def _layout(rows: list[tuple[SourceText, ...]], height: float = 792.0) -> PageLayout:
    return PageLayout(height=height, rows=tuple(rows))


def test_two_column_prose_is_not_classified_as_table():
    rows = [
        _row(100, [(40, "The model learns representations from text.", 200), (320, "Experiments show strong gains on benchmarks.", 210)]),
        _row(114, [(40, "Training uses a standard cosine schedule.", 200), (320, "Evaluation follows the published protocol.", 210)]),
        _row(128, [(40, "All results are averaged over three seeds.", 200), (320, "Details appear in the appendix below.", 210)]),
    ]
    regions = segment_page_regions(_layout(rows))
    assert len(regions) == 1
    assert regions[0].kind == RegionKind.MULTI_COLUMN_PROSE


def test_three_column_prose_is_not_classified_as_table():
    rows = [
        _row(100, [(30, "First column carries narrative prose.", 150), (220, "Second column explains the context.", 150), (410, "Third column concludes this thought.", 150)]),
        _row(114, [(30, "Continued text inside column one.", 150), (220, "Further discussion in column two.", 150), (410, "Final sentence in column three.", 150)]),
        _row(128, [(30, "Paragraphs flow vertically down.", 150), (220, "Readers follow each column.", 150), (410, "Never confuse prose with tables.", 150)]),
    ]
    regions = segment_page_regions(_layout(rows))
    assert len(regions) == 1
    assert regions[0].kind == RegionKind.MULTI_COLUMN_PROSE


def test_text_only_gridless_table_has_positive_evidence():
    rows = [
        _row(100, [(40, "Model", 40), (160, "License", 50), (280, "Architecture", 70)]),
        _row(114, [(40, "Mistral", 45), (160, "Apache", 45), (280, "Transformer", 70)]),
        _row(128, [(40, "Llama", 40), (160, "Custom", 45), (280, "Transformer", 70)]),
        _row(142, [(40, "Gemma", 40), (160, "Open", 35), (280, "Transformer", 70)]),
    ]
    regions = segment_page_regions(_layout(rows))
    assert len(regions) == 1
    assert regions[0].kind == RegionKind.TABLE
    assert regions[0].table_evidence == "aligned_text_grid"


def test_numeric_gridless_table_with_multiline_cell():
    rows = [
        _row(100, [(40, "Year", 30), (160, "Revenue", 45), (280, "Margin", 40)]),
        _row(114, [(40, "2024", 30), (160, "100.5", 35), (280, "12.4%", 35)]),
        _row(128, [(40, "note", 30)]),  # multiline continuation of stub cell
        _row(142, [(40, "2025", 30), (160, "150.2", 35), (280, "15.8%", 35)]),
        _row(156, [(40, "2026", 30), (160, "210.0", 35), (280, "18.1%", 35)]),
    ]
    regions = segment_page_regions(_layout(rows))
    assert len(regions) == 1
    assert regions[0].kind == RegionKind.TABLE


def test_mathematical_matrix_is_formula_not_table():
    rows = [
        _row(100, [(120, "[", 6), (140, "1", 8), (170, "0", 8), (195, "]", 6)]),
        _row(114, [(120, "[", 6), (140, "0", 8), (170, "1", 8), (195, "]", 6)]),
    ]
    regions = segment_page_regions(_layout(rows))
    assert len(regions) == 1
    assert regions[0].kind == RegionKind.FORMULA


def test_key_value_region_is_not_table():
    rows = [
        _row(100, [(40, "Name:", 35), (140, "Alice Smith", 70)]),
        _row(114, [(40, "Role:", 35), (140, "Engineer", 55)]),
        _row(128, [(40, "Location:", 50), (140, "Pune", 30)]),
    ]
    regions = segment_page_regions(_layout(rows))
    assert len(regions) == 1
    assert regions[0].kind == RegionKind.KEY_VALUE


def test_table_embedded_in_two_column_document():
    rows = [
        # Two-column prose band
        _row(80, [(40, "Background text flows inside column one.", 190), (320, "Additional prose continues in column two.", 200)]),
        _row(94, [(40, "More sentences appear right here below.", 190), (320, "This clearly reads as running prose.", 200)]),
        # Embedded 3-column numeric table (immediately adjacent)
        _row(110, [(40, "Model", 40), (160, "MMLU", 35), (280, "GSM8K", 40)]),
        _row(124, [(40, "Base", 35), (160, "44.4%", 35), (280, "55.6%", 35)]),
        _row(138, [(40, "Tuned", 40), (160, "77.1%", 35), (280, "80.7%", 35)]),
    ]
    regions = segment_page_regions(_layout(rows))
    kinds = [r.kind for r in regions]
    assert RegionKind.MULTI_COLUMN_PROSE in kinds
    assert RegionKind.TABLE in kinds


def test_caption_only_does_not_force_table():
    rows = [
        _row(100, [(40, "Table 1: Summary of annual results.", 180)]),
        _row(114, [(40, "This paragraph only introduces the discussion below without any aligned grid.", 360)]),
    ]
    regions = segment_page_regions(_layout(rows))
    assert all(r.kind != RegionKind.TABLE for r in regions)


def test_adversarial_verification_rejects_invented_cells_and_swapped_columns():
    source_table = "| Model | Score |\n| --- | --- |\n| Alpha | 10 |\n| Beta | 20 |"
    # 1. Invented numeric cell
    invented = RepairPatch("t1", "ws", "v1", "table", "| Model | Score |\n| --- | --- |\n| Alpha | 99 |\n| Beta | 20 |")
    ok, reason = verify_source_patch(
        invented, "Alpha 10\nBeta 20", expected_target_id="t1", expected_workspace_id="ws",
        expected_source_version="v1", source_table_markdown=source_table,
    )
    assert not ok and reason == "table_cell_position_mismatch"

    # 2. Swapped columns
    swapped = RepairPatch("t1", "ws", "v1", "table", "| Score | Model |\n| --- | --- |\n| 10 | Alpha |\n| 20 | Beta |")
    ok2, reason2 = verify_source_patch(
        swapped, "Alpha 10\nBeta 20", expected_target_id="t1", expected_workspace_id="ws",
        expected_source_version="v1", source_table_markdown=source_table,
    )
    assert not ok2 and reason2 == "table_cell_position_mismatch"

    # 3. Incorrect formula
    bad_formula = RepairPatch("f1", "ws", "v1", "formula", "$$x^3 + y^2$$")
    ok3, reason3 = verify_source_patch(
        bad_formula, "$$x^2 + y^2$$", expected_target_id="f1", expected_workspace_id="ws",
        expected_source_version="v1",
    )
    assert not ok3 and reason3 in {"ungrounded_numeric_value", "formula_operator_or_operand_mismatch"}


def test_partial_fragment_bbox_coverage_falls_back_to_none(tmp_path: Path):
    """If only SOME lines in a fragment- run have matched bboxes, bbox must be None (no cropped-out lines)."""
    pdf_path = tmp_path / "partial-frag.pdf"
    img = Image.new("RGB", (400, 600), (255, 255, 255))
    img.save(pdf_path, format="PDF")
    labels = [f"Label{i}" for i in range(1, 13)]
    markdown = "\n".join(labels) + "\n"
    # Only the FIRST element has a bounding box; lines 2..12 do not!
    elements = [
        {"type": "paragraph", "id": "b0", "content": labels[0], "page number": 1, "bounding box": [20, 30, 120, 40]},
        *[
            {"type": "paragraph", "id": f"b{i}", "content": lbl, "page number": 1}
            for i, lbl in enumerate(labels[1:], start=1)
        ],
    ]
    extraction = ODLExtractionResult("doc-pf", markdown, elements, [], {}, {"pages": [1]})
    source = read_source(extraction, pdf_path)
    plan = RepairPlan()
    changes = RepairChanges()
    detect_regions(source, plan, changes)
    frags = [r for r in plan.damaged_regions if r.target_id.startswith("fragment-")]
    assert frags
    assert frags[0].bbox is None


def test_pdf_repair_pipeline_invokes_layout_segmenter_to_guard_non_table_region(tmp_path: Path):
    """End-to-end PDFRepair.repair() must invoke segment_page_regions and preserve prose/key-value regions."""
    from phase1.repair.service import PDFRepair

    pdf_path = tmp_path / "kv-under-caption.pdf"
    img = Image.new("RGB", (612, 792), (255, 255, 255))
    img.save(pdf_path, format="PDF")
    markdown = "# Report\n\nTable 1: Metadata\nName: Alice\nRole: Engineer\nCity: Pune\n"
    elements = [
        {"type": "paragraph", "id": "table-3", "content": "Table 1: Metadata", "page number": 1, "bounding box": [40, 640, 300, 700]},
    ]
    extraction = ODLExtractionResult("doc-seg-e2e", markdown, elements, [], {}, {"pages": [1]})
    kv_layout = _layout([
        _row(100, [(40, "Name:", 35), (140, "Alice", 35)]),
        _row(114, [(40, "Role:", 35), (140, "Engineer", 55)]),
        _row(128, [(40, "City:", 35), (140, "Pune", 30)]),
    ])
    from unittest.mock import patch

    with patch("phase1.repair.source.read_page_layout", return_value=kv_layout):
        result = PDFRepair(lambda: (_ for _ in ()).throw(AssertionError("no LLM call expected"))).repair(
            extraction, source_pdf=pdf_path, deterministic_only=True,
        )
    assert any(issue.reason == "layout_classified_key_value" for issue in result.unresolved)
    assert "Name: Alice" in result.markdown


def test_prose_paragraph_after_table_caption_is_not_flagged_as_table(tmp_path: Path):
    """A narrative prose paragraph containing digits (e.g. 'Llama 2') after a Table N: caption stays prose."""
    from phase1.repair.service import PDFRepair

    pdf_path = tmp_path / "prose-after-caption.pdf"
    img = Image.new("RGB", (612, 792), (255, 255, 255))
    img.save(pdf_path, format="PDF")
    prose = (
        "Size and Efficiency. We computed equivalent model sizes of the Llama 2 family, "
        "aiming to understand Mistral 7B models efficiency in the cost performance spectrum."
    )
    markdown = f"# Paper\n\nTable 2: Comparison of Mistral 7B with Llama.\n\n{prose}\n"
    extraction = ODLExtractionResult("doc-prose-cap", markdown, [], [], {}, {"pages": [1]})
    result = PDFRepair(lambda: (_ for _ in ()).throw(AssertionError("no LLM call expected"))).repair(
        extraction, source_pdf=pdf_path, deterministic_only=True,
    )
    assert not any(issue.kind == "table" for issue in result.unresolved)
    assert prose in result.markdown


