"""Parameterized positive and adversarial verification controls for every repair kind."""

import pytest

from phase1.repair.contracts import RepairPatch
from phase1.repair.verification import verify_source_patch


def _patch(kind: str, replacement: str) -> RepairPatch:
    return RepairPatch(target_id="t-1", workspace_id="ws", source_version="v1", kind=kind, replacement=replacement)


@pytest.mark.parametrize("kind,original,indep,replacement,expected_ok,expected_reason", [
    # ocr
    ("ocr", "", "", "Fabricated text", False, "independent_transcription_required"),
    ("ocr", "", "Real OCR text", "Different text", False, "independent_transcription_mismatch"),
    ("ocr", "", "Real OCR text", "Real OCR text", True, None),
    # missing_page
    ("missing_page", "", "", "Invented page", False, "independent_source_required"),
    ("missing_page", "", "Source page text.", "Source page text. Extra fabricated line.", False, "independent_source_mismatch"),
    ("missing_page", "", "Source page text.", "Source page text.", True, None),
    # paragraph (including negation flip)
    ("paragraph", "The model is accurate.", "", "The model is not accurate.", False, "unsupported_negation_change"),
    ("paragraph", "The model is accurate.", "", "The model is accurate.", True, None),
    # key_value (including duplicate keys and swap)
    ("key_value", "Total: 10\nTotal: 20", "", "Total: 20\nTotal: 10", False, "key_value_pair_mismatch"),
    ("key_value", "Total: 10\nTotal: 20", "", "Total: 10", False, "key_value_pair_mismatch"),
    ("key_value", "Total: 10\nTotal: 20", "", "Total: 10\nTotal: 20", True, None),
    # heading (contradictory word introduction)
    ("heading", "Revenue increased", "", "Revenue decreased", False, "ungrounded_text_rewrite"),
    ("heading", "Revenue increased", "", "## Revenue increased", True, None),
    # formula
    ("formula", "$$x^2 + y^2$$", "", "$$x^3 + y^2$$", False, "ungrounded_numeric_value"),
    ("formula", "$$x^2 + y^2$$", "", "$$x^2 + y^2$$", True, None),
    # table
    ("table", "| A | B |\n| --- | --- |\n| 1 | 2 |", "", "| B | A |\n| --- | --- |\n| 2 | 1 |", False, "table_cell_position_mismatch"),
    ("table", "| A | B |\n| --- | --- |\n| 1 | 2 |", "", "| A | B |\n| --- | --- |\n| 1 | 2 |", True, None),
])
def test_type_specific_verification_matrix(kind, original, indep, replacement, expected_ok, expected_reason):
    ok, reason = verify_source_patch(
        _patch(kind, replacement),
        original,
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
        independent_source_text=indep,
        source_table_markdown=original if kind == "table" else None,
    )
    assert ok is expected_ok
    assert reason == expected_reason
