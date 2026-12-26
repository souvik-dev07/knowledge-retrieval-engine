"""Adversarial negative & positive control tests for Phase 1 verify_source_patch integrity."""

from phase1.repair.contracts import RepairPatch
from phase1.repair.verification import verify_source_patch


def _patch(kind: str, replacement: str, target_id: str = "t-1") -> RepairPatch:
    return RepairPatch(target_id=target_id, workspace_id="ws", source_version="v1", kind=kind, replacement=replacement)


def test_missing_page_without_independent_source_is_rejected():
    ok, reason = verify_source_patch(
        _patch("missing_page", "Fabricated page text with 999 revenue."),
        "",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
        independent_source_text="",
    )
    assert not ok
    assert reason == "independent_source_required"


def test_missing_page_with_matching_independent_source_passes():
    ok, reason = verify_source_patch(
        _patch("missing_page", "Actual page content."),
        "",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
        independent_source_text="Actual page content.",
    )
    assert ok and reason is None


def test_swapped_key_value_relationships_are_rejected():
    original = "Revenue: 100\nCost: 200"
    swapped = "Revenue: 200\nCost: 100"
    ok, reason = verify_source_patch(
        _patch("key_value", swapped),
        original,
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
    )
    assert not ok
    assert reason == "key_value_pair_mismatch"


def test_sign_flip_on_numeric_value_is_rejected():
    ok, reason = verify_source_patch(
        _patch("key_value", "Delta: -10"),
        "Delta: +10",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
    )
    assert not ok
    assert reason in {"numeric_sign_or_unit_mismatch", "key_value_pair_mismatch"}


def test_unit_change_on_numeric_value_is_rejected():
    ok, reason = verify_source_patch(
        _patch("paragraph", "Margin was $10 last quarter."),
        "Margin was 10% last quarter.",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
    )
    assert not ok
    assert reason in {"numeric_sign_or_unit_mismatch", "paragraph_content_loss"}


def test_contradictory_word_introduced_in_key_value_is_rejected():
    ok, reason = verify_source_patch(
        _patch("heading", "Revenue decreased in 2025"),
        "Revenue increased in 2025",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
    )
    assert not ok
    assert reason == "ungrounded_text_rewrite"


import pytest


@pytest.mark.parametrize("kind,original,replacement", [
    ("key_value", "Unemployment rate 4.2, PCE inflation 2.5", "Unemployment rate 2.5, PCE inflation 4.2"),
    ("key_value", "Policy rates unchanged", "Policy rates drastically increased"),
    ("paragraph", "Margin changed by -10%", "Margin changed by 10"),
    ("paragraph", "Revenue did not increase", "Revenue did increase"),
    ("paragraph", "Loss 20 and gain 30", "Loss 20 and gain 30. Loss 30."),
])
def test_five_exact_false_acceptances_are_rejected(kind: str, original: str, replacement: str):
    ok, reason = verify_source_patch(
        _patch(kind, replacement),
        original,
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
    )
    assert not ok, f"Expected rejection for {kind}: {original!r} -> {replacement!r}"
    assert reason is not None


def test_paragraph_single_char_unit_change_is_rejected():
    ok, reason = verify_source_patch(
        _patch("paragraph", "Latency was 5 m."),
        "Latency was 5 s.",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
    )
    assert not ok
    assert reason in {"paragraph_content_loss", "source_content_mismatch"}


def test_independently_grounded_dehyphenation_passes_and_ungrounded_fails():
    ok, reason = verify_source_patch(
        _patch("paragraph", "This document explains retrieval."),
        "This docu-\nment explains retrieval.",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
        independent_source_text="This document explains retrieval.",
    )
    assert ok and reason is None

    bad_ok, bad_reason = verify_source_patch(
        _patch("paragraph", "This document explains retrieval."),
        "This docu-\nment explains retrieval.",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
        independent_source_text="This documentary explains retrieval.",
    )
    assert not bad_ok
    assert bad_reason is not None


def test_pdf_repair_production_path_rejects_heading_negation_drop(tmp_path):
    import json
    from PIL import Image
    from aws.bedrock import BedrockClient
    from phase1.extraction.odl import ODLExtractionResult
    from phase1.repair.service import PDFRepair

    pdf_path = tmp_path / "neg.pdf"
    Image.new("RGB", (400, 300), (255, 255, 255)).save(pdf_path, format="PDF")

    class FlipRuntime:
        def converse(self, **kwargs):
            return {
                "output": {"message": {"content": [{"text": json.dumps({
                    "patches": [{"target_id": "h-1", "level": 2, "title": "Revenue did increase"}]
                })}]}},
                "usage": {"inputTokens": 60, "outputTokens": 20},
            }

    ext = ODLExtractionResult(
        "doc-neg",
        "###### Revenue did not increase\n\nBody text.\n",
        [{"type": "heading", "id": "h-1", "content": "Revenue did not increase", "page number": 1}],
        [],
        {},
        {"pages": [1]},
    )
    res = PDFRepair(lambda: BedrockClient(FlipRuntime())).repair(
        ext, source_pdf=pdf_path, workspace_id="ws", job_id="job-neg", source_version="v1", stubbed=True,
    )
    assert "Revenue did not increase" in res.markdown
    assert "Revenue did increase" not in res.markdown



@pytest.mark.parametrize("kind,original,replacement,expected_reason", [
    ("heading", "Revenue did not increase", "Revenue did increase", "unsupported_negation_change"),
    ("paragraph", "Threshold x < 5", "Threshold x > 5", "comparison_operator_mismatch"),
    ("key_value", "Threshold x <= 5", "Threshold x >= 5", "comparison_operator_mismatch"),
    ("heading", "Threshold x <= 5", "Threshold x >= 5", "comparison_operator_mismatch"),
    ("key_value", "Latency 5 s", "Latency 5 m", "comparison_operator_mismatch"),
])
def test_heading_negation_and_operator_flips_are_rejected(kind, original, replacement, expected_reason):
    ok, reason = verify_source_patch(
        _patch(kind, replacement),
        original,
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
    )
    assert not ok, f"Expected rejection for {kind}: {original!r} -> {replacement!r}"
    assert reason is not None


def test_paragraph_single_char_unit_change_is_rejected():
    ok, reason = verify_source_patch(
        _patch("paragraph", "Latency was 5 m."),
        "Latency was 5 s.",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
    )
    assert not ok
    assert reason in {"paragraph_content_loss", "source_content_mismatch"}


def test_independently_grounded_dehyphenation_passes_and_ungrounded_fails():
    ok, reason = verify_source_patch(
        _patch("paragraph", "This document explains retrieval."),
        "This docu-\nment explains retrieval.",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
        independent_source_text="This document explains retrieval.",
    )
    assert ok and reason is None

    bad_ok, bad_reason = verify_source_patch(
        _patch("paragraph", "This document explains retrieval."),
        "This docu-\nment explains retrieval.",
        expected_target_id="t-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
        independent_source_text="This documentary explains retrieval.",
    )
    assert not bad_ok
    assert bad_reason is not None


def test_pdf_repair_production_path_rejects_heading_negation_drop(tmp_path):
    import json
    from PIL import Image
    from aws.bedrock import BedrockClient
    from phase1.extraction.odl import ODLExtractionResult
    from phase1.repair.service import PDFRepair

    pdf_path = tmp_path / "neg.pdf"
    Image.new("RGB", (400, 300), (255, 255, 255)).save(pdf_path, format="PDF")

    class FlipRuntime:
        def converse(self, **kwargs):
            return {
                "output": {"message": {"content": [{"text": json.dumps({
                    "patches": [{"target_id": "h-1", "level": 2, "title": "Revenue did increase"}]
                })}]}},
                "usage": {"inputTokens": 60, "outputTokens": 20},
            }

    ext = ODLExtractionResult(
        "doc-neg",
        "###### Revenue did not increase\n\nBody text.\n",
        [{"type": "heading", "id": "h-1", "content": "Revenue did not increase", "page number": 1}],
        [],
        {},
        {"pages": [1]},
    )
    res = PDFRepair(lambda: BedrockClient(FlipRuntime())).repair(
        ext, source_pdf=pdf_path, workspace_id="ws", job_id="job-neg", source_version="v1", stubbed=True,
    )
    assert "Revenue did not increase" in res.markdown
    assert "Revenue did increase" not in res.markdown



