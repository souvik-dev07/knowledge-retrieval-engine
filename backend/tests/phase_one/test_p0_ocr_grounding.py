"""P0 negative regression tests: unattested or fabricated OCR must never be accepted."""

import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from aws.bedrock import BedrockClient
from phase1.extraction.odl import ODLExtractionResult
from phase1.repair.contracts import RepairPatch
from phase1.repair.service import PDFRepair
from phase1.repair.verification import verify_source_patch


def test_verify_source_patch_rejects_fabricated_non_numeric_ocr_without_source():
    fabricated = RepairPatch(
        target_id="ocr-1",
        workspace_id="ws",
        source_version="v1",
        kind="ocr",
        replacement="Confidential merger approved by board",
        evidence_text="Confidential merger approved by board",
    )
    ok, reason = verify_source_patch(
        fabricated,
        "",
        expected_target_id="ocr-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
        independent_source_text="",
    )
    assert not ok
    assert reason == "independent_transcription_required"


def test_verify_source_patch_rejects_ungrounded_non_numeric_ocr_mismatch():
    fabricated = RepairPatch(
        target_id="ocr-1",
        workspace_id="ws",
        source_version="v1",
        kind="ocr",
        replacement="Invented statement never seen in source",
    )
    ok, reason = verify_source_patch(
        fabricated,
        "",
        expected_target_id="ocr-1",
        expected_workspace_id="ws",
        expected_source_version="v1",
        independent_source_text="Actual printed text from page",
    )
    assert not ok
    assert reason == "independent_transcription_mismatch"


def test_pdf_repair_rejects_fabricated_non_numeric_ocr_when_local_ocr_unavailable(tmp_path: Path):
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    pdf_path = tmp_path / "unreadable.pdf"
    img.save(pdf_path, format="PDF")

    class HallucinatingRuntime:
        def converse(self, **kwargs):
            prompt = json.loads(kwargs["messages"][0]["content"][0]["text"])
            return {
                "output": {"message": {"content": [{"text": json.dumps({
                    "status": "repaired",
                    "target_id": prompt["target_id"],
                    "workspace_id": prompt["workspace_id"],
                    "source_version": prompt["source_version"],
                    "kind": "ocr",
                    "replacement": "Fabricated non numeric secret",
                    "evidence_text": "Fabricated non numeric secret",
                })}]}},
                "usage": {"inputTokens": 100, "outputTokens": 20},
            }

    ext = ODLExtractionResult("doc-hal", "", [], [], {}, {"pages": [1]})
    with patch("phase1.repair.vision.worker.build_local_ocr_attestation", return_value=None):
        res = PDFRepair(lambda: BedrockClient(HallucinatingRuntime())).repair(
            ext, source_pdf=pdf_path, workspace_id="ws", job_id="job-hal", source_version="v1", stubbed=True,
        )
    assert "Fabricated non numeric secret" not in res.markdown
    assert any(i.kind == "ocr" for i in res.unresolved)


def test_deterministic_local_ocr_respects_custom_verifier(tmp_path: Path):
    from PIL import ImageDraw
    import shutil
    import pytest

    if shutil.which("tesseract") is None:
        pytest.skip("tesseract binary not installed")

    img = Image.new("RGB", (800, 300), (255, 255, 255))
    ImageDraw.Draw(img).text((40, 100), "HELLO TESSERACT 2026", fill=(0, 0, 0))
    pdf_path = tmp_path / "custom-ver.pdf"
    img.save(pdf_path, format="PDF")

    ext = ODLExtractionResult("doc-cv", "", [], [], {}, {"pages": [1]})
    res = PDFRepair(
        lambda: (_ for _ in ()).throw(AssertionError("no LLM call expected")),
        verify_patch=lambda patch, original: False,
    ).repair(ext, source_pdf=pdf_path, workspace_id="ws", job_id="job-cv", source_version="v1", stubbed=True)
    assert "HELLO" not in res.markdown.upper()
    assert any(i.reason == "custom_verifier_rejected" for i in res.unresolved)
