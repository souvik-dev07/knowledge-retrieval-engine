"""Tests for independent local OCR evidence acquisition, bbox validation, and anti-self-certification."""

from hashlib import sha256
import math

from phase1.publication.coverage import verified_visual_description
from phase1.repair.vision.independent_evidence import (
    DisabledSecondaryVisionVerifier,
    build_local_ocr_attestation,
    validate_clamped_bbox,
)
from phase1.repair.vision.rendering import PdfPageInfo


def _page() -> PdfPageInfo:
    return PdfPageInfo(page=1, mediabox=(0.0, 0.0, 612.0, 792.0), cropbox=(0.0, 0.0, 612.0, 792.0), rotation=0)


def test_validate_clamped_bbox_handles_valid_overshoot_and_rejects_invalid():
    info = _page()
    assert validate_clamped_bbox([10, 20, 200, 300], info) == (10.0, 20.0, 200.0, 300.0)
    # IRS id=1481 overshoot case clamped safely to page right edge
    assert validate_clamped_bbox([45.363, 186.326, 948.792, 788.553], info) == (45.363, 186.326, 612.0, 788.553)
    # Reject non-finite, boolean, inverted, malformed, and completely non-overlapping boxes
    for bad in (
        [math.nan, 0, 100, 100],
        [0, 0, math.inf, 100],
        [True, 0, 100, 100],
        [100, 0, 50, 100],
        [700, 0, 800, 100],
        [0, 0, 100],
        None,
    ):
        assert validate_clamped_bbox(bad, info) is None


def test_build_local_ocr_attestation_binds_source_and_crop_hashes():
    crop = b"fake-png-bytes"
    att = build_local_ocr_attestation(
        pdf_sha256="a" * 64,
        page=2,
        bbox=(0.0, 0.0, 400.0, 600.0),
        crop_bytes=crop,
        ocr_fn=lambda data: "Four score and seven years ago.",
    )
    assert att is not None
    assert att.pdf_sha256 == "a" * 64
    assert att.page == 2
    assert att.crop_sha256 == sha256(crop).hexdigest()
    assert att.transcription == "Four score and seven years ago."
    # Empty or unavailable OCR returns None (never fabricates attestation)
    assert build_local_ocr_attestation(
        pdf_sha256="a" * 64, page=1, bbox=(0.0, 0.0, 10.0, 10.0), crop_bytes=crop, ocr_fn=lambda _: "   "
    ) is None
    assert build_local_ocr_attestation(
        pdf_sha256="a" * 64, page=1, bbox=(0.0, 0.0, 10.0, 10.0), crop_bytes=crop, ocr_fn=lambda _: None
    ) is None


def test_disabled_secondary_vision_verifier_fails_closed():
    verifier = DisabledSecondaryVisionVerifier()
    assert verifier.verify_region(
        pdf_sha256="a" * 64, page=1, bbox=(0.0, 0.0, 100.0, 100.0), crop_bytes=b"png", kind="formula",
    ) is None


def test_ocr_text_alone_cannot_certify_generated_graphical_description():
    crop_sha = sha256(b"crop").hexdigest()
    pdf_sha = "b" * 64
    record = {
        "figure_id": "fig-1",
        "page": 1,
        "source_version": "v1",
        "generation_origin": "source_crop",
        "crop_sha256": crop_sha,
        "image_sha256": crop_sha,
        "crop_bbox": [0.0, 0.0, 100.0, 100.0],
        "description": "Inferred bar chart trend showing strong growth.",
        # OCR transcription does not include description_sha256 matching the inferred description
        "verification": {
            "kind": "local_ocr_text",
            "pdf_sha256": pdf_sha,
            "figure_id": "fig-1",
            "page": 1,
            "crop_sha256": crop_sha,
            "bbox": [0.0, 0.0, 100.0, 100.0],
        },
    }
    block = {"id": "fig-1", "page": 1, "bbox": [0.0, 0.0, 100.0, 100.0]}
    assert not verified_visual_description(record, block, "v1", pdf_sha)


def test_real_tesseract_ocr_acquires_attestation_in_pdf_repair(tmp_path):
    """End-to-end PDFRepair test using REAL local Tesseract OCR (no mocked OCR)."""
    import json
    import shutil
    import pytest
    from PIL import Image, ImageDraw
    from aws.bedrock import BedrockClient
    from phase1.extraction.odl import ODLExtractionResult
    from phase1.repair.service import PDFRepair

    if shutil.which("tesseract") is None:
        pytest.skip("tesseract binary not installed")

    # Render clear printed text onto an image-only PDF (no embedded text layer).
    img = Image.new("RGB", (800, 300), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 100), "HELLO TESSERACT 2026", fill=(0, 0, 0))
    pdf_path = tmp_path / "scanned.pdf"
    img.save(pdf_path, format="PDF")

    from phase1.repair.vision.independent_evidence import tesseract_ocr_bytes
    from phase1.repair.vision.rendering import CropRequest, inspect_pdf_pages, render_page_crops
    info = inspect_pdf_pages(pdf_path)[1]
    crop = render_page_crops(pdf_path, 1, info, [CropRequest("ocr-1", info.cropbox)])[0]["ocr-1"]
    real_ocr = tesseract_ocr_bytes(crop.image_bytes)
    assert real_ocr and "HELLO" in real_ocr.upper()

    class StubRuntime:
        def converse(self, **kwargs):
            prompt = json.loads(kwargs["messages"][0]["content"][0]["text"])
            return {
                "output": {"message": {"content": [{"text": json.dumps({
                    "status": "repaired",
                    "target_id": prompt["target_id"],
                    "workspace_id": prompt["workspace_id"],
                    "source_version": prompt["source_version"],
                    "kind": "ocr",
                    "replacement": real_ocr,
                    "evidence_text": real_ocr,
                })}]}},
                "usage": {"inputTokens": 120, "outputTokens": 20},
            }

    ext = ODLExtractionResult("doc-scan", "", [], [], {}, {"pages": [1]})
    # High-confidence local Tesseract OCR must recover the text directly with ZERO LLM calls!
    res = PDFRepair(lambda: (_ for _ in ()).throw(AssertionError("redundant LLM call must be skipped"))).repair(
        ext, source_pdf=pdf_path, workspace_id="ws", job_id="job-tess", source_version="v1", stubbed=True,
    )
    assert "HELLO" in res.markdown.upper()
    assert res.telemetry is not None and res.telemetry.calls_attempted == 0
    assert not any(i.reason == "independent_transcription_required" for i in res.unresolved)


def test_tesseract_confidence_gate_rejects_oversized_and_expired():
    from phase1.repair.vision.independent_evidence import tesseract_ocr_with_confidence

    oversized = tesseract_ocr_with_confidence(b"x" * 100, max_image_bytes=10)
    assert oversized is not None and not oversized.is_reliable and oversized.reason == "ocr_image_size_exceeded"
    expired = tesseract_ocr_with_confidence(b"png", timeout_s=0.0)
    assert expired is not None and not expired.is_reliable and expired.reason == "ocr_deadline_exceeded"


def test_tesseract_confidence_gate_rejects_low_confidence_handwriting_tsv():
    from phase1.repair.vision.independent_evidence import _parse_tesseract_tsv

    tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t10\t10\t40\t12\t28.5\tFiguv\n"
        "5\t1\t1\t1\t1\t2\t55\t10\t40\t12\t31.0\tPca@\n"
        "5\t1\t1\t1\t1\t3\t100\t10\t40\t12\t22.0\tpovew\n"
    )
    res = _parse_tesseract_tsv(tsv)
    assert not res.is_reliable
    assert res.reason == "low_ocr_confidence"
    assert res.mean_confidence < 70.0


