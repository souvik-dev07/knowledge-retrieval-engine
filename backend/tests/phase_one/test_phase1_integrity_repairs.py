"""Regression tests reproducing Phase 1 extraction integrity blockers."""

from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import json

from PIL import Image
from pypdf import PdfReader

from aws.bedrock import BedrockClient
from aws.payroll import Usage, UsageLedger
from phase1.extraction.odl import ODLExtractionResult
from phase1.repair.contracts import RegionAttestation, _DamagedRegion
from phase1.repair.service import PDFRepair
from phase1.repair.vision.crops import render_repair_crops
from phase1.repair.vision.rendering import (
    CropRequest,
    PdfPageInfo,
    RenderedCrop,
    RenderStats,
    inspect_pdf_pages,
    render_page_crops,
)


def _make_pdf(path: Path, pages: int = 1, size: tuple[int, int] = (400, 600)) -> Path:
    images = []
    for _ in range(pages):
        img = Image.new("RGB", size, (255, 255, 255))
        # Draw a visible non-blank block so blank-page detection does not skip the page.
        for x in range(40, 200):
            for y in range(80, 120):
                img.putpixel((x, y), (20, 20, 20))
        images.append(img)
    images[0].save(path, format="PDF", save_all=pages > 1, append_images=images[1:])
    return path


def _json_runtime(payload_for_prompt):
    class Runtime:
        def __init__(self):
            self.calls = 0

        def converse(self, **kwargs):
            self.calls += 1
            text = kwargs["messages"][0]["content"][0]["text"]
            return {
                "output": {"message": {"content": [{"text": json.dumps(payload_for_prompt(text))}]}},
                "usage": {"inputTokens": 100, "outputTokens": 20},
            }

    return Runtime()


def _attest(pdf_path: Path, page: int, bbox: tuple[float, float, float, float], text: str, padding_px: int = 8) -> RegionAttestation:
    info = inspect_pdf_pages(pdf_path)[page]
    crops, _ = render_page_crops(
        pdf_path,
        page,
        info,
        [CropRequest("probe", bbox, padding_px=padding_px)] if padding_px != 8 else [CropRequest("probe", bbox)],
    )
    return RegionAttestation(
        pdf_sha256=sha256(pdf_path.read_bytes()).hexdigest(),
        page=page,
        bbox=bbox,
        crop_sha256=sha256(crops["probe"].image_bytes).hexdigest(),
        transcription=text,
    )


def test_global_budget_controls_images_without_fixed_per_doc_cap(tmp_path: Path):
    """A caller-supplied per-doc image_allocation must not artificially defer work within global budget."""
    pdf_path = _make_pdf(tmp_path / "three-pages.pdf", pages=3)
    extraction = ODLExtractionResult("doc-cap", "", [], [], {}, {"pages": [1, 2, 3]})
    runtime = _json_runtime(
        lambda prompt: {
            "status": "repaired",
            "target_id": json.loads(prompt)["target_id"],
            "workspace_id": "ws",
            "source_version": "v1",
            "kind": "ocr",
            "replacement": "Verified text",
            "evidence_text": "Verified text",
        }
    )
    page_info = inspect_pdf_pages(pdf_path)
    attestations = {}
    for p in (1, 2, 3):
        info = page_info[p]
        box = info.cropbox
        crops, _ = render_page_crops(pdf_path, p, info, [CropRequest(f"ocr-{p}", None)])
        attestations[f"ocr-{p}"] = RegionAttestation(
            pdf_sha256=sha256(pdf_path.read_bytes()).hexdigest(),
            page=p,
            bbox=info.cropbox,
            crop_sha256=sha256(crops[f"ocr-{p}"].image_bytes).hexdigest(),
            transcription="Verified text",
        )
    budget = Usage(calls=5, input_tokens=50000, output_tokens=10000, cost_usd=Decimal("1.00"), image_requests=5)
    result = PDFRepair(lambda: BedrockClient(runtime)).repair(
        extraction,
        source_pdf=pdf_path,
        workspace_id="ws",
        job_id="job-cap",
        source_version="v1",
        budget=budget,
        ledger=UsageLedger(),
        image_allocation=1,  # Previously capped the single doc to 1 image despite global budget=5
        stubbed=True,
        attestations=attestations,
    )
    assert not any(issue.reason == "image_budget_deferred" for issue in result.unresolved)
    assert runtime.calls == 3


def test_table_crop_uses_localized_bbox_not_full_page(tmp_path: Path):
    """Table targets with a valid bbox must send a localized crop with adaptive padding, not full page."""
    pdf_path = _make_pdf(tmp_path / "table-crop.pdf", pages=1, size=(400, 600))
    pages = inspect_pdf_pages(pdf_path)
    captured: list[CropRequest] = []

    def fake_render(pdf, pg, info, reqs, **kwargs):
        captured.extend(reqs)
        return (
            {
                r.target_id: RenderedCrop(r.target_id, pg, b"png", r.bbox is None, 100, 50)
                for r in reqs
            },
            RenderStats(1, len(reqs), 100, 5000),
        )

    region = _DamagedRegion(
        target_id="table-12",
        kind="table",
        start_line=1,
        end_line=4,
        suspect_text="A B\n1 2",
        page=1,
        bbox=(40.0, 100.0, 360.0, 400.0),
    )
    batch = render_repair_crops(
        pdf_path,
        pages,
        [region],
        [],
        {},
        set(),
        deterministic_only=False,
        deadline=1e12,
        max_decoded_pixels=10_000_000,
        max_buffered_bytes=10_000_000,
        max_temp_disk_bytes=10_000_000,
        render=fake_render,
    )
    assert len(captured) == 1
    assert captured[0].bbox == (40.0, 100.0, 360.0, 400.0)
    assert captured[0].padding_px > 8
    assert batch.paths["table-12"] == "localized_crop"


def test_crop_renderer_supports_adaptive_padding_and_reuses_duplicates(tmp_path: Path):
    """Adaptive padding expands crop bounds safely, and duplicate requests reuse encoded bytes."""
    pdf_path = _make_pdf(tmp_path / "pad.pdf", pages=1, size=(400, 600))
    info = inspect_pdf_pages(pdf_path)[1]
    bbox = (50.0, 100.0, 150.0, 200.0)
    crops, stats = render_page_crops(
        pdf_path,
        1,
        info,
        [
            CropRequest("t1", bbox, padding_px=20),
            CropRequest("t2", bbox, padding_px=20),
            CropRequest("tight", bbox, padding_px=8),
        ],
    )
    assert crops["t1"].width > crops["tight"].width
    assert crops["t1"].height > crops["tight"].height
    assert crops["t1"].image_bytes == crops["t2"].image_bytes
    assert stats.pages_rendered == 1


def test_attested_table_without_source_grid_repairs_in_place(tmp_path: Path):
    """A table without a rule-based grid can be repaired when an independent crop attestation exists."""
    pdf_path = _make_pdf(tmp_path / "attested-table.pdf", pages=1, size=(400, 600))
    info = inspect_pdf_pages(pdf_path)[1]
    bbox = (40.0, 100.0, 360.0, 400.0)
    markdown = "# Report\n\nTable 1: Summary\nAlpha 10\n\nThis paragraph continues the report after the summary table with normal narrative context.\n"
    expected_table = "| Name | Value |\n| --- | --- |\n| Alpha | 10 |"
    element = {
        "type": "table",
        "id": "table-3",
        "damaged": True,
        "content": "Alpha 10",
        "page number": 1,
        "bounding box": list(bbox),
    }
    extraction = ODLExtractionResult("doc-tbl", markdown, [element], [], {}, {"pages": [1]})
    crops, _ = render_page_crops(pdf_path, 1, info, [CropRequest("table-3", bbox, padding_px=20)])
    attestation = RegionAttestation(
        pdf_sha256=sha256(pdf_path.read_bytes()).hexdigest(),
        page=1,
        bbox=bbox,
        crop_sha256=sha256(crops["table-3"].image_bytes).hexdigest(),
        transcription=expected_table,
    )
    runtime = _json_runtime(
        lambda prompt: {
            "status": "repaired",
            "target_id": json.loads(prompt)["target_id"],
            "workspace_id": "ws",
            "source_version": "v1",
            "kind": "table",
            "replacement": expected_table,
            "evidence_text": "Alpha 10",
        }
    )
    result = PDFRepair(lambda: BedrockClient(runtime)).repair(
        extraction,
        source_pdf=pdf_path,
        workspace_id="ws",
        job_id="job-tbl",
        source_version="v1",
        stubbed=True,
        attestations={"table-3": attestation},
    )
    assert "| Alpha | 10 |" in result.markdown
    assert result.markdown.index("| Alpha | 10 |") < result.markdown.index("This paragraph continues")
    assert runtime.calls == 1
    assert not any(issue.target_id == "table-3" for issue in result.unresolved)


def test_overshooting_unaligned_figure_bbox_is_clamped_and_queued(tmp_path: Path):
    """A figure whose ODL bbox overshoots the page box (e.g. IRS id=1481) is clamped instead of dropped."""
    pdf_path = _make_pdf(tmp_path / "overshoot-fig.pdf", pages=1, size=(612, 792))
    extraction = ODLExtractionResult(
        "doc-fig",
        "# Header\n\nBody text.\n",
        [{"type": "image", "pdfua_tag": "Figure", "id": 1481, "page number": 1, "bounding box": [45.36, 186.33, 948.79, 788.55]}],
        [],
        {},
        {"pages": [1]},
    )
    result = PDFRepair().repair(extraction, source_pdf=pdf_path, deterministic_only=True)
    assert not any(issue.reason == "figure_not_aligned_to_markdown" for issue in result.unresolved)
    assert any(t.get("target_id") == "1481" and t.get("page") == 1 for t in result.target_outcomes)

