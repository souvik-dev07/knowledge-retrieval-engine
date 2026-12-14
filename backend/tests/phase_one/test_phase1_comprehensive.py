"""Comprehensive offline tests for Phase One extraction, repair, AWS wrappers, and telemetry."""

from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
from threading import Barrier
from unittest.mock import MagicMock

from PIL import Image, ImageDraw
from botocore.exceptions import ClientError
from pypdf import PdfReader, PdfWriter
import pytest

from aws.bedrock import BedrockClient, BedrockError, BedrockImage, BedrockModelName
from aws.infra import AWSClient
from aws.payroll import Scope, Usage, UsageLedger
from aws.payroll_persistence import PersistentUsageLedger
from aws.s3 import S3Client, S3ObjectTooLargeError
from phase1.extraction.service import DocumentExtractor
from phase1.extraction.odl import ODLExtractionResult, PDFExtractor
from phase1.repair.contracts import RegionAttestation
from phase1.repair.service import PDFRepair
from phase1.repair.vision.rendering import CropRequest, inspect_pdf_pages, normalize_odl_bbox, render_page_crops
from phase1.audit.pricing import RATE_CARD_DATE, calculate_token_cost_usd, lookup_rate
from phase1.ingestion.upload import DocumentUploadService


def _make_pdf_from_quadrant_image(path: Path, *, rotation: int = 0, pages: int = 1, ocr_texts=None) -> Path:
    """Create a 100x100pt PDF with 4 distinct color quadrants:
    Top-left (x<50, y>50): RED
    Top-right (x>50, y>50): GREEN
    Bottom-left (x<50, y<50): BLUE
    Bottom-right (x>50, y<50): YELLOW
     """
    writer = PdfWriter()
    for page_number in range(1, pages + 1):
        img = Image.new("RGB", (200, 200))
        for x in range(200):
            for y in range(200):
                if x < 100 and y < 100:
                    img.putpixel((x, y), (255, 0, 0))      # Top-left: RED
                elif x >= 100 and y < 100:
                    img.putpixel((x, y), (0, 255, 0))      # Top-right: GREEN
                elif x < 100 and y >= 100:
                    img.putpixel((x, y), (0, 0, 255))      # Bottom-left: BLUE
                else:
                    img.putpixel((x, y), (255, 255, 0))    # Bottom-right: YELLOW
        if ocr_texts and page_number in ocr_texts:
            ImageDraw.Draw(img).text((18, 24), ocr_texts[page_number], fill="white")
        pdf_buf = io.BytesIO()
        img.save(pdf_buf, format="PDF", resolution=144.0)  # 200px @ 144dpi = 100pt x 100pt
        pdf_buf.seek(0)
        page = PdfReader(pdf_buf).pages[0]
        if rotation:
            page.rotate(rotation)
        writer.add_page(page)
    with path.open("wb") as f:
        writer.write(f)
    return path


def _bedrock_ok(text: str, *, in_tok: int = 100, out_tok: int = 20) -> dict:
    return {
        "output": {"message": {"content": [{"text": text}]}},
        "usage": {"inputTokens": in_tok, "outputTokens": out_tok},
        "stopReason": "end_turn",
    }


def test_clean_pdf_makes_zero_calls_and_zero_renders(tmp_path):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "clean.pdf")
    extraction = ODLExtractionResult(
        document_id="doc-clean",
        markdown="# Clean Title\n\n## 1 Introduction\n\nAll text is clean.\n",
        elements=[{"type": "heading", "content": "1 Introduction", "page number": 1}],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"pages": [1]},
        source_version="ver-1",
    )
    repair = PDFRepair(lambda: pytest.fail("Bedrock should not be called for clean PDF"))
    result = repair.repair(extraction, source_pdf=pdf_path, source_version="ver-1", stubbed=True)
    assert result.markdown == extraction.markdown
    assert result.unresolved == ()
    assert result.published_version is not None
    assert result.telemetry is not None
    assert result.telemetry.pages_rendered == 0
    assert result.telemetry.crops_sent == 0
    assert result.telemetry.calls_attempted == 0
    assert result.telemetry.repair_model_cost_usd == "0.00000000"


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotated_crop_maps_odl_bottom_left_bbox_to_correct_visual_quadrant(tmp_path, rotation):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / f"rot_{rotation}.pdf", rotation=rotation)
    pages = inspect_pdf_pages(pdf_path)
    info = pages[1]
    assert info.rotation == rotation

    # Target the unrotated top-left RED quadrant in PDF user-space (bottom-left origin):
    # x in [5, 40], y in [60, 95] on a 100x100pt page.
    crops, stats = render_page_crops(
        pdf_path,
        1,
        info,
        [CropRequest("red-quad", [5.0, 60.0, 40.0, 95.0])],
        dpi=144,
    )
    assert stats.pages_rendered == 1
    assert "red-quad" in crops
    crop = crops["red-quad"]
    assert not crop.used_full_page

    with Image.open(io.BytesIO(crop.image_bytes)) as cropped_img:
        cx, cy = cropped_img.size[0] // 2, cropped_img.size[1] // 2
        r, g, b = cropped_img.convert("RGB").getpixel((cx, cy))
        assert r > 200 and g < 50 and b < 50, f"Expected RED for rotation={rotation}, got {(r, g, b)}"


def test_duplicate_headings_with_ambiguous_odl_match_leave_target_page_unresolved():
    extraction = ODLExtractionResult(
        document_id="doc-dup",
        markdown="# Doc\n\n###### Section Alpha\n\n## Sub\n\n###### Section Alpha\n",
        elements=[
            {"type": "heading", "content": "Section Alpha", "page number": 1},
            {"type": "heading", "content": "Section Alpha", "page number": 2},
        ],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"pages": [1, 2]},
        source_version="v1",
    )
    seen_candidates = []

    class Runtime:
        def converse(self, **kwargs):
            seen_candidates.extend(json.loads(kwargs["messages"][0]["content"][0]["text"]))
            return _bedrock_ok("{}")

    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(extraction, source_version="v1", stubbed=True)
    # Duplicate headings produce page=None (ambiguous) and unaccepted proposals stay unresolved.
    assert len(seen_candidates) == 2
    assert all(c["page"] is None for c in seen_candidates)
    assert len(result.unresolved) == 2


def _attest_page(pdf_path, page_number, text):
    page = inspect_pdf_pages(pdf_path)[page_number]
    target = f"ocr-{page_number}"
    crop = render_page_crops(pdf_path, page_number, page, [CropRequest(target, page.cropbox)])[0][target]
    return RegionAttestation(sha256(pdf_path.read_bytes()).hexdigest(), page_number, page.cropbox,
                             sha256(crop.image_bytes).hexdigest(), text)


def test_missing_page_from_odl_is_rendered_and_sent_to_adapter(tmp_path):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "two_pages.pdf", pages=2, ocr_texts={2: "Recovered text."})
    extraction = ODLExtractionResult(
        document_id="doc-miss",
        markdown="# Page 1\n\nOnly page 1 extracted.\n",
        elements=[{"type": "heading", "content": "Page 1", "page number": 1}],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"pages": [1]},
        source_version="v1",
    )
    sent_prompts = []

    class Runtime:
        def converse(self, **kwargs):
            content = kwargs["messages"][0]["content"]
            sent_prompts.append((json.loads(content[0]["text"]), content[1]["image"]["source"]["bytes"]))
            return _bedrock_ok(json.dumps({
                "target_id": "ocr-2",
                "workspace_id": "ws1",
                "source_version": "v1",
                "kind": "ocr",
                "replacement": "Recovered text.",
                "evidence_text": "Recovered text",
            }))

    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction,
        source_pdf=pdf_path,
        workspace_id="ws1",
        source_version="v1",
        stubbed=True,
        attestations={"ocr-2": _attest_page(pdf_path, 2, "Recovered text.")},
    )
    assert len(sent_prompts) == 1
    meta, img_bytes = sent_prompts[0]
    assert meta["target_id"] == "ocr-2"
    assert meta["page"] == 2
    assert img_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert result.telemetry is not None
    assert result.telemetry.pages_rendered == 1
    assert result.telemetry.crops_sent == 1


def test_broken_positional_encoding_equation_detected_and_repaired(tmp_path):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "pe.pdf", pages=1)
    broken_md = (
        "# Paper\n\n"
        "###### PE(pos,2i) = sin(pos/100002i/d\n\n"
        "model\n\n"
        "###### ) PE(pos,2i+1) = cos(pos/100002i/d\n\n"
        "model\n\n"
        "###### )\n\n"
        "where pos is the position.\n"
    )
    extraction = ODLExtractionResult(
        document_id="doc-pe",
        markdown=broken_md,
        elements=[{
            "type": "heading",
            "id": 99,
            "content": "PE(pos,2i) = sin(pos/100002i/d",
            "page number": 1,
            "bounding box": [10.0, 20.0, 90.0, 80.0],
        }],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"pages": [1]},
        source_version="v-pe",
    )

    class Runtime:
        def converse(self, **kwargs):
            meta = json.loads(kwargs["messages"][0]["content"][0]["text"])
            assert meta["kind"] == "formula"
            return _bedrock_ok(json.dumps({
                "target_id": meta["target_id"],
                "workspace_id": "ws-pe",
                "source_version": "v-pe",
                "kind": "formula",
                "replacement": "$$PE_{(pos, 2i)} = \\sin(pos / 10000^{2i/d_{model}}),\\quad PE_{(pos, 2i+1)} = \\cos(pos / 10000^{2i/d_{model}})$$",
                "evidence_text": "PE(pos,2i) = sin(pos/10000^(2i/d_model)) 2i 2i+1 10000",
            }))

    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction,
        source_pdf=pdf_path,
        workspace_id="ws-pe",
        source_version="v-pe",
        stubbed=True,
    )
    assert "$$PE_{(pos, 2i)}" in result.markdown
    assert not result.unresolved


@pytest.mark.parametrize(
    ("failure", "call_limit", "expected_reason", "attempts"),
    [
        ("tool_exception", 2, None, 2),
        ("malformed_tool_use", 2, None, 2),
        ("other_model_error", 2, "region_request_failed", 1),
        ("tool_exception", 1, "budget_exceeded", 1),
        ("dispatch_limit", 2, "pending_limit_exceeded", 1),
    ],
)
def test_region_retries_malformed_tool_use_with_budgeted_text_json(
    tmp_path, failure, call_limit, expected_reason, attempts,
):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "regions.pdf")
    kind, suspect = "formula", "PE(pos,2i)"
    replacement = "$$PE(pos,2i)$$"
    markdown = "# Paper\n\nSource text.\n"
    extraction = ODLExtractionResult(
        "regions", markdown,
        [{"type": kind, "id": f"{kind}-474", "damaged": True, "content": suspect,
          "page number": 1, "bounding box": [10, 20, 90, 80]}],
        [], {}, {"pages": [1]}, source_version="v1",
    )
    requests = []

    class Runtime:
        def converse(self, **kwargs):
            requests.append(kwargs)
            if "toolConfig" in kwargs:
                if failure == "malformed_tool_use":
                    return {**_bedrock_ok(""), "stopReason": "malformed_tool_use"}
                message = (
                    "The model is unavailable" if failure == "other_model_error"
                    else "Model produced invalid sequence as part of ToolUse."
                )
                raise ClientError({"Error": {"Code": "ModelErrorException", "Message": message}}, "Converse")
            meta = json.loads(kwargs["messages"][0]["content"][0]["text"])
            return _bedrock_ok(json.dumps({
                **meta, "status": "repaired", "replacement": replacement, "evidence_text": replacement,
            }))

    budget = Usage(calls=call_limit, input_tokens=20_000, output_tokens=10_000,
                   cost_usd=Decimal("1.00"), image_requests=call_limit)
    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction, source_pdf=pdf_path, region="ap-south-1", budget=budget, stubbed=True,
        max_pending_tasks=1 if failure == "dispatch_limit" else 64,
    )

    assert len(requests) == attempts
    if attempts == 2:
        assert requests[1] == {key: value for key, value in requests[0].items() if key != "toolConfig"}
    assert result.telemetry is not None
    assert result.telemetry.calls_attempted == attempts
    assert result.telemetry.calls_failed == 1
    if expected_reason:
        assert result.markdown == markdown
        assert [(issue.target_id, issue.reason) for issue in result.unresolved] == [(f"{kind}-474", expected_reason)]
    else:
        assert replacement in result.markdown
        assert result.document_status == "COMPLETE"


@pytest.mark.parametrize("call_limit", [1, 2])
def test_transport_retry_accounts_for_each_provider_attempt(tmp_path, monkeypatch, call_limit):
    pdf = _make_pdf_from_quadrant_image(tmp_path / "retry.pdf")
    extraction = ODLExtractionResult("retry", "![](panel.png)\n", [
        {"id": "panel", "type": "image", "source": "panel.png", "page number": 1,
         "bounding box": [10, 15, 90, 87]},
    ], [], {}, {"pages": [1]})
    requests = []

    class Runtime:
        def converse(self, **kwargs):
            requests.append(kwargs)
            if len(requests) == 1:
                raise ClientError({"Error": {"Code": "ThrottlingException"}}, "Converse")
            return _bedrock_ok("A diagram with four colored regions.")

    monkeypatch.setattr("aws.bedrock._MODEL_LIMITERS", {})
    monkeypatch.setattr("aws.bedrock.time.sleep", lambda *_: None)
    ledger = PersistentUsageLedger(tmp_path / "repair-usage.json")
    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction, source_pdf=pdf, job_id="retry", region="ap-south-1", ledger=ledger,
        budget=Usage(call_limit, 20_000, 10_000, Decimal(1), call_limit),
    )
    assert len(requests) == result.telemetry.calls_attempted == call_limit
    snapshot = ledger.snapshot(Scope("default", "retry"))
    assert snapshot.reserved == Usage()
    assert snapshot.uncertain.calls == snapshot.uncertain.image_requests == 1
    assert snapshot.confirmed.calls == snapshot.confirmed.image_requests == call_limit - 1
    assert result.telemetry.calls_retried == call_limit - 1
    if call_limit == 1:
        assert any(issue.reason == "budget_exceeded" for issue in result.unresolved)


def test_plausible_but_wrong_patch_is_rejected_and_billable_usage_recorded(tmp_path):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "wrong.pdf", pages=1)
    broken_md = "# Paper\n\n###### PE(pos,2i) = sin(pos/100002i/d\n"
    extraction = ODLExtractionResult(
        document_id="doc-wrong",
        markdown=broken_md,
        elements=[{
            "type": "heading",
            "content": "PE(pos,2i) = sin(pos/100002i/d",
            "page number": 1,
            "bounding box": [10.0, 20.0, 90.0, 80.0],
        }],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"pages": [1]},
        source_version="v1",
    )

    class Runtime:
        def converse(self, **kwargs):
            meta = json.loads(kwargs["messages"][0]["content"][0]["text"])
            # Plausible formula, but invents ungrounded numbers (99999) not in source/evidence!
            return _bedrock_ok(json.dumps({
                "target_id": meta["target_id"],
                "workspace_id": "ws1",
                "source_version": "v1",
                "kind": "formula",
                "replacement": "$$PE(pos, 2i) = \\sin(pos / 99999)$$",
                "evidence_text": "PE(pos,2i) = sin(pos/10000)",
            }), in_tok=500, out_tok=50)

    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction,
        source_pdf=pdf_path,
        workspace_id="ws1",
        source_version="v1",
        stubbed=True,
    )
    assert result.markdown == broken_md
    assert any(u.reason == "ungrounded_numeric_value" for u in result.unresolved)
    assert result.telemetry is not None
    assert result.telemetry.calls_attempted == 1
    assert result.telemetry.usage_by_model_and_kind[0].rejected_patch_calls == 1
    assert result.telemetry.usage_by_model_and_kind[0].input_tokens == 500
    assert result.telemetry.usage_by_model_and_kind[0].output_tokens == 50
    assert result.telemetry.repair_model_cost_usd != "0.00000000"


def test_confidential_pdf_disables_odl_image_export_and_tracks_unresolved_images():
    mock_aws = MagicMock()
    mock_aws.s3.return_value.generate_presigned_url.return_value = "https://example.com/presigned"
    odl_payload = {
        "results": [{
            "document_id": "doc-conf",
            "markdown": "# Secret\n\n![](https://public.s3.ap-south-1.amazonaws.com/fig1.png)\n",
            "elements": {
                "number of pages": 1,
                "kids": [
                    {"type": "image", "id": "fig-1", "page number": 1, "bounding box": [10, 20, 80, 90], "source": "https://public.s3.ap-south-1.amazonaws.com/fig1.png"},
                ],
            },
            "image_s3_keys": [{"s3_uri": "s3://public/fig1.png", "url": "https://public.s3.ap-south-1.amazonaws.com/fig1.png"}],
        }],
        "failed": [],
    }
    stream = io.BytesIO(json.dumps(odl_payload).encode("utf-8"))
    mock_aws.lambda_client.return_value.invoke.return_value = {"Payload": stream}

    res = PDFExtractor(mock_aws).extract_pdf("priv-bucket", "uploads/ws/doc-conf/secret.pdf", "doc-conf", confidential=True, source_version="v-sec")
    sent_payload = json.loads(mock_aws.lambda_client.return_value.invoke.call_args.kwargs["Payload"])
    assert sent_payload["save_images"] is False
    assert res.image_s3_keys == []
    assert len(res.unresolved_images) == 1
    assert res.unresolved_images[0]["reason"] == "confidential_source_crop_required"
    assert res.source_version == "v-sec"


def test_s3_bounded_streaming_rejects_oversized_and_closes_stream():
    closed = []

    class FakeStream:
        def __init__(self, chunks):
            self._chunks = list(chunks)

        def read(self, n=-1):
            return self._chunks.pop(0) if self._chunks else b""

        def close(self):
            closed.append(True)

    mock_s3 = MagicMock()
    # Case 1: ContentLength triggers early abort without reading chunks
    mock_s3.get_object.return_value = {"ContentLength": 1000, "Body": FakeStream([b"abc"])}
    client = S3Client(s3_client=mock_s3, bucket_name="bkt")
    with pytest.raises(S3ObjectTooLargeError):
        client.get_bounded("k", max_bytes=100)
    assert len(closed) == 1

    # Case 2: ContentLength omitted, streaming aborts when exceeding max_bytes and closes stream
    mock_s3.get_object.return_value = {"Body": FakeStream([b"a" * 60, b"b" * 60])}
    with pytest.raises(S3ObjectTooLargeError):
        client.get_bounded("k", max_bytes=100)
    assert len(closed) == 2


def test_concurrent_budget_exhaustion_preserves_unresolved_work(tmp_path):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "budget.pdf", pages=3, ocr_texts={2: "Recovered", 3: "Recovered"})
    extraction = ODLExtractionResult(
        document_id="doc-budget",
        markdown="# Title\n\nOnly page 1.\n",
        elements=[{"type": "heading", "content": "Title", "page number": 1}],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"pages": [1]},
        source_version="v1",
    )

    class Runtime:
        def converse(self, **kwargs):
            meta = json.loads(kwargs["messages"][0]["content"][0]["text"])
            return _bedrock_ok(json.dumps({
                "target_id": meta["target_id"],
                "workspace_id": "ws-b",
                "source_version": "v1",
                "kind": "ocr",
                "replacement": "Recovered",
                "evidence_text": "Recovered",
            }), in_tok=100, out_tok=10)

    # 2 missing pages (page 2 and 3), but budget allows only 1 call!
    budget = Usage(calls=1, input_tokens=5000, output_tokens=2500, cost_usd=Decimal("1.00"), image_requests=1)
    ledger = UsageLedger()
    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction,
        source_pdf=pdf_path,
        workspace_id="ws-b",
        job_id="job-b",
        source_version="v1",
        budget=budget,
        ledger=ledger,
        max_workers=2,
        stubbed=True,
        attestations={f"ocr-{p}": _attest_page(pdf_path, p, "Recovered") for p in (2, 3)},
    )
    assert any(issue.reason == "image_budget_deferred" for issue in result.unresolved)
    assert result.telemetry.pages_rendered == 1
    assert result.telemetry is not None
    assert result.telemetry.calls_attempted == 1


def test_pricing_decimal_arithmetic_and_missing_usage_never_zero():
    rate_lite = lookup_rate("apac.amazon.nova-lite-v1:0", "ap-south-1")
    assert rate_lite is not None
    assert rate_lite.effective_date == RATE_CARD_DATE
    # Matches backend/output/1706.03762v7/usage_report.json exact calculation:
    cost = calculate_token_cost_usd(13066, 651, rate_lite)
    assert cost == Decimal("0.00094020")

    # Missing usage or unknown model/region MUST return None, never Decimal(0)
    assert calculate_token_cost_usd(None, 100, rate_lite) is None
    assert calculate_token_cost_usd(100, None, rate_lite) is None
    assert lookup_rate("unknown-model", "ap-south-1") is None
    assert calculate_token_cost_usd(100, 100, None) is None

    # BedrockClient never coerces missing usage to 0
    class MissingUsageRuntime:
        def converse(self, **kwargs):
            return {"output": {"message": {"content": [{"text": "ok"}]}}}

    reply = BedrockClient(MissingUsageRuntime()).invoke(BedrockModelName.NOVA_MICRO, "hello")
    assert reply.input_tokens is None
    assert reply.output_tokens is None
    assert reply.usage_status == "missing"


def test_upload_binding_and_format_validation_rejects_spoofed_and_unbound():
    mock_aws = MagicMock()
    mock_s3 = MagicMock()
    svc = DocumentUploadService(bucket_name="auth-bucket", table_name="tbl", aws_client=mock_aws, s3_client=mock_s3)

    # Wrong workspace/document binding
    with pytest.raises(ValueError, match="not bound"):
        svc.complete_upload("ws-1", "doc-1", "a.pdf", "uploads/ws-2/doc-1/a.pdf")

    # Wrong bucket
    with pytest.raises(ValueError, match="Unauthorized S3 bucket"):
        svc.complete_upload("ws-1", "doc-1", "a.pdf", "uploads/ws-1/doc-1/a.pdf", s3_bucket="evil-bucket")

    # Spoofed PDF (HTML bytes with .pdf extension)
    mock_s3.head.return_value = MagicMock(bucket="auth-bucket", content_length=20, content_type="application/pdf")
    mock_s3.get_bounded.return_value = MagicMock(body=b"<html>not a pdf</html>", content_type="application/pdf")
    with pytest.raises(ValueError, match="Invalid PDF header"):
        svc.complete_upload("ws-1", "doc-1", "a.pdf", "uploads/ws-1/doc-1/a.pdf")


def test_table_without_independent_grid_is_preserved_without_dispatch(tmp_path):
    pdf = _make_pdf_from_quadrant_image(tmp_path / "no-grid.pdf")
    markdown = "# Paper\n\nSource text.\n"
    element = {"type": "table", "id": "table-474", "damaged": True, "content": "Model Score 12",
               "page number": 1, "bounding box": [10, 20, 90, 80]}
    extraction = ODLExtractionResult("doc", markdown, [element], [], {}, {"pages": [1]})
    result = PDFRepair(lambda: pytest.fail("No publishable patch for this table")).repair(
        extraction, source_pdf=pdf,
    )
    assert result.markdown == markdown
    assert any(block.get("content") == "Model Score 12" for block in result.blocks)
    assert [(issue.target_id, issue.reason) for issue in result.unresolved] == [
        ("table-474", "insufficient_source_table_grid"),
    ]
    assert result.telemetry.calls_attempted == 0
