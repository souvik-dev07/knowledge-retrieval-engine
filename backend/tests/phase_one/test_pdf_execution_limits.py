import json
from io import BytesIO
from types import SimpleNamespace

import pytest

from phase1.extraction.odl import PDFExtractor
from phase1.repair.pending import available_image_requests
from aws.payroll import Scope, Usage, UsageLedger


def test_odl_reservation_survives_restart_and_preserves_completed_response(tmp_path):
    calls = []

    def invoke(**kwargs):
        document = json.loads(kwargs["Payload"])["documents"][0]["document_id"]
        calls.append(document)
        if document == "failed":
            raise TimeoutError
        return {"Payload": BytesIO(json.dumps({"results": [
            {"document_id": document, "markdown": "Text", "elements": []},
        ]}).encode())}

    aws = SimpleNamespace(
        s3=lambda: SimpleNamespace(generate_presigned_url=lambda *a, **kw: "temporary"),
        lambda_client=lambda: SimpleNamespace(invoke=invoke),
    )
    path = tmp_path / "attempts.sqlite"
    def run(doc):
        return PDFExtractor(aws, attempt_path=path, max_attempts=2).extract_pdf("bucket", doc, doc, source_version="immutable-version")
    assert run("done").markdown == "Text"
    with pytest.raises(RuntimeError):
        run("failed")
    assert run("done").markdown == "Text"
    with pytest.raises(RuntimeError, match="uncertain"):
        run("failed")
    with pytest.raises(RuntimeError, match="limit"):
        run("other")
    assert calls == ["done", "failed"]


def test_image_preflight_uses_shared_reserved_and_uncertain_capacity():
    ledger = UsageLedger()
    scope = Scope("ws", "one")
    ledger.configure_global(Usage(calls=12, image_requests=4))
    ledger.configure(scope, Usage(calls=12, image_requests=3))
    usage = Usage(calls=1, image_requests=1)
    ledger._settle(scope, ledger._reserve(scope, usage), None)
    ledger._reserve(scope, usage)
    assert available_image_requests(ledger, scope) == 1
    assert available_image_requests(ledger, Scope("ws", "two")) == 2


@pytest.mark.parametrize("drawing, skipped", [("", True), ("15 140 10 10 re f", False)])
def test_furniture_page_needs_no_model_but_visible_graphic_does(tmp_path, drawing, skipped):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    from phase1.extraction.odl import ODLExtractionResult
    from phase1.repair.service import PDFRepair
    from phase2.chunking.service import ContextAwareChunker

    pdf = tmp_path / "example.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(300, 300)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F"): DictionaryObject({
            NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica"),
        })}),
    })
    content = DecodedStreamObject()
    content.set_data(f"BT /F 10 Tf 270 12 Td (1) Tj ET BT /F 10 Tf 35 320 Td (Offpage) Tj ET {drawing}".encode())
    page[NameObject("/Contents")] = writer._add_object(content)
    writer.write(pdf)
    element = {"id": "text", "type": "paragraph", "page number": 2, "content": "Text."}
    writer.add_blank_page(300, 300)
    writer.write(pdf)
    ext = ODLExtractionResult("example", "Text.", [element], [], {}, {"reported_page_count": 2},
                              incomplete=True, incomplete_reasons=("incomplete_page_coverage",))
    result = PDFRepair().repair(ext, source_pdf=pdf, deterministic_only=True)
    artifact = ContextAwareChunker().chunk(result.markdown, result.blocks_payload(filename=pdf.name))
    assert (1 not in artifact["missing_pages"]) == skipped
    assert any(issue.target_id == "missing-page-1" for issue in result.unresolved) != skipped
