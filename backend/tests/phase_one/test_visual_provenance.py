"""Offline rendering and publication checks with a captured provider request."""

from hashlib import sha256
from io import BytesIO

from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from aws.bedrock import BedrockClient
from phase1.publication.grounding import ground_publication
from phase1.repair.service import PDFRepair
from phase1.repair.vision.qualification import BoundedRegion, QualificationCrop, RepairKind
from phase1.repair.vision.qualification_dispatch import _extract_crop_source_text
from phase1.repair.vision.rendering import CropRequest, inspect_pdf_pages, render_page_crops
from phase2.chunking.service import ContextAwareChunker
from tests.phase_one.test_pdf_repair import _ASSET_URL, _IMAGE_LINE, _extraction, _response
from tests.phase_one.test_phase1_comprehensive import _make_pdf_from_quadrant_image


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_offset_cropbox_matches_the_region_sent_to_the_provider(tmp_path, rotation):
    original = _make_pdf_from_quadrant_image(tmp_path / "quadrants.pdf", rotation=rotation)
    source_page = PdfReader(original).pages[0]
    source_page.cropbox.lower_left = (50, 50)
    source_page.cropbox.upper_right = (100, 100)
    writer = PdfWriter()
    writer.add_page(source_page)
    path = tmp_path / "cropbox.pdf"
    writer.write(path)

    crop_map, _ = render_page_crops(path, 1, inspect_pdf_pages(path)[1], [CropRequest("green", [52, 52, 58, 58])])
    with Image.open(BytesIO(crop_map["green"].image_bytes)) as image:
        red, green, blue = image.convert("RGB").getpixel((image.width // 2, image.height // 2))
        assert green > 200 and red < 50 and blue < 50


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_qualification_source_text_comes_from_the_same_localized_crop(tmp_path, rotation):
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=400)
    page.cropbox.lower_left = (200, 200)
    page.cropbox.upper_right = (400, 400)
    page.rotate(rotation)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }),
        }),
    })
    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 12 Tf 220 240 Td (Grounded 818) Tj ET\n"
        b"BT /F1 12 Tf 320 355 Td (Other 723) Tj ET\n"
        b"BT /F1 12 Tf 20 40 Td (Decoy 999) Tj ET\n"
    )
    page.replace_contents(stream)
    pdf = tmp_path / "rotated-labels.pdf"
    writer.write(pdf)
    region = BoundedRegion("figure", 1, (213, 231, 302, 257), RepairKind.FIGURE)
    crop = QualificationCrop(region, "", "", 0, 0, 150)
    assert _extract_crop_source_text(pdf, crop) == "Grounded 818"


@pytest.fixture
def verify_figure(tmp_path):
    path = _make_pdf_from_quadrant_image(tmp_path / "figure.pdf")
    requests = []

    class Runtime:
        def converse(self, **kwargs):
            content = kwargs["messages"][0]["content"]
            requests.append(content[1]["image"]["source"]["bytes"])
            return _response("Four panels contain red, green, blue, and yellow.")

    def run(bbox, markdown=_IMAGE_LINE):
        extraction = _extraction(markdown, elements=[
            {"id": "figure", "type": "image", "source": _ASSET_URL, "page number": 1, "bounding box": bbox},
        ])
        result = PDFRepair(lambda: BedrockClient(Runtime())).repair(extraction, source_pdf=path, stubbed=True)
        return path, result, sha256(requests[0]).hexdigest()

    return run


@pytest.mark.parametrize("markdown", [_IMAGE_LINE, "A paragraph with no figure reference."])
def test_localized_provenance_uses_the_dispatched_bytes(verify_figure, markdown):
    bbox = [10, 10, 90, 90]
    _, result, dispatched = verify_figure(bbox, markdown)
    record = result.figure_descriptions["figure"]
    assert record["generation_origin"] == "source_crop"
    assert record["crop_sha256"] == record["image_sha256"] == dispatched
    assert record["crop_bbox"] == bbox
    assert "verification" not in record
    figure = next(block for block in result.blocks if block["id"] == "figure")
    assert figure["status"] == "unresolved"
    assert figure["reason"] == "visual_description_unverified"
    outcome = next(row for row in result.target_outcomes if row["target_id"] == "figure")
    assert outcome["sent"] and outcome["unresolved"] and not outcome["accepted"]
    assert outcome["reason"] == figure["reason"]
    assert result.image_counts["successful"] == 0
    assert result.image_counts["unresolved"] == 1


def test_full_page_description_does_not_claim_a_localized_crop(verify_figure):
    _, result, dispatched = verify_figure(None)
    record = result.figure_descriptions["figure"]
    assert record["generation_origin"] == "source_page"
    assert record["image_sha256"] == dispatched
    assert "crop_sha256" not in record
    assert "crop_bbox" not in record


@pytest.mark.parametrize("tamper", [
    None, "missing", "description", "page", "crop_bbox", "origin", "image_sha256", "figure_id",
])
def test_only_bound_independent_transcription_reaches_typed_evidence(verify_figure, tamper):
    bbox = [10, 10, 90, 90]
    path, result, dispatched = verify_figure(bbox)
    publication = result.blocks_payload(filename=path.name)
    record = publication["figures"]["figure"]
    record["verification"] = {
        "kind": "source_transcription", "pdf_sha256": sha256(path.read_bytes()).hexdigest(),
        "crop_sha256": dispatched, "bbox": bbox, "figure_id": "figure", "page": 1,
        "description_sha256": sha256(record["description"].encode()).hexdigest(),
    }
    if tamper == "missing":
        record.pop("verification")
    elif tamper == "description":
        record["description"] = "A different description swapped in after review."
    elif tamper == "page":
        record["verification"]["page"] = 2
    elif tamper == "crop_bbox":
        record["crop_bbox"] = [12, 12, 88, 88]
    elif tamper == "origin":
        record["generation_origin"] = "source_asset"
    elif tamper == "image_sha256":
        record["image_sha256"] = "f" * 64
    elif tamper == "figure_id":
        record["verification"]["figure_id"] = "another-figure"

    grounded = ground_publication(result.markdown, publication, path)
    grounded_figure = next(block for block in grounded["blocks"] if block["id"] == "figure")
    chunks = ContextAwareChunker().chunk(result.markdown, grounded)
    assert ("figure" in chunks["typed_evidence_ids"]) is (tamper is None)
    assert ("description" in grounded_figure) is (tamper is None)
    assert ("description" in chunks["blocks"]["figure"]) is (tamper is None)
    assert grounded["document_status"] == ("COMPLETE" if tamper is None else "PARTIAL")


def test_grouped_figure_status_is_not_taken_from_excluded_image_components(verify_figure):
    from phase1.repair.report import _image_rejections

    bbox = [10, 10, 90, 90]
    path, result, crop_hash = verify_figure(bbox)
    figure = next(block for block in result.blocks if block["id"] == "figure")
    components = [
        {"id": "a", "type": "image", "status": "excluded", "figure_id": "figure"},
        {"id": "b", "type": "paragraph", "status": "excluded", "figure_id": "figure"},
    ]
    records = result.figure_descriptions
    source_hash = sha256(path.read_bytes()).hexdigest()
    assert _image_rejections([figure, *components], records, result.source_version, source_hash) == {
        "figure": "visual_description_unverified",
    }
    records["figure"]["verification"] = {
        "kind": "source_transcription", "pdf_sha256": source_hash,
        "crop_sha256": crop_hash, "bbox": bbox, "figure_id": "figure", "page": 1,
        "description_sha256": sha256(records["figure"]["description"].encode()).hexdigest(),
    }
    assert _image_rejections([dict(figure, status="evidence"), *components],
                             records, result.source_version, source_hash) == {}
