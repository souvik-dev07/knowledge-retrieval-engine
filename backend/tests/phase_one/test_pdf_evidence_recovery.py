import json
from hashlib import sha256

import pytest
from PIL import Image, ImageDraw

from aws.bedrock import BedrockClient
from phase1.extraction.odl import ODLExtractionResult
from phase1.repair.contracts import RegionAttestation
from phase1.repair.service import PDFRepair
from phase1.repair.vision.rendering import CropRequest, inspect_pdf_pages, render_page_crops
from tests.phase_one.test_pdf_repair import _response


@pytest.mark.parametrize("proposal, valid_crop, accepted", [
    ("Visible source text", True, True),
    ("Invented source text", True, False),
    ("Visible source text", False, False),
])
def test_empty_markdown_ocr_requires_matching_source_attestation(tmp_path, proposal, valid_crop, accepted):
    pdf = tmp_path / "scan.pdf"
    raster = Image.new("RGB", (240, 160), "white")
    ImageDraw.Draw(raster).text((20, 50), "Visible source text", fill="black")
    raster.save(pdf)
    ext = ODLExtractionResult("scan", "", [{"type": "image", "page number": 1}], [], {}, {"pages": [1]},
                              incomplete=True, incomplete_reasons=("empty_markdown",))
    page = inspect_pdf_pages(pdf)[1]
    image = render_page_crops(pdf, 1, page, [CropRequest("ocr-1", page.cropbox)])[0]["ocr-1"].image_bytes
    ref = RegionAttestation(sha256(pdf.read_bytes()).hexdigest(), 1, page.cropbox,
                            sha256(image).hexdigest() if valid_crop else "0" * 64, "Visible source text")
    calls = []

    class Runtime:
        def converse(self, **request):
            prompt = json.loads(request["messages"][0]["content"][0]["text"])
            calls.append(prompt["target_id"])
            return _response(json.dumps({
                "status": "repaired",
                **{k: prompt[k] for k in ("target_id", "source_version", "workspace_id", "kind")},
                "replacement": proposal,
            }))

    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(ext, source_pdf=pdf, attestations={"ocr-1": ref})
    assert calls == (["ocr-1"] if valid_crop else [])
    assert ("Visible source text" in result.markdown) is accepted
    assert any(b.get("evidence_origin") == "independent_source_crop" for b in result.blocks) is accepted


def test_chart_region_includes_axes_and_keeps_real_tables_separate():
    from phase1.repair.structure.chart_extents import chart_regions
    from phase1.repair.structure.layout import PageLayout, SourceText

    def item(ident, kind, box, text=None, **kwargs):
        return {"id": ident, "type": kind, "page": 1, "bbox": box, "content": text, **kwargs}

    title = item("title", "heading", [95, 280, 205, 295], "Measured values")
    table = item("grid", "table", [50, 80, 250, 258], rows=[{"cells": [{}, {}, {}, {}]}])
    mark = item("asset", "image", [25, 258, 48, 278])
    parts = [title, table, mark]
    for i, (y, value) in enumerate([(254, "50"), (215, "0"), (176, "-50"), (137, "-100"), (98, "-150")]):
        parts.append(item(f"v{i}", "paragraph", [23, y-4, 43, y+4], value))
    for i, (x, value) in enumerate([(52, "2010"), (115, "2015"), (180, "2020"), (245, "2025")]):
        parts.append(item(f"x{i}", "paragraph", [x-5, 62, x+5, 71], value))
    layout = PageLayout(320, tuple((SourceText(p["content"], p["bbox"][0], 320-p["bbox"][3],
                                               p["bbox"][2]-p["bbox"][0], p["bbox"][3]-p["bbox"][1]),)
                                    for p in parts if p["content"]))
    [chart] = list(chart_regions(parts, lambda _: layout))
    assert chart["bbox"] == [23, 62, 250, 295]
    assert {"grid", "asset", "v4", "x3"} <= set(chart["source_block_ids"])
    table["rows"][0]["cells"][0] = {"kids": [{"type": "paragraph", "content": "real cell"}]}
    assert list(chart_regions(parts, lambda _: layout)) == []


def test_positioned_panel_grid_keeps_rows_and_labels_local():
    from phase1.repair.structure.panel_tables import panel_grid
    from phase1.repair.structure.layout import SourceText

    def row(y, columns):
        return [SourceText(text, x, y, 11, 5) for text,x in zip(columns, (16, 42, 70), strict=True)]

    words = [*row(21, ["From","Until","Count"]), SourceText("1,000", 17, 40, 16, 5),
             *row(50, ["1000","1020","20"]), *row(58, ["1020","1040","25"]),
             *row(66, ["1040","1060","28"]), SourceText("Adjacent", 110, 58, 25, 5)]
    grid, labels = panel_grid(words, (10, 18, 100, 75), 120)
    assert grid.headers == ("From", "Until", "Count")
    assert [[cell.text for cell in row] for row in grid.rows] == [
        ["1000","1020","20"], ["1020","1040","25"], ["1040","1060","28"],
    ]
    assert [(word.text, word.x) for word in labels] == [("1,000", 17)]
    words[7] = SourceText("ambiguous", 70, 58, 11, 5)
    assert panel_grid(words, (10, 18, 100, 75), 120) is None


def test_numbered_math_without_equality_includes_underbrace_and_rejects_prose():
    from phase1.publication.source_displays import _display_rows
    from phase1.repair.structure.layout import PageLayout, SourceText

    expr = (SourceText("E[", 25, 50, 12, 10), SourceText("D(x) + D(y)", 40, 50, 54, 10),
            SourceText("(1)", 148, 50, 12, 10))
    labels = (SourceText("{z}", 38, 62, 15, 6), SourceText("L", 58, 65, 6, 6))
    prose = (SourceText("See equation", 20, 95, 61, 10), SourceText("(2)", 148, 95, 12, 10))
    [(label, _, spans)] = list(_display_rows(PageLayout(180, (expr, labels, prose))))
    assert label == "1"
    assert all(span in spans for span in labels)


@pytest.mark.parametrize("proposal, accepted", [
    (r"$$\underbrace{D(x) + D(y)}_{L}$$", True),
    (r"$$\underbrace{D(x)}_{L} + D(y)$$", False),
])
def test_complex_display_dispatch_and_exact_structure_attestation(tmp_path, proposal, accepted):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    from phase1.publication.source_displays import recover_numbered_displays
    from phase1.repair.source import read_source

    pdf = tmp_path / "display.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(300, 300)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F"): DictionaryObject({
            NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica"),
        })}),
    })
    content = DecodedStreamObject()
    content.set_data(b"BT /F 10 Tf 55 180 Td (D\\(x\\) + D\\(y\\)) Tj ET "
                     b"BT /F 10 Tf 255 180 Td (\\(1\\)) Tj ET BT /F 7 Tf 75 167 Td (L) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    writer.write(pdf)
    block = {"id": 1, "type": "paragraph", "content": "D(x) + D(y)", "page number": 1, "bounding box": [50,165,130,190]}
    ext = ODLExtractionResult("formula", "D(x) + D(y)\n", [block], [], {}, {"pages": [1]})
    source = read_source(ext, pdf)
    [target] = [b for b in recover_numbered_displays(source.structured, source.page_layout) if b["type"] == "formula"]
    ident, box = target["id"], target["bbox"]
    raster = render_page_crops(pdf, 1, source.physical_pages[1], [CropRequest(ident, box)])[0][ident]
    proof = RegionAttestation(source.source_sha256, 1, box, sha256(raster.image_bytes).hexdigest(),
                              r"$$\underbrace{D(x) + D(y)}_{L}$$")
    calls = []

    class Runtime:
        def converse(self, **request):
            prompt = json.loads(request["messages"][0]["content"][0]["text"])
            calls.append(prompt["target_id"])
            return _response(json.dumps({
                "status": "repaired",
                **{k: prompt[k] for k in ("target_id", "source_version", "workspace_id", "kind")},
                "replacement": proposal,
            }))

    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(ext, source_pdf=pdf, attestations={ident: proof})
    assert calls == [ident]
    assert any(b.get("evidence_origin") == "independent_source_crop" for b in result.blocks) is accepted
    assert any(issue.reason == "independent_transcription_mismatch" for issue in result.unresolved) is not accepted


@pytest.mark.parametrize("kind, caption, count", [
    ("heading", "Sample Table", 1),
    ("paragraph", "Sample Table", 1),
    ("paragraph", "See the table.", 0),
    ("paragraph", "Unmatched Table", 0),
])
def test_panel_discovery_uses_source_caption_after_heading_demotion(monkeypatch, kind, caption, count):
    from phase1.repair.structure import panel_tables
    from phase1.repair.structure.layout import PageLayout, SourceText

    columns = (16, 44, 72, 100, 128)
    words = [SourceText(text, x, 20, 11, 5)
             for text, x in zip(("Sample", "Table"), (16, 32))]
    words.extend(SourceText(text, x, 35, 11, 5) for text, x in zip(("From", "To", "One", "Two", "Sum"), columns))
    blocks = [{"id": "caption", "type": kind, "page": 1, "bbox": [16, 95, 44, 100], "content": caption}]
    for index, y in enumerate((50, 58, 66)):
        values = [str(100 + index + col) for col in range(5)]
        words.extend(SourceText(text, x, y, 11, 5) for text, x in zip(values, columns))
        blocks.append({"id": str(index), "type": "paragraph", "page": 1,
                       "bbox": [16, 120-y-5, 139, 120-y], "content": " ".join(values)})
    monkeypatch.setattr(panel_tables, "visible_words", lambda *_: (160, 120, words))
    tables = [b for b in panel_tables.recover_panel_tables(blocks, lambda _: PageLayout(120, ()), object())
              if b.get("grid_verified")]
    assert len(tables) == count
    if tables:
        assert [cell["text"] for cell in tables[0]["rows"][-1]] == ["102", "103", "104", "105", "106"]


def test_verified_multiline_panel_caption_links_only_aligned_same_header_group():
    from phase1.repair.structure.panel_tables import _matches_positioned_caption, associate_panel_captions
    from phase1.repair.structure.layout import SourceText
    caption={"id":"caption","type":"paragraph","content":"Annual measures table","page":1,"bbox":[10,160,70,190]}
    words=(SourceText("Annual",10,12,25,9),SourceText("measures",10,23,35,9),SourceText("table",48,23,19,9))
    assert _matches_positioned_caption(caption,words,200)
    a={"id":"a","type":"table","page":1,"bbox":[10,65,90,150],"headers":["Label","Value"],"grid_verified":True}
    b={"id":"b","type":"table","page":1,"bbox":[100,70,180,150],"headers":["Label","Value"],"grid_verified":True}
    unrelated={"id":"c","type":"table","page":1,"bbox":[100,5,180,50],"headers":["Other","Value"],"grid_verified":True}
    associate_panel_captions([a,b,unrelated],[caption])
    assert a["caption_id"]==b["caption_id"]=="caption"
    assert "caption_id" not in unrelated
    assert caption["type"]=="caption"
    other={**caption,"id":"competing","type":"paragraph","bbox":[100,160,160,190]}
    for panel in (a,b):panel.pop("caption_id")
    associate_panel_captions([a,b],[caption,other])
    assert "caption_id" not in a and "caption_id" not in b
