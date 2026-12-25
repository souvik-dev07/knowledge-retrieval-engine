"""Source fidelity across physically wrapped PDF prose, independent fixtures."""
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from phase1.extraction.offline_pdf import _continuous_prose
from phase1.extraction.offline_prose import merge_prose_fragments, physical_prose_slice
from phase2.chunking.narrative import chunk_text
from phase2.chunking.service import ContextAwareChunker
from phase2.indexing.lexical_tokenizer import tokenize_lexical


def _source_blocks():
    a = dict(id="line-A", page=1, type="paragraph", bbox=[50, 700, 430, 712],
             content="An industrial press operates using a high-",
             locator={"page": 1, "flow": 1, "block": 1}, text_provenance="pdf_text_layer")
    b = dict(id="line-B", page=1, type="paragraph", bbox=[50, 684, 430, 696],
             content="pressure hydraulic circuit to position each component.",
             locator={"page": 1, "flow": 1, "block": 2}, text_provenance="pdf_text_layer")
    return a, b


def _write_pdf(path: Path, a, b):
    writer = PdfWriter()
    page = writer.add_blank_page(width=600, height=800)
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({
        NameObject("/F1"): DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                             NameObject("/BaseFont"): NameObject("/Helvetica"),
                                             NameObject("/Subtype"): NameObject("/Type1")})})})
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 50 700 Td ({a['content']}) Tj ET\n"
                    f"BT /F1 12 Tf 50 684 Td ({b['content']}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


def _chunk(merged):
    return ContextAwareChunker().chunk(merged["content"], {
        "publication_schema": 2, "blocks": [merged], "source_pages": [1],
        "document_id": "synthetic-press", "source_version": "v1", "published_version": "v1",
    })


def test_phase2_canonical_source_keeps_printed_wrap_and_logical_projection(tmp_path):
    a, b = _source_blocks()
    pdf = tmp_path / "physical-source.pdf"
    _write_pdf(pdf, a, b)
    [merged] = merge_prose_fragments([a, b], _continuous_prose)
    assert "high-pressure" in merged["content"]
    result = _chunk(merged)
    canonical = result["blocks"][merged["id"]]
    expected = a["content"] + "\n" + b["content"]
    assert canonical["content"] == expected
    assert canonical["logical_content"] == merged["content"]
    assert " ".join(canonical["content"].split()) in " ".join(PdfReader(pdf).pages[0].extract_text().split())
    assert chunk_text(result["chunks"][0], result["blocks"]) == expected
    start = expected.index("high-")
    end = start + len("high-\npressure")
    assert physical_prose_slice(canonical, start, end) == ("high-\npressure", start, end)
    assert "high-pressure" in tokenize_lexical(expected)


def test_mismatched_source_fragments_are_not_published_as_evidence():
    a, b = _source_blocks()
    [merged] = merge_prose_fragments([a, b], _continuous_prose)
    assert merged["physical_wrap_offsets"]
    corrupted = {**merged, "content": merged["content"].replace("hydraulic", "pneumatic")}
    result = _chunk(corrupted)
    canonical = result["blocks"][merged["id"]]
    assert canonical["status"] == "unresolved"
    assert canonical["reason"] == "positioned_prose_source_mismatch"
    assert not result["chunks"]
