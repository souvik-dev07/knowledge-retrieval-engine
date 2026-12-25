from xml.etree import ElementTree

from phase1.extraction.offline_pdf import _paragraphs


def test_trailing_links_do_not_quarantine_complete_prose_or_become_evidence():
    namespace = "http://www.w3.org/1999/xhtml"
    tag = lambda name: f"{{{namespace}}}{name}"
    page = ElementTree.Element(tag("page"), {"height": "800"})
    flow = ElementTree.SubElement(page, tag("flow"))
    block = ElementTree.SubElement(flow, tag("block"), {
        "xMin": "20", "xMax": "400", "yMin": "10", "yMax": "60",
    })
    lines = [
        "The engine improves inference using a different attention mechanism.",
        "This architecture supports arbitrary sequence lengths with lower cost.",
        "Code: https://example.com/code",
        "Webpage: https://example.com/details",
    ]
    for i, text in enumerate(lines):
        line = ElementTree.SubElement(block, tag("line"), {
            "xMin": "20", "xMax": "400", "yMin": str(10 + i * 12), "yMax": str(20 + i * 12),
        })
        for word in text.split():
            ElementTree.SubElement(line, tag("word")).text = word

    prose, metadata = list(_paragraphs(page, 1))
    assert prose["content"] == "\n".join(lines[:2])
    assert "structural_unresolved_reason" not in prose
    assert metadata["content"] == "\n".join(lines[2:])
    assert metadata["structural_unresolved_reason"] == "offline_text_requires_layout_review"
    assert prose["bbox"][1] > metadata["bbox"][1]
    assert prose["locator"]["line_end"] == 2
    assert metadata["locator"]["line_start"] == 3
