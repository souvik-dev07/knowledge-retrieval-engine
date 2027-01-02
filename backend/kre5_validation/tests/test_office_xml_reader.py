"""Unit tests for stdlib DOCX and PPTX XML extractors including security guards."""

from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2.contracts import EvidenceKind  # noqa: E402
from src.kre_core.phase2.office_xml_reader import extract_docx_to_canonical, extract_pptx_to_canonical  # noqa: E402
from src.kre_core.phase2.structured import StructuredDataError  # noqa: E402


class TestOfficeXmlReader(unittest.TestCase):
    def test_docx_extracts_headings_paragraphs_and_tables(self) -> None:
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Architecture</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Alpha engine runs deterministically.</w:t></w:r></w:p>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Metric</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:p><w:r><w:t>Value</w:t></w:r></w:p></w:tc></w:tr>'
            '<w:tr><w:tc><w:p><w:r><w:t>Latency</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:p><w:r><w:t>12ms</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '</w:body></w:document>'
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.docx"
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("word/document.xml", xml)
            doc = extract_docx_to_canonical(p, workspace_id="ws1", source_id="doc1")
            self.assertEqual(doc.source_format, "docx")
            self.assertTrue(doc.doc_authoritative_for_phase2)
            self.assertEqual(len(doc.content_hash), 64)
            kinds = [r.kind for r in doc.regions]
            self.assertEqual(kinds, [EvidenceKind.HEADING, EvidenceKind.NARRATIVE, EvidenceKind.TABLE])
            self.assertIn("Architecture", doc.regions[1].heading_path)
            self.assertIn("12ms", doc.regions[2].raw_text)

    def test_pptx_extracts_ordered_slides_and_notes(self) -> None:
        s1 = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree>'
            '<p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
            '<p:txBody><a:p><a:r><a:t>Overview</a:t></a:r></a:p></p:txBody></p:sp>'
            '<p:sp><p:nvSpPr><p:nvPr/></p:nvSpPr>'
            '<p:txBody><a:p><a:r><a:t>Budget is 500 USD.</a:t></a:r></a:p></p:txBody></p:sp>'
            '</p:spTree></p:cSld></p:sld>'
        )
        s2 = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree>'
            '<p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
            '<p:txBody><a:p><a:r><a:t>Roadmap</a:t></a:r></a:p></p:txBody></p:sp>'
            '<p:sp><p:nvSpPr><p:nvPr/></p:nvSpPr>'
            '<p:txBody><a:p><a:r><a:t>Phase 2 starts Q3.</a:t></a:r></a:p></p:txBody></p:sp>'
            '</p:spTree></p:cSld></p:sld>'
        )
        n1 = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:p><a:r><a:t>Explain assumptions clearly.</a:t></a:r></a:p></p:notes>'
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "deck.pptx"
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("ppt/slides/slide2.xml", s2)
                zf.writestr("ppt/slides/slide1.xml", s1)
                zf.writestr("ppt/notesSlides/notesSlide1.xml", n1)
            doc = extract_pptx_to_canonical(p, workspace_id="ws1", source_id="deck1")
            self.assertEqual(doc.source_format, "pptx")
            self.assertEqual(doc.total_pages, 2)
            self.assertEqual(len(doc.regions), 2)
            self.assertEqual(doc.regions[0].locator.pdf_page_number, 1)
            self.assertIn("Explain assumptions clearly.", doc.regions[0].raw_text)
            self.assertEqual(doc.regions[1].locator.pdf_page_number, 2)
            self.assertIn("Roadmap", doc.regions[1].heading_path[1])

    def test_rejects_xxe_doctype_in_docx(self) -> None:
        bad = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><w:document/>'
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "evil.docx"
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("word/document.xml", bad)
            with self.assertRaises(StructuredDataError):
                extract_docx_to_canonical(p, workspace_id="ws1", source_id="evil")


if __name__ == "__main__":
    unittest.main()
