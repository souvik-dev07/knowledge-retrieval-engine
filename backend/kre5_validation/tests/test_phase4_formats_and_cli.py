"""Phase 4 tests for non-PDF formats (DOCX, PPTX, TXT/log), recovery, multi-req isolation, and CLI."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.main import main as cli_main  # noqa: E402
from src.kre_core.phase2 import (  # noqa: E402
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    extract_docx_to_canonical,
    extract_pptx_to_canonical,
)
from src.kre_core.phase3 import Phase3Slice3Engine, Slice3QueryRequest  # noqa: E402
from src.kre_core.phase4 import Phase4VerificationRequest, Phase4VerifierEngine, VerificationDecision  # noqa: E402


def _create_docx(path: Path, heading: str, body: str) -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>{heading}</w:t></w:r></w:p>'
        f'<w:p><w:r><w:t>{body}</w:t></w:r></w:p>'
        '</w:body></w:document>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def _create_pptx(path: Path, title: str, body: str) -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree>'
        '<p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
        f'<p:txBody><a:p><a:r><a:t>{title}</a:t></a:r></a:p></p:txBody></p:sp>'
        f'<p:sp><p:nvSpPr><p:nvPr/></p:nvSpPr><p:txBody><a:p><a:r><a:t>{body}</a:t></a:r></a:p></p:txBody></p:sp>'
        '</p:spTree></p:cSld></p:sld>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", xml)


class Phase4FormatsAndRecoveryTests(unittest.TestCase):
    def test_docx_pptx_txt_log_locators_verified_without_invented_pdf_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            store = t / "store"
            pipe = Phase2Pipeline(store, vector_store=JsonVectorStore(store), qdrant_status="local_json")
            ws = "ws_fmt"

            docx_p = t / "sop.docx"
            _create_docx(docx_p, "Escalation Workflow", "Severity one outages escalate to the primary oncall engineer within 10 minutes.")
            pipe.ingest_document(extract_docx_to_canonical(docx_p, workspace_id=ws, source_id="sop_docx"))

            pptx_p = t / "deck.pptx"
            _create_pptx(pptx_p, "Latency Targets", "P95 API latency budget is 250 milliseconds across all regional gateways.")
            pipe.ingest_document(extract_pptx_to_canonical(pptx_p, workspace_id=ws, source_id="deck_pptx"))

            log_doc = CanonicalDocument(
                workspace_id=ws, source_id="app_log", source_version="v1", content_hash="b" * 64,
                source_format="txt", title="app.log", total_pages=1,
                doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
                regions=(
                    CanonicalRegion(
                        evidence_id="ev_log0000000000001", workspace_id=ws, source_id="app_log", source_version="v1",
                        content_hash="b" * 64, kind=EvidenceKind.NARRATIVE, order_index=1,
                        raw_text="2026-12-01 10:15:00 ERROR PaymentGateway timeout after 3000ms",
                        repaired_text="2026-12-01 10:15:00 ERROR PaymentGateway timeout after 3000ms",
                        heading_path=("app.log",),
                        locator=SourceLocator(kind="text_line", line_start=1, line_end=1, region_ids=("line_1",)),
                        trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=True,
                    ),
                ),
                source_artifacts={},
            )
            pipe.ingest_document(log_doc)

            eng = Phase4VerifierEngine(pipe.reader)

            pkt_docx = eng.verify(Phase4VerificationRequest(workspace_id=ws, query="When do severity one outages escalate to oncall?"))
            self.assertEqual(pkt_docx.decision, VerificationDecision.VERIFIED)
            self.assertTrue(pkt_docx.ready_for_phase5)
            docx_ev = next(e for e in pkt_docx.verified_evidence if e.source_id == "sop_docx")
            self.assertIsNone(docx_ev.locator["pdf_page_number"])
            self.assertIn("non_pdf_docx_no_physical_page", docx_ev.warnings)

            pkt_pptx = eng.verify(Phase4VerificationRequest(workspace_id=ws, query="What is the P95 API latency budget?"))
            self.assertEqual(pkt_pptx.decision, VerificationDecision.VERIFIED)
            self.assertTrue(any(e.source_id == "deck_pptx" for e in pkt_pptx.verified_evidence))

            pkt_log = eng.verify(Phase4VerificationRequest(workspace_id=ws, query="Show PaymentGateway timeout error"))
            self.assertEqual(pkt_log.decision, VerificationDecision.VERIFIED)
            self.assertTrue(any(e.source_id == "app_log" and e.locator["line_start"] == 1 for e in pkt_log.verified_evidence))

            # CLI --phase4 smoke test (zero paid calls, JSON output).
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "--phase4", "--workspace", ws, "--phase2-dir", str(store),
                    "--query", "What is the P95 API latency budget?", "--json",
                ])
            self.assertEqual(rc, 0)
            cli_out = json.loads(buf.getvalue())
            self.assertEqual(cli_out["decision"], "verified")
            self.assertTrue(cli_out["ready_for_phase5"])
            self.assertFalse(cli_out["semantic_provider_used"])

    def test_caption_only_triggers_bounded_recovery_and_fails_closed_if_no_table_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            pipe = Phase2Pipeline(store, vector_store=JsonVectorStore(store), qdrant_status="local_json")
            ws = "ws_rec"

            doc_with_table = CanonicalDocument(
                workspace_id=ws, source_id="paper_tbl", source_version="v1", content_hash="c" * 64,
                source_format="pdf", title="Table Paper", total_pages=2,
                doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
                regions=(
                    CanonicalRegion(
                        evidence_id="ev_cap0000000000001", workspace_id=ws, source_id="paper_tbl", source_version="v1",
                        content_hash="c" * 64, kind=EvidenceKind.CAPTION, order_index=1,
                        raw_text="Table 2: Benchmark latency cost comparison across engines.",
                        repaired_text="Table 2: Benchmark latency cost comparison across engines.",
                        heading_path=("Results",),
                        locator=SourceLocator(kind="pdf_region", pdf_page_number=1, bbox=(10.0, 20.0, 300.0, 40.0), coord_convention="pdf_bottom_left_pt", region_ids=("cap1",)),
                        trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
                    ),
                    CanonicalRegion(
                        evidence_id="ev_tbl0000000000002", workspace_id=ws, source_id="paper_tbl", source_version="v1",
                        content_hash="c" * 64, kind=EvidenceKind.TABLE, order_index=2,
                        raw_text="| Engine | Latency | Cost |\n| --- | --- | --- |\n| Core | 12ms | 4 USD |",
                        repaired_text="| Engine | Latency | Cost |\n| --- | --- | --- |\n| Core | 12ms | 4 USD |",
                        heading_path=("Results",),
                        locator=SourceLocator(kind="pdf_region", pdf_page_number=1, bbox=(10.0, 60.0, 300.0, 140.0), coord_convention="pdf_bottom_left_pt", region_ids=("tbl1",)),
                        trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
                    ),
                ),
                source_artifacts={},
            )
            pipe.ingest_document(doc_with_table)

            # Force a caption-only initial Phase 3 result to verify neighbor-page recovery!
            s3 = Phase3Slice3Engine(pipe.reader).execute(Slice3QueryRequest(workspace_id=ws, query="What is the cost in Table 2?"))
            rr = s3.requirement_results[0]
            cap_ev = next(ev for ev in rr.primary_evidence if ev.citation.evidence_id == "ev_cap0000000000001")
            s3_cap_only = replace(s3, requirement_results=(replace(rr, primary_evidence=(replace(cap_ev, match_precision="exact_caption_only"),)),))

            eng = Phase4VerifierEngine(pipe.reader)
            pkt_rec = eng.verify(Phase4VerificationRequest(
                workspace_id=ws, query="What is the cost in Table 2?", slice3_result=s3_cap_only,
                enable_recovery=True, max_recovery_candidates=4,
            ))
            self.assertTrue(pkt_rec.recovery.attempted)
            self.assertIn("ev_tbl0000000000002", pkt_rec.recovery.recovered_evidence_ids)
            self.assertTrue(pkt_rec.ready_for_phase5)

            # Without recovery, caption-only fails closed for a table value query.
            pkt_norec = eng.verify(Phase4VerificationRequest(
                workspace_id=ws, query="What is the cost in Table 2?", slice3_result=s3_cap_only,
                enable_recovery=False,
            ))
            self.assertEqual(pkt_norec.decision, VerificationDecision.INSUFFICIENT)
            self.assertFalse(pkt_norec.ready_for_phase5)


if __name__ == "__main__":
    unittest.main()
