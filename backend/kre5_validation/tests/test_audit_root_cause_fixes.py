"""Offline regression tests for the 60-question failure-stage audit root-cause fixes."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from benchmarks.scorer_v2 import score_answer_v2  # noqa: E402
from src.kre_core.phase2 import (  # noqa: E402
    AggregateSpec,
    BM25IndexStore,
    CanonicalDocument,
    CanonicalRegion,
    EvidenceChunk,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    StructuredPlan,
    TitanV2EmbeddingProvider,
    TrustLevel,
    ingest_csv_streaming,
)
from src.kre_core.phase3 import decompose_query, validate_plan_intent_against_query  # noqa: E402
from src.kre_core.phase3.bedrock_planner import BedrockStructuredPlanProvider  # noqa: E402
from src.kre_core.phase3.router import load_registered_datasets_from_reader  # noqa: E402
from src.kre_core.phase4 import BedrockSemanticVerifierProvider  # noqa: E402
from src.kre_core.phase5 import BedrockAnswerGenerator  # noqa: E402


class AuditRootCauseFixesTests(unittest.TestCase):
    def test_all_four_bedrock_adapters_enforce_total_max_attempts_one(self) -> None:
        captured: list[dict] = []

        def _fake_client(service_name, *, region_name=None, endpoint_url=None, config=None, **kwargs):
            captured.append({"service": service_name, "retries": getattr(config, "retries", None)})
            return object()

        with patch("src.kre_core.phase3.bedrock_planner.get_aws_client", _fake_client), \
             patch("src.kre_core.phase4.bedrock_verifier.get_aws_client", _fake_client), \
             patch("src.kre_core.phase5.bedrock_generator.get_aws_client", _fake_client), \
             patch("src.kre_core.phase2.embeddings.get_aws_client", _fake_client):
            BedrockStructuredPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1")._get_client()
            BedrockSemanticVerifierProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1")._get_client()
            BedrockAnswerGenerator(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1")._get_client()
            TitanV2EmbeddingProvider(region_name="ap-south-1")._get_client()

        self.assertEqual(len(captured), 4)
        for item in captured:
            self.assertEqual(item["retries"], {"total_max_attempts": 1, "mode": "standard"})

    def test_missing_explicit_period_filter_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "jobs.csv"
            fp.write_text("Series_ref,Period,Data_value\nS1,2025.03,99000\nS1,2026.03,100537\n", encoding="utf-8")
            ds = ingest_csv_streaming(fp, workspace_id="ws", source_id="jobs", source_version="v1")
            unfiltered_plan = StructuredPlan(
                workspace_id="ws", dataset_id="jobs", sheet_id=ds.descriptor.sheet_id, source_version="v1",
                aggregates=(AggregateSpec(alias="total_jobs", fn="sum", column_id="c003"),),
            )
            err = validate_plan_intent_against_query(
                unfiltered_plan, ds, "What are the March 2026 filled jobs for series S1?",
            )
            self.assertEqual(err, "missing_explicit_period_filter:2026.03")

    def test_generic_structured_routing_preserves_narrative_queries(self) -> None:
        structured_qs = [
            "How many bills: number of bill records with Year 2005?",
            "For employment series AB12, what is the Data_value for period 2011.06?",
            "What share of total net sales came from services in June 2026?",
            "What was the quarterly revenue increase from June 2025 to June 2026?",
        ]
        for q in structured_qs:
            pr = decompose_query(q, workspace_id="ws", pinned_generation="g1", available_sources=[], km={})
            self.assertEqual(pr.planned_requirements[0].route_capability, "structured_csv_xlsx", msg=q)

        narrative_qs = [
            "How does model depth increase generalization performance?",
            "Why do engineering teams share code review guidelines?",
            "Explain how a change in learning rate affects convergence.",
        ]
        for q in narrative_qs:
            pr = decompose_query(q, workspace_id="ws", pinned_generation="g1", available_sources=[], km={})
            self.assertEqual(pr.planned_requirements[0].route_capability, "narrative", msg=q)

    def test_loader_includes_verified_pdf_tables_and_excludes_uncertain_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = "ws_pdft"
            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            sd = {
                "header_rows": [["line_item", "Q2_2026"]],
                "records": [{"row_index": 1, "row_group": "Revenue", "values": {"line_item": "Services", "Q2_2026": "30,739"}}],
            }
            ver_tbl = CanonicalRegion(
                evidence_id="ev_ver_tbl", workspace_id=ws, source_id="filing_pdf", source_version="v1", content_hash="1" * 64,
                kind=EvidenceKind.TABLE, order_index=1, raw_text="Services | 30,739", repaired_text="Services | 30,739",
                heading_path=("filing_pdf",), locator=SourceLocator(kind="pdf_region", pdf_page_number=4, bbox=(10, 10, 200, 100), region_ids=("ev_ver_tbl",)),
                trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=False, structured_data=sd,
            )
            unc_tbl = CanonicalRegion(
                evidence_id="ev_unc_tbl", workspace_id=ws, source_id="filing_pdf", source_version="v1", content_hash="1" * 64,
                kind=EvidenceKind.TABLE, order_index=2, raw_text="Inventories | 11,092", repaired_text="Inventories | 11,092",
                heading_path=("filing_pdf",), locator=SourceLocator(kind="pdf_region", pdf_page_number=6, bbox=(10, 10, 200, 100), region_ids=("ev_unc_tbl",)),
                trust_level=TrustLevel.UNCERTAIN, disposition=RegionDisposition.INDEXED, embed_eligible=False, structured_data=sd,
            )
            pipe.ingest_document(CanonicalDocument(ws, "filing_pdf", "v1", "1" * 64, "pdf", "Filing", 6, True, True, (), (ver_tbl, unc_tbl), {}))
            reg_ds, _ = load_registered_datasets_from_reader(pipe.reader(ws))
            ds_ids = [e.dataset.descriptor.dataset_id for e in reg_ds]
            self.assertIn("ev_ver_tbl", ds_ids)
            self.assertNotIn("ev_unc_tbl", ds_ids)

    def test_bm25_light_singular_plural_variants_keep_exact_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bm = BM25IndexStore(Path(tmp))
            c_pl = EvidenceChunk(
                chunk_id="ck_pl", workspace_id="ws", source_id="s1", source_version="v1", content_hash="1" * 64,
                chunk_index=1, kind=EvidenceKind.TABLE_ROW, text="Inventories June 2026 balance 11,092",
                text_hash="h1", token_estimate=8, heading_path=("s1",), source_evidence_ids=("e1",),
                locator=SourceLocator(kind="pdf_region", pdf_page_number=6, bbox=(0, 0, 10, 10), region_ids=("e1",)),
                trust_level=TrustLevel.UNCERTAIN, trust_reasons=(),
            )
            c_ex = EvidenceChunk(
                chunk_id="ck_ex", workspace_id="ws", source_id="s1", source_version="v1", content_hash="1" * 64,
                chunk_index=2, kind=EvidenceKind.NARRATIVE, text="Inventory June 2026 summary note",
                text_hash="h2", token_estimate=6, heading_path=("s1",), source_evidence_ids=("e2",),
                locator=SourceLocator(kind="pdf_region", pdf_page_number=2, bbox=(0, 0, 10, 10), region_ids=("e2",)),
                trust_level=TrustLevel.VERIFIED, trust_reasons=(),
            )
            bm.index_chunks(workspace_id="ws", generation="g1", chunks=(c_pl, c_ex))
            hits = bm.search(workspace_id="ws", generation="g1", query="inventory June 2026", top_k=5)
            ids = [h.chunk_id for h in hits]
            self.assertIn("ck_pl", ids)
            self.assertEqual(ids[0], "ck_ex")

    def test_scorer_v2_symbolic_percent_partial_and_error_controls(self) -> None:
        # 1. Symbolic dimension: "N × N" matches "N by N.", random text fails.
        gt_sym = {"expected_state": "COMPLETE", "preferred_answer": "N by N.", "expected_sources": [{"document": "paper.pdf", "locator": {"page": 3}}]}
        ok_sym = score_answer_v2(ans_text="The attention matrix has shape N × N [cite:e1].", status="answered", reason="", error="", cited_items=[{"sid": "paper-abc"}], delivered_items=[{"sid": "paper-abc", "loc": {"pdf_page_number": 3}}], gt_row=gt_sym)
        self.assertTrue(ok_sym["strict_full_key_ok"])
        self.assertTrue(ok_sym["grounded_ok"])
        bad_sym = score_answer_v2(ans_text="The paper notes N vectors.", status="answered", reason="", error="", cited_items=[{"sid": "paper-abc"}], delivered_items=[], gt_row=gt_sym)
        self.assertFalse(bad_sym["asked_intent_ok"])

        # 2. Leading percentage with formula: "28.09%" passes; echoing denominator "109,417" alone fails!
        gt_pct = {"expected_state": "COMPLETE", "preferred_answer": "28.09% (30,739 / 109,417 × 100).", "expected_sources": [{"document": "SEC-Form-10Q.pdf", "locator": {"page": 4}}]}
        ok_pct = score_answer_v2(ans_text="Services were 28.09% of net sales [cite:e1].", status="answered", reason="", error="", cited_items=[{"sid": "SEC-Form-10Q-x"}], delivered_items=[{"sid": "SEC-Form-10Q-x", "loc": {"pdf_page_number": 4}}], gt_row=gt_pct)
        self.assertTrue(ok_pct["strict_full_key_ok"])
        bad_pct = score_answer_v2(ans_text="Total net sales were 109,417 million [cite:e1].", status="answered", reason="", error="", cited_items=[{"sid": "SEC-Form-10Q-x"}], delivered_items=[], gt_row=gt_pct)
        self.assertFalse(bad_pct["asked_intent_ok"])

        # 3. Consistent PARTIAL semantics & non-PDF locator match.
        gt_part = {"expected_state": "PARTIAL", "preferred_answer": "Sheet1, Sheet2. No 2050 data.", "expected_sources": [{"document": "Workflow Documentation.docx", "locator": {"document_section_page": 1}}]}
        res_part = score_answer_v2(ans_text="Cannot answer R2.", status="abstained", reason="insufficient_verified_evidence:R2", error="", cited_items=[], delivered_items=[{"sid": "Workflow_Documentation", "loc": {}}], gt_row=gt_part)
        self.assertEqual(res_part["strict_full_key_ok"], res_part["grounded_ok"])
        self.assertTrue(res_part["gold_evidence_delivered"])

        # 4. Operational error NEVER credited as abstention.
        gt_amb = {"expected_state": "CLARIFICATION_REQUIRED", "preferred_answer": "Clarify.", "expected_sources": []}
        res_err = score_answer_v2(ans_text="Cannot answer", status="abstained", reason="semantic_verifier_error:ThrottlingException", error="", cited_items=[], delivered_items=[], gt_row=gt_amb)
        self.assertFalse(res_err["asked_intent_ok"])
        self.assertTrue(res_err["operational_error"])


if __name__ == "__main__":
    unittest.main()
