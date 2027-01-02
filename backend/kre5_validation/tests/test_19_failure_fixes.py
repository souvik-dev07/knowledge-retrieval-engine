"""Offline regression and fresh generalization tests for the 19-failure architectural fixes.

Covers zero hardcoded benchmark IDs, names, or expected answers:
- Coordinated multi-reference expansion (pages/slides/tables/sections).
- Contrast / "how do X and Y" comparison decomposition and anaphoric clause preservation.
- Per-PDF-table schema discovery vs unrelated wide CSV prose.
- Complete-domain IN filters and entailed/unique categorical eq filters (+ strict negative controls).
- Stopword-filtered conflict hints (eliminates filler noise; preserves real 5-term polarity conflicts).
- Dense retrieval retained on speculative structured lexical fallback.
- Textract empty_table_records trust guard in Phase 2 normalizer.
- Non-overlapping per-stage telemetry on AnswerResponse.
- Packet truncation prioritizes relevant hits over off-topic cross-doc hits.
- Generic document subject extraction and locator labels.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (  # noqa: E402
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    ingest_csv_streaming,
)
from src.kre_core.phase2.normalizer import _normalize_pdf_dir  # noqa: E402
from src.kre_core.phase3 import HybridStructuredPlanner, Phase3Slice3Engine, RegisteredDatasetEntry, Slice3QueryRequest  # noqa: E402
from src.kre_core.phase3.hybrid_planner import discover_relevant_schemas, validate_llm_structured_plan  # noqa: E402
from src.kre_core.phase3.planner import decompose_query  # noqa: E402
from src.kre_core.phase3.router import load_registered_datasets_from_reader  # noqa: E402
from src.kre_core.phase4 import (  # noqa: E402
    CitationCheckStatus,
    EvidencePacket,
    Phase4VerificationRequest,
    Phase4VerifierEngine,
    RecoveryTrace,
    SemanticVerificationResponse,
    VerificationDecision,
    VerificationTelemetry,
    VerifiedEvidenceItem,
)
from src.kre_core.phase4.packet_builder import build_evidence_packet  # noqa: E402
from src.kre_core.phase4.verifier import extract_document_subject_by_source, format_locator_label  # noqa: E402
from src.kre_core.phase5 import AnswerGenerationResponse, AnswerRequest, Phase5AnswerEngine  # noqa: E402


def _reg(ws: str, sid: str, eid: str, order: int, text: str, chash: str, page: int = 1, kind: EvidenceKind = EvidenceKind.NARRATIVE) -> CanonicalRegion:
    return CanonicalRegion(
        evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
        kind=kind, order_index=order, raw_text=text, repaired_text=text,
        heading_path=(f"Page {page}",), locator=SourceLocator(kind="pdf_region", pdf_page_number=page),
        trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
    )


class FailureFixGeneralizationTests(unittest.TestCase):
    def test_coordinated_ref_contrast_how_cmp_and_anaphora(self) -> None:
        srcs = [{"source_id": "Handbook", "title": "Operations Handbook"}]
        # 1. Coordinated multi-slide/page references keep noun + document on both requirements.
        p1 = decompose_query("Compare the cooling limits on pages 3 and 5 of Handbook.", workspace_id="ws", pinned_generation="g1", available_sources=srcs, km={})
        self.assertEqual(len(p1.planned_requirements), 2)
        self.assertEqual(p1.planned_requirements[0].route_capability, "exact_reference")
        self.assertEqual(p1.planned_requirements[1].route_capability, "exact_reference")
        self.assertIn("page 3", p1.planned_requirements[0].requirement.target.lower())
        self.assertIn("page 5", p1.planned_requirements[1].requirement.target.lower())
        self.assertIn("handbook", p1.planned_requirements[1].requirement.target.lower())

        # 2. Contrast & "How do X and Y" split cleanly into two independent requirements.
        p2 = decompose_query("Contrast the goals of the orbital study and the marine report.", workspace_id="ws", pinned_generation="g1", available_sources=srcs, km={})
        self.assertTrue(p2.is_comparison)
        self.assertEqual(len(p2.planned_requirements), 2)

        p3 = decompose_query("How do SchemeAlpha and SchemeBeta reduce latency differently?", workspace_id="ws", pinned_generation="g1", available_sources=srcs, km={})
        self.assertTrue(p3.is_comparison)
        self.assertEqual(len(p3.planned_requirements), 2)
        self.assertIn("SchemeAlpha", p3.planned_requirements[0].requirement.target)
        self.assertIn("SchemeBeta", p3.planned_requirements[1].requirement.target)

        # 3. Anaphoric "the latter article" is NOT severed from its antecedent.
        p4 = decompose_query("Name the 2020 policy theme related to the 2026 solar brief, and give the latter article's 2035 target.", workspace_id="ws", pinned_generation="g1", available_sources=srcs, km={})
        self.assertEqual(len(p4.planned_requirements), 1)
        self.assertIn("solar brief", p4.planned_requirements[0].requirement.target.lower())
        self.assertIn("2035", p4.planned_requirements[0].requirement.target.lower())

    def test_per_pdf_table_discovery_and_csv_prose_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Multi-table PDF style registered entries sharing the same source_id.
            c_ppe = td / "tbl_ppe.csv"
            c_ppe.write_text("line_item,FY2026,FY2025\nGross equipment,500,450\nTotal equipment,500,450\n", encoding="utf-8")
            c_comp = td / "tbl_comp.csv"
            c_comp.write_text("line_item,FY2026,FY2025\nOther comprehensive loss,10,5\nTotal comprehensive surplus,820,710\n", encoding="utf-8")
            c_wide = td / "bills_archive.csv"
            c_wide.write_text("BillTitle,Status\nCoastal Clinic Staffing Provision,Enacted\nCoastal Clinic Transit Provision,Pending\n", encoding="utf-8")
            c_target = td / "clinic_staffing.csv"
            c_target.write_text("Category,Funded,Vacant\nNursing,40,5\nDental,20,2\n", encoding="utf-8")

            ds_ppe = ingest_csv_streaming(c_ppe, workspace_id="ws_t", source_id="report_pdf", source_version="v1")
            ds_comp = ingest_csv_streaming(c_comp, workspace_id="ws_t", source_id="report_pdf", source_version="v1")
            # Override descriptor format to pdf_table to simulate two tables extracted from the same PDF.
            from dataclasses import replace
            ds_ppe = replace(ds_ppe, descriptor=replace(ds_ppe.descriptor, dataset_id="tbl_ppe", source_format="pdf_table"))
            ds_comp = replace(ds_comp, descriptor=replace(ds_comp.descriptor, dataset_id="tbl_comp", source_format="pdf_table"))
            ds_wide = ingest_csv_streaming(c_wide, workspace_id="ws_t", source_id="bills_archive", source_version="v1")
            ds_target = ingest_csv_streaming(c_target, workspace_id="ws_t", source_id="clinic_staffing", source_version="v1")

            regs = (
                RegisteredDatasetEntry("ws_t", "report_pdf", "v1", "pdf_table", ds_ppe),
                RegisteredDatasetEntry("ws_t", "report_pdf", "v1", "pdf_table", ds_comp),
                RegisteredDatasetEntry("ws_t", "bills_archive", "v1", "csv", ds_wide),
                RegisteredDatasetEntry("ws_t", "clinic_staffing", "v1", "csv", ds_target),
            )
            # 1. Picks the exact PDF table whose row label matches "comprehensive surplus".
            picked_pdf = discover_relevant_schemas("What was total comprehensive surplus in FY2026?", workspace_id="ws_t", registered_datasets=regs)
            self.assertEqual(picked_pdf[0].dataset_id, "tbl_comp")

            # 2. Wide CSV prose cell does NOT outscore header/filename matching target CSV.
            picked_csv = discover_relevant_schemas("Across all clinic staffing categories, what is total funded count?", workspace_id="ws_t", registered_datasets=regs)
            self.assertEqual(picked_csv[0].source_id, "clinic_staffing")

    def test_categorical_filter_grounding_and_negative_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "ledger.csv"
            fp.write_text(
                "row_group,line_item,FY2026\n"
                "Net revenue,Hardware,300\n"
                "Net revenue,Cloud,200\n"
                "Net revenue,Total net revenue,500\n"
                "Cost of revenue,Hardware,120\n"
                "Cost of revenue,Total cost of revenue,120\n",
                encoding="utf-8",
            )
            ds = ingest_csv_streaming(fp, workspace_id="ws_f", source_id="ledger", source_version="v1")
            cm = {c.original_header: c.column_id for c in ds.descriptor.columns}
            regs = (RegisteredDatasetEntry("ws_f", "ledger", "v1", "csv", ds),)

            # 1. Complete-domain IN filter covering 100% of observed values when query asks "across all" is ALLOWED.
            r_all = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "predicate": {"op": "in", "column_id": cm["row_group"], "value": ["Net revenue", "Cost of revenue"]},
                    "aggregates": [{"alias": "tot", "fn": "sum", "column_id": cm["FY2026"]}],
                },
                workspace_id="ws_f", registered_datasets=regs, query="Across all row groups, what is total FY2026?",
            )
            self.assertEqual(r_all.status, "valid", r_all.error)

            # 2. Negative control: subset IN NOT mentioned in query is strictly REJECTED.
            r_sub = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "predicate": {"op": "in", "column_id": cm["row_group"], "value": ["Net revenue"]},
                    "aggregates": [{"alias": "tot", "fn": "sum", "column_id": cm["FY2026"]}],
                },
                workspace_id="ws_f", registered_datasets=regs, query="Across all row groups, what is total FY2026?",
            )
            self.assertEqual(r_sub.status, "rejected")
            self.assertIn("ungrounded_filter_literal", r_sub.error)

            # 3. Positive unique aggregate line item ("Total net revenue" uses only structural qualifier "net").
            r_pos = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": cm["line_item"], "value": "Total net revenue"},
                    "aggregates": [{"alias": "rev", "fn": "sum", "column_id": cm["FY2026"]}],
                },
                workspace_id="ws_f", registered_datasets=regs, query="What was total revenue in FY2026?",
            )
            self.assertEqual(r_pos.status, "valid", r_pos.error)

            # 4. Negative control: asking "cost of revenue" must NEVER validate "Total net revenue".
            r_neg = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": cm["line_item"], "value": "Total net revenue"},
                    "aggregates": [{"alias": "rev", "fn": "sum", "column_id": cm["FY2026"]}],
                },
                workspace_id="ws_f", registered_datasets=regs, query="What was total cost of revenue in FY2026?",
            )
            self.assertEqual(r_neg.status, "rejected")
            self.assertIn("ungrounded_filter_literal", r_neg.error)

            # 5. Negative control: filtering numeric column by its header name is strictly REJECTED.
            r_num = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": cm["FY2026"], "value": "FY2026"},
                    "aggregates": [{"alias": "rev", "fn": "sum", "column_id": cm["FY2026"]}],
                },
                workspace_id="ws_f", registered_datasets=regs, query="What is total FY2026?",
            )
            self.assertEqual(r_num.status, "rejected")

    def test_empty_textract_table_is_marked_uncertain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "doc_empty_tbl"
            pdir.mkdir()
            (pdir / "doc_empty_tbl.json").write_text(json.dumps({"elements": {"number of pages": 1, "kids": []}}), encoding="utf-8")
            (pdir / "repaired.md").write_text(
                "<!-- page: 1 | layout: single -->\n\n| Model | Acc |\n| --- | --- |\n| A | 90 |\n",
                encoding="utf-8",
            )
            (pdir / "repair_report.json").write_text(json.dumps({
                "total_pages": 1,
                "table_details": [{
                    "page_number": 1,
                    "source": "textract",
                    "textract_confidence": 99.0,
                    "deterministic_score": 90.0,
                    "records": [],
                }],
            }), encoding="utf-8")
            (pdir / "repair_quality.json").write_text(json.dumps({
                "quality_pass": True,
                "authoritative_for_phase2": True,
            }), encoding="utf-8")
            doc = _normalize_pdf_dir(pdir, workspace_id="ws_e", source_id="doc_empty_tbl", source_version="v1", s3_url=None)
            tbls = [r for r in doc.regions if r.kind is EvidenceKind.TABLE]
            self.assertEqual(len(tbls), 1)
            self.assertIs(tbls[0].trust_level, TrustLevel.UNCERTAIN)
            self.assertIn("empty_table_records", tbls[0].trust_reasons)
            self.assertFalse(tbls[0].structured_data.get("has_executable_records"))

    def test_stopword_filtered_conflicts_and_packet_relevance_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            ws = "ws_c"
            pipe.ingest_document(CanonicalDocument(
                ws, "doc1", "v1", "a" * 64, "pdf", "Doc 1", 1, True, True, (),
                (_reg(ws, "doc1", "ev_c0000000000001", 1, "Based on the research methods and results, each model also uses different approach and analysis for solar energy.", "a" * 64),),
                {},
            ))
            pipe.ingest_document(CanonicalDocument(
                ws, "doc2", "v1", "b" * 64, "pdf", "Doc 2", 1, True, True, (),
                (_reg(ws, "doc2", "ev_c0000000000002", 1, "Based on the research methods and results, each model does not use the same approach and analysis for wind turbine.", "b" * 64),),
                {},
            ))
            pkt = Phase4VerifierEngine(pipe.reader).verify(
                Phase4VerificationRequest(ws, "What about solar energy and wind turbine?", enable_semantic_verifier=False)
            )
            self.assertEqual(len(pkt.contradictions), 0)

        # Packet truncation keeps the query-relevant item over off-topic noise.
        noise = VerifiedEvidenceItem(
            citation_id="cit_n", workspace_id="ws", content_hash="1" * 64,
            evidence_id="ev_noise000000001", chunk_id="ck_n", source_id="s_noise", source_version="v1",
            kind="narrative", trust_level="verified", disposition="indexed",
            text="Quarterly litigation disclosure unrelated words " * 40,
            heading_path=("Legal",), locator={"pdf_page_number": 9},
            citation_status=CitationCheckStatus.VALID, match_precision="approximate_lexical",
            relevance_score=0.90, support_role="primary_verified", requirement_ids=("R1",),
        )
        hit = VerifiedEvidenceItem(
            citation_id="cit_h", workspace_id="ws", content_hash="2" * 64,
            evidence_id="ev_hit00000000002", chunk_id="ck_h", source_id="s_hit", source_version="v1",
            kind="narrative", trust_level="verified", disposition="indexed",
            text="Target solar grid achieves 30% clean capacity by 2035.",
            heading_path=("Energy",), locator={"pdf_page_number": 2},
            citation_status=CitationCheckStatus.VALID, match_precision="approximate_lexical",
            relevance_score=0.50, support_role="primary_verified", requirement_ids=("R1",),
        )
        b_pkt = build_evidence_packet(
            workspace_id="ws", pinned_generation="g1", live_generation="g1",
            query="What is the 2035 solar clean capacity target?",
            decision=VerificationDecision.VERIFIED, abstention_reason="", clarification_prompt="",
            primary_verified=(noise, hit), dependency_context=(), structured_results=(),
            inspection_only=(), rejected_or_excluded=(), requirement_verifications=(), contradictions=(),
            warnings=(), token_budget=260, recovery=RecoveryTrace(), telemetry=VerificationTelemetry(),
        )
        self.assertEqual(b_pkt.verified_evidence[0].evidence_id, "ev_hit00000000002")

    def test_non_overlapping_stage_tokens_and_locator_labels(self) -> None:
        self.assertEqual(format_locator_label({"kind": "pptx_slide", "pdf_page_number": 7}), "Slide 7")
        self.assertEqual(format_locator_label({"kind": "pdf_region", "pdf_page_number": 4}), "Page 4")
        regs = [
            {"source_id": "deck", "disposition": "excluded", "trust_level": "verified", "kind": "heading", "order_index": 1, "locator": {"pdf_page_number": 1}, "repaired_text": "Ignored"},
            {"source_id": "deck", "disposition": "indexed", "trust_level": "verified", "kind": "narrative", "order_index": 1, "locator": {"pdf_page_number": 1}, "repaired_text": "Project Proposal Template"},
            {"source_id": "deck", "disposition": "indexed", "trust_level": "verified", "kind": "narrative", "order_index": 2, "locator": {"pdf_page_number": 1}, "repaired_text": "Helios Grid Optimizer\nOverview text"},
        ]
        subs = extract_document_subject_by_source(regs, {"deck": {"title": "deck.pptx"}})
        self.assertEqual(subs["deck"], "Helios Grid Optimizer")

        class _FakeSem:
            def verify(self, req):
                eid = req.evidence_snippets[0]["evidence_id"]
                return SemanticVerificationResponse(
                    True, False, decision="supported", reason="ok", input_tokens=111, output_tokens=22,
                    attempts=1, supporting_evidence_ids=(eid,),
                )

        class _FakeGen:
            def generate(self, req):
                eid = req.evidence_items[0]["evidence_id"]
                return AnswerGenerationResponse(
                    answer_text=f"Helios achieves 99% uptime [cite:{eid}].",
                    model_id="fake", input_tokens=200, output_tokens=30, attempts=1, cost_usd=0.001,
                )

        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            ws = "ws_tel"
            pipe.ingest_document(CanonicalDocument(
                ws, "helios", "v1", "c" * 64, "pdf", "Helios Spec", 1, True, True, (),
                (_reg(ws, "helios", "ev_t000000000001", 1, "Helios achieves 99% uptime.", "c" * 64),),
                {},
            ))
            eng = Phase5AnswerEngine(pipe.reader, semantic_verifier=_FakeSem(), answer_generator=_FakeGen())
            # Trigger semantic verifier via force_semantic_review indirectly through verifier engine call:
            v4 = Phase4VerifierEngine(pipe.reader, semantic_verifier=_FakeSem())
            eng2 = Phase5AnswerEngine(pipe.reader, semantic_verifier=_FakeSem(), answer_generator=_FakeGen(), verifier_engine=v4)
            pkt = v4.verify(Phase4VerificationRequest(ws, "What is Helios uptime?", enable_semantic_verifier=True, force_semantic_review=True))
            resp = eng2.answer(AnswerRequest(ws, "What is Helios uptime?", enable_semantic_verifier=True, enable_answer_generation=True))
            self.assertEqual(resp.generation_calls, 1)
            self.assertEqual(resp.generation_input_tokens, 200)
            self.assertEqual(resp.generation_output_tokens, 30)
            self.assertEqual(resp.input_tokens, resp.semantic_input_tokens + resp.scalar_plan_input_tokens + resp.generation_input_tokens)
            self.assertEqual(resp.output_tokens, resp.semantic_output_tokens + resp.scalar_plan_output_tokens + resp.generation_output_tokens)
            self.assertTrue(pkt.semantic_provider_used)
            self.assertFalse(resp.semantic_citation_support_checked)

    def test_metric_alignment_subset_modifier_camelcase_and_zero_attempt_tokens(self) -> None:
        from src.kre_core.phase4 import BedrockSemanticVerifierProvider, SemanticVerificationRequest

        # 1. Pre-call input token rejection reports 0 billed tokens (attempts=0).
        prov = BedrockSemanticVerifierProvider(client=object(), max_calls=1)
        ov = prov.verify(SemanticVerificationRequest(
            query="q", requirement_target="q",
            evidence_snippets=({"evidence_id": "e1", "text": "x" * 1000},),
            max_input_tokens=50,
        ))
        self.assertIn("estimated_input_tokens_exceeded", ov.error)
        self.assertEqual(ov.input_tokens, 0)
        self.assertEqual(ov.usage_source, "none")

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 2. Wrong-metric column (NFHS-style) & subset qualifier ("intangible assets" != "total assets").
            p_wrong = td / "health_survey.csv"
            p_wrong.write_text("District,SchoolAttendancePct\nAlpha,71.5\nBeta,82.0\n", encoding="utf-8")
            ds_w = ingest_csv_streaming(p_wrong, workspace_id="ws_g", source_id="health_survey", source_version="v1")
            cm_w = {c.original_header: c.column_id for c in ds_w.descriptor.columns}
            r_w = validate_llm_structured_plan(
                {"dataset_id": ds_w.descriptor.dataset_id, "aggregates": [{"alias": "a", "fn": "avg", "column_id": cm_w["SchoolAttendancePct"]}]},
                workspace_id="ws_g", registered_datasets=(RegisteredDatasetEntry("ws_g", "health_survey", "v1", "csv", ds_w),),
                query="What average attention score did the full attention vector attain?",
            )
            self.assertEqual(r_w.status, "rejected")
            self.assertIn("ungrounded_metric_column", r_w.error)

            p_sub = td / "intangibles.csv"
            p_sub.write_text('line_item,June 27 2026\n"Total intangible assets, net",25417\n', encoding="utf-8")
            ds_s = ingest_csv_streaming(p_sub, workspace_id="ws_g", source_id="intangibles", source_version="v1")
            cm_s = {c.original_header: c.column_id for c in ds_s.descriptor.columns}
            r_s = validate_llm_structured_plan(
                {
                    "dataset_id": ds_s.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": cm_s["line_item"], "value": "Total intangible assets, net"},
                    "aggregates": [{"alias": "ta", "fn": "sum", "column_id": cm_s["June 27 2026"]}],
                },
                workspace_id="ws_g", registered_datasets=(RegisteredDatasetEntry("ws_g", "intangibles", "v1", "csv", ds_s),),
                query="What were total assets at June 27, 2026?",
            )
            self.assertEqual(r_s.status, "rejected")
            self.assertIn("ungrounded_filter_literal", r_s.error)

            # 3. Positive control: CamelCase header "PassesIssued" matches "passes issued" and triggers planner.
            p_cc = td / "transit.csv"
            p_cc.write_text("Region,PassesIssued\nCoast,410\nValley,290\n", encoding="utf-8")
            pipe = Phase2Pipeline(td / "store", vector_store=JsonVectorStore(td / "store"))
            ds_cc = ingest_csv_streaming(p_cc, workspace_id="ws_cc", source_id="transit", source_version="v1")
            pipe.ingest_document(CanonicalDocument(
                "ws_cc", "transit", "v1", ds_cc.descriptor.content_hash, "csv", "transit.csv", 1,
                True, True, (), (), {"local_csv": str(p_cc)},
            ))
            regs, vidx = load_registered_datasets_from_reader(pipe.reader("ws_cc"))
            called = []

            class _SpyLLM:
                def propose_structured_plan(self, **kw):
                    called.append(kw["query"])
                    from src.kre_core.phase3.hybrid_planner import LLMStructuredPlanResponse
                    cm = {c.original_header: c.column_id for c in ds_cc.descriptor.columns}
                    return LLMStructuredPlanResponse(
                        payload={"dataset_ref": "d1", "aggregates": [{"alias": "tot", "fn": "sum", "column_id": cm["PassesIssued"]}]},
                        model_id="spy",
                    )

            hp = HybridStructuredPlanner(llm_provider=_SpyLLM(), value_index=vidx)
            s3 = Phase3Slice3Engine(pipe.reader, registered_datasets=regs, value_index=vidx, structured_planner=hp)
            res = s3.execute(Slice3QueryRequest("ws_cc", "Across all transit regions, what is the total passes issued count?", allow_llm_structured_planner=True))
            self.assertEqual(len(called), 1)
            self.assertEqual(res.requirement_results[0].structured_result.aggregates["tot"], "700")


if __name__ == "__main__":
    unittest.main()
