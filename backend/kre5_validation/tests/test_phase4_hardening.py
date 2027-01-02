"""Regression tests for Phase 4 delivery safety, verifier hardening, routing, and XLSX edge cases."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (  # noqa: E402
    BudgetLedger,
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    ingest_csv_streaming,
    ingest_xlsx_workbook,
)
from src.kre_core.phase3 import (  # noqa: E402
    DirectStructuredResult,
    HybridPlanningOutcome,
    Phase3Slice3Engine,
    Slice3QueryRequest,
    decompose_query,
)
from src.kre_core.phase3.router import load_registered_datasets_from_reader  # noqa: E402
from src.kre_core.phase4 import (  # noqa: E402
    BedrockSemanticVerifierProvider,
    CitationCheckStatus,
    ContradictionAssessment,
    ContradictionVerdict,
    Phase4VerificationRequest,
    Phase4VerifierEngine,
    RecoveryTrace,
    RequirementVerification,
    SemanticVerificationRequest,
    SemanticVerificationResponse,
    VerificationDecision,
    VerificationTelemetry,
    VerifiedEvidenceItem,
    build_evidence_packet,
    validate_semantic_claim_checks,
)


def _item(eid: str, sid: str, text: str, *, rid: str = "R1", role: str = "primary_verified") -> VerifiedEvidenceItem:
    return VerifiedEvidenceItem(
        evidence_id=eid, chunk_id=f"ck_{eid}", citation_id=f"cit_{eid}", workspace_id="ws",
        source_id=sid, source_version="v1", content_hash="a" * 64, kind="narrative",
        trust_level="verified", disposition="indexed", text=text, heading_path=(sid,),
        locator={"kind": "pdf_region", "pdf_page_number": 1}, citation_status=CitationCheckStatus.VALID,
        match_precision="approximate_lexical", relevance_score=0.9, support_role=role,  # type: ignore[arg-type]
        requirement_ids=(rid,),
    )


def _reg(ws: str, sid: str, eid: str, order: int, text: str, chash: str) -> CanonicalRegion:
    return CanonicalRegion(
        evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
        kind=EvidenceKind.NARRATIVE, order_index=order, raw_text=text, repaired_text=text, heading_path=(sid,),
        locator=SourceLocator(kind="pdf_region", pdf_page_number=1, bbox=(10.0, 20.0, 200.0, 60.0), coord_convention="pdf_bottom_left_pt", region_ids=(eid,)),
        trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=True,
    )


class _StubConverseClient:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _StubSemanticVerifier:
    def __init__(self, resp: SemanticVerificationResponse) -> None:
        self.resp = resp
        self.calls = 0

    def verify(self, request: SemanticVerificationRequest) -> SemanticVerificationResponse:
        self.calls += 1
        return self.resp


class Phase4HardeningTests(unittest.TestCase):
    def test_delivery_mode_restricts_unresolved_contradictions_but_allows_non_blocking_warnings(self) -> None:
        # Unresolved contradiction hint with BOTH operands retained -> partial_restricted (never unrestricted).
        ca = ContradictionAssessment(
            "R1", "ev_a", "ev_b", "s1", "s2", ContradictionVerdict.UNRESOLVED_HINT,
            reason="lexical_hint", requires_semantic_review=True,
        )
        pkt_hint = build_evidence_packet(
            workspace_id="ws", pinned_generation="g1", live_generation="g1", query="Encryption at rest?",
            decision=VerificationDecision.VERIFIED, abstention_reason="", clarification_prompt="",
            primary_verified=(_item("ev_a", "s1", "Encrypts data."), _item("ev_b", "s2", "Unencrypted by default.")),
            dependency_context=(), structured_results=(), inspection_only=(), rejected_or_excluded=(),
            requirement_verifications=(RequirementVerification("R1", "narrative", VerificationDecision.VERIFIED, "supported", ("ev_a", "ev_b")),),
            contradictions=(ca,), warnings=(), token_budget=2000,
            recovery=RecoveryTrace(), telemetry=VerificationTelemetry(),
        )
        self.assertEqual(pkt_hint.decision, VerificationDecision.VERIFIED_WITH_WARNINGS)
        self.assertTrue(pkt_hint.ready_for_phase5)
        self.assertEqual(pkt_hint.delivery_mode, "partial_restricted")
        self.assertEqual(pkt_hint.unresolved_contradiction_count, 1)

        # Cleared hint -> unrestricted.
        pkt_cleared = build_evidence_packet(
            workspace_id="ws", pinned_generation="g1", live_generation="g1", query="Encryption at rest?",
            decision=VerificationDecision.VERIFIED_WITH_WARNINGS, abstention_reason="", clarification_prompt="",
            primary_verified=(_item("ev_a", "s1", "Encrypts data."), _item("ev_b", "s2", "Unencrypted by default.")),
            dependency_context=(), structured_results=(), inspection_only=(), rejected_or_excluded=(),
            requirement_verifications=(RequirementVerification("R1", "narrative", VerificationDecision.VERIFIED, "supported", ("ev_a", "ev_b")),),
            contradictions=(ca,), warnings=("non_blocking_warning",), token_budget=2000,
            recovery=RecoveryTrace(), telemetry=VerificationTelemetry(), semantic_cleared_hints=True,
        )
        self.assertEqual(pkt_cleared.delivery_mode, "unrestricted")
        self.assertEqual(pkt_cleared.unresolved_contradiction_count, 0)

        # Non-blocking warning with zero unresolved contradictions -> stays unrestricted.
        pkt_warn = build_evidence_packet(
            workspace_id="ws", pinned_generation="g1", live_generation="g1", query="Simple lookup",
            decision=VerificationDecision.VERIFIED_WITH_WARNINGS, abstention_reason="", clarification_prompt="",
            primary_verified=(_item("ev_a", "s1", "Nominal latency is 10 ms."),),
            dependency_context=(), structured_results=(),
            inspection_only=(_item("ev_i", "s1", "Quarantined neighbor", role="inspection_only"),),
            rejected_or_excluded=(),
            requirement_verifications=(RequirementVerification("R1", "narrative", VerificationDecision.VERIFIED, "supported", ("ev_a",)),),
            contradictions=(), warnings=("non_pdf_docx_no_physical_page",), token_budget=2000,
            recovery=RecoveryTrace(), telemetry=VerificationTelemetry(),
        )
        self.assertEqual(pkt_warn.delivery_mode, "unrestricted")

    def test_contradiction_provenance_rejects_single_operand_and_duplicate_id(self) -> None:
        # Exact live failure pattern: sup=['ev_ctrl_p1'], ctr=['ev_ctrl_p1'].
        bad = validate_semantic_claim_checks(
            [{"claim_text": "Encryption conflict", "verdict": "contradicted", "supporting_evidence_ids": ["ev_ctrl_p1"], "contradicting_evidence_ids": ["ev_ctrl_p1"], "rationale": "Conflict."}],
            allowed_evidence_ids={"ev_ctrl_p1", "ev_ctrl_p2"},
        )
        self.assertFalse(bad.valid)
        self.assertIn("contradicted_claim_missing_distinct_operands", bad.rejected_reasons[0])

        # Correct dual-ID provenance passes.
        good = validate_semantic_claim_checks(
            [{"claim_text": "Encryption conflict", "verdict": "contradicted", "supporting_evidence_ids": [], "contradicting_evidence_ids": ["ev_ctrl_p1", "ev_ctrl_p2"], "rationale": "Direct conflict."}],
            allowed_evidence_ids={"ev_ctrl_p1", "ev_ctrl_p2"},
        )
        self.assertTrue(good.valid)
        self.assertEqual(good.accepted_checks[0].contradicting_evidence_ids, ("ev_ctrl_p1", "ev_ctrl_p2"))

    def test_bedrock_verifier_handles_max_tokens_sdk_retries_and_pacing(self) -> None:
        slept: list[float] = []
        with tempfile.TemporaryDirectory() as tmp:
            ledger = BudgetLedger(Path(tmp), max_calls_per_workspace=10, max_tokens_per_workspace=50000)
            client = _StubConverseClient([
                # 1. Explicit max_tokens truncation stopReason.
                {"stopReason": "max_tokens", "usage": {"inputTokens": 300, "outputTokens": 800}, "output": {"message": {"content": [{"text": '{"decision":"supported"'}]}} },
                # 2. Valid JSON but SDK reported RetryAttempts=2 (must be accounted!).
                {
                    "stopReason": "end_turn",
                    "ResponseMetadata": {"RetryAttempts": 2},
                    "usage": {"inputTokens": 200, "outputTokens": 90},
                    "output": {"message": {"content": [{"text": json.dumps({
                        "decision": "supported", "supported": True, "contradiction_confirmed": False, "reason": "ok",
                        "checks": [{"claim_text": "c1", "verdict": "supported", "supporting_evidence_ids": ["ev_1"], "contradicting_evidence_ids": [], "rationale": "matches"}],
                    })}]}},
                },
                # 3. Incomplete contradiction operands rejected even if sup+ctr combined >= 2.
                {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 200, "outputTokens": 90},
                    "output": {"message": {"content": [{"text": json.dumps({
                        "decision": "contradictory", "supported": False, "contradiction_confirmed": True, "reason": "conflict",
                        "checks": [
                            {"claim_text": "c1", "verdict": "supported", "supporting_evidence_ids": ["ev_1"], "contradicting_evidence_ids": [], "rationale": "r1"},
                            {"claim_text": "c2", "verdict": "supported", "supporting_evidence_ids": ["ev_2"], "contradicting_evidence_ids": [], "rationale": "r2"},
                        ],
                    })}]}},
                },
            ])
            prov = BedrockSemanticVerifierProvider(
                client=client, budget_ledger=ledger, workspace_id="ws_p", max_calls=5,
                min_request_interval_ms=250.0, sleep_fn=slept.append,
            )
            req = SemanticVerificationRequest(
                query="Check backups", requirement_target="Check backups",
                evidence_snippets=({"evidence_id": "ev_1", "source_id": "s1", "text": "a"}, {"evidence_id": "ev_2", "source_id": "s2", "text": "b"}),
            )
            r1 = prov.verify(req)
            self.assertEqual(r1.error, "output_truncated_max_tokens")
            r2 = prov.verify(req)
            self.assertEqual(r2.decision, "supported")
            self.assertEqual(r2.attempts, 3)
            self.assertEqual(r2.retries, 2)
            self.assertGreaterEqual(len(slept), 1)
            r3 = prov.verify(req)
            self.assertEqual(r3.error, "contradictory_decision_incomplete_contradicting_ids")
            self.assertEqual(r3.decision, "contradictory")

    def test_verifier_engine_fails_closed_on_semantic_outcomes_and_skips_for_direct_structured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            ws = "ws_sem_gate"
            pipe.ingest_document(CanonicalDocument(
                ws, "doc_a", "v1", "1" * 64, "pdf", "Doc A", 1, True, True, (),
                (_reg(ws, "doc_a", "ev_sg000000000001", 1, "Alpha service timeout is configured to 30 seconds in production.", "1" * 64),),
                {},
            ))
            # Second doc with opposing polarity ("does not") triggers unresolved hint so semantic verifier genuinely runs.
            pipe.ingest_document(CanonicalDocument(
                ws, "doc_b", "v1", "2" * 64, "pdf", "Doc B", 1, True, True, (),
                (_reg(ws, "doc_b", "ev_sg000000000002", 1, "Alpha service timeout does not exceed 30 seconds in production.", "2" * 64),),
                {},
            ))
            # Error -> fails closed (abstain).
            s_err = _StubSemanticVerifier(SemanticVerificationResponse(None, None, error="output_truncated_max_tokens", attempts=1))
            pkt_err = Phase4VerifierEngine(pipe.reader, semantic_verifier=s_err).verify(
                Phase4VerificationRequest(ws, "What is the Alpha service timeout?", enable_semantic_verifier=True)
            )
            self.assertEqual(pkt_err.decision, VerificationDecision.INSUFFICIENT)
            self.assertFalse(pkt_err.ready_for_phase5)
            self.assertEqual(pkt_err.delivery_mode, "abstain")
            self.assertEqual(s_err.calls, 1)

            # Confirmed contradiction -> CONTRADICTORY (abstain).
            s_ctr = _StubSemanticVerifier(SemanticVerificationResponse(False, True, decision="contradictory", reason="conflict"))
            pkt_ctr = Phase4VerifierEngine(pipe.reader, semantic_verifier=s_ctr).verify(
                Phase4VerificationRequest(ws, "What is the Alpha service timeout?", enable_semantic_verifier=True)
            )
            self.assertEqual(pkt_ctr.decision, VerificationDecision.CONTRADICTORY)
            self.assertFalse(pkt_ctr.ready_for_phase5)
            self.assertEqual(pkt_ctr.delivery_mode, "abstain")

            # Direct validated structured result -> skips semantic verifier completely (0 calls!).
            csv_fp = Path(tmp) / "nums.csv"
            csv_fp.write_text("district,received\nPune,100\nNashik,50\n", encoding="utf-8")
            cds = ingest_csv_streaming(csv_fp, workspace_id=ws, source_id="nums", source_version="v1")
            pipe.ingest_document(CanonicalDocument(
                ws, "nums", "v1", cds.descriptor.content_hash, "csv", "nums.csv", 1, True, True, (),
                (CanonicalRegion(
                    evidence_id="ev_csv_01", workspace_id=ws, source_id="nums", source_version="v1",
                    content_hash=cds.descriptor.content_hash, kind=EvidenceKind.DATASET_SCHEMA, order_index=1,
                    raw_text="CSV nums rows=2 cols: district, received", repaired_text="CSV nums rows=2 cols: district, received",
                    heading_path=("nums.csv",), locator=SourceLocator(kind="csv_row", row_number=1, sheet_id=cds.descriptor.sheet_id, sheet_name=cds.descriptor.sheet_name),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=False,
                ),),
                {"local_csv": str(csv_fp)},
            ))
            s_skip = _StubSemanticVerifier(SemanticVerificationResponse(True, False, decision="supported"))
            reg_ds, vidx = load_registered_datasets_from_reader(pipe.reader(ws))
            self.assertEqual(len(reg_ds), 1)
            pkt_csv = Phase4VerifierEngine(pipe.reader, registered_datasets=reg_ds, value_index=vidx, semantic_verifier=s_skip).verify(
                Phase4VerificationRequest(ws, "What is the total received in nums?", enable_semantic_verifier=True)
            )
            self.assertEqual(pkt_csv.decision, VerificationDecision.VERIFIED)
            self.assertTrue(pkt_csv.ready_for_phase5)
            self.assertEqual(len(pkt_csv.structured_results), 1)
            self.assertEqual(pkt_csv.structured_results[0].computed_values.get("metric"), "150")
            self.assertEqual(s_skip.calls, 0)

    def test_planner_recognizes_percentage_and_slice3_delegates_to_hybrid_planner(self) -> None:
        p_pct = decompose_query("What percentage of received were approved for Pune?", workspace_id="ws", pinned_generation="g1", available_sources=[], km={})
        self.assertEqual(p_pct.planned_requirements[0].route_capability, "structured_csv_xlsx")
        p_diff = decompose_query("What is the difference in received between Dhule and Nashik?", workspace_id="ws", pinned_generation="g1", available_sources=[], km={})
        self.assertEqual(p_diff.planned_requirements[0].route_capability, "structured_csv_xlsx")

        class _FakeHybridPlanner:
            def __init__(self) -> None:
                self.calls = 0

            def plan_and_execute(self, **kwargs):
                self.calls += 1
                return HybridPlanningOutcome(
                    status="executed", planning_mode="llm_plan_then_deterministic_exec",
                    direct_result=DirectStructuredResult(
                        status="COMPLETE", planning_mode="llm_plan_then_deterministic_exec",
                        direct_answer_eligible=True, source_id="nums", source_version="v1",
                        dataset_id="nums", sheet_id="s1", computed_values={"pct": "50.00"},
                        rows=(), units={"pct": "%"}, rounding_decimals=2,
                        examined_rows=1, matched_rows=1, rejected_rows=0,
                        null_counts={}, aggregate_matched_counts={"p": 1, "t": 1},
                        selection_digest="abc123", record_locators=({"kind": "csv_row", "row_number": 2},),
                    ),
                )

        with tempfile.TemporaryDirectory() as tmp:
            csv_fp = Path(tmp) / "nums.csv"
            csv_fp.write_text("district,received,approved\nPune,100,50\n", encoding="utf-8")
            cds = ingest_csv_streaming(csv_fp, workspace_id="ws_h", source_id="nums", source_version="v1")
            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            pipe.ingest_document(CanonicalDocument(
                "ws_h", "nums", "v1", cds.descriptor.content_hash, "csv", "nums.csv", 1, True, True, (),
                (CanonicalRegion(
                    evidence_id="ev_csv_h1", workspace_id="ws_h", source_id="nums", source_version="v1",
                    content_hash=cds.descriptor.content_hash, kind=EvidenceKind.DATASET_SCHEMA, order_index=1,
                    raw_text="CSV nums", repaired_text="CSV nums", heading_path=("nums.csv",),
                    locator=SourceLocator(kind="csv_row", row_number=1, sheet_id=cds.descriptor.sheet_id, sheet_name=cds.descriptor.sheet_name),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=False,
                ),),
                {"local_csv": str(csv_fp)},
            ))
            reg_ds, vidx = load_registered_datasets_from_reader(pipe.reader("ws_h"))
            hp = _FakeHybridPlanner()
            s3 = Phase3Slice3Engine(pipe.reader, registered_datasets=reg_ds, value_index=vidx, structured_planner=hp).execute(
                Slice3QueryRequest("ws_h", "What percentage of received were approved for Pune?", allow_llm_structured_planner=True)
            )
            self.assertEqual(hp.calls, 1)
            self.assertIsNotNone(s3.requirement_results[0].structured_result)
            self.assertEqual(s3.requirement_results[0].structured_result.aggregates["pct"], "50.00")

    def test_xlsx_distinguishes_headerless_single_row_kv_from_empty_sheet(self) -> None:
        sample_fp = ROOT / "data" / "non_pdf_formats" / "sample.xlsx"
        sheets = ingest_xlsx_workbook(sample_fp, workspace_id="ws_x", source_id="sample_xlsx", source_version="v1")
        self.assertEqual(len(sheets), 10)
        for ds in sheets:
            self.assertEqual(ds.descriptor.row_count, 0)
            self.assertIn("single_row_sheet_headerless_kv_suspected", ds.descriptor.warnings)

        # Genuinely empty sheet gets empty_sheet warning, NOT headerless KV warning.
        with tempfile.TemporaryDirectory() as tmp:
            empty_fp = Path(tmp) / "empty.xlsx"
            with zipfile.ZipFile(empty_fp, "w") as zf:
                zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/></Types>')
                zf.writestr("xl/workbook.xml", '<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Blank" sheetId="1" r:id="rId1"/></sheets></workbook>')
                zf.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
                zf.writestr("xl/worksheets/sheet1.xml", '<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData/></worksheet>')
            es = ingest_xlsx_workbook(empty_fp, workspace_id="ws_x", source_id="empty_xlsx", source_version="v1")
            self.assertIn("empty_sheet", es[0].descriptor.warnings)
            self.assertNotIn("single_row_sheet_headerless_kv_suspected", es[0].descriptor.warnings)


if __name__ == "__main__":
    unittest.main()
