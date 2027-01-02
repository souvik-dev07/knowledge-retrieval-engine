"""Offline regression tests for Phase 5 structured provenance, selective semantic routing, and ledger accounting."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (  # noqa: E402
    BudgetExhaustedError,
    BudgetLedger,
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    ExecutionResult,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    ingest_csv_streaming,
)
from src.kre_core.phase3 import (  # noqa: E402
    DirectStructuredResult,
    HybridPlanningOutcome,
    Phase3Slice3Engine,
    Slice3QueryRequest,
)
from src.kre_core.phase3.router import load_registered_datasets_from_reader  # noqa: E402
from src.kre_core.phase3.slice3_engine import QueryOutcomeStatus, RequirementSlice3Result, Slice3QueryResult  # noqa: E402
from src.kre_core.phase3.telemetry import ProviderUsageRecord, record_usage_to_budget_ledger  # noqa: E402
from src.kre_core.phase4 import (  # noqa: E402
    Phase4VerificationRequest,
    Phase4VerifierEngine,
    SemanticVerificationRequest,
    SemanticVerificationResponse,
)
from src.kre_core.phase5 import AnswerRequest, AnswerStatus, Phase5AnswerEngine  # noqa: E402


def _nar_reg(ws: str, sid: str, eid: str, order: int, text: str, chash: str) -> CanonicalRegion:
    return CanonicalRegion(
        evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
        kind=EvidenceKind.NARRATIVE, order_index=order, raw_text=text, repaired_text=text, heading_path=(sid,),
        locator=SourceLocator(kind="pdf_region", pdf_page_number=1, bbox=(10.0, 20.0, 200.0, 60.0), coord_convention="pdf_bottom_left_pt", region_ids=(eid,)),
        trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=True,
    )


class _CountingSemantic:
    def __init__(self, resp: SemanticVerificationResponse | None = None) -> None:
        self.calls = 0
        self.resp = resp or SemanticVerificationResponse(True, False, decision="supported", attempts=1)

    def verify(self, request: SemanticVerificationRequest) -> SemanticVerificationResponse:
        self.calls += 1
        return self.resp


class Phase5IntegrationFixesTests(unittest.TestCase):
    def test_structured_provenance_never_uses_alphabetical_first_source(self) -> None:
        """Reproduces Q097 defect: unrelated PDF '000_annual_report' sorts before 'sales_data'."""
        with tempfile.TemporaryDirectory() as tmp:
            ws = "ws_prov"
            csv_fp = Path(tmp) / "sales_data.csv"
            csv_fp.write_text("category,sanction\nAYURVEDA,100\nUNANI,50\n", encoding="utf-8")
            cds = ingest_csv_streaming(csv_fp, workspace_id=ws, source_id="sales_data", source_version="v1")

            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            # Alphabetically FIRST unrelated PDF (exact Q097 setup!).
            pipe.ingest_document(CanonicalDocument(
                ws, "000_annual_report", "v1", "1" * 64, "pdf", "Annual Report", 1, True, True, (),
                (_nar_reg(ws, "000_annual_report", "ev_ar_0001", 1, "Annual financial summary unrelated to posts.", "1" * 64),),
                {},
            ))
            pipe.ingest_document(CanonicalDocument(
                ws, "sales_data", "v1", cds.descriptor.content_hash, "csv", "sales_data.csv", 1, True, True, (),
                (CanonicalRegion(
                    evidence_id="ev_sd_0001", workspace_id=ws, source_id="sales_data", source_version="v1",
                    content_hash=cds.descriptor.content_hash, kind=EvidenceKind.DATASET_SCHEMA, order_index=1,
                    raw_text="CSV sales_data rows=2 cols: category, sanction", repaired_text="CSV sales_data rows=2 cols: category, sanction",
                    heading_path=("sales_data.csv",), locator=SourceLocator(kind="csv_row", row_number=1, sheet_id=cds.descriptor.sheet_id, sheet_name=cds.descriptor.sheet_name),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=False,
                ),),
                {"local_csv": str(csv_fp)},
            ))
            reg_ds, vidx = load_registered_datasets_from_reader(pipe.reader(ws))

            # 1. Deterministic structured route must cite sales_data, NOT 000_annual_report!
            eng_det = Phase5AnswerEngine(pipe.reader, registered_datasets=reg_ds, value_index=vidx)
            r_det = eng_det.answer(AnswerRequest(ws, "What is the total sanction in sales_data?", enable_answer_generation=False))
            self.assertEqual(r_det.status, AnswerStatus.ANSWERED)
            self.assertEqual(r_det.answer_mode, "deterministic_structured")
            self.assertEqual(len(r_det.citations), 1)
            self.assertEqual(r_det.citations[0].source_id, "sales_data")
            self.assertNotEqual(r_det.citations[0].source_id, "000_annual_report")

            # 2. Hybrid planner bridge must ALSO preserve exact source_id (even when dataset_id != source_id!).
            class _FakeHybrid:
                def plan_and_execute(self, **kwargs):
                    return HybridPlanningOutcome(
                        status="executed",
                        planning_mode="llm_plan_then_deterministic_exec",
                        direct_result=DirectStructuredResult(
                            status="COMPLETE",
                            planning_mode="llm_plan_then_deterministic_exec",
                            direct_answer_eligible=True,
                            source_id="sales_data",
                            source_version="v1",
                            dataset_id="sales_data_logical_ds",  # Intentionally distinct from source_id!
                            sheet_id="s001",
                            computed_values={"ayurveda_sanction": "100"},
                            rows=(),
                            units={"ayurveda_sanction": "posts"},
                            rounding_decimals=None,
                            examined_rows=2,
                            matched_rows=1,
                            rejected_rows=0,
                            null_counts={},
                            aggregate_matched_counts={"ayurveda_sanction": 1},
                            selection_digest="dig123456789",
                            record_locators=({"kind": "csv_row", "row_number": 2},),
                        ),
                    )

            eng_hyb = Phase5AnswerEngine(pipe.reader, registered_datasets=reg_ds, value_index=vidx, structured_planner=_FakeHybrid())
            r_hyb = eng_hyb.answer(AnswerRequest(ws, "What percentage of sanction posts are AYURVEDA?", allow_llm_structured_planner=True))
            self.assertEqual(r_hyb.status, AnswerStatus.ANSWERED)
            self.assertEqual(len(r_hyb.citations), 1)
            self.assertEqual(r_hyb.citations[0].source_id, "sales_data")
            self.assertEqual(r_hyb.citations[0].evidence_id, "sales_data_logical_ds:s001")

    def test_unbound_structured_result_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = "ws_unbound"
            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            pipe.ingest_document(CanonicalDocument(ws, "000_doc", "v1", "1" * 64, "pdf", "Doc 0", 1, True, True, (), (_nar_reg(ws, "000_doc", "ev_d0", 1, "Unrelated doc.", "1" * 64),), {}))
            pipe.ingest_document(CanonicalDocument(ws, "zzz_doc", "v1", "2" * 64, "pdf", "Doc Z", 1, True, True, (), (_nar_reg(ws, "zzz_doc", "ev_dz", 1, "Another doc.", "2" * 64),), {}))
            snap = pipe.reader(ws).assert_active_and_authorized()
            # Simulate Slice3 result missing canonical structured_source_id with multiple candidate sources.
            from src.kre_core.phase3.router import CapabilityRouteDecision
            from src.kre_core.phase2 import EvidenceSupportStatus, Phase3DeliveryGate
            from src.kre_core.phase3.contracts import BudgetUsage
            s3_bad = Slice3QueryResult(
                status=QueryOutcomeStatus.RESOLVED, workspace_id=ws, pinned_generation=snap.generation, live_generation=snap.generation,
                query="total revenue?", plan_result=None,
                route_decisions=(CapabilityRouteDecision("R1", "structured_csv_xlsx", "routed", candidate_source_ids=("000_doc", "zzz_doc")),),
                requirement_results=(RequirementSlice3Result(
                    "R1", "structured_csv_xlsx", "resolved", "skipped_non_narrative",
                    structured_result=ExecutionResult(
                        status="COMPLETE", schema_version="kre-tabular-v1", dataset_id="mystery_ds", sheet_id="s1",
                        source_version="v1", examined_rows=1, eligible_rows=1, matched_rows=1, rejected_rows=0,
                        aggregates={"total": "42"}, selection_digest="abc", record_locators=({"kind": "csv_row", "row_number": 2},),
                    ),
                    structured_source_id=None,
                ),),
                supported_requirement_ids=("R1",), missing_requirement_ids=(), ambiguous_requirement_ids=(),
                complete_coverage=True, conflicting_evidence=(), total_primary_evidence=0, total_dependency_context=0,
                total_dropped_primary=0, missing_operands=(), incomplete_parse=False, stages=(),
                budget_usage=BudgetUsage(), delivery_gate=Phase3DeliveryGate(ws, snap.generation, snap.generation, True, (), EvidenceSupportStatus.VERIFIED, (), False, True, ""),
            )
            pkt = Phase4VerifierEngine(pipe.reader).verify(Phase4VerificationRequest(ws, "total revenue?", slice3_result=s3_bad))
            self.assertFalse(pkt.ready_for_phase5)
            self.assertEqual(len(pkt.structured_results), 1)
            self.assertFalse(pkt.structured_results[0].verified)
            self.assertIn("unresolved_canonical_source_binding", pkt.structured_results[0].reasons)

    def test_selective_semantic_verification_skips_clean_verified_but_reviews_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = "ws_sel"
            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            pipe.ingest_document(CanonicalDocument(
                ws, "policy_doc", "v1", "1" * 64, "pdf", "Policy Doc", 1, True, True, (),
                (_nar_reg(ws, "policy_doc", "ev_sel_1", 1, "Backup retention period for production clusters is 30 days.", "1" * 64),),
                {},
            ))
            sem_clean = _CountingSemantic()
            pkt_clean = Phase4VerifierEngine(pipe.reader, semantic_verifier=sem_clean).verify(
                Phase4VerificationRequest(ws, "What is the backup retention period for production clusters?", enable_semantic_verifier=True)
            )
            self.assertTrue(pkt_clean.ready_for_phase5)
            self.assertEqual(pkt_clean.delivery_mode, "unrestricted")
            self.assertEqual(sem_clean.calls, 0)

            # Now add a second conflicting document sharing >=4 content terms with opposing polarity.
            pipe.ingest_document(CanonicalDocument(
                ws, "legacy_doc", "v1", "2" * 64, "pdf", "Legacy Doc", 1, True, True, (),
                (_nar_reg(ws, "legacy_doc", "ev_sel_2", 1, "Backup retention period for production clusters does not exceed seven days.", "2" * 64),),
                {},
            ))
            sem_conflict = _CountingSemantic()
            pkt_c = Phase4VerifierEngine(pipe.reader, semantic_verifier=sem_conflict).verify(
                Phase4VerificationRequest(ws, "What is the backup retention period for production clusters?", enable_semantic_verifier=True)
            )
            self.assertGreaterEqual(len(pkt_c.contradictions), 1)
            self.assertEqual(sem_conflict.calls, 1)

    def test_budget_ledger_separates_budget_denied_and_tracks_multi_attempt_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = BudgetLedger(Path(tmp), max_calls_per_workspace=2, max_tokens_per_workspace=10000)
            ledger.record_success("ws_b", provider="semantic", model_id="m", calls=2, tokens=400)
            with self.assertRaises(BudgetExhaustedError):
                ledger.reserve("ws_b", provider="semantic", model_id="m", estimated_calls=1, estimated_tokens=200)
            with self.assertRaises(BudgetExhaustedError):
                ledger.reserve("ws_b", provider="semantic", model_id="m", estimated_calls=1, estimated_tokens=200)
            det = ledger.detailed_usage("ws_b")
            # Crucial: budget_denied MUST NOT inflate actual dispatched call count!
            self.assertEqual(det["calls"], 2)
            self.assertEqual(det["ok_calls"], 2)
            self.assertEqual(det["budget_denied"], 2)

            ledger2 = BudgetLedger(Path(tmp), max_calls_per_workspace=10, max_tokens_per_workspace=10000)
            record_usage_to_budget_ledger(
                ledger2, "ws_f",
                ProviderUsageRecord(
                    category="answer_generation", model_id="m", attempts=3, failures=3,
                    retries=2, detail="ThrottlingException",
                ),
            )
            det2 = ledger2.detailed_usage("ws_f")
            self.assertEqual(det2["calls"], 3)
            self.assertEqual(det2["failed_calls"], 3)
            self.assertEqual(det2["throttled_calls"], 3)


if __name__ == "__main__":
    unittest.main()
