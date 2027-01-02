"""Independent anti-bias, adversarial, and generalization tests (fresh unseen fixtures only)."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (  # noqa: E402
    CanonicalDocument,
    CanonicalRegion,
    DatasetValueIndex,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    ScalarCalculationPlan,
    SourceLocator,
    TrustLevel,
    ingest_csv_streaming,
)
from src.kre_core.phase3.hybrid_planner import HybridPlanningOutcome, HybridStructuredPlanner, LLMStructuredPlanResponse  # noqa: E402
from src.kre_core.phase3.router import RegisteredDatasetEntry  # noqa: E402
from src.kre_core.phase3.slice3_engine import Phase3Slice3Engine, Slice3QueryRequest  # noqa: E402
from src.kre_core.phase4 import Phase4VerificationRequest, Phase4VerifierEngine, SemanticVerificationResponse, VerificationDecision  # noqa: E402
from src.kre_core.phase5 import AnswerRequest, AnswerStatus, Phase5AnswerEngine  # noqa: E402


def _nar_doc(ws: str, sid: str, eid: str, text: str, chash: str, page: int = 1) -> CanonicalDocument:
    return CanonicalDocument(
        workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
        source_format="pdf", title=f"Doc {sid}", total_pages=page,
        doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
        regions=(CanonicalRegion(
            evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
            kind=EvidenceKind.NARRATIVE, order_index=1, raw_text=text, repaired_text=text,
            heading_path=(f"Section {page}",), locator=SourceLocator(kind="pdf_region", pdf_page_number=page),
            trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
        ),),
        source_artifacts={},
    )


class SemanticNormalizationSafetyTests(unittest.TestCase):
    def test_adversarial_two_req_query_with_only_one_supported_check_stays_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = f"ws_{uuid.uuid4().hex[:8]}"
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            pipe.ingest_document(_nar_doc(ws, "alpha_doc", "ev_alpha_1", "Project Orion uses vector caches for latency.", "ha1", page=1))
            pipe.ingest_document(_nar_doc(ws, "beta_doc", "ev_beta_1", "Project Vega targets offline sync in 2027.", "hb1", page=2))

            class OmittingVerifier:
                def verify(self, req):
                    # Submits ONLY 1 supported check for a 2-requirement query!
                    return SemanticVerificationResponse(
                        supported=False, contradiction_confirmed=False, decision="partial",
                        reason="Second requirement unchecked", model_id="fake", attempts=1,
                        checks=({"claim_text": "Orion uses vector caches", "verdict": "supported", "supporting_evidence_ids": ["ev_alpha_1"], "contradicting_evidence_ids": []},),
                    )

            v_eng = Phase4VerifierEngine(pipe.reader, semantic_verifier=OmittingVerifier())
            pkt = v_eng.verify(Phase4VerificationRequest(
                workspace_id=ws,
                query="Explain what Project Orion uses for latency and what Project Vega targets in 2027.",
                enable_semantic_verifier=True,
                force_semantic_review=True,
            ))
            self.assertFalse(pkt.ready_for_phase5)
            self.assertNotIn("semantic_verifier_normalized_all_checks_supported", pkt.warnings)
            self.assertNotIn("semantic_verifier_normalized_all_checks_supported", pkt.warnings)

    def test_adversarial_missing_requested_slide_stays_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = f"ws_{uuid.uuid4().hex[:8]}"
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            pipe.ingest_document(_nar_doc(ws, "deck_rand", "ev_sl2", "Inspection fee is 400 INR on slide 2.", "hs2", page=2))
            pipe.ingest_document(_nar_doc(ws, "deck_rand2", "ev_sl4", "Transit fee is 85 INR on slide 4.", "hs4", page=4))

            class OnlySlide2Verifier:
                def verify(self, req):
                    return SemanticVerificationResponse(
                        supported=False, contradiction_confirmed=False, decision="partial",
                        reason="Missing slide 4", model_id="fake", attempts=1,
                        checks=(
                            {"claim_text": "fee on slide 2", "verdict": "supported", "supporting_evidence_ids": ["ev_sl2"], "contradicting_evidence_ids": []},
                            {"claim_text": "other note", "verdict": "supported", "supporting_evidence_ids": ["ev_sl2"], "contradicting_evidence_ids": []},
                        ),
                    )

            v_eng = Phase4VerifierEngine(pipe.reader, semantic_verifier=OnlySlide2Verifier())
            pkt = v_eng.verify(Phase4VerificationRequest(
                workspace_id=ws,
                query="What different fees are stated on slides 2 and 4?",
                enable_semantic_verifier=True,
                force_semantic_review=True,
            ))
            self.assertFalse(pkt.ready_for_phase5)
            self.assertNotIn("semantic_verifier_normalized_all_checks_supported", pkt.warnings)

    def test_adversarial_unsent_evidence_id_stays_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = f"ws_{uuid.uuid4().hex[:8]}"
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            pipe.ingest_document(_nar_doc(ws, "doc_u", "ev_real", "Solar yield reached 18 GWh in 2026.", "hu1", page=1))

            class FakeIdVerifier:
                def verify(self, req):
                    return SemanticVerificationResponse(
                        supported=False, contradiction_confirmed=False, decision="partial",
                        reason="partial", model_id="fake", attempts=1,
                        checks=({"claim_text": "solar yield", "verdict": "supported", "supporting_evidence_ids": ["ev_invented_999"], "contradicting_evidence_ids": []},),
                    )

            v_eng = Phase4VerifierEngine(pipe.reader, semantic_verifier=FakeIdVerifier())
            pkt = v_eng.verify(Phase4VerificationRequest(
                workspace_id=ws, query="What was solar yield in 2026?",
                enable_semantic_verifier=True, force_semantic_review=True,
            ))
            self.assertFalse(pkt.ready_for_phase5)
            self.assertNotIn("semantic_verifier_normalized_all_checks_supported", pkt.warnings)


class GeneralizedRoutingInvarianceTests(unittest.TestCase):
    def test_randomized_csv_reordered_cols_shuffled_rows_and_distractors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = f"ws_{uuid.uuid4().hex[:8]}"
            sid_csv = f"tbl_{uuid.uuid4().hex[:6]}"
            rows = [
                ("2024", "North", "E-101"),
                ("2024", "South", "E-102"),
                ("2025", "North", "E-103"),
                ("2024", "East", "E-104"),
                ("2023", "West", "E-105"),
            ]
            rng = random.Random(42)
            rng.shuffle(rows)
            csv_path = Path(tmp) / f"random_{uuid.uuid4().hex[:6]}.csv"
            # Reordered columns: Region, EmployeeCode, HireYear
            csv_path.write_text(
                "Region,EmployeeCode,HireYear\n" + "\n".join(f"{r[1]},{r[2]},{r[0]}" for r in rows) + "\n",
                encoding="utf-8",
            )
            ds = ingest_csv_streaming(csv_path, workspace_id=ws, source_id=sid_csv, source_version="v1")
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            # Ingest CSV source meta + irrelevant distractor PDF
            pipe.ingest_document(_nar_doc(ws, f"distractor_{uuid.uuid4().hex[:4]}", "ev_dist", "Annual workshops convened in 2024 totaled 12 sessions.", "hd1"))
            vidx = DatasetValueIndex()
            vidx.add_dataset(ds)
            reg = RegisteredDatasetEntry(ws, sid_csv, "v1", "csv", ds)

            called_planner: list[str] = []

            class SpyPlanner:
                def plan_and_execute(self, **kw):
                    called_planner.append(kw["query"])
                    return HybridPlanningOutcome(status="unresolved", planning_mode="llm_plan_then_deterministic_exec", validation_error="spy")

            s3 = Phase3Slice3Engine(pipe.reader, registered_datasets=(reg,), value_index=vidx, structured_planner=SpyPlanner())

            # 1. Pure narrative "how many" with year 2024 MUST skip planner (no col/non-year value hit).
            s3.execute(Slice3QueryRequest(workspace_id=ws, query="How many workshops happened in 2024?", allow_llm_structured_planner=True))
            self.assertEqual(called_planner, [])

            # 2. Structured "how many" with HireYear/Employee overlap MUST reach planner even without the word "csv"/"table"!
            s3.execute(Slice3QueryRequest(workspace_id=ws, query="How many employee records were hired in 2024?", allow_llm_structured_planner=True))
            self.assertEqual(len(called_planner), 1)

    def test_cross_document_scalar_calc_and_unit_mismatch_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = f"ws_{uuid.uuid4().hex[:8]}"
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            pipe.ingest_document(_nar_doc(ws, "q1_memo", "ev_q1", "Quarterly cloud spend was $125 million.", "hq1", page=2))
            pipe.ingest_document(_nar_doc(ws, "q2_memo", "ev_q2", "Quarterly cloud spend was $150 million.", "hq2", page=3))
            pipe.ingest_document(_nar_doc(ws, "fx_note", "ev_fx", "Local grant allocation was ₹50 crore.", "hfx", page=1))
            eng = Phase5AnswerEngine(pipe.reader)
            # Valid cross-doc percentage_change: (150 - 125) / 125 * 100 = 20.00%
            ok = eng.answer(AnswerRequest(
                workspace_id=ws, query="What was cloud spend percentage change from $125 to $150?",
                scalar_calc_request=(
                    ScalarCalculationPlan(operation="percentage_change", left_alias="q2", right_alias="q1", scale=2),
                    (
                        {"alias": "q2", "evidence_id": "ev_q2", "raw_text_span": "$150"},
                        {"alias": "q1", "evidence_id": "ev_q1", "raw_text_span": "$125"},
                    ),
                ),
            ))
            self.assertEqual(ok.status, AnswerStatus.ANSWERED)
            self.assertIn("20.00", ok.answer_text)
            self.assertEqual(ok.stage_timings_ms.get("zero_llm_query"), 1.0)

            # Cross-currency USD vs INR MUST fail closed.
            bad_u = eng.answer(AnswerRequest(
                workspace_id=ws, query="Add cloud spend $150 and local grant ₹50.",
                scalar_calc_request=(
                    ScalarCalculationPlan(operation="add", left_alias="a", right_alias="b", scale=2),
                    (
                        {"alias": "a", "evidence_id": "ev_q2", "raw_text_span": "$150"},
                        {"alias": "b", "evidence_id": "ev_fx", "raw_text_span": "₹50"},
                    ),
                ),
            ))
            self.assertEqual(bad_u.status, AnswerStatus.ABSTAINED)
            self.assertIn("incompatible_units", bad_u.abstention_reason)


if __name__ == "__main__":
    unittest.main()
