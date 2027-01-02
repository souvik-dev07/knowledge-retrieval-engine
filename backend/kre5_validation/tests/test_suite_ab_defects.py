"""Offline regression & replay tests for defects exposed by Suite A and Suite B.

Note: Suite B is now permanently treated as development regression data (never unseen holdout).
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
    DatasetValueIndex,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    ingest_csv_streaming,
)
from src.kre_core.phase3.hybrid_planner import HybridPlanningOutcome  # noqa: E402
from src.kre_core.phase3.router import RegisteredDatasetEntry  # noqa: E402
from src.kre_core.phase3.scalar_planner import (  # noqa: E402
    ScalarCalcPlanResponse,
    detect_scalar_calc_intent,
    parse_scalar_calc_json_plan,
)
from src.kre_core.phase4 import Phase4VerificationRequest, Phase4VerifierEngine, SemanticVerificationResponse  # noqa: E402
from src.kre_core.phase5 import AnswerRequest, AnswerStatus, Phase5AnswerEngine  # noqa: E402


def _nar_doc(ws: str, sid: str, eid: str, text: str, chash: str, page: int = 1) -> CanonicalDocument:
    return CanonicalDocument(
        workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
        source_format="pdf", title=f"Doc {sid}", total_pages=page,
        doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
        regions=(CanonicalRegion(
            evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
            kind=EvidenceKind.NARRATIVE, order_index=1, raw_text=text, repaired_text=text,
            heading_path=(f"Sec {page}",), locator=SourceLocator(kind="pdf_region", pdf_page_number=page),
            trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
        ),),
        source_artifacts={},
    )


class SuiteABDefectsTests(unittest.TestCase):
    def test_scalar_rounding_null_omitted_default_and_invalid_rejected(self) -> None:
        for extra in ('', ', "rounding": null', ', "rounding": "   "'):
            raw = f'{{"status":"plan","operation":"delta","left":{{"evidence_id":"e1","raw_text_span":"$520"}},"right":{{"evidence_id":"e2","raw_text_span":"(171)","unit":"USD"}}{extra}}}'
            st, pl, _, err = parse_scalar_calc_json_plan(raw, frozenset({"e1", "e2"}))
            self.assertEqual(st, "plan", err)
            assert pl is not None
            self.assertEqual(pl.rounding, "ROUND_HALF_UP")
        for bad_r in ('"floor"', '"ROUND_CEILING"', '123', 'true'):
            raw_b = f'{{"status":"plan","operation":"delta","left":{{"evidence_id":"e1","raw_text_span":"10"}},"right":{{"evidence_id":"e2","raw_text_span":"5"}},"rounding":{bad_r}}}'
            st_b, pl_b, _, err_b = parse_scalar_calc_json_plan(raw_b, frozenset({"e1", "e2"}))
            self.assertEqual(st_b, "error")
            self.assertIsNone(pl_b)
            self.assertIn("unsupported_rounding_policy", err_b)

    def test_generalized_scalar_intent_positive_and_negative(self) -> None:
        for pos in (
            "Add $180 cloud revenue and ₹50 state grant.",
            "What is 450 multiplied by 1.2?",
            "What is 900 divided by 15?",
            "Subtract $120 from $500.",
            "What is the ratio of operating cash to total debt?",
            "What percentage change occurred between 2024 and 2025?",
            "What share of total net sales came from services?",
            "How much higher is Q2 revenue than Q1 revenue?",
        ):
            self.assertTrue(detect_scalar_calc_intent(pos), f"Missed positive calc intent: {pos!r}")
        for neg in (
            "Explain how a change in learning rate affects convergence.",
            "Which author added multi-head attention?",
            "Share code review guidelines for backend services.",
            "Summarize the quarterly strategy roadmap.",
        ):
            self.assertFalse(detect_scalar_calc_intent(neg), f"False positive calc intent: {neg!r}")

    def test_unrelated_csv_does_not_block_scalar_planner_and_unit_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ws = "ws_sb_repro"
            pipe = Phase2Pipeline(tdir / "store", vector_store=JsonVectorStore(tdir / "store"))
            pipe.ingest_document(_nar_doc(ws, "fin_doc", "ev_fin", "Q2 2026 total revenue was $640 million; Cloud revenue was $180 million.", "h1", page=2))
            pipe.ingest_document(_nar_doc(ws, "grant_doc", "ev_gr", "Local state grant allocation totaled ₹50 crore.", "h2", page=1))
            csv_p = tdir / "staff_unrelated.csv"
            csv_p.write_text("Region,EmployeeCode,HireYear\nNorth,E1,2024\n", encoding="utf-8")
            ds = ingest_csv_streaming(csv_p, workspace_id=ws, source_id="hr_csv", source_version="v1")
            # Proper ingestion: commit source metadata in Phase2Pipeline too.
            pipe.ingest_document(CanonicalDocument(
                workspace_id=ws, source_id="hr_csv", source_version="v1", content_hash=ds.descriptor.content_hash,
                source_format="csv", title="staff_unrelated.csv", total_pages=1,
                doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
                regions=(), source_artifacts={"local_csv": str(csv_p)},
            ))
            vidx = DatasetValueIndex()
            vidx.add_dataset(ds)
            reg = RegisteredDatasetEntry(ws, "hr_csv", "v1", "csv", ds)

            class FailIfTabularCalled:
                def plan_and_execute(self, **kw):
                    raise AssertionError(f"Unrelated hr_csv must not intercept scalar memo query: {kw['query']}")

            class FakeScalarPct:
                def propose_scalar_plan(self, req):
                    raw = json.dumps({
                        "status": "plan", "operation": "percent",
                        "left": {"evidence_id": "ev_fin", "raw_text_span": "$180"},
                        "right": {"evidence_id": "ev_fin", "raw_text_span": "$640"},
                        "scale": 2, "rounding": None,
                    })
                    st, pl, bs, err = parse_scalar_calc_json_plan(raw, frozenset(e["evidence_id"] for e in req.evidence_items))
                    return ScalarCalcPlanResponse(status=st, plan=pl, raw_bindings=bs, error=err, model_id="fake", attempts=1)

            eng_pct = Phase5AnswerEngine(pipe.reader, registered_datasets=(reg,), value_index=vidx, structured_planner=FailIfTabularCalled(), scalar_planner=FakeScalarPct())
            resp_pct = eng_pct.answer(AnswerRequest(
                workspace_id=ws, query="What share of Q2 2026 total revenue came from Cloud? Round to two decimals.",
                allow_llm_structured_planner=True, allow_llm_scalar_planner=True,
            ))
            self.assertEqual(resp_pct.status, AnswerStatus.ANSWERED)
            self.assertEqual(resp_pct.answer_mode, "deterministic_structured")
            self.assertIn("28.13", resp_pct.answer_text)

            class FakeScalarMismatch:
                def propose_scalar_plan(self, req):
                    raw = json.dumps({
                        "status": "plan", "operation": "add",
                        "left": {"evidence_id": "ev_fin", "raw_text_span": "$180"},
                        "right": {"evidence_id": "ev_gr", "raw_text_span": "₹50"},
                        "rounding": None,
                    })
                    st, pl, bs, err = parse_scalar_calc_json_plan(raw, frozenset(e["evidence_id"] for e in req.evidence_items))
                    return ScalarCalcPlanResponse(status=st, plan=pl, raw_bindings=bs, error=err, model_id="fake", attempts=1)

            eng_mm = Phase5AnswerEngine(pipe.reader, registered_datasets=(reg,), value_index=vidx, structured_planner=FailIfTabularCalled(), scalar_planner=FakeScalarMismatch())
            resp_mm = eng_mm.answer(AnswerRequest(
                workspace_id=ws, query="Add $180 cloud revenue and ₹50 state grant.",
                allow_llm_structured_planner=True, allow_llm_scalar_planner=True,
            ))
            self.assertEqual(resp_mm.status, AnswerStatus.ABSTAINED)
            self.assertIn("incompatible_units", resp_mm.abstention_reason)

    def test_explicit_requirement_id_mapping_rejects_omitted_or_duplicate_rids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = "ws_req_map"
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            pipe.ingest_document(_nar_doc(ws, "d1", "ev_r1", "Alpha service caches responses using LRU memory.", "h1", page=1))
            pipe.ingest_document(_nar_doc(ws, "d2", "ev_r2", "Beta service retries idempotent writes with backoff.", "h2", page=2))

            # Both distinct claim texts tagged R1 -> R2 uncovered -> MUST stay blocked!
            class OnlyR1Verifier:
                def verify(self, req):
                    return SemanticVerificationResponse(
                        supported=False, contradiction_confirmed=False, decision="partial",
                        reason="missing R2", model_id="fake", attempts=1,
                        checks=(
                            {"requirement_id": "R1", "claim_text": "Alpha caches", "verdict": "supported", "supporting_evidence_ids": ["ev_r1"], "contradicting_evidence_ids": []},
                            {"requirement_id": "R1", "claim_text": "Alpha uses LRU", "verdict": "supported", "supporting_evidence_ids": ["ev_r1"], "contradicting_evidence_ids": []},
                        ),
                    )

            v1 = Phase4VerifierEngine(pipe.reader, semantic_verifier=OnlyR1Verifier())
            p1 = v1.verify(Phase4VerificationRequest(
                workspace_id=ws,
                query="Explain what Alpha service uses for caching and what Beta service does for writes.",
                enable_semantic_verifier=True, force_semantic_review=True,
            ))
            self.assertFalse(p1.ready_for_phase5)
            self.assertNotIn("semantic_verifier_normalized_all_checks_supported", p1.warnings)

            # Missing requirement_id completely -> MUST stay blocked!
            class NoRidVerifier:
                def verify(self, req):
                    return SemanticVerificationResponse(
                        supported=False, contradiction_confirmed=False, decision="partial",
                        reason="no rid", model_id="fake", attempts=1,
                        checks=(
                            {"claim_text": "Alpha caches", "verdict": "supported", "supporting_evidence_ids": ["ev_r1"], "contradicting_evidence_ids": []},
                            {"claim_text": "Beta retries", "verdict": "supported", "supporting_evidence_ids": ["ev_r2"], "contradicting_evidence_ids": []},
                        ),
                    )

            v2 = Phase4VerifierEngine(pipe.reader, semantic_verifier=NoRidVerifier())
            p2 = v2.verify(Phase4VerificationRequest(
                workspace_id=ws,
                query="Explain what Alpha service uses for caching and what Beta service does for writes.",
                enable_semantic_verifier=True, force_semantic_review=True,
            ))
            self.assertFalse(p2.ready_for_phase5)
            self.assertNotIn("semantic_verifier_normalized_all_checks_supported", p2.warnings)


if __name__ == "__main__":
    unittest.main()
