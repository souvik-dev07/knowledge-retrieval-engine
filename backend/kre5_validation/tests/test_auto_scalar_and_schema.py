"""Offline production-path tests for automatic NL scalar calc planning, PDF table schema hints,
duplicate-check semantic coverage guard, and generic page-1 author metadata extraction.

Uses strictly fresh synthetic fixtures (zero benchmark IDs, filenames, or hardcoded answers).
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
from src.kre_core.phase3.hybrid_planner import build_compact_schema_payload, discover_relevant_schemas  # noqa: E402
from src.kre_core.phase3.router import RegisteredDatasetEntry  # noqa: E402
from src.kre_core.phase3.scalar_planner import (  # noqa: E402
    ScalarCalcPlanResponse,
    detect_scalar_calc_intent,
    parse_scalar_calc_json_plan,
)
from src.kre_core.phase4 import Phase4VerificationRequest, Phase4VerifierEngine, SemanticVerificationResponse  # noqa: E402
from src.kre_core.phase4.verifier import _extract_page1_author_by_source  # noqa: E402
from src.kre_core.phase5 import AnswerRequest, AnswerStatus, Phase5AnswerEngine  # noqa: E402


def _doc(ws: str, sid: str, eid: str, text: str, chash: str, page: int = 1, order: int = 1) -> CanonicalDocument:
    return CanonicalDocument(
        workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
        source_format="pdf", title=f"Doc {sid}", total_pages=page,
        doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
        regions=(CanonicalRegion(
            evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
            kind=EvidenceKind.NARRATIVE, order_index=order, raw_text=text, repaired_text=text,
            heading_path=(f"Sec {page}",), locator=SourceLocator(kind="pdf_region", pdf_page_number=page),
            trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
        ),),
        source_artifacts={},
    )


class AutoScalarPlannerTests(unittest.TestCase):
    def test_intent_detection_positive_and_negative(self) -> None:
        self.assertTrue(detect_scalar_calc_intent("What share of June 2026 sales came from services?"))
        self.assertTrue(detect_scalar_calc_intent("What was the quarterly increase from Q1 to Q2?"))
        self.assertTrue(detect_scalar_calc_intent("What percentage change occurred between 2024 and 2025?"))
        self.assertFalse(detect_scalar_calc_intent("Explain how a transformer normalizes hidden states."))
        self.assertFalse(detect_scalar_calc_intent("Which author introduced multi-head attention?"))

    def test_parse_scalar_calc_json_rejects_disallowed_id_and_bad_op(self) -> None:
        bad_id = json.dumps({
            "status": "plan", "operation": "percent",
            "left": {"evidence_id": "ev_rogue", "raw_text_span": "10"},
            "right": {"evidence_id": "ev_ok", "raw_text_span": "100"},
            "scale": 2,
        })
        st, plan, _, err = parse_scalar_calc_json_plan(bad_id, frozenset({"ev_ok"}))
        self.assertEqual(st, "error")
        self.assertIsNone(plan)
        self.assertIn("operand_evidence_id_not_allowed", err)

        bad_op = json.dumps({
            "status": "plan", "operation": "eval_python",
            "left": {"evidence_id": "ev_ok", "raw_text_span": "10"},
            "right": {"evidence_id": "ev_ok", "raw_text_span": "100"},
        })
        st2, _, _, err2 = parse_scalar_calc_json_plan(bad_op, frozenset({"ev_ok"}))
        self.assertEqual(st2, "error")
        self.assertIn("unsupported_scalar_operation", err2)

    def test_automatic_nl_scalar_routing_through_phase5_no_manual_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            pipe.ingest_document(_doc("ws_auto", "fin_q2", "ev_f1", "Services revenue was $30,739 million out of $109,417 million total net sales.", "hf1", page=4))

            class FakeScalarPlanner:
                def __init__(self, span_left: str) -> None:
                    self.span_left = span_left
                    self.calls = 0

                def propose_scalar_plan(self, req):
                    self.calls += 1
                    raw = json.dumps({
                        "status": "plan", "operation": "percent",
                        "left": {"evidence_id": "ev_f1", "raw_text_span": self.span_left},
                        "right": {"evidence_id": "ev_f1", "raw_text_span": "$109,417"},
                        "scale": 2, "rounding": "ROUND_HALF_UP",
                    })
                    st, pl, bs, err = parse_scalar_calc_json_plan(raw, frozenset({"ev_f1"}))
                    return ScalarCalcPlanResponse(status=st, plan=pl, raw_bindings=bs, error=err, model_id="fake", attempts=1, input_tokens=100, output_tokens=40)

            class NeverCalledGen:
                def generate(self, req):
                    raise AssertionError("Generative LLM must NEVER recompute or fall back for scalar calculation.")

            sp_ok = FakeScalarPlanner("$30,739")
            eng_ok = Phase5AnswerEngine(pipe.reader, scalar_planner=sp_ok, answer_generator=NeverCalledGen())
            resp = eng_ok.answer(AnswerRequest(
                workspace_id="ws_auto",
                query="What share of total net sales came from services revenue?",
                allow_llm_scalar_planner=True,
                enable_answer_generation=True,
            ))
            self.assertEqual(sp_ok.calls, 1)
            self.assertEqual(resp.status, AnswerStatus.ANSWERED)
            self.assertEqual(resp.answer_mode, "deterministic_structured")
            self.assertIn("28.09", resp.answer_text)
            self.assertNotIn("28.10", resp.answer_text)
            # Uses scalar planner LLM, so zero_llm_query MUST be 0.0 (honest telemetry!).
            self.assertEqual(resp.stage_timings_ms.get("zero_llm_query"), 0.0)
            self.assertEqual(resp.stage_timings_ms.get("answer_generation_ms"), 0.0)

            # Fabricated operand span MUST abstain without falling back to NeverCalledGen!
            sp_bad = FakeScalarPlanner("$99,999")
            eng_bad = Phase5AnswerEngine(pipe.reader, scalar_planner=sp_bad, answer_generator=NeverCalledGen())
            bad_resp = eng_bad.answer(AnswerRequest(
                workspace_id="ws_auto",
                query="What share of total net sales came from services revenue?",
                allow_llm_scalar_planner=True,
                enable_answer_generation=True,
            ))
            self.assertEqual(bad_resp.status, AnswerStatus.ABSTAINED)
            self.assertIn("operand_span_not_found_in_evidence", bad_resp.abstention_reason)


class SchemaHintAndCoverageTests(unittest.TestCase):
    def test_compact_schema_separates_filter_cols_and_numeric_cols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Reordered generic financial statement table (non-SEC filename/headers).
            p = Path(tmp) / "acme_quarterly_ops.csv"
            p.write_text(
                "Q2 2026,Q2 2025,Category,LineItem\n"
                "500.00,450.00,Revenue,Cloud\n"
                "200.00,180.00,Revenue,Support\n",
                encoding="utf-8",
            )
            ds = ingest_csv_streaming(p, workspace_id="ws_s", source_id="acme_ops", source_version="v1")
            reg = RegisteredDatasetEntry("ws_s", "acme_ops", "v1", "csv", ds)
            schemas = discover_relevant_schemas("Cloud revenue Q2 2026 vs Q2 2025", workspace_id="ws_s", registered_datasets=(reg,))
            env = build_compact_schema_payload(schemas, query_text="Cloud revenue Q2 2026 vs Q2 2025")
            ds_obj = env["datasets"][0]
            self.assertEqual(ds_obj["filter_cols"], ["c003", "c004"])
            self.assertEqual(ds_obj["numeric_cols"], ["c001", "c002"])
            self.assertIn("filter_cols", ds_obj["schema_hint"])

    def test_duplicate_semantic_check_claims_cannot_mask_missing_requirement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = "ws_dup_chk"
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            pipe.ingest_document(_doc(ws, "doc_a", "ev_a1", "Alpha uses quantized caches for fast lookup.", "ha", page=1))
            pipe.ingest_document(_doc(ws, "doc_b", "ev_b1", "Beta targets edge deployment in 2028.", "hb", page=2))

            class DuplicateClaimVerifier:
                def verify(self, req):
                    return SemanticVerificationResponse(
                        supported=False, contradiction_confirmed=False, decision="partial",
                        reason="Only checked Alpha", model_id="fake", attempts=1,
                        checks=(
                            {"claim_text": "Alpha uses quantized caches", "verdict": "supported", "supporting_evidence_ids": ["ev_a1"], "contradicting_evidence_ids": []},
                            {"claim_text": "alpha uses quantized caches!", "verdict": "supported", "supporting_evidence_ids": ["ev_a1"], "contradicting_evidence_ids": []},
                        ),
                    )

            v_eng = Phase4VerifierEngine(pipe.reader, semantic_verifier=DuplicateClaimVerifier())
            pkt = v_eng.verify(Phase4VerificationRequest(
                workspace_id=ws,
                query="Explain what Alpha uses for fast lookup and what Beta targets in 2028.",
                enable_semantic_verifier=True,
                force_semantic_review=True,
            ))
            self.assertFalse(pkt.ready_for_phase5)
            self.assertNotIn("semantic_verifier_normalized_all_checks_supported", pkt.warnings)

    def test_generic_page1_author_extraction_positive_and_negative(self) -> None:
        regs = [
            {"source_id": "p1", "locator": {"pdf_page_number": 1}, "kind": "narrative", "order_index": 3, "raw_text": "Dr. Maya Patel, Department of Computer Science, Imperial College London, m.patel@imperial.ac.uk"},
            {"source_id": "p2", "locator": {"pdf_page_number": 1}, "kind": "narrative", "order_index": 4, "raw_text": "Abstract. This work studies sparse attention mechanisms across long contexts."},
            {"source_id": "p3", "locator": {"pdf_page_number": 2}, "kind": "narrative", "order_index": 3, "raw_text": "University of Example, Department of Physics"},
        ]
        found = _extract_page1_author_by_source(regs)
        self.assertIn("p1", found)
        self.assertIn("Maya Patel", found["p1"])
        self.assertNotIn("p2", found)
        self.assertNotIn("p3", found)


if __name__ == "__main__":
    unittest.main()
