"""Offline production-path regression tests for clean_60_v2 architectural fixes.

Uses strictly fresh synthetic fixtures (no benchmark IDs, filenames, or expected answers hardcoded in src/).
"""

from __future__ import annotations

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
    ScalarCalculationPlan,
    SourceLocator,
    TrustLevel,
    ingest_csv_streaming,
)
from src.kre_core.phase3.hybrid_planner import build_request_dataset_ref_map, discover_relevant_schemas, validate_llm_structured_plan  # noqa: E402
from src.kre_core.phase3.router import RegisteredDatasetEntry  # noqa: E402
from src.kre_core.phase4 import Phase4VerifierEngine, SemanticVerificationResponse  # noqa: E402
from src.kre_core.phase5 import AnswerGenerationResponse, AnswerRequest, AnswerStatus, Phase5AnswerEngine  # noqa: E402
from src.kre_core.phase5.citation_validator import extract_inline_citation_ids  # noqa: E402


def _make_doc(ws: str, sid: str, eid: str, text: str, chash: str, page: int = 1) -> CanonicalDocument:
    return CanonicalDocument(
        workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
        source_format="pdf", title=f"Title {sid}", total_pages=page,
        doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
        regions=(CanonicalRegion(
            evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
            kind=EvidenceKind.NARRATIVE, order_index=1, raw_text=text, repaired_text=text,
            heading_path=(f"Sec {page}",), locator=SourceLocator(kind="pdf_region", pdf_page_number=page),
            trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
        ),),
        source_artifacts={},
    )


class Clean60V2FixesTests(unittest.TestCase):
    def test_extract_inline_citation_ids_strips_redundant_cite_prefix(self) -> None:
        self.assertEqual(
            extract_inline_citation_ids("Alpha [cite:cite:ev_abc123] and [cite:ev_def456]."),
            ("ev_abc123", "ev_def456"),
        )

    def test_missing_aggregate_alias_gets_deterministic_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bills.csv"
            p.write_text("Year,Title\n1976,Alpha\n1976,Beta\n2016,Gamma\n", encoding="utf-8")
            ds = ingest_csv_streaming(p, workspace_id="ws_a", source_id="src_bills", source_version="v1")
            reg = RegisteredDatasetEntry("ws_a", "src_bills", "v1", "csv", ds)
            schemas = discover_relevant_schemas("bills year 1976", workspace_id="ws_a", registered_datasets=(reg,))
            ref_map = build_request_dataset_ref_map(schemas)
            val = validate_llm_structured_plan(
                {"dataset_ref": "d1", "predicate": {"op": "eq", "column_id": "c001", "value": 1976}, "aggregates": [{"fn": "count_rows"}]},
                workspace_id="ws_a",
                registered_datasets=(reg,),
                dataset_ref_map=ref_map,
            )
            self.assertEqual(val.status, "valid", val.error)
            assert val.plan is not None
            self.assertEqual(val.plan.aggregates[0].alias, "count_rows")

    def test_discover_relevant_schemas_returns_empty_on_zero_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ledger.csv"
            p.write_text("AccountCode,Amount\nA1,100\n", encoding="utf-8")
            ds = ingest_csv_streaming(p, workspace_id="ws_a", source_id="src_ledger", source_version="v1")
            reg = RegisteredDatasetEntry("ws_a", "src_ledger", "v1", "csv", ds)
            # Force > max_datasets check using 2 datasets and max_datasets=1.
            p2 = Path(tmp) / "staff.csv"
            p2.write_text("EmployeeId,Dept\nE1,Eng\n", encoding="utf-8")
            ds2 = ingest_csv_streaming(p2, workspace_id="ws_a", source_id="src_staff", source_version="v1")
            reg2 = RegisteredDatasetEntry("ws_a", "src_staff", "v1", "csv", ds2)
            out = discover_relevant_schemas(
                "What attention score did the full vector achieve in Table 1?",
                workspace_id="ws_a",
                registered_datasets=(reg, reg2),
                max_datasets=1,
            )
            self.assertEqual(out, ())

    def test_phase5_handles_trailing_punctuation_on_insufficient_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            pipe.ingest_document(_make_doc("ws_i", "doc_i", "ev_doc_i_0001", "Alpha solar array generated 42 megawatts in 2025.", "h_i"))

            class FakeGen:
                def generate(self, req):
                    return AnswerGenerationResponse(answer_text="INSUFFICIENT_EVIDENCE.", model_id="fake", attempts=1)

            eng = Phase5AnswerEngine(pipe.reader, answer_generator=FakeGen())
            resp = eng.answer(AnswerRequest(
                workspace_id="ws_i", query="What did the alpha solar array generate in 2025?",
                enable_answer_generation=True,
            ))
            self.assertEqual(resp.status, AnswerStatus.ABSTAINED)
            self.assertEqual(resp.abstention_reason, "generator_reported_insufficient_evidence")

    def test_phase5_production_scalar_calc_verified_and_rejects_fabricated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            text = "Services revenue totaled $30,739 million out of $109,417 million total net sales."
            pipe.ingest_document(_make_doc("ws_s", "doc_s", "ev_fin_0001", text, "h_s", page=4))

            class NeverCalledGen:
                def generate(self, req):
                    raise AssertionError("Generative LLM must never run for verified scalar calculation.")

            eng = Phase5AnswerEngine(pipe.reader, answer_generator=NeverCalledGen())
            ok_resp = eng.answer(AnswerRequest(
                workspace_id="ws_s",
                query="What percentage of net sales came from services revenue?",
                enable_answer_generation=True,
                scalar_calc_request=(
                    ScalarCalculationPlan(operation="percent", left_alias="svc", right_alias="tot", scale=2),
                    (
                        {"alias": "svc", "evidence_id": "ev_fin_0001", "raw_text_span": "$30,739"},
                        {"alias": "tot", "evidence_id": "ev_fin_0001", "raw_text_span": "$109,417"},
                    ),
                ),
            ))
            self.assertEqual(ok_resp.status, AnswerStatus.ANSWERED)
            self.assertEqual(ok_resp.answer_mode, "deterministic_structured")
            self.assertIn("28.09", ok_resp.answer_text)
            self.assertNotIn("28.10", ok_resp.answer_text)
            self.assertEqual(ok_resp.stage_timings_ms.get("zero_llm_query"), 1.0)
            self.assertEqual(ok_resp.scalar_calculations[0].exact_value[:8], "28.09344")

            bad_resp = eng.answer(AnswerRequest(
                workspace_id="ws_s",
                query="What percentage of net sales came from services revenue?",
                enable_answer_generation=True,
                scalar_calc_request=(
                    ScalarCalculationPlan(operation="percent", left_alias="svc", right_alias="tot", scale=2),
                    (
                        {"alias": "svc", "evidence_id": "ev_fin_0001", "raw_text_span": "$99,999"},
                        {"alias": "tot", "evidence_id": "ev_fin_0001", "raw_text_span": "$109,417"},
                    ),
                ),
            ))
            self.assertEqual(bad_resp.status, AnswerStatus.ABSTAINED)
            self.assertIn("operand_span_not_found_in_evidence", bad_resp.abstention_reason)

    def test_semantic_verifier_all_checks_supported_normalizes_partial_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp), vector_store=JsonVectorStore(Path(tmp)))
            pipe.ingest_document(_make_doc("ws_m", "deck_a", "ev_slide2", "Failed trip average cost is ₹500 per visit.", "h_m1", page=2))
            pipe.ingest_document(_make_doc("ws_m", "deck_b", "ev_slide4", "Travel cost avoided is ₹90-130 per visit.", "h_m2", page=4))

            class ContradictoryPartialSem:
                def verify(self, req):
                    return SemanticVerificationResponse(
                        supported=False, contradiction_confirmed=False, decision="partial",
                        reason="Only one slide has cost figure", model_id="fake", attempts=1,
                        checks=(
                            {"requirement_id": "R1", "claim_text": "cost on slide 2", "verdict": "supported", "supporting_evidence_ids": ["ev_slide2"], "contradicting_evidence_ids": []},
                            {"requirement_id": "R2", "claim_text": "cost on slide 4", "verdict": "supported", "supporting_evidence_ids": ["ev_slide4"], "contradicting_evidence_ids": []},
                        ),
                    )

            class FakeGen:
                def generate(self, req):
                    return AnswerGenerationResponse(answer_text="Slide 2 states ₹500 [cite:ev_slide2]; slide 4 states ₹90-130 [cite:ev_slide4].", model_id="fake", attempts=1)

            from src.kre_core.phase4 import Phase4VerificationRequest  # noqa: E402
            v_eng = Phase4VerifierEngine(pipe.reader, semantic_verifier=ContradictoryPartialSem())
            pkt = v_eng.verify(Phase4VerificationRequest(
                workspace_id="ws_m",
                query="What cost per visit figures appear on slide 2 and slide 4?",
                enable_semantic_verifier=True,
                force_semantic_review=True,
            ))
            self.assertTrue(pkt.ready_for_phase5)
            self.assertIn("semantic_verifier_normalized_all_checks_supported", pkt.warnings)


if __name__ == "__main__":
    unittest.main()
