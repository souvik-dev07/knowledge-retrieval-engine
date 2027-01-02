"""Offline acceptance tests for Phase 3 Slice 3 (multi-doc, selective dense, graph preservation)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import JsonVectorStore, Phase2Pipeline
from src.kre_core.phase3 import Phase3Slice3Engine, Slice3QueryRequest, StageName, StageStatus

SCRATCH_QVECS = ROOT / "fixtures" / "audited_query_vectors.json"


class Phase3Slice3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v3_dir = ROOT / "src" / "output" / "phase2_v3"
        cls.pipe = Phase2Pipeline(cls.v3_dir, vector_store=JsonVectorStore(cls.v3_dir), qdrant_status="ready")
        cls.eng = Phase3Slice3Engine(cls.pipe.reader)
        cls.ws = "workspace_001"
        cls.src_attn = "1706.03762v7-ed5cbe31302b"
        cls.src_interp = "2212.14776v3-e4788667ced0"
        cls.src_mod = "2412.20875v1-97634ffc39d3"

    def test_multi_document_comparison_covers_all_requirements_and_preserves_primary(self) -> None:
        res = self.engine_exec(
            "Compare original Transformer attention with Mixture-of-Depths routing, including their computational complexity"
        )
        self.assertEqual(len(res.requirement_results), 4)
        self.assertTrue(res.complete_coverage)
        self.assertEqual(res.total_dropped_primary, 0)
        self.assertEqual(res.missing_requirement_ids, ())
        self.assertEqual(res.ambiguous_requirement_ids, ())
        self.assertFalse(res.semantic_verified)
        self.assertEqual(res.provider_calls, 0)
        self.assertEqual(res.tokens_used, 0)
        # Ensure both 1706 and 2412 evidence were retrieved independently.
        seen_sources = {
            ev.citation.source_id
            for rr in res.requirement_results
            for ev in rr.primary_evidence
        }
        self.assertIn(self.src_attn, seen_sources)
        self.assertIn(self.src_mod, seen_sources)
        # Fresh query without saved vector reports honest unavailable dense status.
        self.assertTrue(all(rr.dense_status == "unavailable_no_saved_query_vector" for rr in res.requirement_results))
        # Stages 6 live, 8-10 honestly NOT_IMPLEMENTED.
        st_map = {s.stage: s.status for s in res.stages}
        self.assertEqual(st_map[StageName.GRAPH_RESOLUTION], StageStatus.OK)
        self.assertEqual(st_map[StageName.VERIFICATION], StageStatus.NOT_IMPLEMENTED)
        self.assertEqual(st_map[StageName.GENERATION], StageStatus.NOT_IMPLEMENTED)

    def test_selective_dense_uses_saved_vector_and_slot_aware_fusion(self) -> None:
        if not SCRATCH_QVECS.is_file():
            self.skipTest("saved audited query vectors not present")
        qcache = json.loads(SCRATCH_QVECS.read_text(encoding="utf-8"))
        # A05 saved query text matches exact key -> triggers selective dense + slot-aware fusion.
        q_a05 = "positional encoding sine cosine wavelength"
        res = self.eng.execute(
            Slice3QueryRequest(
                workspace_id=self.ws,
                query=q_a05,
                saved_query_vectors={q_a05: tuple(qcache["A05"])},
            )
        )
        self.assertEqual(res.requirement_results[0].dense_status, "used")
        self.assertEqual(res.total_dropped_primary, 0)
        self.assertTrue(any(ev.citation.source_id == self.src_attn and ev.citation.locator["pdf_page_number"] == 6 for ev in res.requirement_results[0].primary_evidence))

    def test_incomplete_comparison_and_workspace_denial(self) -> None:
        r_inc = self.engine_exec("Compare Transformer attention with")
        self.assertFalse(r_inc.complete_coverage)
        self.assertTrue(r_inc.incomplete_parse)
        self.assertEqual(r_inc.status.value, "partial")

        r_ws = self.eng.execute(Slice3QueryRequest(workspace_id="foreign_ws", query="attention"))
        self.assertEqual(r_ws.status.value, "unauthorized")
        self.assertFalse(r_ws.delivery_gate.deliverable)

    def test_polarity_hints_are_unverified_and_missing_operand_blocks_complete(self) -> None:
        from unittest import mock

        res = self.engine_exec("How does the Transformer represent token order without recurrent layers?")
        self.assertFalse(res.delivery_gate.contradictions_detected)
        self.assertTrue(res.conflicting_evidence)
        for pair in res.conflicting_evidence:
            self.assertEqual(pair.status, "unverified_hint")
            self.assertFalse(pair.is_established_contradiction)
            self.assertIn("unverified_lexical_polarity_hint", pair.reason)

        # Missing comparison operand must prevent complete_coverage=True even if incomplete_parse=False.
        import dataclasses
        from src.kre_core.phase3.planner import decompose_query

        def _fake_plan(*args, **kwargs):
            pr = decompose_query(*args, **kwargs)
            return dataclasses.replace(pr, missing_operands=("second_operand",), incomplete_parse=False)

        with mock.patch("src.kre_core.phase3.slice3_engine.decompose_query", side_effect=_fake_plan):
            r_miss = self.engine_exec("Compare Transformer attention")
        self.assertFalse(r_miss.complete_coverage)
        self.assertEqual(r_miss.status.value, "partial")
        self.assertEqual(r_miss.missing_operands, ("second_operand",))

    def engine_exec(self, query: str):
        return self.eng.execute(Slice3QueryRequest(workspace_id=self.ws, query=query))


if __name__ == "__main__":
    unittest.main()
