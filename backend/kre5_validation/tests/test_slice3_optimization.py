"""Tests for Phase 3 Slice 3 observability, accounting, KM discovery, preserving fusion, and selective graph."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (
    BudgetLedger,
    CandidateHit,
    JsonVectorStore,
    Phase2Pipeline,
    candidate_preserving_fusion,
)
from src.kre_core.phase3 import (
    DetailedStageName,
    Phase3Slice3Engine,
    ProviderUsageRecord,
    Slice3QueryRequest,
    StageStatus,
    discover_sources_with_km,
    record_usage_to_budget_ledger,
    should_expand_graph,
)

SCRATCH_QVECS = ROOT / "fixtures" / "audited_query_vectors.json"


class CandidatePreservingFusionTests(unittest.TestCase):
    def test_reserved_union_prevents_rrf_suppression_of_rank1_single_retriever_hit(self) -> None:
        # 10 mediocre overlap chunks (bm25 ranks 2..11, dense ranks 2..11) vs one rank-1 dense-only hit and one rank-1 bm25-only hit.
        bm = [CandidateHit("lex_1", "s1", "v1", "bm25", 1, 10.0, "verified")]
        dn = [CandidateHit("den_1", "s2", "v1", "dense", 1, 0.9, "verified")]
        for r in range(2, 13):
            cid = f"both_{r}"
            bm.append(CandidateHit(cid, "s1", "v1", "bm25", r, 5.0 - r * 0.1, "verified"))
            dn.append(CandidateHit(cid, "s2", "v1", "dense", r, 0.6 - r * 0.01, "verified"))
        eligible = frozenset(["lex_1", "den_1"] + [f"both_{r}" for r in range(2, 13)])

        legacy = candidate_preserving_fusion(bm, dn, dense_eligible_ids=eligible, policy="rrf_legacy", top_k=10)
        legacy_ids = {h.chunk_id for h in legacy.fused_hits}
        self.assertNotIn("lex_1", legacy_ids)
        self.assertNotIn("den_1", legacy_ids)
        self.assertEqual(legacy.initial_union_count, 13)
        self.assertEqual(len(legacy.removed), 3)
        self.assertTrue(all(rc.reason == "exceeded_total_budget" for rc in legacy.removed))

        pres = candidate_preserving_fusion(bm, dn, dense_eligible_ids=eligible, policy="reserved_union_rrf", reserve_lexical=2, reserve_dense=2, top_k=10)
        pres_ids = {h.chunk_id for h in pres.fused_hits}
        self.assertIn("lex_1", pres_ids)
        self.assertIn("den_1", pres_ids)
        self.assertEqual(pres.kept_count, 10)
        self.assertEqual(len(pres.removed), 3)

        lanes = candidate_preserving_fusion(bm, dn, dense_eligible_ids=eligible, policy="typed_lanes", top_k=10)
        lanes_ids = {h.chunk_id for h in lanes.fused_hits}
        self.assertIn("lex_1", lanes_ids)
        self.assertIn("den_1", lanes_ids)
        self.assertEqual(lanes.kept_count, 10)


class DiscoveryAndSelectiveGraphTests(unittest.TestCase):
    def test_km_discovery_respects_hard_auth_and_triggers_broad_fallback_on_uncertainty(self) -> None:
        km = {
            "routing_terms": {"alpha": ["source:s1"], "beta": ["source:s2"], "foreign": ["source:s_foreign"]},
            "routing_phrases": {},
        }
        chunks = [
            {"chunk_id": "c1", "source_id": "s1", "text": "alpha details"},
            {"chunk_id": "c2", "source_id": "s1", "text": "more alpha"},
            {"chunk_id": "c3", "source_id": "s2", "text": "beta details"},
            {"chunk_id": "cf", "source_id": "s_foreign", "text": "foreign secret"},
        ]
        # Clear winner narrows candidate space while blocking foreign source.
        d1 = discover_sources_with_km("alpha foreign", km, authorized_source_ids=("s1", "s2"), all_chunks=chunks, max_sources=1)
        self.assertEqual(d1.selected_source_ids, ("s1",))
        self.assertNotIn("s_foreign", d1.ranked_source_ids)
        self.assertFalse(d1.fallback_triggered)
        self.assertGreater(d1.candidate_space_reduction_ratio, 0.0)

        # Tied sources trigger broad authorized fallback (never silently drop s2).
        d2 = discover_sources_with_km("alpha beta", km, authorized_source_ids=("s1", "s2"), all_chunks=chunks, max_sources=1)
        self.assertTrue(d2.fallback_triggered)
        self.assertEqual(set(d2.selected_source_ids), {"s1", "s2"})

        # No KM signal triggers broad fallback.
        d3 = discover_sources_with_km("zzz unknown", km, authorized_source_ids=("s1", "s2"), all_chunks=chunks, max_sources=1)
        self.assertTrue(d3.fallback_triggered)
        self.assertEqual(set(d3.selected_source_ids), {"s1", "s2"})

    def test_selective_graph_skips_bare_adjacency_and_triggers_on_verified_dependency(self) -> None:
        primary = [{"chunk_id": "c1"}, {"chunk_id": "c2"}]
        adj_only = [{"edge_type": "adjacent_proximity", "src_chunk_id": "c1", "dst_chunk_id": "c9", "verified": True}]
        run_adj, _ = should_expand_graph(primary, adj_only)
        self.assertFalse(run_adj)

        with_def = adj_only + [{"edge_type": "formula_explanation", "src_chunk_id": "c1", "dst_chunk_id": "c8", "verified": True}]
        run_dep, reason = should_expand_graph(primary, with_def)
        self.assertTrue(run_dep)
        self.assertIn("formula_explanation", reason)


class TelemetryAndAccountingTests(unittest.TestCase):
    def test_16_stages_unimplemented_status_cached_vs_fresh_and_budget_ledger_bridge(self) -> None:
        v3_dir = ROOT / "src" / "output" / "phase2_v3"
        pipe = Phase2Pipeline(v3_dir, vector_store=JsonVectorStore(v3_dir), qdrant_status="ready")
        eng = Phase3Slice3Engine(pipe.reader)

        saved_map = {}
        q = "positional encoding sine cosine wavelength"
        if SCRATCH_QVECS.is_file():
            qc = json.loads(SCRATCH_QVECS.read_text(encoding="utf-8"))
            saved_map[q] = tuple(qc["A05"])

        res = eng.execute(
            Slice3QueryRequest(
                workspace_id="workspace_001",
                query=q,
                saved_query_vectors=saved_map,
                fusion_policy="reserved_union_rrf",
                selective_graph=True,
                cold_run=True,
            )
        )
        self.assertIsNotNone(res.telemetry)
        tel = res.telemetry
        assert tel is not None
        self.assertTrue(tel.cold_run)
        self.assertGreaterEqual(tel.wall_clock_ms, 0.0)
        self.assertEqual(len(tel.stages), len(DetailedStageName))
        st_map = {s.stage: s for s in tel.stages}
        for unimpl in (DetailedStageName.EVIDENCE_VERIFICATION, DetailedStageName.PACKET_CONSTRUCTION, DetailedStageName.ANSWER_GENERATION):
            self.assertEqual(st_map[unimpl].status, StageStatus.NOT_IMPLEMENTED)
            self.assertIsNone(st_map[unimpl].inclusive_ms)
            self.assertIsNone(st_map[unimpl].exclusive_ms)
        if saved_map:
            self.assertEqual(tel.usage_ledger.total_new_provider_calls, 0)
            self.assertEqual(tel.usage_ledger.total_cache_reused, 1)
            self.assertEqual(tel.usage_ledger.fresh_production_embeddings_required, 1)
            self.assertEqual(res.requirement_results[0].fusion_policy_used, "reserved_union_rrf")
            self.assertGreater(res.requirement_results[0].initial_union_count, 0)
        self.assertGreater(tel.context_funnel.after_hydration.estimated_tokens, 0)

        with tempfile.TemporaryDirectory() as tmp:
            ledger = BudgetLedger(Path(tmp))
            record_usage_to_budget_ledger(
                ledger,
                "ws_test",
                ProviderUsageRecord(
                    category="query_embedding",
                    model_id="amazon.titan-embed-text-v2:0",
                    attempts=2,
                    failures=1,
                    retries=1,
                    embedding_input_tokens=14,
                    usage_source="provider_reported",
                    cost_usd=0.00000028,
                ),
            )
            u = ledger.usage("ws_test")
            self.assertEqual(u["calls"], 2)
            self.assertEqual(u["tokens"], 14)


if __name__ == "__main__":
    unittest.main()
