"""Tests for SnapshotArtifactCache, adaptive KM discovery, rank trace preservation, and main.py Phase 2/3 wiring."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import JsonVectorStore, Phase2Pipeline, SnapshotArtifactCache
from src.kre_core.phase2.local_store import atomic_write_json
from src.kre_core.phase3 import (
    Phase3Slice3Engine,
    Slice3QueryRequest,
    adaptive_discover_for_requirement,
)

SCRATCH_QVECS = ROOT / "fixtures" / "audited_query_vectors.json"


class SnapshotArtifactCacheTests(unittest.TestCase):
    def test_hit_miss_eviction_and_generation_mtime_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            f1 = t / "a.json"
            f2 = t / "b.json"
            f3 = t / "c.json"
            f1.write_text('{"v": 1}', encoding="utf-8")
            f2.write_text('{"v": 2}', encoding="utf-8")
            f3.write_text('{"v": 3}', encoding="utf-8")

            cache = SnapshotArtifactCache(max_entries=2, max_bytes=1024)
            loads = 0

            def _load(p: Path):
                nonlocal loads
                loads += 1
                return json.loads(p.read_text(encoding="utf-8"))

            self.assertEqual(cache.get_or_load(workspace_id="w1", generation="g1", artifact_name="a", path=f1, loader=lambda: _load(f1)), {"v": 1})
            self.assertEqual(cache.get_or_load(workspace_id="w1", generation="g1", artifact_name="a", path=f1, loader=lambda: _load(f1)), {"v": 1})
            self.assertEqual(loads, 1)
            self.assertEqual(cache.stats().hits, 1)
            self.assertEqual(cache.stats().misses, 1)

            # Different generation misses cache.
            self.assertEqual(cache.get_or_load(workspace_id="w1", generation="g2", artifact_name="a", path=f1, loader=lambda: _load(f1)), {"v": 1})
            self.assertEqual(loads, 2)

            # Inserting 3rd entry evicts LRU entry (g1/a).
            self.assertEqual(cache.get_or_load(workspace_id="w1", generation="g1", artifact_name="b", path=f2, loader=lambda: _load(f2)), {"v": 2})
            self.assertGreaterEqual(cache.stats().evictions, 1)

            # Mutating file invalidates cached entry automatically via mtime/size.
            f2.write_text('{"v": 22222}', encoding="utf-8")
            self.assertEqual(cache.get_or_load(workspace_id="w1", generation="g1", artifact_name="b", path=f2, loader=lambda: _load(f2)), {"v": 22222})

            # Invalidate workspace removes remaining entries.
            cache.invalidate_workspace("w1")
            self.assertEqual(cache.stats().entries, 0)

    def test_warm_cache_returns_identical_evidence_and_respects_live_revocation(self) -> None:
        v3_dir = ROOT / "src" / "output" / "phase2_v3"
        pipe = Phase2Pipeline(v3_dir, vector_store=JsonVectorStore(v3_dir), qdrant_status="ready")
        eng = Phase3Slice3Engine(pipe.reader)
        r_cold = eng.execute(Slice3QueryRequest(workspace_id="workspace_001", query="positional encoding", cold_run=True))
        r_warm = eng.execute(Slice3QueryRequest(workspace_id="workspace_001", query="positional encoding", cold_run=False))
        cold_ids = [ev.citation.evidence_id for rr in r_cold.requirement_results for ev in rr.primary_evidence]
        warm_ids = [ev.citation.evidence_id for rr in r_warm.requirement_results for ev in rr.primary_evidence]
        self.assertEqual(cold_ids, warm_ids)

        # Live authorization check never cached: swapping active_commit fails closed.
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p2 = Phase2Pipeline(t)
            from src.kre_core.phase2 import CanonicalDocument, CanonicalRegion, EvidenceKind, RegionDisposition, SourceLocator, TrustLevel
            doc = CanonicalDocument(
                "ws_live", "s_keep", "v1", "h1", "txt", "Keep", 1, True, True, (),
                (CanonicalRegion("ev_k", "ws_live", "s_keep", "v1", "h1", EvidenceKind.NARRATIVE, 1, "keep text", "keep text", ("Keep",), SourceLocator(kind="text_lines", line_start=1, line_end=1), TrustLevel.VERIFIED, RegionDisposition.INDEXED),),
                {},
            )
            p2.ingest_document(doc)
            reader = p2.reader("ws_live")
            _ = reader.get_chunks()  # warm cache
            commit_path = t / "workspaces" / "ws_live" / "active_commit.json"
            cdata = json.loads(commit_path.read_text(encoding="utf-8"))
            cdata["generation"] = "gen_new_live"
            atomic_write_json(commit_path, cdata)
            with self.assertRaises(RuntimeError):
                reader.assert_active_and_authorized()


class AdaptiveDiscoveryAndRankTraceTests(unittest.TestCase):
    def test_adaptive_discovery_multi_doc_stays_broad_and_dominant_single_narrows(self) -> None:
        km = {
            "routing_terms": {"solar": ["source:s1", "source:s1"], "helios": ["source:s1"], "marine": ["source:s2"]},
            "routing_phrases": {},
        }
        chunks = [
            {"chunk_id": "c1", "source_id": "s1", "text": "solar helios"},
            {"chunk_id": "c2", "source_id": "s2", "text": "marine"},
            {"chunk_id": "c3", "source_id": "s3", "text": "other"},
        ]
        # Single-requirement with strong dominance (>=2x) narrows to s1.
        d_dom = adaptive_discover_for_requirement("solar helios", km, authorized_source_ids=("s1", "s2", "s3"), all_chunks=chunks, is_multi_document=False)
        self.assertEqual(d_dom.selected_source_ids, ("s1",))
        self.assertGreater(d_dom.candidate_space_reduction_ratio, 0.0)

        # Multi-document query NEVER narrows even when s1 dominates.
        d_md = adaptive_discover_for_requirement("solar helios", km, authorized_source_ids=("s1", "s2", "s3"), all_chunks=chunks, is_multi_document=True)
        self.assertEqual(set(d_md.selected_source_ids), {"s1", "s2", "s3"})

        # Close/ambiguous scores expand to full authorized workspace.
        d_amb = adaptive_discover_for_requirement("solar marine", km, authorized_source_ids=("s1", "s2", "s3"), all_chunks=chunks, is_multi_document=False)
        self.assertTrue(d_amb.fallback_triggered)
        self.assertEqual(set(d_amb.selected_source_ids), {"s1", "s2", "s3"})

    def test_default_fusion_is_union_budget_interleave_and_preserves_original_ranks(self) -> None:
        v3_dir = ROOT / "src" / "output" / "phase2_v3"
        pipe = Phase2Pipeline(v3_dir, vector_store=JsonVectorStore(v3_dir), qdrant_status="ready")
        eng = Phase3Slice3Engine(pipe.reader)
        q = "positional encoding sine cosine wavelength"
        saved = {}
        if SCRATCH_QVECS.is_file():
            saved[q] = tuple(json.loads(SCRATCH_QVECS.read_text(encoding="utf-8"))["A05"])
        res = eng.execute(Slice3QueryRequest(workspace_id="workspace_001", query=q, saved_query_vectors=saved))
        rr = res.requirement_results[0]
        if saved:
            self.assertEqual(rr.fusion_policy_used, "union_budget_interleave")
        self.assertTrue(rr.candidate_rank_traces)
        first = rr.candidate_rank_traces[0]
        self.assertIn("original_bm25_rank", first)
        self.assertIn("original_dense_rank", first)
        self.assertIn("evidence_type", first)
        self.assertIn("source_id", first)

    def test_unmatched_structured_route_falls_back_to_lexical_without_fabricating_calc(self) -> None:
        v3_dir = ROOT / "src" / "output" / "phase2_v3"
        pipe = Phase2Pipeline(v3_dir, vector_store=JsonVectorStore(v3_dir), qdrant_status="ready")
        eng = Phase3Slice3Engine(pipe.reader)
        # Narrative question containing "how many" triggers speculative structured route with no CSV/table match.
        res = eng.execute(Slice3QueryRequest(workspace_id="workspace_001", query="How many parallel attention layers or heads does the Transformer employ?"))
        rr = res.requirement_results[0]
        self.assertGreater(len(rr.primary_evidence), 0)
        self.assertIsNone(rr.structured_result)
        self.assertIn("structured_route_unmatched_fell_back_to_lexical", rr.warnings)


if __name__ == "__main__":
    unittest.main()
