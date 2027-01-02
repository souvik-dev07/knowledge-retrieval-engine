"""Comprehensive offline regression tests for Phase 2 ingestion, trust, BM25, embeddings, and Knowledge Map."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.kre_core.phase2 import (
    CanonicalDocument,
    CanonicalRegion,
    EmbeddingSpec,
    EvidenceKind,
    KnowledgeMapConflictError,
    NormalizationError,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    chunk_document,
    normalize_phase1_dir,
)


class _FakeEmbeddingProvider:
    """Deterministic unit-vector test double (never used in production)."""

    def __init__(self, spec: EmbeddingSpec, *, fail: bool = False) -> None:
        self.spec = spec
        self.fail = fail
        self.calls = 0

    def embed_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        self.calls += len(texts)
        if self.fail:
            raise RuntimeError("simulated provider outage")
        vecs: list[tuple[float, ...]] = []
        for t in texts:
            v = [0.0] * self.spec.dimension
            v[0] = float(len(t) % 13 + 1)
            v[1] = 1.0 if "attention" in t.lower() else 0.2
            vecs.append(tuple(v))
        return vecs


def _make_region(
    *,
    ws: str = "ws_a",
    src: str = "doc1",
    idx: int = 1,
    kind: EvidenceKind = EvidenceKind.NARRATIVE,
    text: str = "Sample prose sentence.",
    page: int = 1,
    hpath: tuple[str, ...] = ("Intro",),
    trust: TrustLevel = TrustLevel.VERIFIED,
    disp: RegionDisposition = RegionDisposition.INDEXED,
    embed_eligible: bool = True,
    reasons: tuple[str, ...] = (),
) -> CanonicalRegion:
    return CanonicalRegion(
        evidence_id=f"ev_{idx:04d}",
        workspace_id=ws,
        source_id=src,
        source_version="v1",
        content_hash="abc123def456",
        kind=kind,
        order_index=idx,
        raw_text=text,
        repaired_text=text,
        heading_path=hpath,
        locator=SourceLocator(kind="pdf_region", pdf_page_number=page, bbox=(10.0, 20.0, 200.0, 40.0), region_ids=(str(idx),)),
        trust_level=trust,
        disposition=disp,
        trust_reasons=reasons,
        embed_eligible=embed_eligible,
    )


def _make_doc(regions: Sequence[CanonicalRegion], *, ws: str = "ws_a", src: str = "doc1", content_hash: str = "abc123def456") -> CanonicalDocument:
    return CanonicalDocument(
        workspace_id=ws,
        source_id=src,
        source_version="v1",
        content_hash=content_hash,
        source_format="pdf",
        title="Test Doc",
        total_pages=2,
        doc_publication_gate_pass=True,
        doc_authoritative_for_phase2=True,
        doc_defects=(),
        regions=tuple(regions),
        source_artifacts={},
    )


class TestChunkingAndTrustPropagation(unittest.TestCase):
    def test_cross_page_continuation_joins_and_unrelated_sections_stay_separate(self) -> None:
        r1 = _make_region(idx=1, kind=EvidenceKind.HEADING, text="1 Intro", page=1, hpath=("1 Intro",))
        r2 = _make_region(idx=2, text="The Transformer replaces recurrence entirely and relies on", page=1, hpath=("1 Intro",))
        r3 = _make_region(idx=3, text="attention mechanisms to capture global dependencies.", page=2, hpath=("1 Intro",))
        r4 = _make_region(idx=4, kind=EvidenceKind.HEADING, text="2 Methods", page=2, hpath=("2 Methods",))
        r5 = _make_region(idx=5, text="Separate section content.", page=2, hpath=("2 Methods",))

        chunks = chunk_document(_make_doc([r1, r2, r3, r4, r5]))
        narr = [c for c in chunks if c.kind is EvidenceKind.NARRATIVE]
        self.assertEqual(len(narr), 2)
        self.assertIn("relies on\n\nattention mechanisms", narr[0].text)
        self.assertEqual(narr[0].heading_path, ("1 Intro",))
        self.assertEqual(narr[0].parent_chunk_id, chunks[0].chunk_id)
        self.assertEqual(narr[1].text, "Separate section content.")
        self.assertEqual(narr[0].next_chunk_id, chunks[2].chunk_id)

    def test_rejected_regions_excluded_from_chunks_and_uncertain_flagged(self) -> None:
        ok = _make_region(idx=1, text="Verified sentence about softmax.", trust=TrustLevel.VERIFIED)
        unc = _make_region(idx=2, kind=EvidenceKind.FIGURE, text="AI description of plot.", trust=TrustLevel.UNCERTAIN, reasons=("llm_generated_visual_description",))
        bad = _make_region(idx=3, kind=EvidenceKind.EQUATION, text=r"$$d_{kc}$$", trust=TrustLevel.REJECTED, disp=RegionDisposition.QUARANTINED, reasons=("missing_subscript_dk",))

        chunks = chunk_document(_make_doc([ok, unc, bad]))
        self.assertEqual(len(chunks), 2)
        self.assertFalse(any("d_{kc}" in c.text for c in chunks))
        fig = next(c for c in chunks if c.kind is EvidenceKind.FIGURE)
        self.assertEqual(fig.trust_level, TrustLevel.UNCERTAIN)
        self.assertEqual(fig.embed_slot, "narrative_dense")

    def test_deterministic_replay_produces_identical_ids(self) -> None:
        doc = _make_doc([
            _make_region(idx=1, kind=EvidenceKind.HEADING, text="1 Title", hpath=("1 Title",)),
            _make_region(idx=2, text="Exact replayable paragraph.", hpath=("1 Title",)),
        ])
        c1 = chunk_document(doc)
        c2 = chunk_document(doc)
        self.assertEqual([c.chunk_id for c in c1], [c.chunk_id for c in c2])


class TestPipelineIsolationRecoveryAndBudgets(unittest.TestCase):
    def test_idempotent_ingest_dual_model_slots_and_cache_reuse(self) -> None:
        narr_spec = EmbeddingSpec("narrative_dense", "titan-v2", "v2", 1024)
        disc_spec = EmbeddingSpec("discovery_dense", "bge-small", "v1.5", 384)
        narr_prov = _FakeEmbeddingProvider(narr_spec)
        disc_prov = _FakeEmbeddingProvider(disc_spec)

        doc = _make_doc([
            _make_region(idx=1, kind=EvidenceKind.HEADING, text="3.2 Attention", hpath=("3.2 Attention",)),
            _make_region(idx=2, text="Scaled dot-product attention uses queries and keys.", hpath=("3.2 Attention",)),
            _make_region(idx=3, kind=EvidenceKind.TABLE_ROW, text="Model: DeiT-Tiny | Accuracy: 69.76", hpath=("3.2 Attention",), embed_eligible=False),
            _make_region(idx=4, kind=EvidenceKind.EQUATION, text=r"$$d_{kc}$$", hpath=("3.2 Attention",), trust=TrustLevel.REJECTED, disp=RegionDisposition.QUARANTINED, embed_eligible=False),
        ])

        with tempfile.TemporaryDirectory() as td:
            pipe = Phase2Pipeline(Path(td), narrative_provider=narr_prov, discovery_provider=disc_prov)
            r1 = pipe.ingest_document(doc)
            self.assertFalse(r1.skipped_unchanged)
            self.assertEqual(r1.dense_status["narrative_dense"]["vectors_upserted"], 1)  # narrative only
            self.assertEqual(r1.dense_status["discovery_dense"]["vectors_upserted"], 1)  # heading only
            self.assertEqual(r1.metrics["rejected_regions_in_active_chunks"], 0)
            self.assertEqual(r1.metrics["region_accounting_complete"], True)
            self.assertEqual(narr_prov.calls, 1)
            self.assertEqual(disc_prov.calls, 1)

            # Re-ingesting unchanged doc skips everything with zero extra provider calls.
            r2 = pipe.ingest_document(doc)
            self.assertTrue(r2.skipped_unchanged)
            self.assertEqual(narr_prov.calls, 1)
            self.assertEqual(disc_prov.calls, 1)

            # Forced re-ingest hits content-addressed embedding cache (still zero provider calls!).
            r3 = pipe.ingest_document(doc, force=True)
            self.assertFalse(r3.skipped_unchanged)
            self.assertEqual(r3.dense_status["narrative_dense"]["cache_hits"], 1)
            self.assertEqual(narr_prov.calls, 1)

            # BM25 finds exact table value while NEVER returning rejected equation.
            reader = pipe.reader("ws_a")
            self.assertEqual(len(reader.search_bm25("DeiT-Tiny 69.76")), 1)
            self.assertEqual(len(reader.search_bm25("d_kc")), 0)

            # Separate model slots enforce dimensions strictly.
            with self.assertRaises(ValueError):
                reader.search_dense(spec=narr_spec, query_vector=[0.1] * 384)

    def test_workspace_isolation_and_delete_purge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pipe = Phase2Pipeline(Path(td))
            pipe.ingest_document(_make_doc([_make_region(ws="ws_a", src="s1", text="Secret alpha token.")], ws="ws_a", src="s1"))
            pipe.ingest_document(_make_doc([_make_region(ws="ws_b", src="s2", text="Secret beta token.")], ws="ws_b", src="s2"))

            ra = pipe.reader("ws_a")
            rb = pipe.reader("ws_b")
            self.assertEqual(len(ra.search_bm25("alpha")), 1)
            self.assertEqual(len(ra.search_bm25("beta")), 0)
            self.assertEqual(len(rb.search_bm25("alpha")), 0)

            # Deleting s1 removes it completely from active snapshot & BM25.
            pipe.delete_document(workspace_id="ws_a", source_id="s1")
            ra2 = pipe.reader("ws_a")
            self.assertEqual(len(ra2.search_bm25("alpha")), 0)
            self.assertEqual(ra2.list_sources(), [])
            # ws_b untouched.
            self.assertEqual(len(pipe.reader("ws_b").search_bm25("beta")), 1)

    def test_interrupted_staging_preserves_previous_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pipe = Phase2Pipeline(Path(td))
            doc1 = _make_doc([_make_region(text="Stable generation one content.")])
            r1 = pipe.ingest_document(doc1)

            # Force a failure during Knowledge Map publish to simulate interrupted commit.
            orig_publish = pipe.km_store.publish
            def _boom(_cand: Any) -> int:
                raise RuntimeError("simulated crash during publish")
            pipe.km_store.publish = _boom  # type: ignore[method-assign]
            try:
                doc2 = _make_doc([_make_region(text="Broken generation two content.")], content_hash="zzz999888777")
                with self.assertRaises(RuntimeError):
                    pipe.ingest_document(doc2)
            finally:
                pipe.km_store.publish = orig_publish  # type: ignore[method-assign]

            snap = pipe.reader("ws_a")
            assert snap.snapshot is not None
            self.assertEqual(snap.snapshot.generation, r1.generation)
            self.assertEqual(len(snap.search_bm25("one")), 1)
            self.assertEqual(len(snap.search_bm25("two")), 0)

    def test_budget_exhaustion_and_provider_outage_retain_bm25(self) -> None:
        narr_spec = EmbeddingSpec("narrative_dense", "titan-v2", "v2", 1024)
        with tempfile.TemporaryDirectory() as td:
            # Tiny persistent token budget triggers budget_exhausted cleanly without pseudo-vectors.
            pipe = Phase2Pipeline(Path(td), narrative_provider=_FakeEmbeddingProvider(narr_spec), max_budget_tokens=1)
            res = pipe.ingest_document(_make_doc([_make_region(text="This sentence definitely exceeds one token.")]))
            self.assertEqual(res.dense_status["narrative_dense"]["status"], "budget_exhausted")
            self.assertEqual(res.dense_status["narrative_dense"]["vectors_upserted"], 0)
            self.assertEqual(len(pipe.reader("ws_a").search_bm25("definitely")), 1)

            # Provider outage exposes unavailable capability while keeping BM25 live.
            pipe2 = Phase2Pipeline(Path(td) / "outage", narrative_provider=_FakeEmbeddingProvider(narr_spec, fail=True))
            res2 = pipe2.ingest_document(_make_doc([_make_region(text="Resilient lexical search sentence.")]))
            self.assertEqual(res2.dense_status["narrative_dense"]["status"], "unavailable")
            self.assertEqual(len(pipe2.reader("ws_a").search_bm25("resilient")), 1)

    def test_knowledge_map_cas_conflict_and_cross_link_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pipe = Phase2Pipeline(Path(td))
            pipe.ingest_document(_make_doc([_make_region(src="d1", text="Doc one.")], src="d1"))
            c1 = pipe.km_store.stage(workspace_id="ws_a", stage_id="st1", generation="g1", projection={"sources": [{"workspace_id": "ws_a", "source_id": "d1"}]})
            c2 = pipe.km_store.stage(workspace_id="ws_a", stage_id="st2", generation="g2", projection={"sources": [{"workspace_id": "ws_a", "source_id": "d1"}]})
            pipe.km_store.publish(c1)
            with self.assertRaises(KnowledgeMapConflictError):
                pipe.km_store.publish(c2)

            with self.assertRaises(ValueError):
                pipe.km_store.add_verified_cross_link(workspace_id="ws_a", src_source_id="d1", dst_source_id="d1", link_type="cites", provenance={})

    def test_corrupt_or_missing_metadata_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(NormalizationError):
                normalize_phase1_dir(Path(td) / "missing")

    def test_tabular_envelope_uses_tabular_locators_and_embeds_schema_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "sales"
            (d / "sheets").mkdir(parents=True)
            manifest = {
                "sheets": [{
                    "sheet_id": "s001",
                    "sheet_name": "Q1",
                    "status": "available",
                    "row_count": 1000,
                    "column_count": 2,
                    "columns": [{"label": "region", "observed_types": ["string"]}, {"label": "revenue", "observed_types": ["decimal"]}],
                }]
            }
            ds_path = d / "dataset.json"
            ds_path.write_text(json.dumps(manifest), encoding="utf-8")
            env = {
                "workspace_id": "ws_tab",
                "source_id": "sales-123",
                "source_version": "v1",
                "content_hash": "hash123",
                "source_format": "csv",
                "quality_status": "complete",
                "artifacts": {"dataset_json": str(ds_path)},
            }
            (d / "evidence.json").write_text(json.dumps(env), encoding="utf-8")
            doc = normalize_phase1_dir(d, workspace_id="ws_tab")
            self.assertEqual(len(doc.regions), 1)
            self.assertEqual(doc.regions[0].kind, EvidenceKind.DATASET_SCHEMA)
            self.assertEqual(doc.regions[0].locator.kind, "tabular_cell")
            self.assertIsNone(doc.regions[0].locator.pdf_page_number)
            chunks = chunk_document(doc)
            self.assertEqual(chunks[0].embed_slot, "discovery_dense")


if __name__ == "__main__":
    unittest.main()
