"""Offline regression tests for Phase 2 V2/V3 (hierarchy, figure labels, resolver, JSON storage, vectors)."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (
    CanonicalDocument,
    CanonicalRegion,
    EdgeType,
    EmbeddingSpec,
    EvidenceChunk,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    QdrantVectorStore,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    audit_knowledge_map,
    build_map_projection,
    build_typed_edges,
    chunk_document,
    expand_evidence_graph,
    is_concatenated_outline_titles,
    is_figure_label_heading,
    is_probable_table_header_heading,
    match_outline_heading,
    normalize_phase1_dir,
    resolve_evidence_context,
)
from src.kre_core.phase2.contracts import compute_evidence_id
from src.kre_core.phase2.knowledge_map import _extract_heading_phrase, _extract_routing_terms
from src.kre_core.phase2.local_store import cleanup_orphaned_staged_dirs
from src.kre_core.phase2.outline import PdfOutlineItem


def _mk_chunk(
    *,
    ws: str = "ws_1",
    src: str = "doc_a",
    cid: str,
    kind: EvidenceKind,
    text: str,
    page: int = 1,
    heading_path: tuple[str, ...] = ("Root",),
    parent_chunk_id: str | None = None,
    next_chunk_id: str | None = None,
    trust: TrustLevel = TrustLevel.VERIFIED,
    token_estimate: int | None = None,
    trust_reasons: tuple[str, ...] = (),
    embed_slot: str | None = None,
    text_hash: str | None = None,
) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=cid,
        workspace_id=ws,
        source_id=src,
        source_version="v1",
        content_hash="abc123",
        chunk_index=0,
        kind=kind,
        text=text,
        text_hash=text_hash or f"h_{cid}",
        token_estimate=token_estimate if token_estimate is not None else max(1, len(text.split())),
        heading_path=heading_path,
        source_evidence_ids=(f"ev_{cid}",),
        locator=SourceLocator(
            kind="pdf_region",
            pdf_page_number=page,
            bbox=(10.0, 20.0, 100.0, 50.0),
            coord_convention="pdf_bottom_left_pt",
        ),
        trust_level=trust,
        trust_reasons=trust_reasons,
        parent_chunk_id=parent_chunk_id,
        next_chunk_id=next_chunk_id,
        embed_slot=embed_slot,
    )


class ZeroSqliteAndStorageTests(unittest.TestCase):
    def test_phase2_package_has_no_sqlite3_import(self) -> None:
        phase2_dir = ROOT.parent / "src" / "kre_core" / "phase2"
        for py in phase2_dir.glob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name.split(".")[0], "sqlite3", f"sqlite3 imported in {py}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotEqual(node.module.split(".")[0], "sqlite3", f"sqlite3 imported in {py}")

    def test_crash_recovery_cleans_orphans_without_touching_active_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_dir = Path(tmp) / "workspaces" / "ws_1"
            (ws_dir / "generations" / "gen_active").mkdir(parents=True)
            (ws_dir / "generations" / "gen_active" / "documents.json").write_text("[]", encoding="utf-8")
            (ws_dir / "generations" / "gen_orphan").mkdir(parents=True)
            (ws_dir / "generations" / "gen_orphan" / "partial.tmp").write_text("x", encoding="utf-8")
            (ws_dir / "staged_km").mkdir(parents=True)
            (ws_dir / "staged_km" / "st_old.json").write_text("{}", encoding="utf-8")

            removed = cleanup_orphaned_staged_dirs(ws_dir, keep_generation="gen_active")
            self.assertEqual(removed, 2)
            self.assertTrue((ws_dir / "generations" / "gen_active").is_dir())
            self.assertFalse((ws_dir / "generations" / "gen_orphan").exists())
            self.assertFalse((ws_dir / "staged_km" / "st_old.json").exists())

    def test_vector_compatibility_validation_json_and_qdrant_contract(self) -> None:
        spec = EmbeddingSpec("narrative_dense", "amazon.titan-embed-text-v2:0", "v2", 4)
        ch1 = _mk_chunk(cid="c1", kind=EvidenceKind.NARRATIVE, text="hello", embed_slot="narrative_dense", text_hash="th1")
        ch2 = _mk_chunk(cid="c2", kind=EvidenceKind.NARRATIVE, text="world", embed_slot="narrative_dense", text_hash="th2")

        with tempfile.TemporaryDirectory() as tmp:
            vs = JsonVectorStore(Path(tmp))
            # Missing file -> not ready.
            rep0 = vs.validate_compatibility(workspace_id="ws_1", generation="g1", spec=spec, expected_chunks=[ch1, ch2])
            self.assertFalse(rep0.ready)
            # Only 1 of 2 -> not ready.
            vs.upsert_vectors(workspace_id="ws_1", generation="g1", spec=spec, chunks=[ch1], vectors={"c1": (1.0, 0.0, 0.0, 0.0)})
            rep1 = vs.validate_compatibility(workspace_id="ws_1", generation="g1", spec=spec, expected_chunks=[ch1, ch2])
            self.assertFalse(rep1.ready)
            self.assertEqual(rep1.missing_chunks, 1)
            # Full match -> ready.
            vs.upsert_vectors(workspace_id="ws_1", generation="g1", spec=spec, chunks=[ch2], vectors={"c2": (0.0, 1.0, 0.0, 0.0)})
            rep2 = vs.validate_compatibility(workspace_id="ws_1", generation="g1", spec=spec, expected_chunks=[ch1, ch2])
            self.assertTrue(rep2.ready)
            # Changed text_hash -> mismatch, NOT ready.
            ch2_mod = _mk_chunk(cid="c2", kind=EvidenceKind.NARRATIVE, text="world!", embed_slot="narrative_dense", text_hash="th2_new")
            rep3 = vs.validate_compatibility(workspace_id="ws_1", generation="g1", spec=spec, expected_chunks=[ch1, ch2_mod])
            self.assertFalse(rep3.ready)
            self.assertEqual(rep3.mismatched_chunks, 1)

        # Contract test for QdrantVectorStore.validate_compatibility without live network.
        class _FakeQdrant:
            def __init__(self, dim: int, payload_hash: str) -> None:
                self._dim = dim
                self._payload_hash = payload_hash

            def collection_exists(self, _name: str) -> bool:
                return True

            def get_collection(self, _name: str) -> SimpleNamespace:
                return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=self._dim))))

            def scroll(self, **_kw: object) -> tuple[list[SimpleNamespace], None]:
                return (
                    [SimpleNamespace(payload={"chunk_id": "c1", "text_hash": self._payload_hash, "source_version": "v1", "model_id": spec.model_id, "dimension": 4})],
                    None,
                )

        q_ok = QdrantVectorStore(client=_FakeQdrant(4, "th1"))
        self.assertTrue(q_ok.validate_compatibility(workspace_id="ws_1", generation="g1", spec=spec, expected_chunks=[ch1]).ready)
        q_bad_dim = QdrantVectorStore(client=_FakeQdrant(8, "th1"))
        self.assertFalse(q_bad_dim.validate_compatibility(workspace_id="ws_1", generation="g1", spec=spec, expected_chunks=[ch1]).ready)
        q_bad_hash = QdrantVectorStore(client=_FakeQdrant(4, "stale_hash"))
        self.assertFalse(q_bad_hash.validate_compatibility(workspace_id="ws_1", generation="g1", spec=spec, expected_chunks=[ch1]).ready)


class OutlineAndHierarchyTests(unittest.TestCase):
    def test_generalized_outline_splitting_and_figure_label_demotion(self) -> None:
        outline = (
            PdfOutlineItem(title="Scaled Dot-Product Attention", page_number=4, level=3),
            PdfOutlineItem(title="Multi-Head Attention", page_number=4, level=3),
            PdfOutlineItem(title="Applications of Attention in our Model", page_number=5, level=3),
            PdfOutlineItem(title="Training", page_number=7, level=1),
            PdfOutlineItem(title="Experimental Setup", page_number=17, level=1),
            PdfOutlineItem(title="Illustration for Case Study", page_number=17, level=2),
        )
        # Arbitrary body sentence after numbered outline heading splits cleanly.
        item, trailing = match_outline_heading(
            "- 3.2.3 Applications of Attention in our Model The Transformer uses multi-head attention in three ways:",
            5,
            outline,
        )
        self.assertIsNotNone(item)
        assert item is not None
        self.assertEqual(item.title, "Applications of Attention in our Model")
        self.assertEqual(trailing, "The Transformer uses multi-head attention in three ways:")

        # Concatenated diagram panel titles are NEVER promoted.
        self.assertTrue(is_concatenated_outline_titles("Scaled Dot-Product Attention Multi-Head Attention", 4, outline))
        self.assertIsNone(match_outline_heading("Scaled Dot-Product Attention Multi-Head Attention", 4, outline)[0])

        # Unnumbered figure labels on visual fallback pages are demoted; numbered or standard kept.
        self.assertTrue(is_figure_label_heading("Input-Input Layer5", 14, "full_page_visual_fallback", outline))
        self.assertFalse(is_figure_label_heading("References", 14, "full_page_visual_fallback", outline))
        self.assertFalse(is_figure_label_heading("Training", 7, "full_page_visual_fallback", outline))

        # Long prose starting with a section word is NOT promoted.
        long_prose = "Training regimes vary widely across sequence transduction experiments and require careful scheduling."
        self.assertIsNone(match_outline_heading(long_prose, 7, outline)[0])

        # Table header demotion keeps genuine numbered headings intact.
        self.assertTrue(
            is_probable_table_header_heading(
                "Model Method Top-1 Acc (%) FLOPs (G)",
                ["| Model | Method | Top-1 Acc (%) | FLOPs (G) |"],
            )
        )
        self.assertFalse(
            is_probable_table_header_heading(
                "4.1 Training Setup and Model FLOPs",
                ["| Model | Method | Top-1 Acc (%) | FLOPs (G) |"],
            )
        )

    def test_real_audit_v2_v3_hierarchy_and_evidence_reconciliation(self) -> None:
        audit_root = ROOT / "src" / "output_audit_v2"
        if not audit_root.is_dir():
            self.skipTest("output_audit_v2 not present")

        doc_1706 = normalize_phase1_dir(audit_root / "1706.03762v7", workspace_id="ws_audit", pdf_path=ROOT / "data" / "academic_research" / "1706.03762v7.pdf")
        chunks_1706 = chunk_document(doc_1706)
        proj_1706 = build_map_projection(documents=[doc_1706], chunks=chunks_1706, index_capabilities={"bm25": {"status": "available"}})
        secs_1706 = {s["text"]: s for s in proj_1706["sections"]}
        self.assertIn("#### 3.2.3 Applications of Attention in our Model", secs_1706)
        self.assertEqual(secs_1706["#### 3.2.3 Applications of Attention in our Model"]["parent_chunk_id"], secs_1706["### 3.2 Attention"]["chunk_id"])
        self.assertIn("## 5 Training", secs_1706)
        self.assertIn("### 5.4 Regularization", secs_1706)
        for bad_heading in (
            "#### Scaled Dot-Product Attention Multi-Head Attention",
            "## Attention Input-Input Visualizations Layer5",
            "## Input-Input Layer5",
        ):
            self.assertNotIn(bad_heading, secs_1706)

        doc_2412 = normalize_phase1_dir(audit_root / "2412.20875v1", workspace_id="ws_audit", pdf_path=ROOT / "data" / "academic_research" / "set_aside" / "2412.20875v1.pdf")
        chunks_2412 = chunk_document(doc_2412)
        proj_2412 = build_map_projection(documents=[doc_2412], chunks=chunks_2412, index_capabilities={"bm25": {"status": "available"}})
        sec_texts_2412 = [s["text"] for s in proj_2412["sections"]]
        self.assertIn("### A.1 MODEL SPECS", sec_texts_2412)
        self.assertFalse(any("Top-1 Acc (%)" in t for t in sec_texts_2412))
        self.assertTrue(any("A.13 RESULTS ON OBJECT DETECTION" in t.upper() for t in sec_texts_2412))

        doc_2212 = normalize_phase1_dir(audit_root / "2212.14776v3", workspace_id="ws_audit", pdf_path=ROOT / "data" / "academic_research" / "set_aside" / "2212.14776v3.pdf")
        chunks_2212 = chunk_document(doc_2212)
        proj_2212 = build_map_projection(documents=[doc_2212], chunks=chunks_2212, index_capabilities={"bm25": {"status": "available"}})
        sec_texts_2212 = [s["text"] for s in proj_2212["sections"]]
        self.assertIn("### 1.1. Contributions", sec_texts_2212)
        self.assertIn("## Appendix A. Codes for Reproducing Results", sec_texts_2212)
        self.assertIn("## Appendix B. Selective Dependence Classiﬁcation", sec_texts_2212)
        self.assertIn("## Appendix C. Experimental Setup", sec_texts_2212)
        self.assertTrue(any("C.1." in t for t in sec_texts_2212))

        excl_2212 = [r for r in doc_2212.regions if r.disposition is RegionDisposition.EXCLUDED]
        self.assertFalse(any(r.locator.pdf_page_number == 18 and "1 1 0 0" in r.raw_text for r in excl_2212))
        self.assertFalse(any(r.locator.pdf_page_number == 18 and "0.3 0.3 0.2 0.2" in r.raw_text for r in excl_2212))
        excl_1706 = [r for r in doc_1706.regions if r.disposition is RegionDisposition.EXCLUDED]
        self.assertFalse(any(r.locator.pdf_page_number == 13 and r.raw_text.strip() == "2009" for r in excl_1706))

        all_docs = [doc_1706, doc_2412, doc_2212]
        all_chunks = chunks_1706 + chunks_2212 + chunks_2412
        proj_all = build_map_projection(documents=all_docs, chunks=all_chunks, index_capabilities={"bm25": {"status": "available"}})
        audit = audit_knowledge_map(proj_all, active_chunk_ids={c.chunk_id for c in all_chunks})
        self.assertTrue(audit["structural_integrity"]["pass"])
        self.assertEqual(audit["structural_integrity"]["parent_child_page_inconsistencies"], 0)
        self.assertEqual(audit["structural_integrity"]["incomplete_document_roots"], 0)
        self.assertEqual(audit["source_fidelity"]["status"], "partial")
        self.assertEqual(audit["figures_count"], 85)
        self.assertEqual(sum(1 for f in proj_all["figures"] if not f["image_urls"]), 0)
        self.assertGreaterEqual(audit["graph_edge_counts"].get("figure_caption", 0), 1)
        total_regions = sum(len(d.regions) for d in all_docs)
        self.assertEqual(
            audit["discovery_eligibility"]["regions_discoverable"]
            + audit["discovery_eligibility"]["regions_quarantined_inspection_only"]
            + audit["discovery_eligibility"]["regions_excluded_noise"],
            total_regions,
        )
        for d in all_docs:
            for r in d.regions:
                self.assertEqual(r.locator.bbox is not None, r.locator.coord_convention == "pdf_bottom_left_pt")


class GraphResolverAndPipelineTests(unittest.TestCase):
    def test_routing_term_cleaning_and_phrase_stripping(self) -> None:
        terms = _extract_routing_terms("Classif cation during the first (a) (b) DeiT-Tiny A-MoD BLEU EN-DE FLOPs")
        self.assertIn("classification", terms)
        self.assertIn("deit-tiny", terms)
        self.assertIn("a-mod", terms)
        self.assertNotIn("classi", terms)
        self.assertNotIn("cation", terms)
        self.assertNotIn("(a)", terms)
        self.assertEqual(_extract_heading_phrase("### A.10 Model Throughput"), "model throughput")
        self.assertIsNone(_extract_heading_phrase("## 5.4 Regularization"))

    def test_two_phase_resolver_prereq_order_cycles_budget_and_isolation(self) -> None:
        a = _mk_chunk(cid="a", kind=EvidenceKind.NARRATIVE, text="Primary result A.", token_estimate=50)
        b = _mk_chunk(cid="b", kind=EvidenceKind.NARRATIVE, text="Intermediate dep B.", token_estimate=50)
        c = _mk_chunk(cid="c", kind=EvidenceKind.NARRATIVE, text="Base prerequisite C.", token_estimate=50)
        d_unc = _mk_chunk(cid="d_unc", kind=EvidenceKind.FIGURE, text="AI description", token_estimate=40, trust=TrustLevel.UNCERTAIN, trust_reasons=("llm_generated_visual_description",))
        bad = _mk_chunk(cid="bad", kind=EvidenceKind.EQUATION, text="corrupt", token_estimate=20, trust=TrustLevel.REJECTED, trust_reasons=("math_fail",))
        other_ws = _mk_chunk(ws="ws_other", cid="x", kind=EvidenceKind.NARRATIVE, text="Secret other workspace.", token_estimate=20)
        edges = [
            {"workspace_id": "ws_1", "link_type": "requires", "src_chunk_id": "a", "dst_chunk_id": "b", "verified": True, "reason": "r1"},
            {"workspace_id": "ws_1", "link_type": "requires", "src_chunk_id": "b", "dst_chunk_id": "c", "verified": True, "reason": "r2"},
            # Cycle back edge c -> a must terminate cleanly and set cycle_detected=True.
            {"workspace_id": "ws_1", "link_type": "requires", "src_chunk_id": "c", "dst_chunk_id": "a", "verified": True, "reason": "cycle"},
            # Non-transitive edge a -> d_unc attached at hop 1 only.
            {"workspace_id": "ws_1", "link_type": "figure_caption", "src_chunk_id": "a", "dst_chunk_id": "d_unc", "verified": True, "reason": "cap"},
            # Quarantined and cross-workspace must be blocked.
            {"workspace_id": "ws_1", "link_type": "requires", "src_chunk_id": "a", "dst_chunk_id": "bad", "verified": True, "reason": "bad"},
            {"workspace_id": "ws_1", "link_type": "requires", "src_chunk_id": "a", "dst_chunk_id": "x", "verified": True, "reason": "leak"},
            {"workspace_id": "ws_1", "link_type": "unverified_suggestion", "src_chunk_id": "a", "dst_chunk_id": "c", "verified": False, "reason": "guess"},
        ]
        lookup = {ch.chunk_id: ch.to_dict() for ch in (a, b, c, d_unc, bad, other_ws)}

        res = resolve_evidence_context(
            workspace_id="ws_1",
            seed_chunk_ids=["a", "missing_id", "bad", "x"],
            edges=edges,
            chunk_lookup=lookup,
            max_hops=2,
            max_nodes=8,
            max_tokens=160,
        )
        # Primary seed ALWAYS comes first (never displaced); missing/quarantined/cross-ws reported.
        self.assertEqual([ch["chunk_id"] for ch in res.primary_chunks], ["a"])
        self.assertIn("missing_id", res.missing_ids)
        self.assertIn("bad", res.missing_ids)
        self.assertIn("x", res.missing_ids)
        self.assertTrue(res.cycle_detected)
        # Prerequisite C precedes dependent B in dependency_chunks.
        dep_ids = [ch["chunk_id"] for ch in res.dependency_chunks]
        self.assertEqual(dep_ids[:2], ["c", "b"])
        # Budget 160 keeps a(50)+c(50)+b(50)=150, trims d_unc(40) cleanly!
        self.assertTrue(res.truncated)
        self.assertLessEqual(res.total_tokens, 160)
        self.assertNotIn("bad", res.verified_answer_eligible_ids)
        self.assertNotIn("x", [ch["chunk_id"] for ch in res.ordered_chunks])

        # Bounds enforcement.
        with self.assertRaises(ValueError):
            resolve_evidence_context(workspace_id="ws_1", seed_chunk_ids=["a"], edges=edges, chunk_lookup=lookup, max_hops=3)
        with self.assertRaises(ValueError):
            resolve_evidence_context(workspace_id="ws_1", seed_chunk_ids=["a"], edges=edges, chunk_lookup=lookup, max_nodes=20)

    def test_typed_edges_isolated_per_source_and_figure_caption_binding(self) -> None:
        a_p = _mk_chunk(src="doc_a", cid="a_p", kind=EvidenceKind.NARRATIVE, text="See Table 1 for details.", next_chunk_id="a_eq")
        a_eq = _mk_chunk(src="doc_a", cid="a_eq", kind=EvidenceKind.EQUATION, text="$$y = mx + b \\tag{1}$$", next_chunk_id="a_w")
        a_w = _mk_chunk(src="doc_a", cid="a_w", kind=EvidenceKind.NARRATIVE, text="where m denotes the slope.")
        a_t = _mk_chunk(src="doc_a", cid="a_t", kind=EvidenceKind.TABLE, text="| Col | Val |\n| a | 1 |")
        a_c = _mk_chunk(src="doc_a", cid="a_c", kind=EvidenceKind.CAPTION, text="Table 1: Doc A table")
        a_f = _mk_chunk(src="doc_a", cid="a_f", kind=EvidenceKind.FIGURE, text="![Figure](https://example.com/1.png)", page=2)
        a_fc = _mk_chunk(src="doc_a", cid="a_fc", kind=EvidenceKind.CAPTION, text="Figure 1: Sample plot", page=2)
        b_t = _mk_chunk(src="doc_b", cid="b_t", kind=EvidenceKind.TABLE, text="| Col | Val |\n| b | 2 |")
        b_c = _mk_chunk(src="doc_b", cid="b_c", kind=EvidenceKind.CAPTION, text="Table 1: Doc B table")

        edges = build_typed_edges([a_p, a_eq, a_w, a_t, a_c, a_f, a_fc, b_t, b_c])
        ref_targets = {e.dst_chunk_id for e in edges if e.edge_type is EdgeType.EXPLICIT_REFERENCE and e.src_chunk_id == "a_p"}
        self.assertIn("a_t", ref_targets)
        self.assertNotIn("b_t", ref_targets)
        self.assertTrue(any(e.edge_type is EdgeType.FORMULA_EXPLANATION and e.src_chunk_id == "a_eq" and e.dst_chunk_id == "a_w" for e in edges))
        self.assertTrue(any(e.edge_type is EdgeType.TABLE_CAPTION and e.src_chunk_id == "a_t" and e.dst_chunk_id == "a_c" for e in edges))
        self.assertTrue(any(e.edge_type is EdgeType.FIGURE_CAPTION and e.src_chunk_id == "a_f" and e.dst_chunk_id == "a_fc" for e in edges))

    def test_incremental_update_and_delete_preserve_phrases_and_json_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp))
            for sid, title, body in [
                ("src_1", "Alpha Study", "## 2 Model Architecture\n\nSee details."),
                ("src_2", "Beta Report", "## 3 Experimental Results\n\nBenchmark output."),
            ]:
                reg_h = CanonicalRegion(
                    evidence_id=compute_evidence_id("ws_1", sid, "v1", "h1", 1),
                    workspace_id="ws_1", source_id=sid, source_version="v1", content_hash=f"hash_{sid}",
                    kind=EvidenceKind.HEADING, order_index=1, raw_text=body.splitlines()[0], repaired_text=body.splitlines()[0],
                    heading_path=(title,),
                    locator=SourceLocator(kind="pdf_region", pdf_page_number=1, bbox=(1.0, 2.0, 10.0, 20.0), coord_convention="pdf_bottom_left_pt"),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=True,
                )
                reg_t = CanonicalRegion(
                    evidence_id=compute_evidence_id("ws_1", sid, "v1", "t1", 2),
                    workspace_id="ws_1", source_id=sid, source_version="v1", content_hash=f"hash_{sid}",
                    kind=EvidenceKind.TABLE, order_index=2,
                    raw_text="| Model | FLOPs (G) | Accuracy (%) |\n| M1 | 1.2 | 80.5 |",
                    repaired_text="| Model | FLOPs (G) | Accuracy (%) |\n| M1 | 1.2 | 80.5 |",
                    heading_path=(title,),
                    locator=SourceLocator(kind="pdf_region", pdf_page_number=1),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
                    structured_data={"source": "textract", "records": [{"row_index": 0, "values": {"Model": "M1"}}], "merged_cells": []},
                )
                pipe.ingest_document(CanonicalDocument(
                    workspace_id="ws_1", source_id=sid, source_version="v1", content_hash=f"hash_{sid}",
                    source_format="pdf", title=title, total_pages=1, doc_publication_gate_pass=True,
                    doc_authoritative_for_phase2=True, doc_defects=(), source_artifacts={}, regions=(reg_h, reg_t),
                ))

            # Confirm NO .sqlite files exist anywhere in the store.
            self.assertEqual(list(Path(tmp).rglob("*.sqlite")), [])
            reader = pipe.reader("ws_1")
            self.assertEqual(reader.capabilities()["storage_backend"], "local_json")
            km = reader.get_knowledge_map()
            self.assertIn("model architecture", km["routing_phrases"])
            self.assertIn("experimental results", km["routing_phrases"])
            self.assertTrue(any(u["unit"] == "G" for u in km["tables"][0]["units"]))
            resolved = reader.resolve_context([km["sections"][0]["chunk_id"]], max_hops=1, max_nodes=4, max_tokens=500)
            self.assertEqual(resolved.primary_chunks[0]["chunk_id"], km["sections"][0]["chunk_id"])

            pipe.delete_document(workspace_id="ws_1", source_id="src_1")
            reader2 = pipe.reader("ws_1")
            km2 = reader2.get_knowledge_map()
            self.assertNotIn("model architecture", km2["routing_phrases"])
            self.assertIn("experimental results", km2["routing_phrases"])
            self.assertEqual(len(km2["tables"]), 1)
            self.assertEqual(km2["tables"][0]["source_id"], "src_2")
            self.assertTrue(km2["quality_audit"]["structural_integrity"]["pass"])


if __name__ == "__main__":
    unittest.main()
