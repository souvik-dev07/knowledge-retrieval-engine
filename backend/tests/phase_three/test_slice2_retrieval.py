"""Offline tests for Phase 3 Slice 2 decomposition, KMap discovery, BM25, fallback, hydration, and coverage."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from phase2.chunking.service import ContextAwareChunker
from phase2.embedding.admission import admit_document_inputs, load_document_admission_inputs
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase3.contracts import Requirement, Slice2QueryRequest
from phase3.planner import decompose_query, validate_dag
from phase3.retrieval import Slice2Retriever
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext


def _auth(workspace_id: str, principal_id: str = "user-1") -> TrustedAuthContext:
    return TrustedAuthContext(
        principal_id=principal_id,
        authorized_workspace_id=workspace_id,
        access_policy_version="1",
    )


def _publish_pdf(
    pipeline: CombinedBaselinePipeline,
    base_dir: Path,
    *,
    workspace_id: str,
    doc_id: str,
    filename: str,
    md: str,
    blocks: list[dict],
) -> Path:
    doc_dir = base_dir / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    source_ver = sha256(f"{doc_id}:{md}".encode()).hexdigest()
    pub_ver = sha256(f"pub:{doc_id}:{md}".encode()).hexdigest()[:16]
    blocks_payload = {
        "schema_version": "2.0",
        "document_id": doc_id,
        "source_version": source_ver,
        "published_version": pub_ver,
        "filename": filename,
        "status": "PARTIAL",
        "blocks": blocks,
        "unresolved": [
            {"target_id": b["id"], "reason": "unverified"}
            for b in blocks
            if b.get("status") in ("unresolved", "excluded")
        ],
    }
    (doc_dir / "repaired.md").write_text(md, encoding="utf-8")
    (doc_dir / "blocks.json").write_text(json.dumps(blocks_payload, indent=2), encoding="utf-8")
    chunks = ContextAwareChunker().chunk(md, blocks_payload)
    chunked_bytes = (json.dumps(chunks, indent=2) + "\n").encode("utf-8")
    (doc_dir / "chunked.json").write_bytes(chunked_bytes)
    (doc_dir / "embedding_inputs.json").write_bytes(
        encode_manifest(
            build_embedding_inputs(
                chunks, artifact_sha256=sha256(chunked_bytes).hexdigest(), integrity="chunked.json"
            )
        )
    )
    m_sha, elig, unres, blockers = load_document_admission_inputs(doc_dir)
    adm = admit_document_inputs(doc_id, m_sha, elig, unres)
    readiness = {
        "schema_version": 1,
        "document_id": doc_id,
        "workspace_id": workspace_id,
        "manifest_sha256": m_sha,
        "status": "PARTIAL" if blockers else "READY",
        "records": [
            {
                "input_id": rec["id"],
                "type": rec["type"],
                "admission_tier": tier,
                "status": "cached",
                "payload_sha256": rec["content_sha256"],
                "source_version": source_ver,
            }
            for rec, tier in adm.admitted_pairs
        ],
    }
    (doc_dir / "embedding_readiness.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")
    res = pipeline.publish_document(doc_dir, workspace_id=workspace_id, allow_degraded_lexical=True)
    assert res.status in ("PUBLISHED", "DEGRADED")
    return doc_dir


def _setup_env(tmp_path: Path):
    store_dir = tmp_path / "store"
    commits = PublicationCommitStore(store_dir / "commits.sqlite")
    kmap = KnowledgeMapStore(store_dir / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=store_dir / "bm25")
    boundary = SQLiteWorkspaceBoundaryRepository(store_dir / "boundary.sqlite")
    boundary.create_workspace("WS 1", "user-1", workspace_id="ws_1")
    boundary.create_workspace("WS 2", "user-2", workspace_id="ws_2")
    pipeline = CombinedBaselinePipeline(
        commit_store=commits,
        knowledge_map=kmap,
        lexical_store=lexical,
        embedding_cache_path=store_dir / "titan_cache.sqlite",
    )
    retriever = Slice2Retriever(commits, kmap, lexical, boundary)
    return pipeline, commits, kmap, lexical, boundary, retriever


def test_planner_decomposition_and_dag_cycle_detection() -> None:
    plan = decompose_query("Compare Mistral 7B MMLU score with LLaMA 2 13B MMLU score")
    assert len(plan.requirements) == 3
    assert plan.requirements[0].id == "req-1"
    assert plan.requirements[1].id == "req-2"
    assert plan.requirements[2].kind == "compare"
    assert plan.requirements[2].dependencies == ("req-1", "req-2")
    assert plan.topological_order == ("req-1", "req-2", "req-3")

    cyclic = [
        Requirement(id="req-1", text="a", offset_start=0, offset_end=1, kind="lookup", terms=("a",), dependencies=("req-2",)),
        Requirement(id="req-2", text="b", offset_start=2, offset_end=3, kind="lookup", terms=("b",), dependencies=("req-1",)),
    ]
    with pytest.raises(ValueError, match="Cyclic"):
        validate_dag(cyclic)


def test_progressive_hydration_recovers_split_heading_and_caption_without_unverified(tmp_path: Path) -> None:
    pipeline, _commits, _kmap, _lex, _bnd, retriever = _setup_env(tmp_path)
    md = "# Forecast Uncertainty\n\nStatistical models are imperfect descriptions of reality.\n\nFigure 1: PCE inflation projections."
    _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_1",
        doc_id="fomc",
        filename="fomc.pdf",
        md=md,
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "Forecast Uncertainty", "page": 17, "status": "evidence"},
            {"id": "p1", "type": "paragraph", "content": "Statistical models are imperfect descriptions of reality.", "page": 17, "status": "evidence"},
            {"id": "cap1", "type": "caption", "content": "Figure 1: PCE inflation projections.", "page": 17, "status": "evidence"},
            {"id": "bad1", "type": "image", "content": "Unverified chart note.", "page": 17},
        ],
    )

    # Without hydration: hitting p1 alone misses "Forecast Uncertainty"
    res_no_hyd = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Forecast Uncertainty imperfect descriptions", hydrate_context=False),
    )
    assert res_no_hyd.evidence
    assert "forecast uncertainty" not in res_no_hyd.evidence[0].text.casefold()

    # With progressive hydration: parent section heading is recovered, unresolved block is never included
    res_hyd = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Forecast Uncertainty imperfect descriptions", hydrate_context=True),
    )
    assert res_hyd.status == "answered"
    combined = " ".join(ev.text for ev in res_hyd.evidence).casefold()
    assert "forecast uncertainty" in combined
    assert "imperfect descriptions" in combined
    assert "unverified chart note" not in combined
    assert all(c.page == 17 for c in res_hyd.citations)


def test_cross_document_comparison_partial_and_hard_scope_isolation(tmp_path: Path) -> None:
    pipeline, _commits, _kmap, _lex, boundary, retriever = _setup_env(tmp_path)
    _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_1",
        doc_id="mistral",
        filename="mistral.pdf",
        md="# Benchmarks\n\nMistral 7B achieves 60.1% on MMLU.",
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "Benchmarks", "page": 4, "status": "evidence"},
            {"id": "p1", "type": "paragraph", "content": "Mistral 7B achieves 60.1% on MMLU.", "page": 4, "status": "evidence"},
        ],
    )
    _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_1",
        doc_id="fomc",
        filename="fomc.pdf",
        md="# Projections\n\nReal GDP median is 2.5 percent in 2024.",
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "Projections", "page": 2, "status": "evidence"},
            {"id": "p1", "type": "paragraph", "content": "Real GDP median is 2.5 percent in 2024.", "page": 2, "status": "evidence"},
        ],
    )
    # Foreign tenant decoy
    _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_2",
        doc_id="foreign_doc",
        filename="foreign.pdf",
        md="# Secret\n\nForeign tenant secret 99.9%.",
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "Secret", "page": 1, "status": "evidence"},
            {"id": "p1", "type": "paragraph", "content": "Foreign tenant secret 99.9%.", "page": 1, "status": "evidence"},
        ],
    )

    # Cross-doc comparison: both supported -> answered
    res_ok = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Compare Mistral 7B 60.1% with Real GDP median 2.5"),
    )
    assert res_ok.status == "answered"
    assert {e.document_id for e in res_ok.evidence} == {"mistral", "fomc"}

    # One operand missing -> partial
    res_part = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Compare Mistral 7B 60.1% with Quantum Error Rate"),
    )
    assert res_part.status == "partial"
    assert res_part.coverage[0].status == "supported"
    assert res_part.coverage[1].status == "missing"

    # Hard scope blocks mistral -> insufficient_evidence
    res_scoped = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Mistral 7B 60.1%", document_ids=("fomc",)),
    )
    assert res_scoped.status == "insufficient_evidence"

    # Foreign tenant data never leaks
    res_foreign = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Foreign tenant secret 99.9%"),
    )
    assert res_foreign.status == "insufficient_evidence"

    # Tombstone before delivery blocks access
    boundary.record_source_tombstone("ws_1", "mistral", "user-1")
    res_tomb = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Mistral 7B 60.1%"),
    )
    assert res_tomb.status == "insufficient_evidence"
