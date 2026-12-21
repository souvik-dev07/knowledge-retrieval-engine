"""Capability-first Knowledge Map and Slice 3/5 capability matrix tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.indexing import BM25LexicalIndexStore, QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, CommitPointer, PublicationCommitStore, WorkspaceDocumentRef, WorkspaceSnapshot
from phase3.embedding_seam import SavedVectorQueryEmbedder
from phase3.slice5_retrieval import DEFAULT_SHARED_QUERY_BUDGET, Slice5Retriever
from phase3.synthesis_contracts import Slice5QueryRequest
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext
from tests.phase_three.test_slice3_retrieval import _publish_pdf_with_dense, _unit_vec


def test_capability_matrix_dense_only_bm25_only_structured_only_and_isolation(tmp_path: Path):
    commits = PublicationCommitStore(tmp_path / "commits.sqlite")
    kmap = KnowledgeMapStore(tmp_path / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=tmp_path / "bm25")
    dense = QdrantDenseIndexStore(path=tmp_path / "qdrant")
    datasets = DatasetRegistry(tmp_path / "datasets.sqlite")
    provider = JsonlDatasetProvider(datasets)
    cache_path = tmp_path / "titan_cache.json"
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("Cap WS", "u1", workspace_id="ws_cap")
    boundary.create_workspace("Foreign WS", "u2", workspace_id="ws_foreign")
    auth = TrustedAuthContext(authorized_workspace_id="ws_cap", principal_id="u1", access_policy_version="1")

    try:
        # 1. Genuine Dense-only publication (lexical_store=None)
        dense_only_pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=kmap,
            lexical_store=None,
            dense_store=dense,
            embedding_cache_path=cache_path,
        )
        _publish_pdf_with_dense(
            dense_only_pipeline,
            tmp_path / "docs",
            cache_path,
            workspace_id="ws_cap",
            doc_id="dense_only_doc",
            filename="dense_only.pdf",
            md='# Vector Cache\n\nQuote exact phrase: "circular ring memory".',
            blocks=[
                {"id": "b1", "type": "heading", "level": 1, "page": 1, "content": "Vector Cache", "status": "evidence"},
                {"id": "b2", "type": "paragraph", "page": 1, "content": 'Quote exact phrase: "circular ring memory".', "status": "evidence"},
            ],
            vectors_by_substring={"circular ring memory": _unit_vec(10)},
            default_vec=_unit_vec(0),
        )
        ptr_dense = commits.get_pointer("ws_cap", "dense_only_doc")
        assert ptr_dense is not None and ptr_dense.dense_generation is not None and ptr_dense.bm25_generation is None

        # 2. Genuine BM25-only publication (dense_store=None)
        from phase2.chunking.service import ContextAwareChunker
        from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
        from hashlib import sha256

        bm25_only_pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=kmap,
            lexical_store=lexical,
            dense_store=None,
        )
        bm25_dir = tmp_path / "docs" / "bm25_only_doc"
        bm25_dir.mkdir(parents=True, exist_ok=True)
        b_md = "# Error Reference\n\nFor ERR-9102, the operator must flush the session pool.\n"
        b_can = {
            "publication_schema": 2, "document_id": "bm25_only_doc", "filename": "bm25_only.pdf",
            "source_version": "sv-b1", "published_version": "pv-b1", "document_status": "COMPLETE",
            "blocks": [
                {"id": "b1", "type": "heading", "level": 1, "page": 1, "content": "Error Reference", "status": "evidence"},
                {"id": "b2", "type": "paragraph", "page": 1, "content": "For ERR-9102, the operator must flush the session pool.", "status": "evidence"},
            ],
            "unresolved": [],
        }
        (bm25_dir / "repaired.md").write_text(b_md, encoding="utf-8")
        (bm25_dir / "blocks.json").write_text(json.dumps(b_can), encoding="utf-8")
        b_chunks = ContextAwareChunker().chunk(b_md, b_can)
        b_bytes = (json.dumps(b_chunks) + "\n").encode("utf-8")
        (bm25_dir / "chunked.json").write_bytes(b_bytes)
        (bm25_dir / "embedding_inputs.json").write_bytes(encode_manifest(
            build_embedding_inputs(b_chunks, artifact_sha256=sha256(b_bytes).hexdigest(), integrity="chunked.json")
        ))
        b_res = bm25_only_pipeline.publish_document(bm25_dir, workspace_id="ws_cap", allow_degraded_lexical=True)
        assert b_res.status == "DEGRADED"
        ptr_bm25 = commits.get_pointer("ws_cap", "bm25_only_doc")
        assert ptr_bm25 is not None and ptr_bm25.bm25_generation is not None and ptr_bm25.dense_generation is None

        # 3. Genuine Structured-only dataset without BM25 (lexical_store=None)
        ds_only_pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=kmap,
            lexical_store=None,
            dataset_registry=datasets,
            dataset_provider=provider,
        )
        csv_path = tmp_path / "metrics.csv"
        csv_path.write_text("service,retries\nauth,4\nbilling,2\n", encoding="utf-8")
        ds_res = ds_only_pipeline.publish_dataset(
            workspace_id="ws_cap",
            document_id="metrics_ds",
            source_path=csv_path,
            artifact_output_root=tmp_path / "ds_out",
            header_policy="first_row",
        )
        ptr_ds = ds_res.commit_pointer
        assert ptr_ds is not None and ptr_ds.bm25_generation is None

        # 4. Higher-ranked foreign distractor in ws_foreign
        foreign_pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=kmap,
            lexical_store=lexical,
            dense_store=dense,
            embedding_cache_path=cache_path,
        )
        _publish_pdf_with_dense(
            foreign_pipeline,
            tmp_path / "docs",
            cache_path,
            workspace_id="ws_foreign",
            doc_id="foreign_doc",
            filename="foreign.pdf",
            md="# Foreign\n\nERR-9102 foreign distractor.",
            blocks=[{"id": "b1", "type": "paragraph", "page": 1, "content": "ERR-9102 foreign distractor.", "status": "evidence"}],
            vectors_by_substring={},
            default_vec=_unit_vec(10),
        )

        q1 = 'Quote "circular ring memory"'
        q2 = "What should the operator do for ERR-9102?"
        q3 = "What is the sum of retries in metrics?"
        embedder = SavedVectorQueryEmbedder({q1: _unit_vec(10)})
        retriever = Slice5Retriever(
            commits, kmap, lexical, boundary,
            dense=dense, embedder=embedder, dataset_provider=provider,
            query_budget=DEFAULT_SHARED_QUERY_BUDGET,
        )

        # Dense-only source succeeds without BM25!
        r1 = retriever.execute(auth, Slice5QueryRequest(query=q1, route="dense"))
        assert r1.status == "answered"
        assert all(c.document_id == "dense_only_doc" for c in r1.citations)

        # BM25-only source succeeds without Dense and never discloses foreign_doc!
        r2 = retriever.execute(auth, Slice5QueryRequest(query=q2, route="adaptive"))
        assert r2.status == "answered"
        assert all(c.document_id == "bm25_only_doc" for c in r2.citations)

        # Structured-only dataset without BM25 executes exact SUM=6!
        r3 = retriever.execute(auth, Slice5QueryRequest(query=q3, route="adaptive"))
        assert r3.status == "answered"
        assert any("6" in c.text for c in r3.claims)

        # Missing/corrupted lexical generation fails closed
        assert ptr_bm25.bm25_generation is not None
        lexical.delete_generation("ws_cap", ptr_bm25.search_key, ptr_bm25.bm25_generation)
        r_bad = retriever.execute(auth, Slice5QueryRequest(query=q2, route="bm25"))
        assert r_bad.status == "unavailable"
        assert r_bad.reason in {"missing_committed_lexical_generation", "authority_unavailable"}
    finally:
        commits.close()
        kmap.close()
        dense.client.close()
