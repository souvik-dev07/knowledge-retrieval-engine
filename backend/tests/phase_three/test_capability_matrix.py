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


def test_canonical_only_execution_and_long_lived_qdrant_upload_query_lifecycle(tmp_path: Path):
    from api.boundary_adapters import build_phase3_retriever

    store_root = tmp_path / "p3_store"
    boundary = SQLiteWorkspaceBoundaryRepository(store_root / "boundary.sqlite")
    boundary.create_workspace("Life WS", "u1", workspace_id="ws_life")
    commits = PublicationCommitStore(store_root / "commits.sqlite")
    kmap = KnowledgeMapStore(store_root / "kmap.sqlite")
    cache_path = store_root / "titan_cache.json"
    auth = TrustedAuthContext(principal_id="u1", authorized_workspace_id="ws_life", access_policy_version="1")

    # 1. Canonical-only publication (no BM25, no Dense)
    from hashlib import sha256
    from phase2.chunking.service import ContextAwareChunker
    from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest

    canon_pipe = CombinedBaselinePipeline(commit_store=commits, knowledge_map=kmap, lexical_store=None, dense_store=None)
    c_dir = tmp_path / "docs" / "canon_doc"
    c_dir.mkdir(parents=True, exist_ok=True)
    c_md = "# Policy\n\nERR-5501: Restart worker pool immediately.\n"
    c_can = {
        "schema_version": "2.0", "document_id": "canon_doc",
        "source_version": sha256(b"canon_doc").hexdigest(), "published_version": "pub_c1",
        "filename": "canon.pdf", "status": "PARTIAL", "unresolved": [],
        "blocks": [{"id": "b1", "type": "paragraph", "page": 1, "content": "ERR-5501: Restart worker pool immediately.", "status": "evidence"}],
    }
    (c_dir / "repaired.md").write_text(c_md, encoding="utf-8")
    (c_dir / "blocks.json").write_text(json.dumps(c_can), encoding="utf-8")
    c_chunks = ContextAwareChunker().chunk(c_md, c_can)
    c_bytes = (json.dumps(c_chunks) + "\n").encode("utf-8")
    (c_dir / "chunked.json").write_bytes(c_bytes)
    (c_dir / "embedding_inputs.json").write_bytes(
        encode_manifest(build_embedding_inputs(c_chunks, artifact_sha256=sha256(c_bytes).hexdigest(), integrity="chunked.json"))
    )
    canon_pipe.publish_document(c_dir, workspace_id="ws_life")
    retriever_c = Slice5Retriever(commits, kmap, BM25LexicalIndexStore(path=store_root / "bm25"), boundary, query_budget=DEFAULT_SHARED_QUERY_BUDGET)
    res_c = retriever_c.execute(auth, Slice5QueryRequest(query="What should the operator do for ERR-5501?", route="adaptive"))
    assert res_c.status == "answered"
    assert res_c.telemetry.retrieval_telemetry.effective_routes.get("req-1") == "canonical"

    # 2. Long-lived retriever sees sequential Dense uploads via shared Qdrant state
    qdir = store_root / "qdrant"
    dense_r = QdrantDenseIndexStore(path=qdir)
    q1 = 'Quote "alpha ring buffer"'
    q2 = 'Quote "beta ring buffer"'
    embedder = SavedVectorQueryEmbedder({q1: _unit_vec(2), q2: _unit_vec(3)})
    long_retriever = build_phase3_retriever(store_root, boundary_repo=boundary, embedder=embedder)

    dense_w1 = QdrantDenseIndexStore(path=qdir)
    pipe_w1 = CombinedBaselinePipeline(
        commit_store=commits, knowledge_map=kmap, lexical_store=None, dense_store=dense_w1, embedding_cache_path=cache_path,
    )
    _publish_pdf_with_dense(
        pipe_w1, tmp_path / "docs", cache_path,
        workspace_id="ws_life", doc_id="d1", filename="d1.pdf",
        md="# D1\n\nThe alpha ring buffer prevents overflow.",
        blocks=[{"id": "b1", "type": "paragraph", "page": 1, "content": "The alpha ring buffer prevents overflow.", "status": "evidence"}],
        vectors_by_substring={"alpha ring buffer": _unit_vec(2)}, default_vec=_unit_vec(2),
    )
    assert long_retriever.execute(auth, Slice5QueryRequest(query=q1, route="dense")).status == "answered"

    dense_w2 = QdrantDenseIndexStore(path=qdir)
    pipe_w2 = CombinedBaselinePipeline(
        commit_store=commits, knowledge_map=kmap, lexical_store=None, dense_store=dense_w2, embedding_cache_path=cache_path,
    )
    _publish_pdf_with_dense(
        pipe_w2, tmp_path / "docs", cache_path,
        workspace_id="ws_life", doc_id="d2", filename="d2.pdf",
        md="# D2\n\nThe beta ring buffer handles bursts.",
        blocks=[{"id": "b1", "type": "paragraph", "page": 1, "content": "The beta ring buffer handles bursts.", "status": "evidence"}],
        vectors_by_substring={"beta ring buffer": _unit_vec(3)}, default_vec=_unit_vec(3),
    )
    assert long_retriever.execute(auth, Slice5QueryRequest(query=q2, route="dense")).status == "answered"

    dense_w1.close()
    dense_w2.close()
    # Long-lived store remains usable after writer close!
    assert long_retriever.execute(auth, Slice5QueryRequest(query=q2, route="dense")).status == "answered"
    dense_r.close()
    if long_retriever._slice4._slice3.dense is not None:
        long_retriever._slice4._slice3.dense.close()
    commits.close()
    kmap.close()


def test_factory_shared_ledger_and_semantic_rejects_budget_error(tmp_path: Path):
    from api.boundary_adapters import build_phase3_retriever
    from phase3.semantic_verifier import BoundedSemanticVerifier

    store_root = tmp_path / "p3_ledger"
    (store_root / "qdrant").mkdir(parents=True, exist_ok=True)
    boundary = SQLiteWorkspaceBoundaryRepository(store_root / "boundary.sqlite")
    boundary.create_workspace("Led WS", "u1", workspace_id="ws_led")
    commits = PublicationCommitStore(store_root / "commits.sqlite")
    kmap = KnowledgeMapStore(store_root / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=store_root / "bm25")
    from hashlib import sha256
    from phase2.chunking.service import ContextAwareChunker
    from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest

    pipe = CombinedBaselinePipeline(commit_store=commits, knowledge_map=kmap, lexical_store=lexical, dense_store=None)
    a_dir = tmp_path / "docs" / "doc_a"
    a_dir.mkdir(parents=True, exist_ok=True)
    a_md = "# A\n\nThe backup service stops working because its database becomes unreachable.\n"
    a_can = {
        "schema_version": "2.0", "document_id": "doc_a",
        "source_version": sha256(b"doc_a").hexdigest(), "published_version": "pub_a1",
        "filename": "a.pdf", "status": "PARTIAL", "unresolved": [],
        "blocks": [{"id": "b1", "type": "paragraph", "page": 1, "content": "The backup service stops working because its database becomes unreachable.", "status": "evidence"}],
    }
    (a_dir / "repaired.md").write_text(a_md, encoding="utf-8")
    (a_dir / "blocks.json").write_text(json.dumps(a_can), encoding="utf-8")
    a_chunks = ContextAwareChunker().chunk(a_md, a_can)
    a_bytes = (json.dumps(a_chunks) + "\n").encode("utf-8")
    (a_dir / "chunked.json").write_bytes(a_bytes)
    (a_dir / "embedding_inputs.json").write_bytes(
        encode_manifest(build_embedding_inputs(a_chunks, artifact_sha256=sha256(a_bytes).hexdigest(), integrity="chunked.json"))
    )
    pipe.publish_document(a_dir, workspace_id="ws_led")

    class _SpySemClient:
        def __init__(self) -> None:
            self.calls = 0

        def verify(self, *, question: str, evidence_text: str):
            self.calls += 1
            return {"verdict": "supported", "supporting_span": evidence_text}

    spy = _SpySemClient()
    ret = build_phase3_retriever(
        store_root,
        boundary_repo=boundary,
        titan_client=object(),
        enable_semantic_verifier=True,
        semantic_verifier_client=spy,
    )
    assert ret.semantic_verifier is not None
    assert ret.semantic_verifier._ledger is ret.ledger
    assert ret._slice4._slice3.embedder is not None and ret._slice4._slice3.embedder._ledger is ret.ledger

    # Missing query_budget rejects semantic dispatch cleanly
    no_budget_ret = Slice5Retriever(
        commits, kmap, lexical, boundary,
        query_budget=None,
        semantic_verifier=BoundedSemanticVerifier(spy, ledger=ret.ledger),
    )
    res = no_budget_ret.execute(
        TrustedAuthContext(principal_id="u1", authorized_workspace_id="ws_led", access_policy_version="1"),
        Slice5QueryRequest(query="Why does the backup service fail?", route="bm25"),
    )
    assert spy.calls == 0
    assert res.status != "answered"

    # Conflicting query_budget rejects semantic dispatch cleanly
    from aws.payroll import Scope, Usage
    from decimal import Decimal
    conflict_ret = Slice5Retriever(
        commits, kmap, lexical, boundary,
        ledger=ret.ledger,
        query_budget=Usage(calls=2, input_tokens=5000, output_tokens=500, cost_usd=Decimal("0.05")),
        semantic_verifier=BoundedSemanticVerifier(spy, ledger=ret.ledger),
    )
    ret.ledger.configure(Scope("ws_led", "phase3_query:conflict_q"), Usage(calls=1, input_tokens=100, output_tokens=100, cost_usd=Decimal("0.01")))
    res_conf = conflict_ret.execute(
        TrustedAuthContext(principal_id="u1", authorized_workspace_id="ws_led", access_policy_version="1"),
        Slice5QueryRequest(query="Why does the backup service fail?", route="bm25"),
        query_id="conflict_q",
    )
    assert spy.calls == 0
    assert res_conf.status != "answered"

    # Exhausted query_budget rejects semantic dispatch cleanly
    exhausted_ret = Slice5Retriever(
        commits, kmap, lexical, boundary,
        ledger=ret.ledger,
        query_budget=Usage(calls=0, input_tokens=0, output_tokens=0, cost_usd=Decimal("0")),
        semantic_verifier=BoundedSemanticVerifier(spy, ledger=ret.ledger),
    )
    res_exh = exhausted_ret.execute(
        TrustedAuthContext(principal_id="u1", authorized_workspace_id="ws_led", access_policy_version="1"),
        Slice5QueryRequest(query="Why does the backup service fail?", route="bm25"),
    )
    assert spy.calls == 0
    assert res_exh.status != "answered"

    if ret._slice4._slice3.dense is not None:
        ret._slice4._slice3.dense.close()
    commits.close()
    kmap.close()


def test_qdrant_concurrent_publication_replacement_deletion_and_independent_updates(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    from phase2.indexing.contracts import DenseIndexConfig, DenseIndexRecord
    from tests.phase_three.test_slice3_retrieval import _unit_vec

    qdir = tmp_path / "shared_qdrant"
    s1 = QdrantDenseIndexStore(path=qdir)
    s2 = QdrantDenseIndexStore(path=qdir)
    cfg = DenseIndexConfig()
    s1.ensure_collection(cfg)

    def _rec(doc_id: str, gen: str, text: str) -> DenseIndexRecord:
        from phase2.indexing.store import deterministic_point_id

        return DenseIndexRecord(
            point_id=deterministic_point_id("ws_conc", doc_id, "in_1", gen),
            workspace_id="ws_conc",
            document=doc_id,
            input_id="in_1",
            evidence_type="narrative",
            admission_tier="auto_admitted",
            original_content_sha256="a" * 64,
            payload_sha256="a" * 64,
            sanitized=False,
            source_version="sv1",
            published_version=gen,
            heading_path=(),
            page_refs=(1,),
            text=text,
            cache_key=f"ck:{doc_id}:{gen}",
            model_id="amazon.titan-embed-text-v2:0",
            dimensions=1024,
            normalize=True,
            index_generation=gen,
        )

    def _publish_one(idx: int) -> str:
        store = s1 if idx % 2 == 0 else s2
        doc_id = f"doc_{idx}"
        gen = f"gen_{idx}_v1"
        with store.document_lock("ws_conc", doc_id):
            rec = _rec(doc_id, gen, f"independent document {idx}")
            store.upsert_records(cfg, [rec], {rec.cache_key: _unit_vec(idx % 64)})
            store.activate_generation("ws_conc", doc_id, gen)
        return store.get_active_generation("ws_conc", doc_id) or ""

    # Concurrent independent document publications across two store instances
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_publish_one, range(12)))
    assert all(r.startswith("gen_") for r in results)
    # Shared registry state visible from both instances immediately
    assert set(s1.get_workspace_active_generations("ws_conc")) == set(s2.get_workspace_active_generations("ws_conc"))
    assert len(s1.get_workspace_active_generations("ws_conc")) == 12

    # Replacement + deletion concurrently on distinct documents
    def _replace_doc0() -> None:
        with s1.document_lock("ws_conc", "doc_0"):
            rec = _rec("doc_0", "gen_0_v2", "replaced document 0")
            s1.upsert_records(cfg, [rec], {rec.cache_key: _unit_vec(5)})
            s1.activate_generation("ws_conc", "doc_0", "gen_0_v2")

    def _delete_doc1() -> None:
        with s2.document_lock("ws_conc", "doc_1"):
            prev = s2.deactivate_document("ws_conc", "doc_1")
            assert prev == "gen_1_v1"

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_replace_doc0)
        f2 = pool.submit(_delete_doc1)
        f1.result()
        f2.result()

    assert s2.get_active_generation("ws_conc", "doc_0") == "gen_0_v2"
    assert s1.get_active_generation("ws_conc", "doc_1") is None
    assert len(s1.get_workspace_active_generations("ws_conc")) == 11

    # Shared close semantics: closing s1 leaves s2 usable; closing s2 releases client
    s1.close()
    assert s2.get_active_generation("ws_conc", "doc_0") == "gen_0_v2"
    hits = s2.search(cfg, "ws_conc", _unit_vec(5), limit=3, allowed_generations=["gen_0_v2"])
    assert any(h.document == "doc_0" and h.index_generation == "gen_0_v2" for h in hits)
    s2.close()


def test_factory_enabled_semantic_verifier_uses_real_aws_client_config(tmp_path: Path, monkeypatch):
    import boto3
    from api.boundary_adapters import build_phase3_retriever
    from phase3.semantic_verifier import BedrockSemanticVerifierClient

    captured: dict = {}

    class _FakeBedrock:
        def converse(self, **kwargs):
            captured["converse"] = kwargs
            return {
                "output": {"message": {"content": [{"text": '{"verdict":"insufficient"}'}]}},
                "usage": {"inputTokens": 10, "outputTokens": 5},
            }

    class _FakeSession:
        def __init__(self, **kwargs):
            self.region_name = kwargs.get("region_name")

        def client(self, service_name, **kwargs):
            captured["service_name"] = service_name
            captured["config"] = kwargs.get("config")
            return _FakeBedrock()

    monkeypatch.setattr(boto3, "Session", _FakeSession)

    store_root = tmp_path / "p3_real_factory"
    store_root.mkdir()
    boundary = SQLiteWorkspaceBoundaryRepository(store_root / "boundary.sqlite")
    boundary.create_workspace("Real Factory WS", "u1", workspace_id="ws_rf")

    # Exercise enable_semantic_verifier=True WITHOUT injecting semantic_verifier_client
    ret = build_phase3_retriever(
        store_root,
        boundary_repo=boundary,
        enable_semantic_verifier=True,
    )
    assert ret.semantic_verifier is not None
    assert isinstance(ret.semantic_verifier._client, BedrockSemanticVerifierClient)
    assert ret.semantic_verifier._ledger is ret.ledger
    assert captured["service_name"] == "bedrock-runtime"
    cfg = captured["config"]
    assert cfg.read_timeout == 10
    assert cfg.connect_timeout == 5
    assert cfg.retries == {"total_max_attempts": 1}
