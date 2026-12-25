"""Offline tests for Phase 3 Slice 3 Dense (Titan/Qdrant), unweighted RRF, and adaptive routing."""

from __future__ import annotations

from decimal import Decimal
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from aws.payroll import Pricing, Usage, UsageLedger
from phase2.chunking.service import ContextAwareChunker
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.embedding.admission import admit_document_inputs, load_document_admission_inputs
from phase2.embedding.batch import embed_document
from phase2.embedding.cache import EmbeddingCache, EmbeddingCacheEntry, embedding_cache_key
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.embedding.titan import TITAN_V2_DIMENSIONS, TITAN_V2_MODEL_ID, TitanEmbeddingClient, TitanEmbeddingConfig
from phase2.indexing.contracts import DenseIndexConfig
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.store import QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase2.pipeline.service import _OfflineCacheOnlyClient
from phase3.contracts import Slice3QueryRequest
from phase3.embedding_seam import SavedVectorQueryEmbedder, TitanQueryEmbedder
from phase3.routing import rrf_fuse
from phase3.slice3_retrieval import Slice3Retriever
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext


def _auth(workspace_id: str, principal_id: str = "user-1") -> TrustedAuthContext:
    return TrustedAuthContext(
        principal_id=principal_id,
        authorized_workspace_id=workspace_id,
        access_policy_version="1",
    )


def _unit_vec(primary_idx: int, secondary_idx: int | None = None, secondary_weight: float = 0.2) -> list[float]:
    vec = [0.0] * TITAN_V2_DIMENSIONS
    vec[primary_idx] = 1.0
    if secondary_idx is not None:
        vec[secondary_idx] = secondary_weight
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


def _publish_pdf_with_dense(
    pipeline: CombinedBaselinePipeline,
    base_dir: Path,
    cache_path: Path,
    *,
    workspace_id: str,
    doc_id: str,
    filename: str,
    md: str,
    blocks: list[dict],
    vectors_by_substring: dict[str, list[float]],
    default_vec: list[float],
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
        "unresolved": [],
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

    cache = EmbeddingCache.load(cache_path)
    for rec, _tier in adm.admitted_pairs:
        chosen_vec = default_vec
        for sub, vec in vectors_by_substring.items():
            if sub in rec["text"]:
                chosen_vec = vec
                break
        sver = str(rec.get("source", {}).get("source_version", ""))
        ck = embedding_cache_key(
            workspace_id=workspace_id,
            model_id=TITAN_V2_MODEL_ID,
            dimensions=TITAN_V2_DIMENSIONS,
            normalize=True,
            content_sha256=rec["content_sha256"],
            source_version=sver,
        )
        cache.put(
            EmbeddingCacheEntry(
                cache_key=ck,
                workspace_id=workspace_id,
                model_id=TITAN_V2_MODEL_ID,
                dimensions=TITAN_V2_DIMENSIONS,
                normalize=True,
                content_sha256=rec["content_sha256"],
                source_version=sver,
                vector=tuple(chosen_vec),
                input_tokens=10,
            )
        )
    cache.save(cache_path)
    embed_document(
        doc_dir,
        workspace_id=workspace_id,
        cache=cache,
        cache_path=cache_path,
        execute=True,
        client=_OfflineCacheOnlyClient(),
        doc_budget=Usage(calls=1, input_tokens=1000, output_tokens=0, cost_usd=Decimal("0.01")),
        readiness_dir=doc_dir.parent,
    )

    res = pipeline.publish_document(doc_dir, workspace_id=workspace_id)
    assert res.status == "PUBLISHED", f"Expected PUBLISHED, got {res.status} ({res.failure_reason})"
    assert res.commit_pointer is not None and res.commit_pointer.dense_generation is not None
    return doc_dir


def _build_env(tmp_path: Path, *, with_dense: bool = True):
    commits = PublicationCommitStore(tmp_path / "commits.sqlite")
    knowledge = KnowledgeMapStore(tmp_path / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=tmp_path / "bm25")
    dense = QdrantDenseIndexStore(path=tmp_path / "qdrant") if with_dense else None
    cache_path = tmp_path / "titan_cache.json"
    datasets = DatasetRegistry(tmp_path / "datasets.sqlite")
    provider = JsonlDatasetProvider(datasets)
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("Test WS", "user-1", workspace_id="ws_1")
    boundary.create_workspace("Foreign WS", "user-2", workspace_id="ws_foreign")
    pipeline = CombinedBaselinePipeline(
        commit_store=commits,
        knowledge_map=knowledge,
        lexical_store=lexical,
        dense_store=dense,
        embedding_cache_path=cache_path if with_dense else None,
        dataset_registry=datasets,
        dataset_provider=provider,
    )
    return commits, knowledge, lexical, dense, cache_path, pipeline, boundary


def _make_bedrock_stub(vector: list[float], *, tokens: int = 12, fail_code: str | None = None):
    class _BedrockStub:
        def __init__(self) -> None:
            self.calls = 0

        def invoke_model(self, **kwargs):
            self.calls += 1
            if fail_code is not None:
                raise ClientError(
                    {"Error": {"Code": fail_code, "Message": "stub error"}},
                    "InvokeModel",
                )
            payload = json.dumps({"embedding": vector, "inputTextTokenCount": tokens}).encode("utf-8")
            return {"ResponseMetadata": {"RequestId": "req-1"}, "body": io.BytesIO(payload)}

    return _BedrockStub()


def test_slice3_dense_paraphrase_adaptive_and_hybrid_dedup(tmp_path: Path):
    commits, knowledge, lexical, dense, cache_path, pipeline, boundary = _build_env(tmp_path)
    try:
        # Doc 1: Conceptual narrative (Dense match via vector axis 10; zero lexical overlap with paraphrase)
        _publish_pdf_with_dense(
            pipeline,
            tmp_path / "docs",
            cache_path,
            workspace_id="ws_1",
            doc_id="attention_guide",
            filename="attention_guide.pdf",
            md="# Rolling Cache\n\nStoring recent activations in a fixed circular ring prevents unbounded memory growth.",
            blocks=[
                {"id": "b1", "type": "heading", "level": 1, "page": 1, "content": "Rolling Cache", "status": "evidence"},
                {
                    "id": "b2",
                    "type": "paragraph",
                    "page": 1,
                    "content": "Storing recent activations in a fixed circular ring prevents unbounded memory growth.",
                    "status": "evidence",
                },
            ],
            vectors_by_substring={"circular ring": _unit_vec(10)},
            default_vec=_unit_vec(0),
        )
        # Doc 2: Exact numeric lookup (BM25 match; vector axis 20)
        _publish_pdf_with_dense(
            pipeline,
            tmp_path / "docs",
            cache_path,
            workspace_id="ws_1",
            doc_id="specs_doc",
            filename="specs_doc.pdf",
            md="# Specifications\n\nTable 4 shows window size 4096 tokens.",
            blocks=[
                {"id": "b1", "type": "heading", "level": 1, "page": 1, "content": "Specifications", "status": "evidence"},
                {
                    "id": "b2",
                    "type": "paragraph",
                    "page": 1,
                    "content": "Table 4 shows window size 4096 tokens.",
                    "status": "evidence",
                },
            ],
            vectors_by_substring={"4096": _unit_vec(20)},
            default_vec=_unit_vec(0),
        )
        # Foreign tenant decoy with identical vector axis 10
        _publish_pdf_with_dense(
            pipeline,
            tmp_path / "docs_foreign",
            cache_path,
            workspace_id="ws_foreign",
            doc_id="foreign_secret",
            filename="foreign_secret.pdf",
            md="# Secret\n\nForeign tenant secret circular ring.",
            blocks=[
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Secret", "status": "evidence"},
                {
                    "id": "b1",
                    "type": "paragraph",
                    "page": 1,
                    "content": "Foreign tenant secret circular ring.",
                    "status": "evidence",
                },
            ],
            vectors_by_substring={"Foreign": _unit_vec(10)},
            default_vec=_unit_vec(10),
        )

        paraphrase_q = "How do bounded buffers limit memory?"
        embedder = SavedVectorQueryEmbedder({paraphrase_q: _unit_vec(10)})
        retriever = Slice3Retriever(commits, knowledge, lexical, boundary, dense=dense, embedder=embedder)

        # 1. Dense retrieves conceptual paraphrase with zero lexical overlap; zero foreign hits
        dense_res = retriever.execute(_auth("ws_1"), Slice3QueryRequest(query=paraphrase_q, route="dense"))
        assert dense_res.telemetry.embedding_status == "cached"
        assert dense_res.telemetry.embedding_attempts == 0
        assert dense_res.evidence[0].document_id == "attention_guide"
        assert any("circular ring" in ev.text for ev in dense_res.evidence)
        assert all("foreign_secret" != ev.document_id for ev in dense_res.evidence)

        # 2. Adaptive selects BM25 for exact lookup (0 embedding calls)
        lookup_res = retriever.execute(
            _auth("ws_1"),
            Slice3QueryRequest(query="window size 4096 tokens", route="adaptive"),
        )
        assert lookup_res.telemetry.embedding_status == "not_needed"
        assert lookup_res.telemetry.effective_routes["req-1"] == "bm25"
        assert lookup_res.status == "answered"
        assert lookup_res.citations[0].document_id == "specs_doc"

        # 3. Hybrid RRF deduplicates overlapping hits and respects shared hydration budget
        hybrid_res = retriever.execute(
            _auth("ws_1"),
            Slice3QueryRequest(query=paraphrase_q, route="hybrid_rrf"),
        )
        assert hybrid_res.route_decisions[0].effective_route == "hybrid_rrf"
        ev_keys = [(ev.document_id, ev.input_id) for ev in hybrid_res.evidence]
        assert len(ev_keys) == len(set(ev_keys))
    finally:
        commits.close()
        knowledge.close()


def test_slice3_single_embedding_attempt_across_requirements_and_fallback(tmp_path: Path):
    commits, knowledge, lexical, dense, cache_path, pipeline, boundary = _build_env(tmp_path)
    try:
        for i in range(1, 10):
            heading = "Bounded Memory" if i == 1 else f"Section {i}"
            _publish_pdf_with_dense(
                pipeline,
                tmp_path / "docs",
                cache_path,
                workspace_id="ws_1",
                doc_id=f"doc_{i:02d}",
                filename=f"doc_{i:02d}.pdf",
                md=f"# {heading}\n\nDocument {i} discusses unrelated topic {i}.",
                blocks=[
                    {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": heading, "status": "evidence"},
                    {"id": "b1", "type": "paragraph", "page": 1, "content": f"Document {i} discusses unrelated topic {i}.", "status": "evidence"},
                ],
                vectors_by_substring={},
                default_vec=_unit_vec(100 + i),
            )
        # Target doc excluded by initial confident KMap narrowing to doc_01
        _publish_pdf_with_dense(
            pipeline,
            tmp_path / "docs",
            cache_path,
            workspace_id="ws_1",
            doc_id="z_target",
            filename="z_target.pdf",
            md="# Appendix\n\nCircular activation ring keeps memory bounded.",
            blocks=[
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Appendix", "status": "evidence"},
                {"id": "b1", "type": "paragraph", "page": 1, "content": "Circular activation ring keeps memory bounded.", "status": "evidence"},
            ],
            vectors_by_substring={"Circular": _unit_vec(15)},
            default_vec=_unit_vec(15),
        )

        bedrock = _make_bedrock_stub(_unit_vec(15), tokens=14)
        titan = TitanEmbeddingClient(
            bedrock_client=bedrock,
            config=TitanEmbeddingConfig(max_attempts=4),
        )
        ledger = UsageLedger()
        budget = Usage(calls=1, input_tokens=100, output_tokens=0, cost_usd=Decimal("0.01"))
        embedder = TitanQueryEmbedder(titan, ledger=ledger, query_budget=budget)
        retriever = Slice3Retriever(commits, knowledge, lexical, boundary, dense=dense, embedder=embedder)

        # Two narrative clauses + wider fallback -> still at most 1 Bedrock embed attempt!
        res = retriever.execute(
            _auth("ws_1"),
            Slice3QueryRequest(
                query="Why does bounded memory help and how do activation rings work?",
                route="dense",
            ),
        )
        assert bedrock.calls == 1
        assert res.telemetry.embedding_attempts == 1
        assert res.telemetry.provider_calls == 1
        assert res.telemetry.embedding_status == "ok"
        assert res.telemetry.input_tokens == 14
        assert Decimal(res.telemetry.cost_usd) > Decimal("0")
        assert res.telemetry.fallback_used is True
        assert any("z_target" in decision.wider_pass_document_ids and
                   "z_target" not in decision.first_pass_document_ids
                   for decision in res.route_decisions)
        assert any(ev.document_id == "z_target" for ev in res.evidence)
    finally:
        commits.close()
        knowledge.close()


def test_slice3_throttle_and_budget_exceeded_fall_back_to_lexical(tmp_path: Path):
    commits, knowledge, lexical, dense, cache_path, pipeline, boundary = _build_env(tmp_path)
    try:
        _publish_pdf_with_dense(
            pipeline,
            tmp_path / "docs",
            cache_path,
            workspace_id="ws_1",
            doc_id="coolant",
            filename="coolant.pdf",
            md="# Safety\n\nEmergency coolant bypass valve opens automatically.",
            blocks=[
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Safety", "status": "evidence"},
                {"id": "b1", "type": "paragraph", "page": 1, "content": "Emergency coolant bypass valve opens automatically.", "status": "evidence"},
            ],
            vectors_by_substring={},
            default_vec=_unit_vec(30),
        )

        # 1. Throttled Bedrock -> 1 attempt max (no retries) + clean lexical fallback
        throttled_stub = _make_bedrock_stub(_unit_vec(30), fail_code="ThrottlingException")
        titan = TitanEmbeddingClient(bedrock_client=throttled_stub, config=TitanEmbeddingConfig(max_attempts=4))
        embedder = TitanQueryEmbedder(titan, ledger=UsageLedger(), query_budget=Usage(
            calls=1, input_tokens=100, cost_usd=Decimal("0.01"),
        ))
        retriever = Slice3Retriever(commits, knowledge, lexical, boundary, dense=dense, embedder=embedder)
        res = retriever.execute(
            _auth("ws_1"),
            Slice3QueryRequest(query="Emergency coolant bypass valve opens automatically", route="dense"),
        )
        assert throttled_stub.calls == 1
        assert res.telemetry.embedding_status == "throttled"
        assert res.telemetry.lexical_fallback_used is True
        assert res.telemetry.effective_routes["req-1"] == "bm25"
        assert res.status == "answered"

        # 2. Budget exceeded -> 0 Bedrock calls + clean lexical fallback
        ok_stub = _make_bedrock_stub(_unit_vec(30))
        titan2 = TitanEmbeddingClient(bedrock_client=ok_stub, config=TitanEmbeddingConfig(max_attempts=1))
        ledger = UsageLedger()
        tiny_budget = Usage(calls=1, input_tokens=1, output_tokens=0, cost_usd=Decimal("0"))
        embedder2 = TitanQueryEmbedder(titan2, ledger=ledger, query_budget=tiny_budget)
        retriever2 = Slice3Retriever(commits, knowledge, lexical, boundary, dense=dense, embedder=embedder2)
        res2 = retriever2.execute(
            _auth("ws_1"),
            Slice3QueryRequest(query="Emergency coolant bypass valve opens automatically", route="hybrid_rrf"),
        )
        assert ok_stub.calls == 0
        assert res2.telemetry.embedding_attempts == 0
        assert res2.telemetry.embedding_status == "budget_exceeded"
        assert res2.telemetry.lexical_fallback_used is True
        assert res2.status == "answered"
    finally:
        commits.close()
        knowledge.close()


def test_slice3_dense_unavailable_and_pre_delivery_revocation(tmp_path: Path):
    commits, knowledge, lexical, dense, cache_path, pipeline, boundary = _build_env(tmp_path)
    try:
        _publish_pdf_with_dense(
            pipeline,
            tmp_path / "docs",
            cache_path,
            workspace_id="ws_1",
            doc_id="pump",
            filename="pump.pdf",
            md="# Pump\n\nPrimary coolant pump rated at 450 RPM.",
            blocks=[
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Pump", "status": "evidence"},
                {"id": "b1", "type": "paragraph", "page": 1, "content": "Primary coolant pump rated at 450 RPM.", "status": "evidence"},
            ],
            vectors_by_substring={},
            default_vec=_unit_vec(40),
        )

        # Dense store absent -> lexical fallback
        no_dense_retriever = Slice3Retriever(commits, knowledge, lexical, boundary, dense=None, embedder=None)
        res = no_dense_retriever.execute(
            _auth("ws_1"),
            Slice3QueryRequest(query="Primary coolant pump rated at 450 RPM", route="dense"),
        )
        assert res.telemetry.lexical_fallback_used is True
        assert res.route_decisions[0].fallback_reason == "dense_unavailable"
        assert res.status == "answered"

        # Pre-delivery revocation via tombstone blocks delivery even on Dense
        boundary.record_source_tombstone("ws_1", "pump", "user-1")
        embedder = SavedVectorQueryEmbedder({"Q": _unit_vec(40)})
        dense_retriever = Slice3Retriever(commits, knowledge, lexical, boundary, dense=dense, embedder=embedder)
        revoked_res = dense_retriever.execute(
            _auth("ws_1"),
            Slice3QueryRequest(query="Primary coolant pump rated at 450 RPM", route="dense"),
            query_id="Q",
        )
        assert not revoked_res.evidence
        assert not revoked_res.citations
    finally:
        commits.close()
        knowledge.close()


def test_slice3_unweighted_rrf_deduplicates_deterministically():
    from phase2.indexing.contracts import DenseIndexSearchHit
    from phase2.indexing.lexical_contracts import LexicalSearchHit

    bm_a = LexicalSearchHit(
        score=5.0, workspace_id="ws", document="doc1", doc_key="ws:doc1:in1", input_id="in1",
        evidence_type="narrative", source_version="sv", published_version="pv",
        original_content_sha256="c1", payload_sha256="p1", heading_path=(), page_refs=(1,),
        text="a", matched_terms=("a",), index_generation="bg",
    )
    bm_b = LexicalSearchHit(
        score=4.0, workspace_id="ws", document="doc2", doc_key="ws:doc2:in2", input_id="in2",
        evidence_type="narrative", source_version="sv", published_version="pv",
        original_content_sha256="c2", payload_sha256="p2", heading_path=(), page_refs=(1,),
        text="b", matched_terms=("b",), index_generation="bg",
    )
    dn_b = DenseIndexSearchHit(
        point_id="pt2", score=0.9, workspace_id="ws", document="doc2", input_id="in2", evidence_type="narrative",
        source_version="sv", published_version="pv", original_content_sha256="c2",
        payload_sha256="p2", heading_path=(), page_refs=(1,), text="b", index_generation="dg",
    )
    fused = rrf_fuse([bm_a, bm_b], [dn_b], k=60, limit=10)
    assert [(h.document, h.input_id) for h in fused] == [("doc2", "in2"), ("doc1", "in1")]

@pytest.mark.parametrize("missing", ["ledger", "budget", "pricing"])
def test_query_embedding_requires_accounting_before_dispatch(missing, monkeypatch):
    bedrock = _make_bedrock_stub(_unit_vec(5))
    titan = TitanEmbeddingClient(bedrock_client=bedrock, config=TitanEmbeddingConfig(max_attempts=4))
    if missing == "pricing":
        monkeypatch.setattr("phase2.embedding.titan.lookup_rate", lambda *_: None)
    embedder = TitanQueryEmbedder(
        titan,
        ledger=None if missing == "ledger" else UsageLedger(),
        query_budget=None if missing == "budget" else Usage(calls=4, input_tokens=100, cost_usd=Decimal("0.01")),
    )
    result = embedder.embed_query("bounded coolant", workspace_id="ws_1", query_id="q")
    assert result.vector is None
    assert result.attempts == bedrock.calls == 0
    assert result.reason == {
        "ledger": "embedding_ledger_required", "budget": "embedding_budget_required", "pricing": "embedding_pricing_required",
    }[missing]


def test_query_embedding_caps_reused_query_id_at_one_attempt():
    bedrock = _make_bedrock_stub(_unit_vec(5), tokens=4)
    titan = TitanEmbeddingClient(bedrock_client=bedrock, config=TitanEmbeddingConfig(max_attempts=4))
    embedder = TitanQueryEmbedder(
        titan, ledger=UsageLedger(), query_budget=Usage(calls=4, input_tokens=100, cost_usd=Decimal("0.01")),
    )
    for expected in ("ok", "budget_exceeded"):
        assert embedder.embed_query("bounded coolant", workspace_id="ws_1", query_id="q").status == expected
    assert bedrock.calls == 1


@pytest.mark.parametrize("failure", ["empty", "failed", "insufficient", "unavailable"])
@pytest.mark.parametrize("route", ["dense", "hybrid_rrf"])
def test_dense_search_falls_back_within_hard_scope(tmp_path, monkeypatch, failure, route):
    from dataclasses import replace

    commits, knowledge, lexical, dense, cache_path, pipeline, boundary = _build_env(tmp_path)
    query = "Backup coolant pump runs at 450 RPM"
    try:
        for document in ("pump", "decoy"):
            _publish_pdf_with_dense(
                pipeline, tmp_path / "docs", cache_path, workspace_id="ws_1",
                doc_id=document, filename=f"{document}.pdf", md=f"# Pump\n\n{query}.",
                blocks=[
                    {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Pump", "status": "evidence"},
                    {"id": "b1", "type": "paragraph", "page": 1, "content": f"{query}.", "status": "evidence"},
                ],
                vectors_by_substring={}, default_vec=_unit_vec(40),
            )
        original_dense = dense.search

        def failing_search(*args, **kwargs):
            if failure == "failed":
                raise OSError("Dense store offline")
            if failure == "empty":
                return []
            return [replace(hit, payload_sha256="tampered") for hit in original_dense(*args, **kwargs)]

        monkeypatch.setattr(dense, "search", failing_search)
        original_lexical = lexical.search
        lexical_calls = []

        def counted_lexical(*args, **kwargs):
            lexical_calls.append(kwargs["generation_by_document"])
            return original_lexical(*args, **kwargs)

        monkeypatch.setattr(lexical, "search", counted_lexical)
        retriever = Slice3Retriever(
            commits, knowledge, lexical, boundary, dense=None if failure == "unavailable" else dense,
            embedder=SavedVectorQueryEmbedder({query: _unit_vec(40)}),
        )
        result = retriever.execute(_auth("ws_1"), Slice3QueryRequest(query=query, document_ids=("pump",), route=route))
        assert result.status == "answered"
        assert {ev.document_id for ev in result.evidence} == {"pump"}
        assert {hit.document_id for hit in result.candidate_hits} == {"pump"}
        assert result.route_decisions[0].effective_route == "bm25"
        assert result.route_decisions[0].fallback_reason == f"dense_{failure}"
        assert result.route_decisions[0].first_pass_document_ids == ("pump",)
        assert result.route_decisions[0].wider_pass_document_ids == ()
        assert result.telemetry.lexical_fallback_used
        assert result.telemetry.embedding_attempts == 0
        assert len(lexical_calls) == 1
        assert result.telemetry.hydrated_anchors <= 24
    finally:
        dense.close()
        commits.close()
        knowledge.close()


def test_dense_valid_but_missing_required_literal_uses_bm25(tmp_path, monkeypatch):
    commits, knowledge, lexical, dense, cache_path, pipeline, boundary = _build_env(tmp_path)
    query = "Backup coolant pump runs at 450 RPM"
    try:
        for document, passage in {
            "target": query,
            "overview": "Emergency systems are maintained automatically",
        }.items():
            _publish_pdf_with_dense(
                pipeline, tmp_path / "docs", cache_path, workspace_id="ws_1",
                doc_id=document, filename=f"{document}.pdf", md=f"# Pump\n\n{passage}.",
                blocks=[
                    {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Pump", "status": "evidence"},
                    {"id": "b1", "type": "paragraph", "page": 1, "content": f"{passage}.", "status": "evidence"},
                ],
                vectors_by_substring={}, default_vec=_unit_vec(40),
            )
        actual_search = dense.search

        def partial_search(*args, **kwargs):
            return [hit for hit in actual_search(*args, **kwargs) if hit.document == "overview"]

        monkeypatch.setattr(dense, "search", partial_search)
        retriever = Slice3Retriever(
            commits, knowledge, lexical, boundary, dense=dense,
            embedder=SavedVectorQueryEmbedder({query: _unit_vec(40)}),
        )
        result = retriever.execute(_auth("ws_1"), Slice3QueryRequest(query=query, route="dense"))
        assert result.status == "answered"
        assert {ev.document_id for ev in result.evidence} == {"overview", "target"}
        assert {ev.document_id for ev in result.claim_evidence} == {"target"}
        decision = result.route_decisions[0]
        assert decision.effective_route == "dense_with_bm25_fallback"
        assert "dense_insufficient" in decision.fallback_reasons
        assert "dense_claim_support_missing" in decision.fallback_reasons
        assert decision.dense_searched and decision.bm25_searched

        from scripts.benchmark_phase3_slice3 import _audit_passages

        pointers = {pointer.document_id: pointer for pointer in commits.list_active_pointers("ws_1")}
        artifacts = {
            doc_id: json.loads(commits.canonical_publication(pointer).chunked) for doc_id, pointer in pointers.items()
        }
        blocks = {doc_id: artifact["blocks"] for doc_id, artifact in artifacts.items()}
        filenames = {doc_id: artifact["filename"] for doc_id, artifact in artifacts.items()}
        assert _audit_passages(result, blocks, filenames, pointers) > 0
        overview = next(ev for ev in result.evidence if ev.document_id == "overview")
        altered = (overview.passages[0].model_copy(update={"text": "unbound excerpt"}), *overview.passages[1:])
        corrupted = overview.model_copy(update={"passages": altered, "text": "\n".join(p.text for p in altered)})
        with pytest.raises(ValueError, match="Unbound canonical passage"):
            _audit_passages(result.model_copy(update={"evidence": (corrupted,)}), blocks, filenames, pointers)
    finally:
        dense.close()
        commits.close()
        knowledge.close()


def test_slice3_replay_distinguishes_type_content_and_complete_oracle():
    from scripts.benchmark_phase3_slice3 import _oracle_abstention, _target_rank

    target = {"document_id": "report", "page": 6, "evidence_type": "table", "anchors": ["maximum", "450 RPM"]}
    ranked = [
        ("report", "table", {5: "maximum 450 RPM", 6: "maximum", 7: "450 RPM"}),
        ("other", "table", {6: "Maximum 450 RPM"}),
        ("report", "narrative", {6: "Maximum 450 RPM"}),
        ("report", "table", {6: "Maximum 450 RPM"}),
    ]
    assert _target_rank(target, ranked[:-1], strict=True) is None
    assert _target_rank(target, ranked, strict=True) == 4
    assert _target_rank(target, ranked, strict=False) == 3
    assert not _oracle_abstention({"unanswerable": False}, [], "insufficient_evidence")
    assert not _oracle_abstention({"unanswerable": False}, [True, False], "insufficient_evidence")
    assert not _oracle_abstention({"unanswerable": True}, [True, True], "insufficient_evidence")
    assert not _oracle_abstention({"unanswerable": False}, [True, True], "unavailable")
    assert _oracle_abstention({"unanswerable": False}, [True, True], "insufficient_evidence")

def test_dataset_schema_discovery_is_ranked_without_exposing_rows(tmp_path):
    commits,knowledge,lexical,dense,cache,pipeline,boundary=_build_env(tmp_path)
    try:
        source=tmp_path/"metrics.csv";source.write_text("Sensor,FlowRate\nprivate-row-777,314159\n")
        result=pipeline.publish_dataset(workspace_id="ws_1",document_id="meter_data",source_path=source,
            artifact_output_root=tmp_path/"datasets",header_policy="first_row")
        assert result.commit_pointer
        engine=Slice3Retriever(commits,knowledge,lexical,boundary)
        resp=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="meter data Sensor FlowRate",route="bm25"))
        assert resp.candidate_hits and {h.document_id for h in resp.candidate_hits}=={"meter_data"}
        assert not resp.evidence and not resp.citations and resp.status!="answered"
        assert "private-row-777" not in str(resp.model_dump()) and "314159" not in str(resp.model_dump())
    finally:
        dense.close();commits.close();knowledge.close()
