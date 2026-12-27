"""Remediation 6 tests: HTTP PDF upload-to-answer, live Titan V2 adapter wiring, and NL verification."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from phase2.embedding.titan import TITAN_V2_DIMENSIONS
from phase2.pipeline import PublicationCommitStore
from src.api.boundary_adapters import build_phase3_retriever
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext
from tests.phase_three.test_remediation5_production_integration import _MemoryCache, _make_test_app


def _minimal_pdf_bytes(text: str) -> bytes:
    """Build a minimal valid single-page PDF containing extractable text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        b"4 0 obj\n<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def test_http_pdf_upload_reaches_phase2_commit_and_phase3_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from phase1.extraction.odl import PDFExtractor
    from tests.phase_three.test_slice3_retrieval import _unit_vec

    store_root = tmp_path / "phase3_store"
    monkeypatch.setenv("PHASE3_STORE_DIR", str(store_root))
    repo = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    repo.create_workspace("Alice WS", "alice", workspace_id="ws_alice")
    import src.db.workspace_boundary_repo as bnd_mod
    monkeypatch.setattr(bnd_mod, "get_workspace_boundary_repo", lambda: repo)
    cache = _MemoryCache()
    auth_holder = {
        "current": TrustedAuthContext(
            authorized_workspace_id="ws_alice",
            principal_id="alice",
            access_policy_version="pol-2",
        )
    }

    unit_vec = _unit_vec(12)

    class _SpyBedrock:
        def __init__(self) -> None:
            self.calls = 0

        def invoke_model(self, **_kwargs):
            self.calls += 1
            payload = json.dumps({"embedding": unit_vec, "inputTextTokenCount": 11}).encode("utf-8")
            return {"body": SimpleNamespace(read=lambda: payload)}

    class _FakeS3Transport:
        def __init__(self) -> None:
            self.puts = []
            self.presigns = []

        def put_object(self, **kwargs):
            self.puts.append((kwargs["Bucket"], kwargs["Key"]))
            return {}

        def generate_presigned_url(self, op, *, Params, ExpiresIn):
            assert Params["Bucket"] and Params["Key"]
            self.presigns.append((op, Params["Bucket"], Params["Key"]))
            return f"https://s3.local/{Params['Bucket']}/{Params['Key']}"

    class _FakeLambdaTransport:
        def invoke(self, *, Payload, **_kwargs):
            req = json.loads(Payload.decode("utf-8"))
            doc_req = req["documents"][0]
            assert doc_req["s3_bucket"] and doc_req["s3_key"] and doc_req["document_id"]
            text = "Sliding window attention bounds KV cache memory during long sequence decoding."
            out = {
                "results": [{
                    "document_id": doc_req["document_id"],
                    "status": "success",
                    "markdown": text + "\n",
                    "elements": [{"id": "el-1", "type": "paragraph", "page number": 1, "content": text}],
                    "image_s3_keys": [],
                    "page_metadata": {"pages": [{"page": 1}]},
                }]
            }
            raw = json.dumps(out).encode("utf-8")
            return {"Payload": SimpleNamespace(read=lambda: raw, close=lambda: None)}

    s3_transport = _FakeS3Transport()
    fake_aws = SimpleNamespace(
        s3=lambda: s3_transport,
        lambda_client=lambda: _FakeLambdaTransport(),
    )
    real_extractor = PDFExtractor(aws_client=fake_aws, function_name="odl-parser-test")

    app = _make_test_app(store_root, repo, cache, auth_holder, monkeypatch)
    import sys
    spy = _SpyBedrock()
    svc = sys.modules["modules.documents.documents_router"].documents_service
    monkeypatch.setenv("PHASE3_USE_ODL", "true")
    monkeypatch.setattr(svc, "odl_extractor", None)
    monkeypatch.setattr(svc, "s3_client", None)
    monkeypatch.setattr(svc, "s3_bucket", "test-odl-bucket")
    monkeypatch.setattr(svc, "titan_client", spy)
    monkeypatch.setattr(svc, "aws_client", fake_aws)
    client = TestClient(app)

    pdf_bytes = _minimal_pdf_bytes(
        "Sliding window attention bounds KV cache memory during long sequence decoding."
    )
    up = client.post(
        "/api/v1/workspaces/ws_alice/documents",
        files=[("files", ("architecture.pdf", pdf_bytes, "application/pdf"))],
    )
    assert up.status_code == 201, up.text
    doc_id = up.json()["items"][0]["document_id"]
    assert spy.calls >= 1
    assert len(s3_transport.puts) == 1 and s3_transport.puts[0][0] == "test-odl-bucket"
    assert len(s3_transport.presigns) == 1
    assert (store_root / "provider_budget.json").is_file()

    # Verify PDF reached Phase 2 commits.sqlite with BOTH bm25_generation and dense_generation
    commits = PublicationCommitStore(store_root / "commits.sqlite")
    try:
        with commits.pinned_workspace_pointers("ws_alice") as ptrs:
            assert any(p.document_id == doc_id and p.bm25_generation and p.dense_generation for p in ptrs)
    finally:
        commits.close()

    # Query via HTTP and verify grounded NL answer + PDF page citation
    q_resp = client.post(
        "/api/v1/workspaces/ws_alice/query",
        json={"query": "How does sliding window attention bound KV cache memory during decoding?"},
    )
    assert q_resp.status_code == 200, q_resp.text
    body = q_resp.json()
    assert body["status"] == "SUCCESS"
    assert "Sliding window attention" in body["answer"]
    assert body["citations"][0]["location"]["type"] == "document"
    assert body["citations"][0]["location"]["page"] == 1


def test_production_titan_v2_query_embedder_wiring_and_cache(tmp_path: Path, monkeypatch):
    from phase2.indexing import BM25LexicalIndexStore, QdrantDenseIndexStore
    from phase2.knowledge_map import KnowledgeMapStore
    from phase2.pipeline import CombinedBaselinePipeline
    from phase3.synthesis_contracts import Slice5QueryRequest
    from tests.phase_three.test_slice3_retrieval import _publish_pdf_with_dense, _unit_vec

    unit_vec = _unit_vec(10)

    class _FakeBedrock:
        def __init__(self) -> None:
            self.calls = 0

        def invoke_model(self, **_kwargs):
            self.calls += 1
            payload = json.dumps({"embedding": unit_vec, "inputTextTokenCount": 7}).encode("utf-8")
            return {"body": SimpleNamespace(read=lambda: payload)}

    bedrock = _FakeBedrock()
    store_root = tmp_path / "phase3_store"
    store_root.mkdir(parents=True, exist_ok=True)
    commits = PublicationCommitStore(store_root / "commits.sqlite")
    kmap = KnowledgeMapStore(store_root / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=store_root / "bm25")
    dense = QdrantDenseIndexStore(path=store_root / "qdrant")
    cache_path = tmp_path / "titan_cache.json"
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("WS 1", "u1", workspace_id="ws_1")
    auth = TrustedAuthContext(authorized_workspace_id="ws_1", principal_id="u1", access_policy_version="1")
    try:
        pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=kmap,
            lexical_store=lexical,
            dense_store=dense,
            embedding_cache_path=cache_path,
        )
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
            vectors_by_substring={"circular ring": unit_vec},
            default_vec=_unit_vec(0),
        )
    finally:
        commits.close()
        kmap.close()
        if hasattr(dense, "close"):
            dense.close()
        elif hasattr(dense, "_client") and hasattr(dense._client, "close"):
            dense._client.close()

    retriever = build_phase3_retriever(
        store_root,
        boundary_repo=boundary,
        enable_live_titan=True,
        titan_client=bedrock,
    )
    assert retriever._slice4._slice3.embedder is not None

    res = retriever.execute(
        auth,
        Slice5QueryRequest(
            query="How does a fixed circular ring prevent unbounded memory growth?",
            route="dense",
        ),
    )
    assert bedrock.calls == 1
    assert res.telemetry.retrieval_telemetry.embedding_status == "ok"
    assert res.telemetry.retrieval_telemetry.input_tokens == 7
    assert res.status == "answered"
    assert res.claims
    assert any("circular ring" in c.text.lower() for c in res.claims)


def test_claim_verification_rejects_modals_and_cross_refs_and_handles_inflection():
    from hashlib import sha256
    from phase3.contracts import CitationRef, EvidencePassage, EvidenceType, HydratedEvidence
    from phase3.planner import decompose_query
    from phase3.support import verify_claim

    def _ev(doc_id: str, text: str) -> HydratedEvidence:
        cit = CitationRef(
            citation_id="c1",
            document_id=doc_id,
            publication_id="pub-1",
            source_version="sv-1",
            published_version="pv-1",
            artifact_sha256="a" * 64,
            page=1,
            block_id="b1",
            start=0,
            end=len(text),
            passage_sha256=sha256(text.encode()).hexdigest(),
        )
        return HydratedEvidence(
            requirement_id="req-1",
            evidence_id="ev-1",
            input_id="in-1",
            chunk_id="chk-1",
            document_id=doc_id,
            evidence_type=EvidenceType.NARRATIVE,
            pages=(1,),
            citations=(cit,),
            text=text,
            passages=(EvidencePassage(text=text, role="primary", citation=cit),),
        )

    # 1. Modal possibility ("may occur") rejected as causal explanation
    r1 = decompose_query("What causes ERR-901?").requirements[0]
    assert verify_claim(r1, _ev("doc1", "Error ERR-901 may occur during initialization of the worker pool."), "ws_1") is None

    # 2. Cross-reference to operations manual rejected as explanation of failure
    r2 = decompose_query("Why did Service Svc-Alpha fail?").requirements[0]
    assert verify_claim(r2, _ev("doc1", "For Service Svc-Alpha failure steps, see the operations manual for details."), "ws_1") is None

    # 3. Cross-reference to appendix rejected as definition
    r3 = decompose_query("What is sliding window attention?").requirements[0]
    assert verify_claim(r3, _ev("doc1", "For the formal definition of sliding window attention, refer to Appendix B."), "ws_1") is None

    # 4. Valid causal sentence with inflection ("fail" vs "fails") accepted
    ok = verify_claim(r2, _ev("doc1", "Service Svc-Alpha fails when the upstream authentication token expires."), "ws_1")
    assert ok is not None
    assert "upstream authentication token expires" in ok.passages[0].text


def test_http_pdf_preserves_phase1_provenance_and_log_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    store_root = tmp_path / "phase3_store"
    monkeypatch.setenv("PHASE3_STORE_DIR", str(store_root))
    repo = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    repo.create_workspace("Ops WS", "ops", workspace_id="ws_ops")
    import src.db.workspace_boundary_repo as bnd_mod
    monkeypatch.setattr(bnd_mod, "get_workspace_boundary_repo", lambda: repo)
    auth_holder = {
        "current": TrustedAuthContext(
            authorized_workspace_id="ws_ops",
            principal_id="ops",
            access_policy_version="pol-1",
        )
    }
    app = _make_test_app(store_root, repo, _MemoryCache(), auth_holder, monkeypatch)
    client = TestClient(app)

    # 1. PDF upload uses Phase 1 extract_positioned_pdf (PARTIAL status, not falsely COMPLETE)
    pdf_bytes = _minimal_pdf_bytes("Gateway GW-77 retries idle connections every 500 milliseconds.")
    up_pdf = client.post(
        "/api/v1/workspaces/ws_ops/documents",
        files=[("files", ("gateway.pdf", pdf_bytes, "application/pdf"))],
    )
    assert up_pdf.status_code == 201, up_pdf.text
    pdf_doc_id = up_pdf.json()["items"][0]["document_id"]
    blocks_payload = json.loads((store_root / "artifacts" / "ws_ops" / pdf_doc_id / "blocks.json").read_text())
    assert blocks_payload["extraction_provenance"] == "poppler_pdftotext_bbox_layout"
    assert blocks_payload["document_status"] == "PARTIAL"

    # 2. Raw .log upload preserves multiline stack traces and colliding error codes
    log_text = (
        "2026-12-18T10:00:01Z ERROR auth-svc ERR-4012: Token signature expired\n"
        "  at verifyJwt(auth.py:42)\n"
        "2026-12-18T10:00:05Z ERROR billing-svc ERR-40121: Card gateway timeout\n"
    ).encode("utf-8")
    up_log = client.post(
        "/api/v1/workspaces/ws_ops/documents",
        files=[("files", ("service.log", log_text, "text/plain"))],
    )
    assert up_log.status_code == 201, up_log.text

    q_log = client.post(
        "/api/v1/workspaces/ws_ops/query",
        json={"query": "What caused ERR-4012?"},
    )
    assert q_log.status_code == 200, q_log.text
    body = q_log.json()
    assert body["status"] == "SUCCESS"
    assert "Token signature expired" in body["answer"]
    assert "Card gateway timeout" not in body["answer"]
    assert body["citations"][0]["location"]["type"] == "text"
    assert body["citations"][0]["location"]["line_start"] == 1


def test_semantic_verification_causal_consequence_temporal_circular_and_meta_controls():
    from hashlib import sha256
    from phase3.contracts import CitationRef, EvidencePassage, EvidenceType, HydratedEvidence
    from phase3.planner import decompose_query
    from phase3.support import verify_claim

    def _ev(text: str) -> HydratedEvidence:
        cit = CitationRef(
            citation_id="c1",
            document_id="doc1",
            publication_id="pub-1",
            source_version="sv-1",
            published_version="pv-1",
            artifact_sha256="a" * 64,
            page=1,
            block_id="b1",
            start=0,
            end=len(text),
            passage_sha256=sha256(text.encode()).hexdigest(),
        )
        return HydratedEvidence(
            requirement_id="req-1",
            evidence_id="ev-1",
            input_id="in-1",
            chunk_id="chk-1",
            document_id="doc1",
            evidence_type=EvidenceType.NARRATIVE,
            pages=(1,),
            citations=(cit,),
            text=text,
            passages=(EvidencePassage(text=text, role="primary", citation=cit),),
        )

    r_fail = decompose_query("Why does the backup service fail?").requirements[0]
    assert verify_claim(r_fail, _ev("When the backup service fails, investigators collect diagnostic reports."), "ws_1") is None
    assert verify_claim(r_fail, _ev("The backup service fails because the backup service encounters a failure."), "ws_1") is None
    assert verify_claim(r_fail, _ev("The backup service fails after engineers begin reviewing unrelated performance reports."), "ws_1") is None
    # Deterministic verifier does NOT rely on hardcoded synonym tables
    assert verify_claim(r_fail, _ev("The backup service stops working because its database becomes unreachable."), "ws_1") is None

    r_purp = decompose_query("What is the purpose of the access control module?").requirements[0]
    assert verify_claim(r_purp, _ev("The purpose of the access control module is discussed in the technical appendix."), "ws_1") is None
    assert verify_claim(r_purp, _ev("The purpose of the access control module remains a topic of ongoing engineering discussion."), "ws_1") is None

    # BoundedSemanticVerifier handles paraphrases ONLY with valid verbatim canonical span and rejects fabricated/contradicted ones
    from phase3.provider_budget import shared_provider_ledger
    from phase3.semantic_verifier import BoundedSemanticVerifier, SemanticProviderResult

    class _StubSemClient:
        def __init__(self, verdict: str, span: str, *, causal: bool = True, entity: str = "") -> None:
            self.verdict = verdict
            self.span = span
            self.causal = causal
            self.entity = entity

        def verify(self, *, question: str, evidence_text: str):
            return SemanticProviderResult(
                payload={
                    "verdict": self.verdict,
                    "supporting_span": self.span,
                    "claimed_entity": self.entity,
                    "causal_relation_present": self.causal,
                    "polarity": "affirmative",
                },
                input_tokens=20,
                output_tokens=12,
                stop_reason="end_turn",
            )

    ledger = shared_provider_ledger(None)
    ev_para = _ev("The backup service stops working because its database becomes unreachable.")
    v_ok = BoundedSemanticVerifier(
        _StubSemClient("supported", "The backup service stops working because its database becomes unreachable.", causal=True),
        ledger=ledger,
    )
    verified, verdict = v_ok.verify(r_fail, ev_para, "ws_1")
    assert verdict == "supported" and verified is not None

    # Model misjudgment: LLM claims "supported" + verbatim quote on unrelated sentence is rejected fail-closed!
    ev_unrel = _ev("The backup service runs scheduled daily snapshots at 02:00 UTC.")
    v_mis = BoundedSemanticVerifier(
        _StubSemClient("supported", "The backup service runs scheduled daily snapshots at 02:00 UTC.", causal=False),
        ledger=ledger,
    )
    assert v_mis.verify(r_fail, ev_unrel, "ws_1") == (None, "insufficient")

    # Fabricated span not in canonical evidence is rejected fail-closed even when model claims "supported"
    v_fab = BoundedSemanticVerifier(_StubSemClient("supported", "Invented cause not in text.", causal=True), ledger=ledger)
    assert v_fab.verify(r_fail, ev_para, "ws_1") == (None, "insufficient")

    # Contradicted verdict is rejected
    v_con = BoundedSemanticVerifier(_StubSemClient("contradicted", "The backup service stops working because its database becomes unreachable.", causal=True), ledger=ledger)
    assert v_con.verify(r_fail, ev_para, "ws_1") == (None, "contradicted")

    # 3 P0 Negative Controls (worker schedule != fail, retry interval != default timeout, 4 concurrent tasks != 4 permitted retries)
    r_worker = decompose_query("Why does the worker fail?").requirements[0]
    ev_worker = _ev("The worker starts automatically because of its cron schedule.")
    assert verify_claim(r_worker, ev_worker, "ws_1") is None
    v_worker = BoundedSemanticVerifier(
        _StubSemClient("supported", "The worker starts automatically because of its cron schedule.", causal=True),
        ledger=ledger,
    )
    # Even with claimed_predicate="starts", mismatched effect is rejected
    assert BoundedSemanticVerifier(
        type("_C", (), {"verify": lambda _s, **_k: {"verdict": "supported", "supporting_span": "The worker starts automatically because of its cron schedule.", "claimed_predicate": "starts", "causal_relation_present": True, "polarity": "affirmative"}})(),
        ledger=ledger,
    ).verify(r_worker, ev_worker, "ws_1") == (None, "insufficient")

    r_to = decompose_query("What is the default timeout?").requirements[0]
    ev_to = _ev("The retry interval is 500 milliseconds by default.")
    assert verify_claim(r_to, ev_to, "ws_1") is None
    assert v_ok.verify(r_to, ev_to, "ws_1") == (None, "insufficient")

    r_ret = decompose_query("How many retries are permitted?").requirements[0]
    ev_ret = _ev("The worker pool runs four concurrent tasks.")
    assert verify_claim(r_ret, ev_ret, "ws_1") is None
    assert v_ok.verify(r_ret, ev_ret, "ws_1") == (None, "insufficient")


def test_semantic_verifier_reconciles_parent_budget_tokens_and_deadline():
    import time
    from decimal import Decimal
    from aws.payroll import Scope, Usage, UsageLedger
    from phase3.contracts import CitationRef, EvidencePassage, HydratedEvidence
    from phase3.planner import decompose_query
    from phase3.semantic_verifier import BoundedSemanticVerifier

    class _CountingClient:
        def __init__(self) -> None:
            self.calls = 0

        def verify(self, *, question: str, evidence_text: str):
            from phase3.semantic_verifier import SemanticProviderResult

            self.calls += 1
            return SemanticProviderResult(
                payload={
                    "verdict": "supported",
                    "supporting_span": evidence_text,
                    "claimed_entity": "backup service",
                    "claimed_predicate": "fails",
                    "polarity": "affirmative",
                    "causal_relation_present": True,
                },
                input_tokens=20,
                output_tokens=30,
                stop_reason="end_turn",
            )

    req = decompose_query("Why does the backup service fail?").requirements[0]
    cit = CitationRef(
        citation_id="cit_1",
        document_id="doc_sem",
        evidence_id="ev_1",
        block_id="blk_1",
        page_start=1,
        page_end=1,
        artifact_sha256="sha",
        passage_sha256="psha",
        publication_id="pub_1",
        source_version="1",
        published_version="1",
    )
    txt = "The backup service stops working because its database becomes unreachable."
    ev = HydratedEvidence(
        requirement_id=req.id,
        document_id="doc_sem",
        evidence_id="ev_1",
        input_id="in_1",
        evidence_type="narrative",
        pages=(1,),
        text=txt,
        passages=(EvidencePassage(evidence_id="ev_1", document_id="doc_sem", role="primary", text=txt, citation=cit),),
        citations=(cit,),
    )

    # 1. Output token reservation is 256 (matching maxTokens=256), so a 200-token cap fails closed before dispatch.
    ledger1 = UsageLedger()
    c1 = _CountingClient()
    v1 = BoundedSemanticVerifier(
        c1, ledger=ledger1,
        budget=Usage(calls=5, input_tokens=5000, output_tokens=200, cost_usd=Decimal("0.05")),
    )
    assert v1.verify_with_telemetry(req, ev, "ws_b")[1] == "insufficient"
    assert c1.calls == 0

    # 2. Parent query scope enforces shared query budget exhaustion across semantic verification.
    ledger2 = UsageLedger()
    parent = Scope("ws_b", "phase3_query:q_1")
    ledger2.configure(parent, Usage(calls=1, input_tokens=5000, output_tokens=600, cost_usd=Decimal("0.05")))
    c2 = _CountingClient()
    v2 = BoundedSemanticVerifier(c2, ledger=ledger2)
    out_ev, verdict, c_u, _, _ = v2.verify_with_telemetry(req, ev, "ws_b", parent_scope=parent)
    assert verdict == "supported" and out_ev is not None and c_u.calls == 1
    assert c2.calls == 1
    # Second call exceeds parent calls=1 limit and fails closed without dispatching.
    out_ev2, verdict2, _, _, _ = v2.verify_with_telemetry(req, ev, "ws_b", parent_scope=parent)
    assert out_ev2 is None and verdict2 == "insufficient"
    assert c2.calls == 1

    # 3. Expired deadline fails closed without accepting verdict.
    ledger3 = UsageLedger()
    c3 = _CountingClient()
    v3 = BoundedSemanticVerifier(c3, ledger=ledger3)
    out_ev3, verdict3, _, _, _ = v3.verify_with_telemetry(req, ev, "ws_b", deadline=time.monotonic() - 0.1)
    assert out_ev3 is None and verdict3 == "insufficient"
    assert c3.calls == 0


def test_coordinator_semantic_verifier_end_to_end_answer_and_telemetry(tmp_path: Path):
    from phase2.indexing import BM25LexicalIndexStore, QdrantDenseIndexStore
    from phase2.knowledge_map import KnowledgeMapStore
    from phase2.pipeline import CombinedBaselinePipeline
    from phase3.synthesis_contracts import Slice5QueryRequest
    from src.api.boundary_adapters import build_phase3_retriever
    from tests.phase_three.test_slice3_retrieval import _publish_pdf_with_dense, _unit_vec

    store_root = tmp_path / "phase3_store"
    store_root.mkdir(parents=True, exist_ok=True)
    commits = PublicationCommitStore(store_root / "commits.sqlite")
    kmap = KnowledgeMapStore(store_root / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=store_root / "bm25")
    dense = QdrantDenseIndexStore(path=store_root / "qdrant")
    cache_path = tmp_path / "titan_cache.json"
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("WS 1", "u1", workspace_id="ws_1")
    auth = TrustedAuthContext(authorized_workspace_id="ws_1", principal_id="u1", access_policy_version="1")
    try:
        pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=kmap,
            lexical_store=lexical,
            dense_store=dense,
            embedding_cache_path=cache_path,
        )
        _publish_pdf_with_dense(
            pipeline,
            tmp_path / "docs",
            cache_path,
            workspace_id="ws_1",
            doc_id="backup_doc",
            filename="backup_doc.pdf",
            md="# Backup Service\n\nThe backup service stops working because its database becomes unreachable.",
            blocks=[
                {"id": "b1", "type": "heading", "level": 1, "page": 1, "content": "Backup Service", "status": "evidence"},
                {
                    "id": "b2",
                    "type": "paragraph",
                    "page": 1,
                    "content": "The backup service stops working because its database becomes unreachable.",
                    "status": "evidence",
                },
            ],
            vectors_by_substring={},
            default_vec=_unit_vec(0),
        )
    finally:
        commits.close()
        kmap.close()
        if hasattr(dense, "close"):
            dense.close()
        elif hasattr(dense, "_client") and hasattr(dense._client, "close"):
            dense._client.close()

    class _SemStub:
        def verify(self, *, question: str, evidence_text: str):
            from phase3.semantic_verifier import SemanticProviderResult

            return SemanticProviderResult(
                payload={
                    "verdict": "supported",
                    "supporting_span": "The backup service stops working because its database becomes unreachable.",
                    "claimed_entity": "backup service",
                    "claimed_predicate": "stops working",
                    "polarity": "affirmative",
                    "causal_relation_present": True,
                },
                input_tokens=30,
                output_tokens=15,
                stop_reason="end_turn",
            )

    # Disabled by default -> deterministic abstention
    ret_off = build_phase3_retriever(store_root, boundary_repo=boundary)
    try:
        res_off = ret_off.execute(auth, Slice5QueryRequest(query="Why does the backup service fail?"))
        assert res_off.status == "insufficient_evidence"
        assert res_off.telemetry.semantic_calls == 0
    finally:
        ret_off._slice4._slice3.dense.client.close()

    # Enabled via feature flag -> grounded answer with canonical citation + semantic telemetry
    ret_on = build_phase3_retriever(
        store_root,
        boundary_repo=boundary,
        enable_semantic_verifier=True,
        semantic_verifier_client=_SemStub(),
    )
    try:
        res_on = ret_on.execute(auth, Slice5QueryRequest(query="Why does the backup service fail?"))
        assert res_on.status == "answered"
        assert len(res_on.claims) == 1
        assert "database becomes unreachable" in res_on.rendered_answer
        assert len(res_on.citations) == 1
        assert res_on.telemetry.semantic_calls == 1
        assert res_on.telemetry.semantic_input_tokens == 30
        assert res_on.telemetry.semantic_output_tokens == 15
        assert res_on.telemetry.total_provider_calls == 1
    finally:
        ret_on._slice4._slice3.dense.client.close()


def test_http_txt_and_log_live_titan_embedding_and_shared_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from tests.phase_three.test_slice3_retrieval import _unit_vec

    store_root = tmp_path / "phase3_store"
    monkeypatch.setenv("PHASE3_STORE_DIR", str(store_root))
    repo = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    repo.create_workspace("TxtLog WS", "u1", workspace_id="ws_tl")
    import src.db.workspace_boundary_repo as bnd_mod
    monkeypatch.setattr(bnd_mod, "get_workspace_boundary_repo", lambda: repo)
    auth_holder = {
        "current": TrustedAuthContext(
            authorized_workspace_id="ws_tl",
            principal_id="u1",
            access_policy_version="pol-1",
        )
    }

    unit_vec = _unit_vec(15)

    class _SpyBedrock:
        def __init__(self) -> None:
            self.calls = 0

        def invoke_model(self, **_kwargs):
            self.calls += 1
            payload = json.dumps({"embedding": unit_vec, "inputTextTokenCount": 9}).encode("utf-8")
            return {"body": SimpleNamespace(read=lambda: payload)}

    app = _make_test_app(store_root, repo, _MemoryCache(), auth_holder, monkeypatch)
    import sys
    spy = _SpyBedrock()
    monkeypatch.setattr(sys.modules["modules.documents.documents_router"].documents_service, "titan_client", spy)
    client = TestClient(app)

    # 1. TXT upload triggers prepare_plain_text_document_dir + Titan embedding + Qdrant commit
    up_txt = client.post(
        "/api/v1/workspaces/ws_tl/documents",
        files=[("files", ("notes.txt", b"Token bucket limiter drops burst requests above 500 rps.", "text/plain"))],
    )
    assert up_txt.status_code == 201, up_txt.text
    txt_id = up_txt.json()["items"][0]["document_id"]

    # 2. LOG upload preserves multiline trace + error code + dense_generation + shares provider_budget.json
    log_payload = (
        "2026-12-18T11:00:00Z ERROR auth-api ERR-8821: JWT key rotation failed\n"
        "  at rotateKeys(keys.py:19)\n"
        "2026-12-18T11:00:02Z ERROR auth-api ERR-88210: Near-match distractor\n"
    ).encode("utf-8")
    up_log = client.post(
        "/api/v1/workspaces/ws_tl/documents",
        files=[("files", ("app.log", log_payload, "text/plain"))],
    )
    assert up_log.status_code == 201, up_log.text
    log_id = up_log.json()["items"][0]["document_id"]

    assert spy.calls >= 2
    commits = PublicationCommitStore(store_root / "commits.sqlite")
    try:
        with commits.pinned_workspace_pointers("ws_tl") as ptrs:
            by_id = {p.document_id: p for p in ptrs}
            assert by_id[txt_id].dense_generation is not None
            assert by_id[log_id].dense_generation is not None
    finally:
        commits.close()

    from phase3.provider_budget import shared_provider_ledger
    snap = shared_provider_ledger(store_root).global_snapshot()
    assert snap is not None and snap.confirmed.calls >= 2
