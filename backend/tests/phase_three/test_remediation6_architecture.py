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
    app = _make_test_app(store_root, repo, cache, auth_holder, monkeypatch)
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

    # Verify PDF reached Phase 2 commits.sqlite
    commits = PublicationCommitStore(store_root / "commits.sqlite")
    try:
        with commits.pinned_workspace_pointers("ws_alice") as ptrs:
            assert any(p.document_id == doc_id and p.bm25_generation for p in ptrs)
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
