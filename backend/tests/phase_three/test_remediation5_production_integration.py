"""End-to-end HTTP production integration and authorization tests for Remediation 5."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from phase1.extraction.plain_text import extract_plain_text_or_log
from phase2.pipeline import PublicationCommitStore
from scripts.slice6_scoring import SCORER_VERSION, audit_schema
from src.api.boundary_adapters import ProductionExecutionEngine, build_production_execution_engine
from src.api.workspace_boundary_routes import (
    get_boundary_repo,
    get_cache_store,
    get_execution_engine,
    router as boundary_router,
)
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.phase3.structured_contracts import StructuredExecutionResult, StructuredLineage, StructuredPlan
from src.schemas.contracts.boundary import CachedQueryResult, WorkspaceAccessDeniedError
from src.schemas.contracts.envelope import TrustedAuthContext
from src.security.auth import require_auth_context


class _MemoryCache:
    def __init__(self) -> None:
        self.entries: dict[str, CachedQueryResult] = {}

    def get_cached_query_by_key(self, cache_key: str) -> CachedQueryResult | None:
        return self.entries.get(cache_key)

    def set_cached_query(self, cache_key: str, result: CachedQueryResult) -> None:
        self.entries[cache_key] = result


class _InMemoryDocsRepo:
    def __init__(self) -> None:
        self.docs: dict[str, object] = {}
        self.ws_docs: dict[str, list[dict]] = {}

    def get(self, doc_id: str):
        return self.docs.get(doc_id)

    def save(self, doc) -> None:
        self.docs[doc.id] = doc

    def add_placeholder_document(self, *, workspace_id: str, doc_id: str, filename: str, format_str: str, size_str: str, raw_bytes: bytes) -> None:
        self.ws_docs.setdefault(workspace_id, []).append({"id": doc_id, "filename": filename, "status": "processing"})

    def add_document_to_workspace(self, *, workspace_id: str, document, raw_bytes: bytes, size_str: str) -> None:
        self.docs[document.id] = document
        self.ws_docs.setdefault(workspace_id, []).append({"id": document.id, "filename": getattr(document, "filename", ""), "status": "ready"})

    def update_document_status(self, doc_id: str, status: str, **kwargs) -> None:
        pass


def _make_test_app(
    store_root: Path,
    repo: SQLiteWorkspaceBoundaryRepository,
    cache: _MemoryCache,
    auth_holder: dict[str, TrustedAuthContext],
    monkeypatch: pytest.MonkeyPatch,
) -> FastAPI:
    import sys
    import aws.infra as aws_infra
    import config as cfg_mod
    monkeypatch.setattr(aws_infra, "get_resource", lambda *_a, **_kw: SimpleNamespace(Table=lambda *_x: SimpleNamespace()), raising=False)
    monkeypatch.setattr(aws_infra, "get_client", lambda *_a, **_kw: SimpleNamespace(), raising=False)
    monkeypatch.setattr(
        cfg_mod,
        "settings",
        SimpleNamespace(
            **cfg_mod.settings.model_dump(),
            QDRANT_URL="http://localhost:6333",
            QDRANT_API_KEY=None,
            MODEL_PROVIDER=getattr(cfg_mod.settings, "MODEL_PROVIDER", "bedrock"),
            BGE_EMBEDDING_LAMBDA_NAME=None,
            PROD_EMBEDDING_MODEL="amazon.titan-embed-text-v2:0",
        ),
    )
    monkeypatch.setattr(cfg_mod, "CACHE_MIN_CONFIDENCE", 0.5, raising=False)
    monkeypatch.setattr(cfg_mod, "CACHE_TTL_SECONDS", 3600, raising=False)
    import modules.documents.documents_router  # noqa: F401
    doc_router_mod = sys.modules["modules.documents.documents_router"]
    from modules.documents.documents_service import DocumentsService

    test_svc = DocumentsService(repo=_InMemoryDocsRepo())
    monkeypatch.setattr(doc_router_mod, "documents_service", test_svc)

    app = FastAPI()
    app.include_router(boundary_router, prefix="/api/v1")
    app.include_router(doc_router_mod.router, prefix="/api/v1")
    app.dependency_overrides[require_auth_context] = lambda: auth_holder["current"]
    app.dependency_overrides[get_boundary_repo] = lambda: repo
    app.dependency_overrides[get_cache_store] = lambda: cache
    app.dependency_overrides[get_execution_engine] = lambda: build_production_execution_engine(
        store_root=store_root,
        boundary_repo=repo,
    )
    return app


def test_p0_production_auth_rejects_missing_and_cross_workspace_and_invalidates_cache_on_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    store_root = tmp_path / "phase3_store"
    monkeypatch.setenv("PHASE3_STORE_DIR", str(store_root))
    repo = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    repo.create_workspace("Alice WS", "alice", workspace_id="ws_alice")
    repo.create_workspace("Bob WS", "bob", workspace_id="ws_bob")
    cache = _MemoryCache()
    auth_holder = {
        "current": TrustedAuthContext(
            authorized_workspace_id="ws_alice",
            principal_id="alice",
            access_policy_version="pol-2",
        )
    }

    # Missing auth_context on ProductionExecutionEngine must fail closed, never fabricate api_boundary
    engine = build_production_execution_engine(store_root=store_root, boundary_repo=repo)
    with pytest.raises(WorkspaceAccessDeniedError):
        engine.execute_query("ws_alice", "What should the operator do for ERR-4012?")

    app = _make_test_app(store_root, repo, cache, auth_holder, monkeypatch)
    client = TestClient(app)

    log_bytes = (
        b"2026-12-17T09:00:01Z ERROR auth-svc: For ERR-4012, the operator must flush the token cache.\r\n"
        b"  Traceback (most recent call last):\r\n"
        b"    at token_guard.verify(line 42)\r\n"
        b"\r\n"
        b"2026-12-17T09:00:05Z ERROR billing-svc: For ERR-4021, the operator must rotate the webhook secret.\r\n"
    )
    up = client.post(
        "/api/v1/workspaces/ws_alice/documents",
        files=[("files", ("auth.log", log_bytes, "text/plain"))],
    )
    assert up.status_code == 201, up.text
    doc_id = up.json()["items"][0]["document_id"]

    # Query via real HTTP endpoint
    q_resp = client.post(
        "/api/v1/workspaces/ws_alice/query",
        json={"query": "What should the operator do for ERR-4012?", "route": "adaptive"},
    )
    assert q_resp.status_code == 200, q_resp.text
    body = q_resp.json()
    assert body["status"] == "SUCCESS"
    assert "flush the token cache" in body["answer"]
    assert "ERR-4021" not in body["answer"]
    assert len(cache.entries) == 1

    # Verify TextLineLocation (no fabricated PDF page=1) and Unicode char offset reconstruction
    cit = body["citations"][0]
    assert cit["location"]["type"] == "text"
    assert cit["location"]["line_start"] == 1
    assert cit["location"]["line_end"] == 3
    assert cit["source_version_digest"] is not None
    assert cit["published_version"] is not None
    assert cit["canonical_digest"] is not None
    decoded_text = log_bytes.decode("utf-8")
    reconstructed = decoded_text[cit["location"]["offset_start"] : cit["location"]["offset_end"]]
    assert reconstructed.replace("\r\n", "\n").startswith(
        "2026-12-17T09:00:01Z ERROR auth-svc: For ERR-4012, the operator must flush the token cache."
    )

    # Cross-workspace caller cannot query ws_alice even with cached entry
    auth_holder["current"] = TrustedAuthContext(
        authorized_workspace_id="ws_bob",
        principal_id="bob",
        access_policy_version="pol-2",
    )
    forbidden = client.post(
        "/api/v1/workspaces/ws_alice/query",
        json={"query": "What should the operator do for ERR-4012?"},
    )
    assert forbidden.status_code == 404

    # Restore Alice, delete source -> cached entry must NOT bypass tombstone fence!
    auth_holder["current"] = TrustedAuthContext(
        authorized_workspace_id="ws_alice",
        principal_id="alice",
        access_policy_version="pol-2",
    )
    del_resp = client.delete(f"/api/v1/workspaces/ws_alice/sources/{doc_id}")
    assert del_resp.status_code == 200
    after_del = client.post(
        "/api/v1/workspaces/ws_alice/query",
        json={"query": "What should the operator do for ERR-4012?"},
    )
    assert after_del.status_code == 422


def test_p0_http_upload_rejects_binary_and_handles_csv_schema_and_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    store_root = tmp_path / "phase3_store"
    monkeypatch.setenv("PHASE3_STORE_DIR", str(store_root))
    repo = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    repo.create_workspace("Alice WS", "alice", workspace_id="ws_alice")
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

    # Invalid binary .log rejected immediately at upload boundary
    bad = client.post(
        "/api/v1/workspaces/ws_alice/documents",
        files=[("files", ("corrupt.log", b"ERR-1\x00binary", "text/plain"))],
    )
    assert bad.status_code == 400

    # Upload CSV and query schema without row scan
    csv_bytes = b"Team,Budget,Region\nCore,1200,EMEA\nPlatform,800,NA\n"
    up_csv = client.post(
        "/api/v1/workspaces/ws_alice/documents",
        files=[("files", ("budgets.csv", csv_bytes, "text/csv"))],
    )
    assert up_csv.status_code == 201
    csv_doc_id = up_csv.json()["items"][0]["document_id"]

    schema_q = client.post(
        "/api/v1/workspaces/ws_alice/query",
        json={"query": f"Which columns are in {csv_doc_id}?"},
    )
    assert schema_q.status_code == 200, schema_q.text
    s_body = schema_q.json()
    assert "Team, Budget, Region" in s_body["answer"]
    assert "Core" not in s_body["answer"]
    assert s_body["citations"][0]["structured_payload"]["scanned_rows"] == 0
    assert s_body["citations"][0]["source_version_digest"] is not None

    # Upload .txt, query, then replace with updated content -> new answer returned
    up_txt1 = client.post(
        "/api/v1/workspaces/ws_alice/documents",
        files=[("files", ("guide.txt", b"For ERR-7001, the operator must drain cache A.\n", "text/plain"))],
    )
    assert up_txt1.status_code == 201
    q1 = client.post(
        "/api/v1/workspaces/ws_alice/query",
        json={"query": "What should the operator do for ERR-7001?", "route": "dense"},
    )
    assert q1.status_code == 200
    assert "drain cache A" in q1.json()["answer"]

    up_txt2 = client.post(
        "/api/v1/workspaces/ws_alice/documents",
        files=[("files", ("guide.txt", b"For ERR-7001, the operator must drain cache B.\n", "text/plain"))],
    )
    assert up_txt2.status_code == 201
    q2 = client.post(
        "/api/v1/workspaces/ws_alice/query",
        json={"query": "What should the operator do for ERR-7001?", "route": "hybrid_rrf"},
    )
    assert q2.status_code == 200
    assert "drain cache B" in q2.json()["answer"]


def test_p0_crlf_unicode_trailing_newline_offsets_and_p1_scorer_v2():
    raw = "Line α one\r\n\r\nLine β two\r\n".encode("utf-8")
    text, struct, blocks = extract_plain_text_or_log(raw, extension=".txt")
    assert struct["offset_unit"] == "unicode_chars"
    assert len(blocks) == 2
    assert blocks[0]["line_start"] == 1 and blocks[0]["line_end"] == 1
    assert text[blocks[0]["offset_start"] : blocks[0]["offset_end"]] == "Line α one"
    assert blocks[1]["line_start"] == 3 and blocks[1]["line_end"] == 3
    assert text[blocks[1]["offset_start"] : blocks[1]["offset_end"]] == "Line β two"

    # Scorer v2 schema audit verifies against original CSV headers and pointer lineage
    assert SCORER_VERSION == "2.0"
    ptr = SimpleNamespace(
        workspace_id="ws_1",
        document_id="ds1",
        publication_id="pub1",
        source_version="sv1",
        published_version="pv1",
        dataset_artifact_id="art1",
    )
    plan = StructuredPlan(
        plan_id="req-1",
        source_kind="dataset",
        document_id="ds1",
        sheet_id="s1",
        operation="schema",
        select_columns=("c1", "c2"),
    )
    sr = StructuredExecutionResult(
        requirement_id="req-1",
        status="supported",
        plan_digest="pd",
        result_digest="rd",
        source_kind="dataset",
        document_id="ds1",
        artifact_id="art1",
        source_version="sv1",
        published_version="pv1",
        sheet_id="s1",
        operation="schema",
        selected_columns=("A", "B"),
        complete=True,
        scanned_rows=0,
        expected_total_rows=10,
        matched_rows=0,
        lineage=(
            StructuredLineage(
                source_kind="dataset",
                workspace_id="ws_1",
                document_id="ds1",
                publication_id="pub1",
                artifact_id="art1",
                source_version="sv1",
                published_version="pv1",
                sheet_id="s1",
                column_ids=("c1", "c2"),
                plan_digest="pd",
                scanned_rows=0,
                matched_rows=0,
                selection_sha256="sh",
            ),
        ),
        execution_plan=plan,
    )
    assert audit_schema(sr, ptr, (["A", "B"], [["1", "2"]]), ("c1", "c2")) is True
    assert audit_schema(sr, ptr, (["A", "C"], [["1", "2"]]), ("c1", "c2")) is False
