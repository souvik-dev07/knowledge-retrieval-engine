"""Real migrated Phase 1→5 entrypoint with old authoritative workspace boundary."""
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

from src.api.kre5_service import Kre5Service
from src.db.workspace_boundary_repo import InMemoryWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext
from src.schemas.contracts.boundary import StorageUnavailableError, WorkspaceAccessDeniedError


class MigratedBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = InMemoryWorkspaceBoundaryRepository()
        self.repo.create_workspace("Migration workspace", "usr_alice", "ws_migrate")
        self.auth = TrustedAuthContext(authorized_workspace_id="ws_migrate", principal_id="usr_alice", principal_roles=("owner",), access_policy_version="v1")
        self.service = Kre5Service(Path(self.tmp.name), self.repo)
        self.csv = b"District,Amount\nAlpha,10\nBeta,20\n"

    def test_real_all_five_phases_and_source_identity(self):
        source = self.service.publish_bytes(self.auth, "src_sales", "sales.csv", self.csv)
        self.assertEqual(self.repo.get_document_snapshot("ws_migrate", "src_sales").version, source.source_version)
        answer = self.service.answer(self.auth, "How many data rows are in sales.csv?")
        self.assertEqual(answer.response.status.value, "answered", answer.response.answer_text)
        self.assertIn("2", answer.response.answer_text)
        self.assertEqual(answer.response.provider_calls, 0)
        self.assertTrue(answer.response.citations)
        self.assertEqual({c.source_id for c in answer.response.citations}, {"src_sales"})
        self.assertEqual(answer.response.pinned_generation, source.generation)
        self.assertEqual(answer.response.delivery_state.value, "verified_answer")

    def test_foreign_principal_and_explicit_scope_denied(self):
        self.service.publish_bytes(self.auth, "src_sales", "sales.csv", self.csv)
        bad = self.auth.model_copy(update={"principal_id":"usr_bob"})
        with self.assertRaises(WorkspaceAccessDeniedError): self.service.answer(bad, "How many rows?")
        with self.assertRaises(WorkspaceAccessDeniedError): self.service.answer(self.auth, "How many rows?", source_ids=("src_foreign",))

    def test_tombstone_cannot_leak_indexed_evidence(self):
        self.service.publish_bytes(self.auth, "src_sales", "sales.csv", self.csv)
        self.repo.record_source_tombstone("ws_migrate", "src_sales", "usr_alice")
        with self.assertRaises(StorageUnavailableError): self.service.answer(self.auth, "How many rows?")
        with self.assertRaises(WorkspaceAccessDeniedError): self.service.publish_bytes(self.auth, "src_sales", "sales.csv", self.csv)

    def test_stale_version_rejected_before_engine(self):
        self.service.publish_bytes(self.auth, "src_sales", "sales.csv", self.csv)
        snap = self.repo.get_document_snapshot("ws_migrate", "src_sales")
        self.repo.save_document_snapshot(snap.model_copy(update={"version":"a"*32}))
        with patch.object(self.service,"_answer_factory",side_effect=AssertionError("must not enter engine")):
            with self.assertRaises(StorageUnavailableError): self.service.answer(self.auth, "How many rows?")

    def test_missing_migration_does_not_fall_back(self):
        with self.assertRaises(StorageUnavailableError): self.service.answer(self.auth, "Find revenues")

    def test_invalid_paths_and_live_pdf_disabled(self):
        with self.assertRaises(ValueError): self.service.publish_bytes(self.auth, "../src", "sales.csv", self.csv)
        with self.assertRaises(ValueError): self.service.publish_bytes(self.auth, "src_sales", "../sales.csv", self.csv)
        with self.assertRaises(ValueError): self.service.publish_bytes(self.auth, "src_pdf", "source.pdf", b"%PDF-1.4 fake")

    def test_existing_workspace_http_route_selects_new_engine(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from src.api.workspace_boundary_routes import router, get_boundary_repo
        from src.security.auth import require_auth_context
        self.service.publish_bytes(self.auth, "src_sales", "sales.csv", self.csv)
        app = FastAPI(); app.include_router(router)
        app.dependency_overrides[get_boundary_repo] = lambda: self.repo
        app.dependency_overrides[require_auth_context] = lambda: self.auth
        with patch.dict("os.environ", {"KRE5_STORE_DIR":self.tmp.name}), patch("src.db.workspace_boundary_repo.get_workspace_boundary_repo", return_value=self.repo):
            with TestClient(app) as client:
                r = client.post("/workspaces/ws_migrate/query",json={"query":"How many data rows are in sales.csv?"})
                self.assertEqual(r.status_code,200,r.text)
                self.assertIn("2",r.json()["answer"])
                self.assertEqual(r.json()["citations"][0]["source_id"],"src_sales")
                self.assertEqual(client.post("/workspaces/ws_migrate/query",json={"query":"How many data rows are in sales.csv?","snapshot_id":"old_generation"}).status_code,503)
                self.assertEqual(client.post("/workspaces/ws_foreign/query",json={"query":"How many rows?"}).status_code,404)
                self.repo.record_source_tombstone("ws_migrate","src_sales","usr_alice")
                self.assertEqual(client.post("/workspaces/ws_migrate/query",json={"query":"How many data rows are in sales.csv?"}).status_code,503)

    def test_actual_frontend_upload_query_and_stream_cutover(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from types import SimpleNamespace
        fake_resource = SimpleNamespace(Table=lambda *_a,**_kw: SimpleNamespace())
        class PlaceholderRepository:
            def __init__(self): self.docs={}
            def add_placeholder_document(self,**kwargs): self.docs[kwargs["doc_id"]] = kwargs
            def update_document_status(self,**kwargs): self.docs[kwargs["doc_id"]].update(kwargs)
        with patch("aws.infra.get_resource",return_value=fake_resource),patch("aws.infra.get_client",return_value=SimpleNamespace()):
            from src.security.auth import require_auth_context
            from importlib import import_module
            documents_router = import_module("modules.documents.documents_router")
            from modules.documents.documents_service import DocumentsService
            query_router = import_module("modules.query.query_router")
            docs = PlaceholderRepository()
            app = FastAPI(); app.include_router(documents_router.router);app.include_router(query_router.router)
            app.dependency_overrides[require_auth_context] = lambda: self.auth
            with patch.dict("os.environ",{"KRE5_STORE_DIR":self.tmp.name}), patch("src.db.workspace_boundary_repo.get_workspace_boundary_repo",return_value=self.repo), patch.object(documents_router,"documents_service",DocumentsService(repo=docs)), patch.object(query_router.query_service,"execute_query",side_effect=AssertionError("legacy engine must not run")):
                with TestClient(app) as client:
                    upload = client.post("/workspaces/ws_migrate/documents", files={"files":("sales.csv",self.csv,"text/csv")})
                    self.assertEqual(upload.status_code,201,upload.text)
                    sid=upload.json()["items"][0]["document_id"]
                    self.assertEqual(docs.docs[sid]["status"],"Ready",str(docs.docs[sid]))
                    payload={"workspace_id":"ws_migrate","query":"How many data rows are in sales.csv?","document_ids":[sid]}
                    headers={"Authorization":"Bearer test_token_alice"}
                    query=client.post("/query",json=payload,headers=headers)
                    self.assertEqual(query.status_code,200,query.text)
                    self.assertEqual(query.json()["retrieval_path"],"kre5")
                    self.assertEqual(query.json()["delivery_state"],"verified_answer")
                    self.assertIn("2",query.json()["answer"])
                    stream=client.post("/query/stream",json=payload,headers=headers)
                    self.assertEqual(stream.status_code,200,stream.text)
                    self.assertIn("verified_answer",stream.text)
                    self.assertIn("[DONE]",stream.text)
                    self.assertEqual(client.post("/query",json=payload).status_code,401)
                    self.assertEqual(client.post("/query",json=payload,headers={"Authorization":"Bearer test_token_bob"}).status_code,404)

    def test_committed_artifact_tamper_fails_before_engine(self):
        published=self.service.publish_bytes(self.auth,"src_sales","sales.csv",self.csv)
        regions=Path(self.tmp.name)/"index/workspaces/ws_migrate/generations"/published.generation/"regions.json"
        regions.write_bytes(regions.read_bytes()+b" ")
        with patch.object(self.service,"_answer_factory",side_effect=AssertionError("must not enter engine")):
            with self.assertRaises(StorageUnavailableError): self.service.answer(self.auth,"How many rows in sales.csv?")

    def test_tombstone_then_reconcile_preserves_other_source(self):
        self.service.publish_bytes(self.auth,"src_sales","sales.csv",self.csv)
        self.service.publish_bytes(self.auth,"src_cost","cost.csv",b"District,Cost\nAlpha,10\n")
        with self.assertRaises(WorkspaceAccessDeniedError): self.service.reconcile_deleted_source(self.auth,"src_sales")
        self.repo.record_source_tombstone("ws_migrate","src_sales","usr_alice")
        self.service.reconcile_deleted_source(self.auth,"src_sales")
        result=self.service.answer(self.auth,"How many data rows are in cost.csv?")
        self.assertEqual(set(result.source_metadata),{"src_cost"})
        self.assertEqual(result.response.delivery_state.value,"verified_answer")
        self.assertTrue(all(c.source_id=="src_cost" for c in result.response.citations))

    def test_new_engine_default_and_explicit_rollback(self):
        from src.api.kre5_mode import kre5_enabled, configured_store
        with patch.dict("os.environ",{},clear=True):
            self.assertTrue(kre5_enabled())
            self.assertEqual(configured_store().name,"kre5_store")
        with patch.dict("os.environ",{"KRE_ENGINE_MODE":"legacy"},clear=True):
            self.assertFalse(kre5_enabled())
        with patch.dict("os.environ",{"KRE_ENGINE_MODE":"invalid"},clear=True):
            with self.assertRaises(RuntimeError):
                kre5_enabled()
