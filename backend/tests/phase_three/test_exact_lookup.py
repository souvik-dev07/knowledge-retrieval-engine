import asyncio
import json
import shutil

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from config import settings
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from src.api import workspace_boundary_routes as routes
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.security import auth
from aws.bedrock import BedrockClient
from phase2.embedding.titan import TitanEmbeddingClient

OWNER = {"Authorization": "Bearer test_token_alice"}
PHRASE = "meridian valve"
TEXT = "The meridian valve closes at forty degrees."


@pytest.fixture
def lookup(tmp_path, monkeypatch):
    def unexpected_provider(*_args, **_kwargs):
        pytest.fail("Exact lookup must never dispatch a provider call")

    monkeypatch.setattr(BedrockClient, "invoke", unexpected_provider)
    monkeypatch.setattr(TitanEmbeddingClient, "embed", unexpected_provider)
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    ws = boundary.create_workspace(name="Test", owner_principal_id="usr_alice").workspace_id
    foreign = boundary.create_workspace(name="Foreign", owner_principal_id="usr_bob").workspace_id
    monkeypatch.setattr(auth, "workspace_boundary_repo", boundary)
    store_dir = tmp_path / "stores"
    monkeypatch.setattr(settings, "PHASE3_STORE_DIR", store_dir)
    commits = PublicationCommitStore(store_dir / "commits.sqlite")
    knowledge = KnowledgeMapStore(store_dir / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=store_dir / "bm25")
    pipeline = CombinedBaselinePipeline(commit_store=commits, knowledge_map=knowledge, lexical_store=lexical)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_boundary_repo] = lambda: boundary

    def publish(workspace, doc, content, version="1", *, block_fields=None, control=None):
        folder = tmp_path / workspace / doc
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        markdown = f"# Calibration\n\n{content}\n"
        if control:
            markdown += f"\n{control}\n"
        (folder / "repaired.md").write_text(markdown)
        (folder / "blocks.json").write_text(json.dumps({
            "publication_schema": 2, "document_id": doc, "filename": f"{doc}.pdf",
            "source_version": f"source-{version}", "published_version": f"publication-{version}",
            "blocks": [
                {"id": "h1", "type": "heading", "level": 1, "content": "Calibration", "page": 3,
                 "status": "container"},
                {"id": "p1", "type": "paragraph", "content": content, "page": 3, "status": "evidence", **(block_fields or {})},
                *([{"id": "p2", "type": "paragraph", "content": control, "page": 3,
                    "status": "evidence"}] if control else []),
            ],
        }))
        result = pipeline.publish_document(workspace_id=workspace, doc_dir=folder, allow_degraded_lexical=True)
        assert result.status == "DEGRADED", result
        return folder

    def post(path, **kwargs):
        async def send():
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                return await client.post(path, **kwargs)
        return asyncio.run(send())

    def query(**payload):
        return post(f"/workspaces/{ws}/query/exact", json={"query": PHRASE, **payload}, headers=OWNER)

    yield ws, foreign, commits, publish, query, post, boundary
    knowledge.close()
    commits.close()


def test_authenticated_lookup_returns_canonical_passage_and_page(lookup):
    ws, foreign, _, publish, query, client, _ = lookup
    folder = publish(ws, "manual", TEXT)
    publish(ws, "other", "Another checklist covers the throttle.")
    publish(foreign, "secret", "The meridian valve is strictly confidential.")
    shutil.rmtree(folder)
    result = query(document_id="manual", section="Calibration")
    assert result.status_code == 200, result.text
    out = result.json()
    assert out["status"] == "answered" and out["answer"] == TEXT
    assert out["citations"][0]["page"] == 3
    assert out["citations"][0]["block_id"] == "p1"
    assert out["telemetry"]["provider_calls"] == 0
    assert query(document_id="secret").json()["answer"] is None
    assert client(f"/workspaces/{foreign}/query/exact", json={"query": PHRASE}, headers=OWNER).status_code == 404
    assert client(f"/workspaces/{ws}/query/exact", json={"query": PHRASE}).status_code == 401


@pytest.mark.parametrize("change", ["replace", "commit_delete", "boundary_delete", "workspace_revoke"])
def test_delivery_fence_withholds_every_old_passage(lookup, monkeypatch, change):
    from src.phase3.exact_lookup import ExactLookup

    ws, _, commits, publish, query, _, boundary = lookup
    publish(ws, "manual", TEXT)
    old = commits.get_pointer(ws, "manual")
    real_fence = ExactLookup._deliverable

    def change_at_delivery(self, caller, pointer):
        assert pointer == old
        if change == "replace":
            publish(ws, "manual", "The meridian valve now opens at fifty degrees.", "2")
            assert commits.canonical_publication(old) is not None
        elif change == "commit_delete":
            commits.mark_deleted(ws, "manual", reason="test")
        elif change == "boundary_delete":
            boundary.record_source_tombstone(ws, "manual", "usr_alice")
        else:
            commits.revoke_workspace(ws)
        return real_fence(self, caller, pointer)

    monkeypatch.setattr(ExactLookup, "_deliverable", change_at_delivery)
    response = query(document_id="manual")
    assert response.status_code == 503, response.text
    assert response.json()["reason"] == "publication_changed"
    assert not response.json()["citations"] and response.json()["answer"] is None
    if change == "replace":
        monkeypatch.setattr(ExactLookup, "_deliverable", real_fence)
        assert query(document_id="manual").json()["answer"] == "The meridian valve now opens at fifty degrees."


@pytest.mark.parametrize("damage", ["missing", "tampered"])
def test_unavailable_retained_bytes_never_fall_back_to_index_text(lookup, damage):
    import sqlite3

    ws, _, commits, publish, query, _, _ = lookup
    publish(ws, "manual", TEXT)
    with sqlite3.connect(commits.db_path) as conn:
        if damage == "missing":
            conn.execute("DELETE FROM canonical_publications_v1")
        else:
            conn.execute("UPDATE canonical_publications_v1 SET manifest = X'7B7D'")
    response = query(document_id="manual")
    assert response.status_code == 503, response.text
    assert response.json()["reason"] == "canonical_artifact_unavailable"
    assert response.json()["answer"] is None and response.json()["citations"] == []


def test_lexical_overlap_and_wrong_heading_cannot_supply_a_passage(lookup):
    ws, _, _, publish, query, _, _ = lookup
    publish(ws, "manual", TEXT)
    assert query(query="meridian emergency valve").json()["status"] == "insufficient_evidence"
    assert query(section="Operations").json()["status"] == "insufficient_evidence"


def test_replacement_before_scoring_preserves_query_pin_but_blocks_delivery(lookup, monkeypatch):
    import sqlite3

    ws, _, commits, publish, query, _, _ = lookup
    publish(ws, "manual", TEXT)
    old = commits.get_pointer(ws, "manual")
    search = BM25LexicalIndexStore.search

    def replace_then_score(store, config, workspace, text, **kwargs):
        assert kwargs["generation_by_document"] == {old.search_key: old.bm25_generation}
        publish(ws, "manual", "The meridian valve now opens at fifty degrees.", "2")
        assert old.bm25_generation in commits.protected_generations(ws, "manual")
        hits = search(store, config, workspace, text, **kwargs)
        assert hits and all(h.index_generation == old.bm25_generation for h in hits)
        return hits

    monkeypatch.setattr(BM25LexicalIndexStore, "search", replace_then_score)
    response = query(document_id="manual")
    assert response.status_code == 503
    assert response.json()["answer"] is None and response.json()["citations"] == []
    with sqlite3.connect(commits.db_path) as conn:
        assert conn.execute("SELECT count(*) FROM workspace_pins_v1").fetchone() == (0,)
        assert conn.execute("SELECT count(*) FROM reader_pins_v1").fetchone() == (0,)


def test_hard_source_scope_never_widens_to_another_authorized_document(lookup):
    ws, _, _, publish, query, _, _ = lookup
    publish(ws, "requested", "This manual covers the pump lever.")
    publish(ws, "other", TEXT)
    assert query().json()["answer"] == TEXT
    result = query(document_id="requested").json()
    assert result["status"] == "insufficient_evidence"
    assert result["answer"] is None and result["citations"] == []


@pytest.mark.parametrize("status", ["excluded", "unresolved"])
def test_excluded_or_unresolved_passages_cannot_be_cited(lookup, status):
    ws, _, _, publish, query, _, _ = lookup
    reason_key = "exclusion_reason" if status == "excluded" else "structural_unresolved_reason"
    control = "The inspection schedule starts in spring."
    publish(ws, "manual", TEXT, block_fields={"status": status, reason_key: "fixture_withheld_evidence"},
            control=control)
    assert query(query="inspection schedule", document_id="manual").json()["answer"] == control
    result = query(document_id="manual").json()
    assert result["status"] == "insufficient_evidence"
    assert result["answer"] is None and result["citations"] == []


def test_joined_paragraph_cites_only_the_physical_page_containing_the_match(lookup):
    from hashlib import sha256

    ws, _, _, publish, query, _, _ = lookup
    previous_page = "The prior page describes the pump assembly. "
    body = previous_page + TEXT
    publish(ws, "manual", body, block_fields={
        "source_spans": [
            {"page": 3, "start": 0, "end": len(previous_page)},
            {"page": 4, "start": len(previous_page), "end": len(body)},
        ],
    })
    result = query(document_id="manual").json()
    assert result["answer"] == TEXT
    citation, = result["citations"]
    assert (citation["page"], citation["start"], citation["end"]) == (4, len(previous_page), len(body))
    assert citation["passage_sha256"] == sha256(TEXT.encode()).hexdigest()


def test_missing_committed_lexical_generation_reports_unavailable(lookup):
    ws, _, commits, publish, query, _, _ = lookup
    publish(ws, "manual", TEXT)
    for generation in (commits.db_path.parent / "bm25" / "generations").rglob("*.json"):
        generation.unlink()
    response = query(document_id="manual")
    assert response.status_code == 503
    assert response.json()["reason"] == "authority_unavailable"
    assert response.json()["answer"] is None and response.json()["citations"] == []
