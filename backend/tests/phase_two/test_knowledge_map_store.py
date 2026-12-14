from hashlib import sha256
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from phase2.chunking.service import ContextAwareChunker
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.knowledge_map.builder import build_document_map
from phase2.knowledge_map.store import KnowledgeMapStore, StaleKnowledgeMap


@pytest.fixture
def document(tmp_path):
    doc_dir = tmp_path / "doc-1706"
    doc_dir.mkdir(parents=True, exist_ok=True)
    md = "# Attention\n\nFirst section body text.\n\n## Scaled Dot Product\n\nSecond section body text.\n"
    (doc_dir / "repaired.md").write_text(md, encoding="utf-8")
    blocks_payload = {
        "document_id": "1706.03762v7",
        "filename": "1706.03762v7.pdf",
        "source_version": "sv-1706",
        "published_version": "pv-1706",
        "publication_schema": 2,
        "document_status": "COMPLETE",
        "source_pages": [1],
        "markdown_sha256": sha256(md.encode("utf-8")).hexdigest(),
        "blocks": [
            {"id": "h1", "type": "heading", "level": 1, "content": "Attention", "page": 1},
            {"id": "p1", "type": "paragraph", "content": "First section body text.", "page": 1},
            {"id": "h2", "type": "heading", "level": 2, "content": "Scaled Dot Product", "page": 1},
            {"id": "p2", "type": "paragraph", "content": "Second section body text.", "page": 1},
        ],
        "headings": [],
        "figures": {},
    }
    (doc_dir / "blocks.json").write_text(json.dumps(blocks_payload), encoding="utf-8")
    chunked = ContextAwareChunker().chunk(md, blocks_payload)
    chunked_bytes = json.dumps(chunked).encode("utf-8")
    (doc_dir / "chunked.json").write_bytes(chunked_bytes)
    (doc_dir / "embedding_inputs.json").write_bytes(
        encode_manifest(
            build_embedding_inputs(
                chunked,
                artifact_sha256=sha256(chunked_bytes).hexdigest(),
                integrity="chunked.json",
            )
        )
    )
    return build_document_map(doc_dir, workspace_id="qualification")


def test_staging_replacement_recovery_and_pagination(tmp_path, document):
    path = tmp_path / "map.sqlite"
    store = KnowledgeMapStore(path)
    staged = store.stage(document)
    assert store.list_sources("qualification").items == ()
    first = store.publish(staged)
    assert store.publish(staged) == first
    second = document.model_copy(update={"document_id": "unrelated", "filename": "fresh.txt"})
    store.register(second)
    assert store.list_sources("foreign").items == ()
    page = store.list_sources("qualification", limit=1)
    assert len(page.items) == 1 and page.next_after
    assert len(store.list_sources("qualification", limit=1, after=page.next_after).items) == 1
    with pytest.raises(ValueError, match="limit"):
        store.list_sources("qualification", limit=101)
    store.close()
    with KnowledgeMapStore(path) as reopened:
        assert reopened.get_source("qualification", document.document_id) == first
        assert reopened.find_sections("qualification", "", limit=2).items
        assert reopened.find_sections("foreign", "", limit=2).items == ()


def test_concurrent_update_and_delete_invalidate_staging(tmp_path, document):
    path = tmp_path / "map.sqlite"
    with KnowledgeMapStore(path) as one, KnowledgeMapStore(path) as two:
        one.register(document)
        updates = [
            document.model_copy(update={"published_version": version})
            for version in ("new-a", "new-b")
        ]
        staged = [one.stage(update) for update in updates]

        def apply(pair):
            store, token = pair
            try:
                return store.publish(token).published_version
            except StaleKnowledgeMap:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sorted(v for v in pool.map(apply, zip((one, two), staged)) if v) in [["new-a"], ["new-b"]]
        pending = one.stage(document)
        assert two.delete("qualification", document.document_id)
        assert not two.delete("qualification", document.document_id)
        with pytest.raises(StaleKnowledgeMap):
            one.publish(pending)
        assert not one.get_source("qualification", document.document_id)


def test_verified_links_require_live_endpoints_and_survive_same_version_refresh(tmp_path, document):
    from phase2.knowledge_map.contracts import EndpointRef, VerifiedRelationship, VersionedEndpoint

    with KnowledgeMapStore(tmp_path / "map.sqlite") as store:
        store.register(document)
        other = document.model_copy(update={"document_id": "other", "filename": "other.txt"})
        store.register(other)
        first, second = (
            VersionedEndpoint(
                workspace_id=doc.workspace_id, document_id=doc.document_id,
                source_version=doc.source_version, published_version=doc.published_version,
                endpoint=EndpointRef(kind="section", id=doc.sections[0].id),
            )
            for doc in (document, other)
        )
        link = VerifiedRelationship(source=first, target=second, verification_ref="review:local")
        initial = store.relationships("qualification", first).items
        key = store.add_verified_relationship("qualification", link)
        assert store.add_verified_relationship("qualification", link) == key
        with pytest.raises(ValueError, match="workspace"):
            store.add_verified_relationship("foreign", link)
        with pytest.raises(StaleKnowledgeMap):
            stale = second.model_copy(update={"published_version": "stale"})
            store.add_verified_relationship("qualification", link.model_copy(update={"target": stale}))
        store.register(other.model_copy(update={"limitations": ("readiness changed",)}))
        assert any(hit.id == key for hit in store.relationships("qualification", first).items)
        store.register(other.model_copy(update={"published_version": "replacement"}))
        assert store.resolve_evidence("qualification", second) is None
        assert store.relationships("qualification", first).items == initial


def test_failed_stage_or_sql_write_leaves_published_source(tmp_path, document):
    import sqlite3
    from phase2.knowledge_map.contracts import EndpointRef, LocalRelationship
    from phase2.contracts import RelationshipKind

    path = tmp_path / "map.sqlite"
    with KnowledgeMapStore(path) as store:
        first = store.register(document)
        edge = LocalRelationship(
            source=EndpointRef(kind="section", id=document.sections[0].id),
            target=EndpointRef(kind="section", id="absent"),
            kind=RelationshipKind.EXPLICIT_REFERENCE, strength="explicit",
        )
        invalid = document.model_copy(update={"edges": (*document.edges, edge)})
        with pytest.raises(ValueError, match="Dangling"):
            store.stage(invalid)
        pending = store.stage(document.model_copy(update={"published_version": "replacement"}))
        with sqlite3.connect(path) as db:
            db.execute("""CREATE TRIGGER reject_insert BEFORE INSERT ON map_nodes_v1
                          BEGIN SELECT RAISE(ABORT,'fault injection'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="fault injection"):
            store.publish(pending)
        assert store.get_source("qualification", document.document_id) == first
        assert store.find_sections("qualification", "").items


def test_schema_projection_fails_closed_when_authorization_changes(tmp_path):
    from phase1.datasets import extract_dataset
    from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
    from phase2.knowledge_map.builder import build_dataset_map

    path = tmp_path / "fresh.csv"
    path.write_text("Private Name,QTY\nAda,10\n", encoding="utf-8")
    registry = DatasetRegistry(tmp_path / "registry.sqlite")

    def register(authorized):
        artifact = extract_dataset(
            path, tmp_path / "artifacts", workspace_id="owned", document_id="dataset",
            header_policy="first_row", schema_authorized=authorized, source_version="v1",
        )
        return registry.register(
            artifact.directory, workspace_id="owned", document_id="dataset", source_version="v1",
        )

    try:
        original = register(True)
        with KnowledgeMapStore(tmp_path / "map.sqlite", registry=registry) as store:
            projection = build_dataset_map(registry, JsonlDatasetProvider(registry),
                                           workspace_id="owned", dataset_id=original.dataset_id)
            sheet = projection.sheets[0]
            forged = sheet.columns[0].model_copy(update={"name": "unauthorized"})
            with pytest.raises(ValueError, match="unauthorized"):
                store.stage(projection.model_copy(update={
                    "sheets": (sheet.model_copy(update={"columns": (forged, *sheet.columns[1:])}),),
                }))
            store.register(projection)
            (hit,) = store.find_columns("owned", "Private Name").items
            (evidence,) = store.list_evidence("owned", "dataset").items
            assert hit.sheet_id and store.resolve_evidence("owned", hit.reference) == hit
            assert store.resolve_sheet("owned", "dataset", 1) is not None
            assert not store.find_columns("foreign", "Private Name").items
            register(False)
            assert not store.find_columns("owned", "Private Name").items
            assert store.resolve_evidence("owned", hit.reference) is None
            assert not store.list_evidence("owned", "dataset").items
            assert store.resolve_evidence("owned", evidence.reference) is None
            assert store.resolve_sheet("owned", "dataset", 1) is None
            assert not store.capabilities("owned", "dataset").dataset.capabilities.record_streaming
    finally:
        registry.close()
