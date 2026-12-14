"""Direct pytest tests for Phase 2 dense vector indexing, isolation, deduplication, and recovery."""

from __future__ import annotations

import io
import json
import shutil
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest
from aws.payroll import Usage
from phase2.chunking.service import ContextAwareChunker
from phase2.embedding import EmbeddingCache, TITAN_V2_DIMENSIONS, TitanEmbeddingClient, TitanEmbeddingConfig, embed_document
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.indexing import (
    DenseIndexConfig,
    QdrantDenseIndexStore,
    index_document,
    index_workspace,
    remove_document_from_index,
    search_dense_index,
)


class _FakeBedrock:
    def invoke_model(self, *, modelId, contentType, accept, body):
        txt = json.loads(body)["inputText"]
        h = int.from_bytes(sha256(txt.encode("utf-8")).digest()[:4], "big")
        vec = [0.0] * TITAN_V2_DIMENSIONS
        vec[h % TITAN_V2_DIMENSIONS] = 1.0
        return {"body": io.BytesIO(json.dumps({"embedding": vec, "inputTextTokenCount": 20}).encode())}


def _make_embedded_doc(
    root: Path,
    doc_id: str,
    *,
    texts: list[str],
    cache: EmbeddingCache,
    cache_path: Path,
    workspace_id: str = "qualification",
    source_version: str = "sv-shared",
    rejected_count: int = 0,
    unresolved_count: int = 0,
    structural_count: int = 0,
) -> Path:
    doc_dir = root / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    blocks = [{"id": "h1", "type": "heading", "level": 1, "content": doc_id, "page": 1}]
    parts = [f"# {doc_id}"]
    for i, body in enumerate(texts):
        if i > 0:
            sec_title = "Same Section" if body == "Shared duplicate evidence payload." else f"Sec {i}"
            blocks.append({"id": f"sh{i}", "type": "heading", "level": 2, "content": sec_title, "page": 1})
            parts.append(f"## {sec_title}")
        blocks.append({"id": f"p{i}", "type": "paragraph", "content": body, "page": 1})
        parts.append(body)
    md = "\n\n".join(parts) + "\n"
    (doc_dir / "repaired.md").write_text(md, encoding="utf-8")
    blocks_payload = {
        "document_id": doc_id,
        "filename": f"{doc_id}.pdf",
        "source_version": source_version,
        "published_version": f"pv-{doc_id}",
        "publication_schema": 2,
        "document_status": "PARTIAL" if (rejected_count or unresolved_count) else "COMPLETE",
        "source_pages": [1],
        "markdown_sha256": sha256(md.encode("utf-8")).hexdigest(),
        "blocks": blocks,
        "headings": [],
        "figures": {},
    }
    (doc_dir / "blocks.json").write_text(json.dumps(blocks_payload), encoding="utf-8")
    chunked = ContextAwareChunker().chunk(md, blocks_payload)
    chunked_bytes = json.dumps(chunked).encode("utf-8")
    (doc_dir / "chunked.json").write_bytes(chunked_bytes)
    emb_bytes = encode_manifest(
        build_embedding_inputs(
            chunked,
            artifact_sha256=sha256(chunked_bytes).hexdigest(),
            integrity="chunked.json",
        )
    )
    emb_data = json.loads(emb_bytes.decode("utf-8"))
    eligible_count = len(texts) - rejected_count
    rejections = [
        {
            "input_id": r["id"],
            "source_version": r["source"]["source_version"],
            "published_version": r["source"]["published_version"],
            "reason": "policy_sparse_table",
        }
        for r in emb_data["inputs"][eligible_count:]
    ]
    for idx in range(unresolved_count):
        emb_data["inputs"].append({
            "id": f"unres-{doc_id}-{idx}",
            "type": "formula",
            "text": "",
            "content_sha256": "0" * 64,
            "source": {"source_version": source_version, "published_version": f"pv-{doc_id}", "page": 1},
            "status": "unresolved",
            "reason": "formula_structure_unverified",
        })
    for idx in range(structural_count):
        emb_data["inputs"].append({
            "id": f"struct-{doc_id}-{idx}",
            "type": "caption",
            "text": "Caption text",
            "content_sha256": "1" * 64,
            "source": {"source_version": source_version, "published_version": f"pv-{doc_id}", "page": 1},
            "status": "excluded",
            "reason": "standalone_caption",
        })
    (doc_dir / "embedding_inputs.json").write_text(json.dumps(emb_data), encoding="utf-8")
    if rejections:
        (doc_dir / "evidence_rejections.json").write_text(json.dumps({"rejections": rejections}), encoding="utf-8")

    client = TitanEmbeddingClient(_FakeBedrock(), config=TitanEmbeddingConfig(min_interval_s=0.0, requests_per_minute=None))
    embed_document(
        doc_dir,
        workspace_id=workspace_id,
        gate=None,
        execute=True,
        client=client,
        cache=cache,
        cache_path=cache_path,
        doc_budget=Usage(calls=500, input_tokens=500_000, output_tokens=0, cost_usd=Decimal("0.10")),
        readiness_dir=root,
    )
    return doc_dir


def _build_full_corpus(root: Path, *, unresolved_total: int = 373) -> tuple[Path, EmbeddingCache]:
    cache = EmbeddingCache()
    cache_path = root / "titan_cache.json"
    corpus_dir = root / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(20):
        doc_id = f"doc-{idx:02d}"
        admitted_n = 1122 // 20 + (1 if idx < (1122 % 20) else 0)
        is_partial = idx >= 8
        rej_n = 5 if is_partial and idx < 19 else (6 if idx == 19 else 0)
        base_u = unresolved_total // 12
        rem_u = unresolved_total % 12
        unres_n = (base_u + (1 if (idx - 8) < rem_u else 0)) if is_partial else 0
        struct_n = 59 if idx < 19 else 60
        if idx == 0:
            # 3 identical records under identical heading inside doc-00 -> 2 deduplicated records
            texts = [f"Unique lead for {doc_id}."] + ["Shared duplicate evidence payload." for _ in range(3)] + [
                f"Unique record {j} for {doc_id}." for j in range(4, admitted_n + rej_n)
            ]
        else:
            texts = [f"Unique record {j} for {doc_id}." for j in range(admitted_n + rej_n)]
        _make_embedded_doc(
            corpus_dir,
            doc_id,
            texts=texts,
            cache=cache,
            cache_path=cache_path,
            rejected_count=rej_n,
            unresolved_count=unres_n,
            structural_count=struct_n,
        )
    return corpus_dir, cache


def test_full_corpus_indexing_deduplication_exclusions_and_exact_cosine_search(tmp_path):
    corpus_dir, cache = _build_full_corpus(tmp_path, unresolved_total=373)
    store = QdrantDenseIndexStore()
    try:
        rep = index_workspace(
            corpus_dir,
            workspace_id="qualification",
            cache=cache,
            store=store,
            index_state_dir=tmp_path / "idx_state",
        )
        assert rep.total_documents == 20
        assert rep.indexed_documents == 8
        assert rep.partial_documents == 12
        assert rep.unavailable_documents == 0
        assert rep.total_indexed_records == 1122
        assert rep.total_deduplicated_records == 2
        assert rep.total_excluded_rejected == 61
        assert rep.total_excluded_unresolved == 373
        assert rep.total_excluded_failed == 0

        # Idempotent re-index replaces generation and cleans up old generation points
        rep2 = index_workspace(
            corpus_dir,
            workspace_id="qualification",
            cache=cache,
            store=store,
            index_state_dir=tmp_path / "idx_state",
        )
        assert rep2.total_indexed_records == 1122
        assert rep2.total_deleted_stale == 1122

        # Deduplicated vector must resolve to all corresponding evidence records in search
        seen_hashes: dict[str, list[str]] = {}
        for doc_p in sorted(corpus_dir.glob("*/embedding_payloads.json")):
            for row in json.loads(doc_p.read_text()):
                seen_hashes.setdefault(row["payload_sha256"], []).append(row["input_id"])
        dup_sha, dup_ids = next((k, v) for k, v in seen_hashes.items() if len(v) > 1)
        dup_entry = next(e for e in cache._entries.values() if e.content_sha256 == dup_sha)

        hits = search_dense_index(dup_entry.vector, workspace_id="qualification", store=store, limit=5)
        hit_ids = {h.input_id for h in hits}
        assert set(dup_ids).issubset(hit_ids)
        assert hits[0].score > 0.9999

        # Workspace isolation: different workspace returns 0 hits
        other_hits = search_dense_index(dup_entry.vector, workspace_id="other-ws", store=store, limit=5)
        assert other_hits == []
    finally:
        store.close()


def test_stale_versions_model_mismatch_replacement_and_deletion(tmp_path):
    cache = EmbeddingCache()
    doc_dir = _make_embedded_doc(
        tmp_path, "survay", texts=["Survey dataset schema summary."], cache=cache, cache_path=tmp_path / "c.json",
    )

    store = QdrantDenseIndexStore()
    try:
        # Workspace mismatch fails closed
        with pytest.raises(ValueError, match="workspace_id_mismatch"):
            index_document(doc_dir, workspace_id="wrong-ws", cache=cache, store=store)

        # Model dimension mismatch fails closed
        with pytest.raises(ValueError, match="model_config_mismatch"):
            index_document(
                doc_dir,
                workspace_id="qualification",
                cache=cache,
                store=store,
                config=DenseIndexConfig(dimensions=512),
            )

        # Stale payload hash fails closed
        p_path = doc_dir / "embedding_payloads.json"
        payloads = json.loads(p_path.read_text())
        orig_text = payloads[0]["text"]
        payloads[0]["text"] = orig_text + " tampered"
        p_path.write_text(json.dumps(payloads))
        with pytest.raises(ValueError, match="payload_sha256_mismatch"):
            index_document(doc_dir, workspace_id="qualification", cache=cache, store=store)

        # Restore valid payload, index, then replace input_id to verify stale point cleanup & deletion
        payloads[0]["text"] = orig_text
        p_path.write_text(json.dumps(payloads))
        idx_dir = tmp_path / "idx"
        r1 = index_document(doc_dir, workspace_id="qualification", cache=cache, store=store, index_state_dir=idx_dir)
        assert r1.status == "INDEXED"
        assert r1.indexed_count == 1
        assert (idx_dir / "survay" / "dense_index_manifest.json").is_file()

        # Replace with a new input_id sharing the same content_sha256/vector
        new_id = "embed-replaced-survay-v2"
        payloads[0]["input_id"] = new_id
        p_path.write_text(json.dumps(payloads))
        r_path = doc_dir / "embedding_readiness.json"
        readiness = json.loads(r_path.read_text())
        readiness["records"][0]["input_id"] = new_id
        r_path.write_text(json.dumps(readiness))

        r2 = index_document(doc_dir, workspace_id="qualification", cache=cache, store=store, index_state_dir=idx_dir)
        assert r2.deleted_stale_count == 1
        assert r2.indexed_count == 1
        pts = store.list_document_points(DenseIndexConfig(), "qualification", "survay")
        assert len(pts) == 1 and pts[0].payload["input_id"] == new_id

        removed = remove_document_from_index("qualification", "survay", store=store, index_state_dir=idx_dir)
        assert removed == 1
        assert store.list_document_points(DenseIndexConfig(), "qualification", "survay") == []
        assert not (idx_dir / "survay" / "dense_index_manifest.json").exists()
    finally:
        store.close()


def test_interrupted_publication_and_disk_restart_recovery(tmp_path, monkeypatch):
    cache = EmbeddingCache()
    doc_dir = _make_embedded_doc(
        tmp_path, "MO_Post_2024_25", texts=["MO Post dataset schema summary."], cache=cache, cache_path=tmp_path / "c.json",
    )
    db_path = tmp_path / "qdrant_disk"
    idx_dir = tmp_path / "idx"

    store1 = QdrantDenseIndexStore(path=db_path)
    monkeypatch.setattr(store1, "upsert_records", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk error")))
    with pytest.raises(OSError, match="disk error"):
        index_document(
            doc_dir,
            workspace_id="qualification",
            cache=cache,
            store=store1,
            index_state_dir=idx_dir,
        )
    assert not (idx_dir / "MO_Post_2024_25" / "dense_index_manifest.json").exists()
    store1.close()

    # Publish cleanly, close, reopen from disk, and verify search works across restart
    store2 = QdrantDenseIndexStore(path=db_path)
    res = index_document(
        doc_dir,
        workspace_id="qualification",
        cache=cache,
        store=store2,
        index_state_dir=idx_dir,
    )
    assert res.status == "INDEXED"
    store2.close()

    store3 = QdrantDenseIndexStore(path=db_path)
    try:
        r_data = json.loads((doc_dir / "embedding_readiness.json").read_text())
        key = r_data["records"][0]["cache_key"]
        vec = cache.get(key).vector
        hits = search_dense_index(vec, workspace_id="qualification", store=store3, limit=1)
        assert len(hits) == 1
        assert hits[0].document == "MO_Post_2024_25"
        assert hits[0].score > 0.9999
    finally:
        store3.close()


def test_interrupted_multibatch_replacement_preserves_previous_generation(tmp_path):
    cache = EmbeddingCache()
    doc_dir = _make_embedded_doc(
        tmp_path,
        "2103.16775v1",
        texts=[f"Synthetic paragraph {i} for multibatch test." for i in range(212)],
        cache=cache,
        cache_path=tmp_path / "c.json",
    )  # 212 admitted records -> multiple batches
    idx_dir = tmp_path / "idx"
    cfg = DenseIndexConfig(batch_size=50)
    store = QdrantDenseIndexStore(path=tmp_path / "qdrant")
    try:
        r1 = index_document(doc_dir, workspace_id="qualification", cache=cache, store=store, config=cfg, index_state_dir=idx_dir)
        assert r1.indexed_count == 212
        gen1 = r1.index_generation

        r_data = json.loads((doc_dir / "embedding_readiness.json").read_text())
        q_vec = cache.get(r_data["records"][0]["cache_key"]).vector

        # Simulate crash during 2nd upsert batch of replacement generation
        orig_upsert = store.client.upsert
        calls = 0

        def failing_upsert(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("mid-batch crash")
            return orig_upsert(*args, **kwargs)

        store.client.upsert = failing_upsert
        with pytest.raises(OSError, match="mid-batch crash"):
            index_document(doc_dir, workspace_id="qualification", cache=cache, store=store, config=cfg, index_state_dir=idx_dir)
        store.client.upsert = orig_upsert

        # Previous generation must remain active, complete, and searchable; unpublished batch invisible
        assert store.get_active_generation("qualification", "2103.16775v1") == gen1
        hits = search_dense_index(q_vec, workspace_id="qualification", store=store, config=cfg, limit=5, document="2103.16775v1")
        assert hits and all(h.index_generation == gen1 for h in hits)
        all_active_pts = store.list_document_points(cfg, "qualification", "2103.16775v1", index_generation=gen1)
        assert len(all_active_pts) == 212
    finally:
        store.close()


def test_concurrent_replacement_and_search_during_publication(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    cache = EmbeddingCache()
    doc_dir = _make_embedded_doc(
        tmp_path,
        "2501.09166v1",
        texts=[f"Synthetic paragraph {i} for concurrent test." for i in range(25)],
        cache=cache,
        cache_path=tmp_path / "c.json",
    )  # 25 records
    cfg = DenseIndexConfig(batch_size=5)
    store = QdrantDenseIndexStore()
    try:
        r0 = index_document(doc_dir, workspace_id="qualification", cache=cache, store=store, config=cfg)
        r_data = json.loads((doc_dir / "embedding_readiness.json").read_text())
        q_vec = cache.get(r_data["records"][0]["cache_key"]).vector

        seen_generations = set()
        errors = []

        def writer():
            for _ in range(3):
                index_document(doc_dir, workspace_id="qualification", cache=cache, store=store, config=cfg)

        def reader():
            for _ in range(15):
                hits = search_dense_index(q_vec, workspace_id="qualification", store=store, config=cfg, limit=25, document="2501.09166v1")
                gens = {h.index_generation for h in hits}
                if len(hits) != 25 or len(gens) != 1:
                    errors.append((len(hits), gens))
                seen_generations.update(gens)

        with ThreadPoolExecutor(max_workers=3) as pool:
            f1 = pool.submit(writer)
            f2 = pool.submit(writer)
            f3 = pool.submit(reader)
            f1.result()
            f2.result()
            f3.result()

        assert not errors, f"Reader observed non-atomic state: {errors}"
        assert len(seen_generations) >= 1
    finally:
        store.close()


def test_consumed_structural_fragments_counted_as_structural_exclusions(tmp_path):
    from phase2.embedding import embed_workspace

    corpus_dir, cache = _build_full_corpus(tmp_path, unresolved_total=367)
    rep = embed_workspace(corpus_dir, workspace_id="qualification", gate=None, execute=False, cache=cache)
    assert rep.structural_exclusions_inputs == 1181
    assert rep.genuine_unresolved_inputs == 367
