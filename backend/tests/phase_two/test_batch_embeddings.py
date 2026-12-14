import io
import json
import shutil
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest
from aws.payroll import Usage
from phase2.embedding import (
    ApprovedInputGate,
    EmbeddingCache,
    EvidenceRejectionSet,
    TITAN_V2_DIMENSIONS,
    TitanEmbeddingClient,
    TitanEmbeddingConfig,
    embed_document,
    embed_workspace,
)

from phase2.chunking.service import ContextAwareChunker
from phase2.embedding.contracts import ApprovedApprovalRecord
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "docs" / "reviews" / "2026-12-10-titan-v2-approved-inputs.json"

_DOC_BUDGET = Usage(calls=50, input_tokens=50_000, output_tokens=0, cost_usd=Decimal("0.01"))


def _make_doc_dir(
    doc_dir: Path,
    *,
    doc_id: str,
    blocks: list[dict],
    md: str,
    source_version: str = "sv-1",
    published_version: str = "pv-1",
    rejections: list[dict] | None = None,
) -> Path:
    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / "repaired.md").write_text(md, encoding="utf-8")
    blocks_payload = {
        "document_id": doc_id,
        "filename": f"{doc_id}.pdf",
        "source_version": source_version,
        "published_version": published_version,
        "publication_schema": 2,
        "document_status": "COMPLETE",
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
    (doc_dir / "embedding_inputs.json").write_bytes(emb_bytes)
    if rejections is not None:
        (doc_dir / "evidence_rejections.json").write_text(
            json.dumps({"rejections": rejections}), encoding="utf-8"
        )
    return doc_dir


def _make_simple_doc(doc_dir: Path, doc_id: str, count: int = 1, *, heading: str = "Summary") -> Path:
    blocks = [{"id": "h1", "type": "heading", "level": 1, "content": heading, "page": 1}]
    parts = [f"# {heading}"]
    for i in range(count):
        if i > 0:
            blocks.append({"id": f"sh{i}", "type": "heading", "level": 2, "content": f"Section {i}", "page": 1})
            parts.append(f"## Section {i}")
        body = f"Synthetic verified paragraph {i} for {doc_id} with enough detail for admission."
        blocks.append({"id": f"p{i}", "type": "paragraph", "content": body, "page": 1})
        parts.append(body)
    return _make_doc_dir(doc_dir, doc_id=doc_id, blocks=blocks, md="\n\n".join(parts) + "\n")


class _FakeInvokeModel:
    def __init__(self, handler):
        self._handler = handler
        self.calls = 0

    def invoke_model(self, *, modelId, contentType, accept, body):
        self.calls += 1
        return self._handler(self.calls, json.loads(body))


def _ok_body(tokens=25):
    vec = [1.0] + [0.0] * (TITAN_V2_DIMENSIONS - 1)
    return {"body": io.BytesIO(json.dumps({"embedding": vec, "inputTextTokenCount": tokens}).encode())}


def test_version_bound_rejections_blocked_without_manifest_and_unblocked_on_version_change(tmp_path):
    # Without gate, all 3 previously rejected inputs in MANIFEST must still be rejected via version-bound metadata
    manifest_data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    excluded = manifest_data["excluded_failed_inputs"]
    rejected_ids = {row["input_id"] for row in excluded}
    assert len(rejected_ids) == 3

    ws_dir = tmp_path / "ws"
    target_id = "embed-37a2de3b148235fbbf0a45ad2eaa08341a5e981272512438004cf4a12cb3e7ee"
    nfra_dir = _make_simple_doc(ws_dir / "2022050694-NFRA-Annual-Report", "2022050694-NFRA-Annual-Report", count=3)
    nfra_emb = json.loads((nfra_dir / "embedding_inputs.json").read_text(encoding="utf-8"))
    for idx, exc in enumerate(excluded):
        nfra_emb["inputs"][idx]["id"] = exc["input_id"]
        nfra_emb["inputs"][idx]["source"]["source_version"] = "sv-1"
    (nfra_dir / "embedding_inputs.json").write_text(json.dumps(nfra_emb), encoding="utf-8")
    (nfra_dir / "evidence_rejections.json").write_text(
        json.dumps({
            "rejections": [
                {
                    "input_id": exc["input_id"],
                    "source_version": "sv-1",
                    "published_version": "pv-1",
                    "reason": exc.get("reason", "rejected_by_review"),
                }
                for exc in excluded
            ]
        }),
        encoding="utf-8",
    )

    rep_no_gate = embed_workspace(ws_dir, workspace_id="qualification", gate=None, execute=False)
    admitted_ids = {rec.input_id for doc in rep_no_gate.documents for rec in doc.records}
    assert not (rejected_ids & admitted_ids)

    # Version change invalidates stale rejection metadata for the updated input
    dst = tmp_path / "nfra-updated"
    shutil.copytree(nfra_dir, dst)
    emb_path = dst / "embedding_inputs.json"
    emb_data = json.loads(emb_path.read_text(encoding="utf-8"))
    for row in emb_data["inputs"]:
        if row["id"] == target_id:
            row["source"]["source_version"] = "updated-source-v2"
    emb_path.write_text(json.dumps(emb_data), encoding="utf-8")

    res_updated = embed_document(dst, workspace_id="ws-updated", gate=None, execute=False)
    assert any(r.input_id == target_id for r in res_updated.records)


def test_corrupted_inherited_headings_sanitized_and_hashes_recomputed(tmp_path):
    # Inherited garbled KrutiDev heading on clean descendants
    nfra_dir = _make_simple_doc(
        tmp_path / "2022050694-NFRA-Annual-Report",
        "2022050694-NFRA-Annual-Report",
        count=1,
        heading="fjiksVZ lk/kkj.k",
    )
    nfra_res = embed_document(nfra_dir, workspace_id="ws", gate=None, execute=False)
    assert nfra_res.auto_admitted_count > 0
    inputs = json.loads((nfra_dir / "embedding_inputs.json").read_text())["inputs"]
    for rec in nfra_res.records:
        cache_item = next(r for r in inputs if r["id"] == rec.input_id)
        if "fjiksVZ" in cache_item["text"]:
            # Sanitized payload_sha256 differs from preserved original_content_sha256
            assert rec.original_content_sha256 == cache_item["content_sha256"]
            assert rec.payload_sha256 != rec.original_content_sha256
            assert rec.sanitized is True


def test_unseen_document_with_real_source_provenance_without_manual_manifest(tmp_path):
    dst = _make_simple_doc(tmp_path / "2501.09166v1", "2501.09166v1", count=25)

    cache_path = tmp_path / "vectors.json"
    readiness_dir = tmp_path / "readiness"
    c = TitanEmbeddingClient(_FakeInvokeModel(lambda _c, _b: _ok_body(30)), config=TitanEmbeddingConfig(min_interval_s=0.0))
    res = embed_document(
        dst, workspace_id="ws-unseen", gate=None, execute=True, client=c,
        cache=EmbeddingCache(), cache_path=cache_path, doc_budget=_DOC_BUDGET, readiness_dir=readiness_dir,
    )
    assert res.source_verified_count == 0
    assert res.auto_admitted_count == 25
    assert res.rejected_count == 0
    assert res.genuine_unresolved_count == 0
    assert res.readiness_status == "READY"
    assert cache_path.exists()
    assert (readiness_dir / "2501.09166v1" / "embedding_readiness.json").exists()
    assert (readiness_dir / "2501.09166v1" / "embedding_payloads.json").exists()


def test_durable_persistence_required_before_provider_calls(tmp_path, monkeypatch):
    survay_dir = _make_simple_doc(tmp_path / "survay", "survay", count=1)
    readiness_dir = tmp_path / "readiness"
    fake = _FakeInvokeModel(lambda _c, _b: _ok_body(20))
    c = TitanEmbeddingClient(fake, config=TitanEmbeddingConfig(min_interval_s=0.0))

    # Missing cache_path must fail BEFORE any provider call
    with pytest.raises(ValueError, match="cache_path is required"):
        embed_document(
            survay_dir, workspace_id="ws-nopersist", gate=None, execute=True,
            client=c, cache=EmbeddingCache(), cache_path=None, doc_budget=_DOC_BUDGET, readiness_dir=readiness_dir,
        )
    assert fake.calls == 0
    assert not (readiness_dir / "survay" / "embedding_readiness.json").exists()

    # Interrupted cache.save blocks readiness publication
    def fail_save(_self, _path):
        raise OSError("disk full")

    monkeypatch.setattr(EmbeddingCache, "save", fail_save)
    with pytest.raises(OSError, match="disk full"):
        embed_document(
            survay_dir, workspace_id="ws-fail", gate=None, execute=True,
            client=c, cache=EmbeddingCache(), cache_path=tmp_path / "c.json", doc_budget=_DOC_BUDGET, readiness_dir=readiness_dir,
        )
    assert not (readiness_dir / "survay" / "embedding_readiness.json").exists()


def test_stale_approvals_strict_manual_gate_and_partial_recovery(tmp_path):
    ws_dir = tmp_path / "ws"
    sample_dir = _make_simple_doc(ws_dir / "sample", "sample", count=1)
    doc_dir = _make_simple_doc(ws_dir / "1706.03762v7", "1706.03762v7", count=3)
    big_dir = _make_simple_doc(ws_dir / "big", "big", count=1015)

    def _pin_doc(d: Path, doc_name: str) -> dict[str, ApprovedApprovalRecord]:
        raw = d / "embedding_inputs.json"
        msha = sha256(raw.read_bytes()).hexdigest()
        data = json.loads(raw.read_text(encoding="utf-8"))
        return {
            r["id"]: ApprovedApprovalRecord(
                doc_name, r["id"], r["type"], r["content_sha256"],
                r["source"]["source_version"], r["source"]["published_version"], msha,
            )
            for r in data["inputs"]
        }

    approved = {**_pin_doc(sample_dir, "sample"), **_pin_doc(doc_dir, "1706.03762v7")}
    # Pad to 15 approved pins using first 11 items from big_dir, leaving >1000 pending_review
    big_pins = list(_pin_doc(big_dir, "big").items())[:11]
    approved.update(dict(big_pins))
    gate = ApprovedInputGate(approved_by_id=approved, rejections=EvidenceRejectionSet.empty())
    sample_id = next(iter(r.input_id for r in gate.approved_by_id.values() if r.document == "sample"))

    for field, val, match in (
        ("published_version", "stale-pub", "stale_published_version_approval"),
        ("source_version", "stale-src", "stale_source_version_approval"),
        ("content_sha256", "0" * 64, "stale_content_approval"),
        ("manifest_sha256", "0" * 64, "stale_manifest_approval"),
    ):
        stale_gate = ApprovedInputGate(
            approved_by_id={sample_id: replace(gate.approved_by_id[sample_id], **{field: val})},
            rejections=gate.rejections,
        )
        with pytest.raises(ValueError, match=match):
            embed_document(sample_dir, workspace_id="ws", gate=stale_gate, execute=False)

    # Strict manual gating keeps unpinned eligible inputs in pending_review
    rep_manual = embed_workspace(
        ws_dir, workspace_id="qualification", gate=gate, require_manual_gate=True, execute=False,
    )
    assert rep_manual.source_verified_inputs == 15
    assert rep_manual.auto_admitted_inputs == 0
    assert rep_manual.pending_review_inputs > 1000

    # Partial failure recovery
    cache = EmbeddingCache()
    cache_path = tmp_path / "resume.json"
    c1 = TitanEmbeddingClient(
        _FakeInvokeModel(lambda call, _b: {"body": io.BytesIO(b"bad")} if call == 2 else _ok_body(30)),
        config=TitanEmbeddingConfig(min_interval_s=0.0),
    )
    r1 = embed_document(
        doc_dir, workspace_id="ws-rec", gate=gate, require_manual_gate=True, execute=True,
        client=c1, cache=cache, cache_path=cache_path, doc_budget=_DOC_BUDGET, readiness_dir=tmp_path,
    )
    assert r1.embedded_count == 2
    assert r1.failed_count == 1
    assert r1.readiness_status == "PARTIAL"

    c2 = TitanEmbeddingClient(_FakeInvokeModel(lambda _c, _b: _ok_body(30)), config=TitanEmbeddingConfig(min_interval_s=0.0))
    r2 = embed_document(
        doc_dir, workspace_id="ws-rec", gate=gate, require_manual_gate=True, execute=True,
        client=c2, cache=EmbeddingCache.load(cache_path), cache_path=cache_path, doc_budget=_DOC_BUDGET, readiness_dir=tmp_path,
    )
    assert r2.cached_count == 2
    assert r2.embedded_count == 1
    assert r2.calls_attempted == 1


def test_rejected_evidence_prevents_ready_status(tmp_path):
    # Rejected table -> cannot reach READY even if all admitted inputs embed
    doc_dir = _make_simple_doc(tmp_path / "2203.14263v1", "2203.14263v1", count=2)
    emb = json.loads((doc_dir / "embedding_inputs.json").read_text(encoding="utf-8"))
    rej = emb["inputs"][1]
    (doc_dir / "evidence_rejections.json").write_text(
        json.dumps({
            "rejections": [{
                "input_id": rej["id"],
                "source_version": rej["source"]["source_version"],
                "published_version": rej["source"]["published_version"],
                "reason": "policy_sparse_table",
            }]
        }),
        encoding="utf-8",
    )
    c = TitanEmbeddingClient(_FakeInvokeModel(lambda _c, _b: _ok_body(20)), config=TitanEmbeddingConfig(min_interval_s=0.0))
    res = embed_document(
        doc_dir, workspace_id="ws-part", gate=None, execute=True,
        client=c, cache=EmbeddingCache(), cache_path=tmp_path / "c.json",
        doc_budget=Usage(calls=200, input_tokens=200_000, output_tokens=0, cost_usd=Decimal("0.05")),
        readiness_dir=tmp_path / "r",
    )
    assert res.rejected_count > 0
    assert res.readiness_status == "PARTIAL"


def test_workspace_readiness_reflects_partial_and_not_ready_documents(tmp_path):
    # Direct service-level verification: partial failure yields PARTIAL, total failure yields NOT_READY
    ws_dir = tmp_path / "ws"
    _make_simple_doc(ws_dir / "survay", "survay", count=1)
    fail_client = TitanEmbeddingClient(
        _FakeInvokeModel(lambda _c, _b: {"body": io.BytesIO(b"bad")}),
        config=TitanEmbeddingConfig(min_interval_s=0.0),
    )
    ws_budget = Usage(calls=50, input_tokens=50_000, output_tokens=0, cost_usd=Decimal("0.01"))
    rep = embed_workspace(
        ws_dir, workspace_id="ws-fail", gate=None, execute=True,
        client=fail_client, cache=EmbeddingCache(), cache_path=tmp_path / "c.json",
        workspace_budget=ws_budget, doc_budget=_DOC_BUDGET, readiness_dir=tmp_path / "r",
    )
    assert rep.executed is True
    assert rep.not_ready_documents == 1
    assert rep.documents[0].failed_count == 1
    assert rep.documents[0].readiness_status == "NOT_READY"


def test_manual_approval_cannot_override_generic_admission_policy():
    from phase2.embedding.admission import admit_document_inputs
    from phase2.embedding.contracts import ApprovedApprovalRecord

    text = "Broken \ufffd narrative."
    digest = sha256(text.encode()).hexdigest()
    record = {
        "id": "approved", "type": "narrative", "text": text, "content_sha256": digest,
        "source": {"source_version": "source", "published_version": "publication"},
    }
    pin = ApprovedApprovalRecord("document", "approved", "narrative", digest, "source", "publication", "manifest")
    result = admit_document_inputs(
        "document", "manifest", [record], [], require_manual_gate=True,
        gate=ApprovedInputGate(approved_by_id={"approved": pin}, rejections=EvidenceRejectionSet.empty()),
    )
    assert result.admitted_pairs == []
    assert result.rejection_reasons == {"policy_replacement_char": 1}
