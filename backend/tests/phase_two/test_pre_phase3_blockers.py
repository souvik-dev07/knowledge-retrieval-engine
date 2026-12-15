"""Regression tests reproducing pre-Phase-3 budget and Knowledge Map blockers."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from aws.payroll import BudgetExceeded, Scope, Usage, UsageLedger
from aws.payroll_persistence import PersistentUsageLedger
from phase1.extraction.attempts import ODLAttemptJournal
from phase2.contracts import CanonicalArtifact
from phase2.embedding.titan import TitanEmbeddingClient, TitanEmbeddingConfig
from phase2.knowledge_map.builder import build_document_map


def test_odl_cumulative_journal_blocks_rotation_across_files(tmp_path: Path) -> None:
    cum_path = tmp_path / "odl_cumulative.sqlite"
    j1 = ODLAttemptJournal(tmp_path / "run1.sqlite", 3, cumulative_path=cum_path, cumulative_limit=3)
    j1.invoke("doc1:v1", lambda: {"ok": 1})
    j1.invoke("doc2:v1", lambda: {"ok": 2})

    # Rotate to a brand new local journal file, sharing the same cumulative ledger
    j2 = ODLAttemptJournal(tmp_path / "run2.sqlite", 3, cumulative_path=cum_path, cumulative_limit=3)
    j2.invoke("doc3:v1", lambda: {"ok": 3})

    with pytest.raises(RuntimeError, match="limit exhausted"):
        j2.invoke("doc4:v1", lambda: {"ok": 4})


def test_usage_ledger_configure_global_after_configure_seeds_existing_spend(tmp_path: Path) -> None:
    ledger_path = tmp_path / "budget.json"
    ledger = PersistentUsageLedger(ledger_path)
    s1 = Scope("ws", "doc1")
    ledger.configure(s1, Usage(calls=2, input_tokens=100, cost_usd=Decimal("0.002")))
    ticket = ledger._reserve(s1, Usage(calls=1, input_tokens=50, cost_usd=Decimal("0.001")))
    ledger._settle(s1, ticket, Usage(calls=1, input_tokens=50, cost_usd=Decimal("0.001")))

    # Configuring global limit after doc1 must seed existing spend (1 call, 50 tokens)
    ledger.configure_global(Usage(calls=2, input_tokens=100, cost_usd=Decimal("0.002")))

    # Reload across restart and verify only 1 call remains globally
    reloaded = PersistentUsageLedger(ledger_path)
    reloaded.configure_global(Usage(calls=2, input_tokens=100, cost_usd=Decimal("0.002")))
    s2 = Scope("ws", "doc2")
    reloaded.configure(s2, Usage(calls=2, input_tokens=100, cost_usd=Decimal("0.002")))
    t2 = reloaded._reserve(s2, Usage(calls=1, input_tokens=50, cost_usd=Decimal("0.001")))
    reloaded._settle(s2, t2, Usage(calls=1, input_tokens=50, cost_usd=Decimal("0.001")))

    with pytest.raises(BudgetExceeded):
        reloaded._reserve(s2, Usage(calls=1, input_tokens=10, cost_usd=Decimal("0.0001")))


def test_titan_embed_enforces_persistent_ledger(tmp_path: Path) -> None:
    class _StubBedrock:
        def invoke_model(self, **_kwargs):
            vec = [1.0] + [0.0] * 1023
            body = json.dumps({"embedding": vec, "inputTextTokenCount": 12}).encode("utf-8")
            return {"body": type("B", (), {"read": lambda _self: body})()}

    ledger_path = tmp_path / "titan_query_budget.json"
    ledger = PersistentUsageLedger(ledger_path)
    ledger.configure_global(Usage(calls=1, input_tokens=100, cost_usd=Decimal("0.01")))
    scope = Scope("ws", "queries")
    ledger.configure(scope, Usage(calls=1, input_tokens=100, cost_usd=Decimal("0.01")))

    client = TitanEmbeddingClient(config=TitanEmbeddingConfig(), bedrock_client=_StubBedrock())
    res = client.embed("hello world", ledger=ledger, scope=scope)
    assert res.input_tokens == 12

    with pytest.raises(BudgetExceeded):
        client.embed("second query", ledger=ledger, scope=scope)


def test_knowledge_map_restores_valid_caption_keyvalue_sidenote_and_blocks_unverified(tmp_path: Path) -> None:
    doc_dir = tmp_path / "doc1"
    doc_dir.mkdir()
    blocks = {
        "h1": {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Intro", "status": "evidence"},
        "cap1": {"id": "cap1", "type": "caption", "page": 1, "content": "Figure 1 caption", "status": "evidence"},
        "kv1": {"id": "kv1", "type": "key_value", "page": 1, "content": "Median: 2.5", "status": "evidence"},
        "sn1": {"id": "sn1", "type": "sidenote", "page": 1, "content": "Side note", "status": "evidence"},
        "bad1": {"id": "bad1", "type": "caption", "page": 2, "content": "Unresolved", "status": "unresolved"},
        "bad2": {"id": "bad2", "type": "table", "page": 2, "content": "Excluded", "status": "excluded"},
    }
    chunked_payload = {
        "schema_version": "2.0",
        "document_id": "doc1",
        "source_version": "src-v1",
        "published_version": "pub-v1",
        "filename": "doc1.pdf",
        "status": "PARTIAL",
        "pages": [
            {"page": 1, "status": "covered", "block_ids": ["h1", "cap1", "kv1", "sn1"]},
            {"page": 2, "status": "covered", "block_ids": ["bad1", "bad2"]},
        ],
        "sections": [],
        "blocks": blocks,
        "chunks": [],
        "typed_evidence_ids": ["cap1", "kv1", "sn1"],
    }
    from hashlib import sha256
    from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
    chunked_bytes = json.dumps(chunked_payload).encode("utf-8")
    (doc_dir / "chunked.json").write_bytes(chunked_bytes)
    (doc_dir / "embedding_inputs.json").write_bytes(
        encode_manifest(build_embedding_inputs(chunked_payload, artifact_sha256=sha256(chunked_bytes).hexdigest(), integrity="chunked.json"))
    )

    doc_map = build_document_map(doc_dir, workspace_id="ws")
    ev_ids = {e.id for e in doc_map.evidence}
    assert {"cap1", "kv1", "sn1"} <= ev_ids
    assert "bad1" not in ev_ids
    assert "bad2" not in ev_ids
