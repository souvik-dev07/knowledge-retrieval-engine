"""Offline tests for Phase 3 Slice 2 decomposition, KMap discovery, BM25, fallback, hydration, and coverage."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import pytest

from phase2.chunking.service import ContextAwareChunker
from phase2.embedding.admission import admit_document_inputs, load_document_admission_inputs
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase3.contracts import Requirement, Slice2QueryRequest
from phase3.planner import decompose_query, validate_dag
from phase3.retrieval import Slice2Retriever
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext


def _auth(workspace_id: str, principal_id: str = "user-1") -> TrustedAuthContext:
    return TrustedAuthContext(
        principal_id=principal_id,
        authorized_workspace_id=workspace_id,
        access_policy_version="1",
    )


def _publish_pdf(
    pipeline: CombinedBaselinePipeline,
    base_dir: Path,
    *,
    workspace_id: str,
    doc_id: str,
    filename: str,
    md: str,
    blocks: list[dict],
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
        "unresolved": [
            {"target_id": b["id"], "reason": "unverified"}
            for b in blocks
            if b.get("status") in ("unresolved", "excluded")
        ],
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
    readiness = {
        "schema_version": 1,
        "document_id": doc_id,
        "workspace_id": workspace_id,
        "manifest_sha256": m_sha,
        "status": "PARTIAL" if blockers else "READY",
        "records": [
            {
                "input_id": rec["id"],
                "type": rec["type"],
                "admission_tier": tier,
                "status": "cached",
                "payload_sha256": rec["content_sha256"],
                "source_version": source_ver,
            }
            for rec, tier in adm.admitted_pairs
        ],
    }
    (doc_dir / "embedding_readiness.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")
    res = pipeline.publish_document(doc_dir, workspace_id=workspace_id, allow_degraded_lexical=True)
    assert res.status in ("PUBLISHED", "DEGRADED")
    return doc_dir


def _setup_env(tmp_path: Path):
    store_dir = tmp_path / "store"
    commits = PublicationCommitStore(store_dir / "commits.sqlite")
    kmap = KnowledgeMapStore(store_dir / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=store_dir / "bm25")
    boundary = SQLiteWorkspaceBoundaryRepository(store_dir / "boundary.sqlite")
    boundary.create_workspace("WS 1", "user-1", workspace_id="ws_1")
    boundary.create_workspace("WS 2", "user-2", workspace_id="ws_2")
    pipeline = CombinedBaselinePipeline(
        commit_store=commits,
        knowledge_map=kmap,
        lexical_store=lexical,
        embedding_cache_path=store_dir / "titan_cache.sqlite",
    )
    retriever = Slice2Retriever(commits, kmap, lexical, boundary)
    return pipeline, commits, kmap, lexical, boundary, retriever


def test_planner_decomposition_and_dag_cycle_detection() -> None:
    plan = decompose_query("Compare Mistral 7B MMLU score with LLaMA 2 13B MMLU score")
    assert len(plan.requirements) == 3
    assert plan.requirements[0].id == "req-1"
    assert plan.requirements[1].id == "req-2"
    assert plan.requirements[2].kind == "compare"
    assert plan.requirements[2].dependencies == ("req-1", "req-2")
    assert plan.topological_order == ("req-1", "req-2", "req-3")

    cyclic = [
        Requirement(id="req-1", text="a", offset_start=0, offset_end=1, kind="lookup", terms=("a",), dependencies=("req-2",)),
        Requirement(id="req-2", text="b", offset_start=2, offset_end=3, kind="lookup", terms=("b",), dependencies=("req-1",)),
    ]
    with pytest.raises(ValueError, match="Cyclic"):
        validate_dag(cyclic)


def test_progressive_hydration_recovers_split_heading_and_caption_without_unverified(tmp_path: Path) -> None:
    pipeline, _commits, _kmap, _lex, _bnd, retriever = _setup_env(tmp_path)
    md = "# Forecast Uncertainty\n\nStatistical models are imperfect descriptions of reality.\n\nFigure 1: PCE inflation projections."
    _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_1",
        doc_id="fomc",
        filename="fomc.pdf",
        md=md,
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "Forecast Uncertainty", "page": 17, "status": "evidence"},
            {"id": "p1", "type": "paragraph", "content": "Statistical models are imperfect descriptions of reality.", "page": 17, "status": "evidence"},
            {"id": "cap1", "type": "caption", "content": "Figure 1: PCE inflation projections.", "page": 17, "status": "evidence"},
            {"id": "bad1", "type": "image", "content": "Unverified chart note.", "page": 17},
        ],
    )

    # Without hydration: hitting p1 alone misses "Forecast Uncertainty"
    res_no_hyd = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Forecast Uncertainty imperfect descriptions", hydrate_context=False),
    )
    assert res_no_hyd.status == "insufficient_evidence"
    assert res_no_hyd.evidence and not res_no_hyd.claim_evidence

    # With progressive hydration: parent section heading is recovered, unresolved block is never included
    res_hyd = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Forecast Uncertainty imperfect descriptions", hydrate_context=True),
    )
    assert res_hyd.status == "answered"
    combined = " ".join(ev.text for ev in res_hyd.evidence).casefold()
    assert "forecast uncertainty" in combined
    assert "imperfect descriptions" in combined
    assert "unverified chart note" not in combined
    assert all(c.page == 17 for c in res_hyd.citations)


def test_cross_document_comparison_partial_and_hard_scope_isolation(tmp_path: Path) -> None:
    pipeline, _commits, _kmap, _lex, boundary, retriever = _setup_env(tmp_path)
    _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_1",
        doc_id="mistral",
        filename="mistral.pdf",
        md="# Benchmarks\n\nMistral 7B achieves 60.1% on MMLU.",
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "Benchmarks", "page": 4, "status": "evidence"},
            {"id": "p1", "type": "paragraph", "content": "Mistral 7B achieves 60.1% on MMLU.", "page": 4, "status": "evidence"},
        ],
    )
    _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_1",
        doc_id="fomc",
        filename="fomc.pdf",
        md="# Projections\n\nReal GDP median is 2.5 percent in 2024.",
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "Projections", "page": 2, "status": "evidence"},
            {"id": "p1", "type": "paragraph", "content": "Real GDP median is 2.5 percent in 2024.", "page": 2, "status": "evidence"},
        ],
    )
    # Foreign tenant decoy
    _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_2",
        doc_id="foreign_doc",
        filename="foreign.pdf",
        md="# Secret\n\nForeign tenant secret 99.9%.",
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "Secret", "page": 1, "status": "evidence"},
            {"id": "p1", "type": "paragraph", "content": "Foreign tenant secret 99.9%.", "page": 1, "status": "evidence"},
        ],
    )

    # Both excerpts can be attributed without asserting compatible operands.
    res_ok = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Compare Mistral 7B achieves 60.1% with Real GDP median is 2.5"),
    )
    assert res_ok.status == "partial"
    assert res_ok.coverage[-1].reason == "comparison_operand_not_typed"
    assert {e.document_id for e in res_ok.evidence} == {"mistral", "fomc"}

    # One operand missing -> partial
    res_part = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Compare Mistral 7B achieves 60.1% with Quantum Error Rate"),
    )
    assert res_part.status == "partial"
    assert res_part.coverage[0].status == "supported"
    assert res_part.coverage[1].status == "missing"

    # Hard scope blocks mistral -> insufficient_evidence
    res_scoped = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Mistral 7B achieves 60.1%", document_ids=("fomc",)),
    )
    assert res_scoped.status == "insufficient_evidence"

    # Foreign tenant data never leaks
    res_foreign = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Foreign tenant secret 99.9%"),
    )
    assert res_foreign.status == "insufficient_evidence"

    # Tombstone before delivery blocks access
    boundary.record_source_tombstone("ws_1", "mistral", "user-1")
    res_tomb = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="Mistral 7B achieves 60.1%"),
    )
    assert res_tomb.status == "insufficient_evidence"



def _text_document(pipeline, tmp_path, doc, text):
    return _publish_pdf(
        pipeline, tmp_path / "docs", workspace_id="ws_1", doc_id=doc, filename=f"{doc}.pdf",
        md=f"# Findings\n\n{text}",
        blocks=[
            {"id": "head", "type": "heading", "level": 1, "content": "Findings", "page": 1, "status": "evidence"},
            {"id": "body", "type": "paragraph", "content": text, "page": 1, "status": "evidence"},
        ],
    )


def test_planning_reports_unbound_and_unexecuted_requirements():
    plan = decompose_query("pump design; count failures; which heater; quote outlet valve", max_requirements=3)
    assert len(plan.requirements) == 4
    assert [r.planning_reason for r in plan.requirements] == [
        None, "unsupported_execution", "ambiguous_requirement", "requirement_budget_exceeded",
    ]
    assert all(plan.original_query[r.offset_start:r.offset_end] == r.text for r in plan.requirements)
    cmp = decompose_query("Compare A with B", max_requirements=1)
    assert len(cmp.requirements) == 3 and all(r.planning_reason for r in cmp.requirements)


def test_relevance_cannot_establish_an_inference_or_union_of_terms(tmp_path):
    p, _, _, _, _, retriever = _setup_env(tmp_path)
    _text_document(p, tmp_path, "unrelated", "Temperature changes the reading. The coolant valve is open.")
    for phrase in ("Why does the coolant valve change temperature?", "coolant temperature valve reading"):
        result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query=phrase))
        assert result.status == "insufficient_evidence" and result.evidence and not result.claim_evidence


@pytest.mark.parametrize("right, outcome, reason", [
    ("Beta: capacity = 14 kW in 2024.", "answered", None),
    ("Beta: capacity = 14 MW in 2024.", "partial", "incompatible_comparison_operands"),
    ("Beta: capacity = 14 kW in 2025.", "partial", "incompatible_comparison_operands"),
    ("Beta: consumption = 14 kW in 2024.", "partial", "incompatible_comparison_operands"),
])
def test_comparison_checks_same_metric_unit_and_period(tmp_path, right, outcome, reason):
    p, _, _, _, _, retriever = _setup_env(tmp_path)
    left = "Alpha: capacity = 12 kW in 2024"
    _text_document(p, tmp_path, "alpha", left + ".")
    _text_document(p, tmp_path, "beta", right)
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query=f"Compare {left} with {right}"))
    assert result.status == outcome
    assert result.coverage[-1].reason == reason
    assert {c.document_id for c in result.citations} == {"alpha", "beta"}


def test_conflicting_values_for_one_operand_keep_both_attributions(tmp_path):
    p, _, _, _, _, retriever = _setup_env(tmp_path)
    for doc, value in (("first", 12), ("second", 15)):
        _text_document(p, tmp_path, doc, f"Alpha: capacity = {value} kW in 2024.")
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="Alpha: capacity = 12 kW in 2024"))
    assert result.status == "insufficient_evidence"
    assert result.coverage[0].status == "conflicting"
    assert not result.citations
    assert {c.document_id for ev in result.evidence for c in ev.citations} == {"first", "second"}


@pytest.mark.parametrize("change", ["replace", "source_revoke", "workspace_revoke"])
def test_delivery_fences_all_contributors_against_one_authoritative_read(tmp_path, monkeypatch, change):
    p, commits, _, _, boundary, retriever = _setup_env(tmp_path)
    _text_document(p, tmp_path, "alpha", "The first outlet valve is open.")
    _text_document(p, tmp_path, "beta", "The second throttle is closed.")
    atomic = commits.publications_are_current

    def mutate():
        if change == "replace":
            _text_document(p, tmp_path, "alpha", "This replaces the previous outlet passage.")
        elif change == "source_revoke":
            boundary.record_source_tombstone("ws_1", "alpha", "user-1")
        else:
            commits.revoke_workspace("ws_1")

    def change_at_publication_read(workspace, pointers):
        assert {ptr.document_id for ptr in pointers} == {"alpha", "beta"}
        with ThreadPoolExecutor(max_workers=1) as writer:
            writer.submit(mutate).result(timeout=5)
        return atomic(workspace, pointers)

    monkeypatch.setattr(commits, "publications_are_current", change_at_publication_read)
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="first outlet valve; second throttle"))
    assert result.status == "unavailable" and result.reason == "publication_changed"
    assert len(result.coverage) == 2 and not result.evidence and not result.citations


def test_missing_committed_generation_fails_closed(tmp_path):
    p, commits, _, lexical, _, retriever = _setup_env(tmp_path)
    _text_document(p, tmp_path, "alpha", "The first outlet valve is open.")
    ptr = commits.get_pointer("ws_1", "alpha")
    lexical.delete_generation("ws_1", ptr.search_key, ptr.bm25_generation)
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="first outlet valve"))
    assert result.status == "unavailable" and result.reason == "missing_committed_lexical_generation"
    assert not result.citations


def test_context_expansion_charges_shared_budget_and_keeps_page_citations(tmp_path, monkeypatch):
    from phase3.hydration import HydrationBudget
    import phase3.retrieval as implementation

    p, _, _, _, _, retriever = _setup_env(tmp_path)
    _text_document(p, tmp_path, "pipe", "The pump valve opens in spring.")
    monkeypatch.setattr(implementation, "HydrationBudget", lambda deadline: HydrationBudget(deadline, limit=1))
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="Findings pump valve"))
    assert result.telemetry.hydrated_anchors == 1
    assert result.coverage[0].status == "over_budget" and result.evidence and not result.claim_evidence
    monkeypatch.setattr(implementation, "HydrationBudget", HydrationBudget)
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="Findings pump valve"))
    assert result.telemetry.hydrated_anchors == 2
    assert result.status == "answered" and all(c.page == 1 for c in result.citations)


def test_dataset_schema_is_discovery_only(tmp_path):
    from phase2.datasets import DatasetRegistry, JsonlDatasetProvider

    _, commits, kmap, lexical, _, retriever = _setup_env(tmp_path)
    registry = DatasetRegistry(tmp_path / "datasets.sqlite")
    p = CombinedBaselinePipeline(commit_store=commits, knowledge_map=kmap, lexical_store=lexical,
                                 dataset_registry=registry, dataset_provider=JsonlDatasetProvider(registry))
    source = tmp_path / "metrics.csv"
    source.write_text("Period,Revenue\n2024,12\n")
    published = p.publish_dataset(workspace_id="ws_1", document_id="metrics", source_path=source,
                                  artifact_output_root=tmp_path / "artifacts", header_policy="first_row")
    assert published.commit_pointer
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="quote Revenue", document_ids=("metrics",)))
    assert result.coverage[0].reason == "dataset_schema_discovery_only"
    assert not result.evidence and not result.citations


def test_nearby_unbound_caption_cannot_complete_figure_requirement(tmp_path):
    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    text = "The red coolant valve opens when the motor rotates."
    caption = "Figure 7. The coolant valve and motor."
    _publish_pdf(
        pipeline, tmp_path / "docs", workspace_id="ws_1", doc_id="manual", filename="manual.pdf",
        md=f"# Calibration\n\n{text}\n\n{caption}",
        blocks=[
            {"id": "h", "type": "heading", "level": 1, "content": "Calibration", "page": 2},
            {"id": "p", "type": "paragraph", "content": text, "page": 2},
            {"id": "c", "type": "caption", "content": caption, "page": 2},
            {"id": "f", "type": "image", "content": caption, "caption_id": "c", "page": 2},
        ],
    )
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="Figure 7 red coolant valve motor"))
    assert result.status == "insufficient_evidence" and result.evidence and not result.claim_evidence
    assert not {"c", "f"} & {c.block_id for ev in result.evidence for c in ev.citations}


def test_slice2_cites_the_physical_page_of_a_joined_passage(tmp_path):
    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    first = "One page describes the housing. "
    second = "The pump valve opens in spring."
    text = first + second
    _publish_pdf(
        pipeline, tmp_path / "docs", workspace_id="ws_1", doc_id="joined", filename="joined.pdf",
        md=f"# Calibration\n\n{text}",
        blocks=[
            {"id": "h", "type": "heading", "level": 1, "content": "Calibration", "page": 2},
            {"id": "p", "type": "paragraph", "page": 2, "content": text, "source_spans": [
                {"page": 2, "start": 0, "end": len(first)}, {"page": 3, "start": len(first), "end": len(text)},
            ]},
        ],
    )
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="pump valve opens"))
    support, = result.claim_evidence
    citation, = support.citations
    assert support.text == second and support.pages == (3,)
    assert result.evidence[0].pages == (2, 3)
    assert (citation.page, citation.start, citation.end) == (3, len(first), len(text))


def test_returns_a_coverage_row_for_every_clause(tmp_path):
    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    _text_document(pipeline, tmp_path, "pipe", "The outlet valve is open.")
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(
        query="outlet valve; find alpha or find beta; count pumps; quote more evidence", max_requirements=3,
    ))
    assert result.status == "partial"
    assert [c.requirement_id for c in result.coverage] == [r.id for r in result.plan.requirements]
    assert [c.status for c in result.coverage] == ["supported", "ambiguous", "unsupported", "over_budget"]



def test_bare_keyword_needs_a_requirement_but_explicit_quote_can_match(tmp_path):
    p, _, _, _, _, retriever = _setup_env(tmp_path)
    _text_document(p, tmp_path, "alpha", "The first outlet valve is open.")
    broad = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="outlet"))
    assert broad.coverage[0].status == "ambiguous" and broad.evidence and not broad.claim_evidence
    quoted = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="quote outlet"))
    assert quoted.status == "answered" and quoted.citations


def test_natural_question_returns_canonical_evidence_without_claiming_entailment(tmp_path):
    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    body = "The emergency shutoff protects the pump when the coolant level drops."
    _text_document(pipeline, tmp_path, "manual", body)
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="Why is the emergency shutoff important?"))
    assert result.status == "answered"
    assert result.candidate_hits
    assert result.evidence[0].passages[0].text == body
    assert result.evidence[0].citations[0].passage_sha256 == sha256(body.encode()).hexdigest()
    assert result.claim_evidence and result.citations and result.coverage[0].evidence_ids
    # Unrelated question without causal link still returns canonical evidence without claiming entailment
    absent = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="Why does the emergency shutoff overheat?"))
    assert absent.status == "insufficient_evidence"
    assert absent.evidence and not absent.claim_evidence and not absent.citations


def test_candidate_only_evidence_is_withheld_if_its_publication_changes(tmp_path, monkeypatch):
    pipeline, commits, _, _, _, retriever = _setup_env(tmp_path)
    _text_document(pipeline, tmp_path, "manual", "The relief valve prevents overpressure.")
    atomic = commits.publications_are_current

    def revoke_before_delivery(workspace, pointers):
        assert {pointer.document_id for pointer in pointers} == {"manual"}
        commits.mark_deleted(workspace, "manual")
        return atomic(workspace, pointers)

    monkeypatch.setattr(commits, "publications_are_current", revoke_before_delivery)
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="Why use a relief valve?"))
    assert result.status == "unavailable" and result.reason == "publication_changed"
    assert not (result.candidate_hits or result.evidence or result.claim_evidence or result.citations)


@pytest.mark.parametrize("expand", [False, True])
def test_verified_section_context_does_not_resolve_a_natural_language_claim(tmp_path, expand):
    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    _text_document(pipeline, tmp_path, "manual", "The bypass lowers coolant pressure.")
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(
        query="Why do the findings mention the bypass?", hydrate_context=expand,
    ))
    assert result.status == "insufficient_evidence"
    assert result.evidence and not result.claim_evidence
    assert result.telemetry.hydrated_anchors == (2 if expand else 1)
    assert {part.role for part in result.evidence[0].passages} == (
        {"primary", "parent_section"} if expand else {"primary"}
    )


def test_caption_expansion_follows_only_the_verified_relationship(tmp_path):
    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    body = "The coolant bypass lowers intake pressure."
    linked = "Figure 3. The coolant bypass."
    unrelated = "Figure 4. The backup coolant pump."
    _publish_pdf(
        pipeline, tmp_path / "docs", workspace_id="ws_1", doc_id="manual", filename="manual.pdf",
        md=f"# Routing\n\n{body}\n\n{linked}\n\n{unrelated}",
        blocks=[
            {"id": "h", "type": "heading", "level": 1, "content": "Routing", "page": 2},
            {"id": "p", "type": "paragraph", "content": body, "caption_id": "linked", "page": 2},
            {"id": "linked", "type": "caption", "content": linked, "page": 2},
            {"id": "other", "type": "caption", "content": unrelated, "page": 2},
        ],
    )
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="How does the figure show the coolant bypass?"))
    assert result.status == "insufficient_evidence" and not result.claim_evidence
    assert [(part.role, part.text) for part in result.evidence[0].passages] == [
        ("primary", body), ("caption", linked),
    ]
    assert result.telemetry.hydrated_anchors == 2
    assert {citation.block_id for ev in result.evidence for citation in ev.citations} == {"p", "linked"}


def test_retrieval_and_hydration_are_independent_of_claim_verification(tmp_path, monkeypatch):
    import phase3.retrieval as implementation

    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    _text_document(pipeline, tmp_path, "manual", "The coolant bypass is open.")
    _text_document(pipeline, tmp_path, "notice", "A coolant bypass prevents overpressure.")
    request = Slice2QueryRequest(query="quote coolant bypass")
    supported = retriever.execute(_auth("ws_1"), request)
    monkeypatch.setattr(implementation, "verify_claim", lambda *_: None)
    withheld = retriever.execute(_auth("ws_1"), request)
    assert supported.status == "answered" and supported.claim_evidence
    assert withheld.status == "insufficient_evidence" and not withheld.claim_evidence and not withheld.citations
    assert withheld.candidate_hits == supported.candidate_hits
    assert withheld.evidence == supported.evidence


def test_verified_table_rows_hydrate_without_fabricated_offsets_and_reject_unverified_grid(tmp_path: Path) -> None:
    pipeline, _commits, _kmap, _lex, _bnd, retriever = _setup_env(tmp_path)
    md = "# 2024 Tax Table\n\n| At Least | But Less Than | Single |\n|---|---|---|\n| 2,975 | 3,000 | 299 |"
    _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_1",
        doc_id="irs_sample",
        filename="irs_sample.pdf",
        md=md,
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "2024 Tax Table", "page": 3, "status": "evidence"},
            {
                "id": "tbl_verified",
                "type": "table",
                "page": 3,
                "status": "evidence",
                "content": None,
                "headers": ["At Least", "But Less Than", "Single"],
                "rows": [
                    {"row number": 1, "cells": [
                        {"row number": 1, "column number": 1, "page number": 3, "kids": [{"content": "2,975"}]},
                        {"row number": 1, "column number": 2, "page number": 3, "kids": [{"content": "3,000"}]},
                        {"row number": 1, "column number": 3, "page number": 3, "kids": [{"content": "299"}]},
                    ]},
                ],
            },
            {
                "id": "tbl_unverified",
                "type": "table",
                "page": 4,
                "status": "evidence",
                "grid_verified": False,
                "content": None,
                "headers": ["At Least", "But Less Than", "Single"],
                "rows": [["9,999", "10,000", "999"]],
            },
        ],
    )

    res = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="2,975 3,000 299"),
    )
    assert res.evidence, "Verified table hit must survive canonical hydration"
    ev = res.evidence[0]
    assert "2,975" in ev.text and "299" in ev.text
    assert "At Least" in ev.text
    assert ev.passages[0].grid_verified is True
    cit = ev.passages[0].citation
    assert cit.page == 3
    assert cit.start is None and cit.end is None
    assert cit.row_index is not None

    # Unverified grid must never be admitted
    res_unv = retriever.execute(
        _auth("ws_1"),
        Slice2QueryRequest(query="9,999 10,000 999"),
    )
    assert not any("9,999" in e.text for e in res_unv.evidence)


def test_multipage_table_cell_coordinates_and_tamper_rejection(tmp_path: Path) -> None:
    from phase3.hydration import verify_canonical_passage as _valid_passage

    pipeline, _commits, _kmap, _lex, _bnd, retriever = _setup_env(tmp_path)
    md = "# Multi Page Table\n\n| Bracket | Tax |\n|---|---|\n| 2,975 | 299 |\n| 3,000 | 303 |"
    doc_dir = _publish_pdf(
        pipeline,
        tmp_path / "docs",
        workspace_id="ws_1",
        doc_id="mp_table",
        filename="mp_table.pdf",
        md=md,
        blocks=[
            {"id": "h1", "type": "heading", "level": 1, "content": "Multi Page Table", "page": 3, "status": "evidence"},
            {
                "id": "tbl_mp",
                "type": "table",
                "page": 3,
                "status": "evidence",
                "content": None,
                "headers": ["Bracket", "Tax"],
                "rows": [
                    {"row number": 1, "cells": [
                        {"row number": 1, "column number": 1, "page number": 3, "kids": [{"content": "2,975"}]},
                        {"row number": 1, "column number": 2, "page number": 3, "kids": [{"content": "299"}]},
                    ]},
                    {"row number": 2, "cells": [
                        {"row number": 2, "column number": 1, "page number": 4, "kids": [{"content": "3,000"}]},
                        {"row number": 2, "column number": 2, "page number": 4, "kids": [{"content": "303"}]},
                    ]},
                ],
            },
        ],
    )
    canonical = {"mp_table": json.loads((doc_dir / "chunked.json").read_text())["blocks"]}

    res = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="2,975 3,000 303"))
    assert res.evidence
    tbl_ev = next(e for e in res.evidence if e.evidence_id == "tbl_mp")
    assert tbl_ev.pages == (3, 4)
    p1, p2 = tbl_ev.passages[0], tbl_ev.passages[1]
    assert p1.citation.page == 3 and p1.citation.row_index == 1
    assert p1.citation.cell_coordinates == ((1, 1, 3), (1, 2, 3))
    assert p2.citation.page == 4 and p2.citation.row_index == 2
    assert p2.citation.cell_coordinates == ((2, 1, 4), (2, 2, 4))
    assert _valid_passage(p1, canonical)
    assert _valid_passage(p2, canonical)

    # Negative 1: incorrect row_index
    bad_row = p1.model_copy(update={"citation": p1.citation.model_copy(update={"row_index": 2})})
    assert not _valid_passage(bad_row, canonical)

    # Negative 2: altered cell text
    bad_cell = p1.model_copy(update={"text": p1.text.replace("299", "999")})
    assert not _valid_passage(bad_cell, canonical)

    # Negative 3: mismatched page
    bad_page = p2.model_copy(update={"citation": p2.citation.model_copy(update={"page": 3})})
    assert not _valid_passage(bad_page, canonical)

    # Negative 4: fabricated text WITH recomputed passage_sha256
    fake_text = "Headers: Bracket | Tax\nRow 1: 9,999 | 999"
    fake_hash = sha256(fake_text.encode()).hexdigest()
    fabricated = p1.model_copy(
        update={
            "text": fake_text,
            "citation": p1.citation.model_copy(update={"passage_sha256": fake_hash}),
        }
    )
    assert not _valid_passage(fabricated, canonical)
