"""Focused regressions for Phase 3 Remediation 3 upgrades."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from aws.payroll import ModelReply, Pricing, Scope, Usage, UsageLedger
from phase1.ingestion.validation import validate_file_bytes
from phase2.embedding.preparation.serializers.evidence import typed_content
from phase2.indexing import BM25LexicalIndexStore, QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.knowledge_map.contracts import ColumnRef, DocumentMap, EvidenceRef, SectionRef, SheetRef
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase2.pipeline.plain_text import publish_plain_text_document
from phase3.contracts import QueryPlan, Requirement
from phase3.discovery import discover_candidates_with_trace
from phase3.kmap_planner import (
    KMapLLMPlan,
    KMapLLMRequirement,
    KMapPlannerConfig,
    build_kmap_projection,
    plan_with_kmap_llm,
    validate_kmap_llm_plan,
)
from phase3.routing import select_requirement_route
from phase3.slice5_retrieval import Slice5Retriever
from phase3.structured_binding import bind_structured_requirement
from phase3.synthesis_contracts import Slice5QueryRequest
from src.api.boundary_adapters import ProductionExecutionEngine
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext


def _doc_map(
    doc_id: str,
    *,
    filename: str | None = None,
    sections: tuple[SectionRef, ...] = (),
    sheets: tuple[SheetRef, ...] = (),
    evidence: tuple[EvidenceRef, ...] = (),
) -> DocumentMap:
    return DocumentMap(
        workspace_id="ws_1",
        document_id=doc_id,
        filename=filename or f"{doc_id}.pdf",
        source_version="sv-1",
        published_version="pv-1",
        kind="dataset" if sheets else "document",
        sections=sections,
        sheets=sheets,
        evidence=evidence,
    )


def test_discovery_retains_full_scope_when_confidence_is_weak(tmp_path: Path):
    commits = PublicationCommitStore(tmp_path / "commits.db")
    knowledge = KnowledgeMapStore(tmp_path / "kmap.db")
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    lexical = BM25LexicalIndexStore()
    pipeline = CombinedBaselinePipeline(
        commit_store=commits,
        knowledge_map=knowledge,
        lexical_store=lexical,
    )
    try:
        for i in range(1, 11):
            doc_dir = tmp_path / "docs" / f"doc_{i:02d}"
            publish_plain_text_document(
                pipeline,
                tmp_path / "txt",
                workspace_id="ws_1",
                document_id=f"doc_{i:02d}",
                filename=f"doc_{i:02d}.txt",
                text=f"Unrelated note {i} about generic table operations.",
            )
        with commits.pinned_workspace_pointers("ws_1") as pointers:
            plan = QueryPlan(
                query_id="q1",
                original_query="How do table retries behave?",
                requirements=(
                    Requirement(
                        id="req-1",
                        text="How do table retries behave?",
                        kind="narrative",
                        offset_start=0,
                        offset_end=28,
                        terms=("table", "retries", "behave"),
                    ),
                ),
                topological_order=("req-1",),
            )
            _eligible, soft_by_req, missing, traces = discover_candidates_with_trace(
                "ws_1", pointers, knowledge, boundary, plan, max_soft_candidates=8,
            )
        assert missing is False
        assert len(soft_by_req["req-1"]) == 10
        assert traces["req-1"].scope_mode == "full_authorized_scope"
        assert traces["req-1"].fallback_reason == "insufficient_metadata_confidence"
    finally:
        commits.close()
        knowledge.close()


def test_adaptive_routing_sends_conceptual_numbers_to_dense_and_codes_to_bm25():
    conceptual_with_digit = Requirement(
        id="req-1",
        text="Why do 3 retry policies behave differently during congestion?",
        kind="narrative",
        offset_start=0,
        offset_end=61,
        terms=("retry", "policies", "behave", "differently", "congestion"),
    )
    assert select_requirement_route(
        conceptual_with_digit, mode="adaptive", dense_available=True, has_pdfs=True, has_datasets=False,
    ).effective_route == "dense"
    assert select_requirement_route(
        conceptual_with_digit, mode="adaptive", dense_available=False, has_pdfs=True, has_datasets=False,
    ).effective_route == "bm25"

    strict_code = Requirement(
        id="req-2",
        text="What is the remediation for ERR-9041?",
        kind="narrative",
        offset_start=0,
        offset_end=37,
        terms=("remediation", "err", "9041"),
    )
    assert select_requirement_route(
        strict_code, mode="adaptive", dense_available=True, has_pdfs=True, has_datasets=False,
    ).effective_route == "bm25"

    mixed_acronym = Requirement(
        id="req-3",
        text="How does SLA enforcement handle failover?",
        kind="narrative",
        offset_start=0,
        offset_end=41,
        terms=("sla", "enforcement", "handle", "failover"),
    )
    assert select_requirement_route(
        mixed_acronym, mode="adaptive", dense_available=True, has_pdfs=True, has_datasets=False,
    ).effective_route == "hybrid_rrf"


def test_standalone_caption_serializes_as_searchable_evidence():
    kind, context, units, reason = typed_content(
        {"id": "fig2", "type": "caption", "content": "Figure 2: Pipeline latency distribution."},
        "doc.pdf",
        None,
    )
    assert kind == "caption"
    assert reason is None
    assert units == ["Figure 2: Pipeline latency distribution."]


def test_structured_binding_leading_group_by_and_schema_queries(tmp_path: Path):
    commits = PublicationCommitStore(tmp_path / "commits.db")
    try:
        ptr = SimpleNamespace(
            kind="dataset",
            document_id="alloc",
            dataset_artifact_id="art-1",
            source_version="sv-1",
            published_version="pv-1",
        )
        doc = SimpleNamespace(
            filename="alloc.csv",
            dataset=SimpleNamespace(artifact_id="art-1",
                capabilities=SimpleNamespace(record_streaming=True, exact_calculations=True)),
            sheets=(
                SheetRef(
                    id="s1",
                    name="alloc",
                    source_sheet=1,
                    coverage="complete",
                    row_count=3,
                    columns=(
                        ColumnRef(id="team", name="team", source_column=1, types=("string",)),
                        ColumnRef(id="hours", name="hours", source_column=2, types=("integer",)),
                    ),
                ),
            ),
            sections=(),
            evidence=(),
        )

        gb_req = Requirement(id="req-1", text="Group by team sum hours in alloc", kind="narrative", offset_start=0, offset_end=32, terms=("group", "team", "sum", "hours", "alloc"))
        gb_plan, gb_err = bind_structured_requirement(gb_req, ((ptr, doc),), commits, hard_scoped=False)
        assert gb_err is None
        assert gb_plan is not None and gb_plan.operation == "group_by"
        assert gb_plan.group_by_columns == ("team",)
        assert gb_plan.target_column == "hours"

        schema_req = Requirement(id="req-2", text="Which columns are in alloc?", kind="lookup", offset_start=0, offset_end=27, terms=("columns", "alloc"))
        sc_plan, sc_err = bind_structured_requirement(schema_req, ((ptr, doc),), commits, hard_scoped=False)
        assert sc_err is None
        assert sc_plan is not None and sc_plan.operation == "schema"
        assert sc_plan.select_columns == ("team", "hours")

        for query in ("In alloc, count rows", "What is the row count in alloc?"):
            count_req = Requirement(id="req-count", text=query, kind="lookup", offset_start=0,
                                    offset_end=len(query), terms=("count", "alloc"))
            count_plan, count_err = bind_structured_requirement(count_req, ((ptr, doc),), commits, hard_scoped=False)
            assert count_err is None
            assert count_plan is not None and count_plan.operation == "count"
            assert count_plan.target_column is None

        narrative = "In alloc, what happened last year?"
        narrative_req = Requirement(id="req-narrative", text=narrative, kind="narrative",
                                    offset_start=0, offset_end=len(narrative), terms=("alloc",))
        assert bind_structured_requirement(narrative_req, ((ptr, doc),), commits, hard_scoped=False) == (None, None)

        # Ambiguous multi-dataset schema question must reject without guessing
        ptr2 = SimpleNamespace(kind="dataset", document_id="costs", dataset_artifact_id="art-2", source_version="sv-1", published_version="pv-1")
        doc2 = SimpleNamespace(
            filename="costs.csv",
            dataset=SimpleNamespace(artifact_id="art-2"),
            sheets=doc.sheets,
            sections=(),
            evidence=(),
        )
        ambig_req = Requirement(id="req-3", text="Which columns are in the csv dataset?", kind="lookup", offset_start=0, offset_end=37, terms=("columns", "csv"))
        amb_plan, amb_err = bind_structured_requirement(ambig_req, ((ptr, doc), (ptr2, doc2)), commits, hard_scoped=False)
        assert amb_plan is None
        assert amb_err in {"ambiguous_structured_source", "structured_source_unavailable"}
    finally:
        commits.close()


def test_raw_log_and_txt_ingestion_boundary_and_retrieval(tmp_path: Path):
    # Upload validation accepts both .txt and .log at Phase 1 boundary, rejecting binary content
    assert validate_file_bytes(b"hello", "app.txt").extension == ".txt"
    assert validate_file_bytes(b"hello", "app.log").extension == ".log"
    with pytest.raises(ValueError, match="Binary content"):
        validate_file_bytes(b"hello\x00world", "app.log")

    # Smallest safe Phase 2 plain-text/log publisher indexes raw .log/.txt cleanly
    commits = PublicationCommitStore(tmp_path / "commits.db")
    knowledge = KnowledgeMapStore(tmp_path / "kmap.db")
    lexical = BM25LexicalIndexStore(path=tmp_path / "bm25")
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("Test WS", "test_user", workspace_id="ws_1")
    pipeline = CombinedBaselinePipeline(commit_store=commits, knowledge_map=knowledge, lexical_store=lexical)
    try:
        log_body = "\n".join([
            "2026-12-17T10:00:01Z auth-svc. For ERR-7731, the operator must rotate the signing key.",
            "2026-12-17T10:00:02Z auth-svc. For ERR-7732, the operator must backoff 5 seconds.",
        ])
        publish_plain_text_document(
            pipeline,
            tmp_path / "raw",
            workspace_id="ws_1",
            document_id="auth_log",
            filename="auth.log",
            text=log_body,
        )
        retriever = Slice5Retriever(commits, knowledge, lexical, boundary)
        res = retriever.execute(
            TrustedAuthContext(
                authorized_workspace_id="ws_1",
                principal_id="test_user",
                access_policy_version="v1",
            ),
            Slice5QueryRequest(query="What should the operator do for ERR-7731?"),
        )
        assert res.status == "answered", res.rendered_answer
        assert "rotate the signing key" in res.rendered_answer
        assert "backoff" not in res.rendered_answer

        publish_plain_text_document(
            pipeline, tmp_path / "labelled", workspace_id="ws_1",
            document_id="labelled_log", filename="labelled.log",
            text="2026-12-17T10:00:01Z ERROR svc ERR-8801: Failure. Action: Restart proxy.\n"
                 "2026-12-17T10:00:02Z ERROR svc ERR-8802: Failure. Action: Wait 60 seconds.\n"
                 "2026-12-17T10:00:03Z ERROR svc ERR-8803: Failure alongside ERR-8804. Action: Reset.",
        )
        auth = TrustedAuthContext(authorized_workspace_id="ws_1", principal_id="test_user", access_policy_version="v1")
        # A separate retriever sees the newly committed publication.
        labelled = Slice5Retriever(commits, knowledge, lexical, boundary)
        exact = labelled.execute(auth, Slice5QueryRequest(query="What action is required for ERR-8801?"))
        assert exact.status == "answered"
        assert "Restart proxy" in exact.rendered_answer
        assert "Wait 60 seconds" not in exact.rendered_answer
        assert {c.line_start for c in exact.citations} == {1}
        ambiguous = labelled.execute(auth, Slice5QueryRequest(query="What action is required for ERR-8803?"))
        assert ambiguous.status != "answered"
    finally:
        commits.close()
        knowledge.close()


def test_kmap_llm_planner_disabled_by_default_and_validates_contracts(tmp_path: Path):
    commits = PublicationCommitStore(tmp_path / "commits.db")
    knowledge = KnowledgeMapStore(tmp_path / "kmap.db")
    lexical = BM25LexicalIndexStore()
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    pipeline = CombinedBaselinePipeline(commit_store=commits, knowledge_map=knowledge, lexical_store=lexical)
    try:
        publish_plain_text_document(
            pipeline, tmp_path / "raw", workspace_id="ws_1", document_id="guide", filename="guide.txt",
            text="ERR-4012 requires cache flush.",
        )
        with commits.pinned_workspace_pointers("ws_1") as pointers:
            proj = build_kmap_projection("ws_1", pointers, knowledge, boundary)
        disabled = plan_with_kmap_llm("What does ERR-4012 require?", proj)
        assert disabled.status == "disabled"
        assert disabled.plan is None

        # Rejects unauthorized document IDs
        bad_plan = KMapLLMPlan(
            requirements=(
                KMapLLMRequirement(id="req-1", text="Leak", source_ids=("foreign_doc",), route="bm25"),
            )
        )
        with pytest.raises(ValueError, match="unauthorized_or_unknown_source"):
            validate_kmap_llm_plan(bad_plan, proj)

        class _StubModel:
            pricing = Pricing(input_per_million=Decimal("1"), output_per_million=Decimal("2"))

            def __init__(self) -> None:
                self.calls = 0

            def count_input_upper_bound(self, request: object) -> int:
                return max(1, len(str(request)) // 4)

            def generate(self, _prompt: str, *, max_output_tokens: int = 256) -> ModelReply:
                self.calls += 1
                return ModelReply(
                    text=json.dumps({
                        "requirements": [
                            {"id": "req-1", "text": "What does ERR-4012 require?", "source_ids": ["guide"], "route": "bm25"}
                        ]
                    }),
                    input_tokens=20,
                    output_tokens=15,
                )

        model = _StubModel()
        ledger = UsageLedger()
        scope = Scope(workspace_id="ws_1", job_id="q1")
        ledger.configure(scope, Usage(calls=2, input_tokens=500, output_tokens=500, cost_usd=Decimal("0.05")))
        attempt = plan_with_kmap_llm(
            "What does ERR-4012 require?",
            proj,
            config=KMapPlannerConfig(enabled=True),
            model=model,
            ledger=ledger,
            scope=scope,
        )
        assert attempt.status == "ok", attempt.reason
        assert model.calls == 1
        assert attempt.status == "ok"
        assert attempt.plan is not None and attempt.plan.requirements[0].source_ids == ("guide",)
    finally:
        commits.close()
        knowledge.close()


def test_production_execution_engine_routes_to_slice5_when_configured(tmp_path: Path):
    commits = PublicationCommitStore(tmp_path / "commits.db")
    knowledge = KnowledgeMapStore(tmp_path / "kmap.db")
    lexical = BM25LexicalIndexStore(path=tmp_path / "bm25")
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("API WS", "api_boundary", workspace_id="ws_1")
    pipeline = CombinedBaselinePipeline(commit_store=commits, knowledge_map=knowledge, lexical_store=lexical)
    try:
        publish_plain_text_document(
            pipeline, tmp_path / "raw", workspace_id="ws_1", document_id="runbook", filename="runbook.txt",
            text="For ERR-5510, the operator must restart the ingress proxy.",
        )
        retriever = Slice5Retriever(commits, knowledge, lexical, boundary)
        engine = ProductionExecutionEngine(slice5_retriever=retriever)
        outcome = engine.execute_query(
            "ws_1",
            "What should be done for ERR-5510?",
            auth_context=TrustedAuthContext(
                authorized_workspace_id="ws_1",
                principal_id="api_boundary",
                access_policy_version="v1",
            ),
        )
        assert outcome.status == "SUCCESS"
        assert "restart the ingress proxy" in outcome.answer
        assert len(outcome.citations) >= 1
        assert outcome.citations[0].source_id == "runbook"
    finally:
        commits.close()
        knowledge.close()
