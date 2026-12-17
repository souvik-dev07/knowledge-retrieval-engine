"""Phase 3 Slice 6 qualification with isolated source judgments and measured retrieval."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from uuid import uuid4

from phase1.audit.pricing import lookup_rate
from phase1.extraction.offline_pdf import extract_positioned_pdf
from phase2.chunking.service import ContextAwareChunker
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.embedding.titan import TITAN_V2_MODEL_ID
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase3.embedding_seam import SavedVectorQueryEmbedder
from phase3.slice5_retrieval import DEFAULT_SHARED_QUERY_BUDGET, Slice5Retriever
from phase3.structured_contracts import ArithmeticPlan, ColumnPredicate, SortKey, StructuredPlan
from phase3.structured_executor import execute_arithmetic_plan, execute_dataset_plan, execute_pdf_grid_plan
from phase3.synthesis_contracts import Slice5QueryRequest
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext
from scripts.benchmark_phase3_slice3 import ROUTES, WORKSPACE, dense_replay_workspace
from scripts.qualify_phase3_slice4 import FROZEN_BENCHMARK_SHA256, frozen_cases
from scripts.qualify_phase3_slice5 import PresentationFixture
from scripts.slice6_scoring import (
    candidate_source_pages, normalized, rank_result, read_csv_rows, read_pdf_pages, score_answer, summarize, wire,
)
from phase2.embedding.admission import admit_document_inputs, load_document_admission_inputs
from token_count import proven_token_upper_bound

BLIND_SHA256 = "65a5ad685b0ad480c9bb87438cf9464722b5cc23fa735e1822e2478060d550d0"
LEGACY_FIXTURE_SHA256 = "e25dc36d407a2b9eb7f93c2ab817cd8228895b683d803d851fe7bfc2a38e08ae"
FROZEN_ANSWER_ORACLES_SHA256 = "8911d97af4038d49ddb7673367072044ecc0c02f1260536c7a768c1385bd7c0a"
DEFAULT_FROZEN_ORACLES_PATH = (
    Path(__file__).resolve().parents[2] / "docs/reviews/fixtures/2026-12-17-phase3-frozen-answer-oracles.json"
)


def _auth(workspace_id: str, principal_id: str = "qual-owner") -> TrustedAuthContext:
    return TrustedAuthContext(
        principal_id=principal_id,
        authorized_workspace_id=workspace_id,
        access_policy_version="v1",
    )


def _corpus_specs() -> list[dict]:
    return [
        {
            "doc_id": "app_logs",
            "workspace_id": "ws_qual",
            "filename": "app_logs.pdf",
            "md": (
                "# Gateway Error Logs\n\n"
                "ERR-4012: Upstream TLS handshake timeout on gateway-east. Do NOT retry ERR-4012 automatically.\n\n"
                "ERR-4021: Downstream auth token expired on gateway-west. Refresh token before retry."
            ),
            "blocks": [
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Gateway Error Logs", "status": "evidence"},
                {
                    "id": "p1",
                    "type": "paragraph",
                    "page": 1,
                    "content": "ERR-4012: Upstream TLS handshake timeout on gateway-east. Do NOT retry ERR-4012 automatically.",
                    "status": "evidence",
                },
                {
                    "id": "p2",
                    "type": "paragraph",
                    "page": 1,
                    "content": "ERR-4021: Downstream auth token expired on gateway-west. Refresh token before retry.",
                    "status": "evidence",
                },
                {"id": "img1", "type": "image", "page": 2, "content": "Unverified stack trace screenshot.", "status": "unresolved"},
            ],
        },
        {
            "doc_id": "tech_spec",
            "workspace_id": "ws_qual",
            "filename": "tech_spec.pdf",
            "md": (
                "# Service Architecture\n\n"
                "SVC-ALPHA-1 never caches bearer tokens in local memory.\n\n"
                "SVC-ALPHA-2 timeout is 500ms under default configuration.\n\n"
                "Formula 1: P99_ms = base_ms + 2 * jitter_ms.\n\n"
                "Figure 2: Circuit breaker state transitions."
            ),
            "blocks": [
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Service Architecture", "status": "evidence"},
                {"id": "p1", "type": "paragraph", "page": 1, "content": "SVC-ALPHA-1 never caches bearer tokens in local memory.", "status": "evidence"},
                {"id": "p2", "type": "paragraph", "page": 1, "content": "SVC-ALPHA-2 timeout is 500ms under default configuration.", "status": "evidence"},
                {"id": "f1", "type": "formula", "page": 2, "content": "Formula 1: P99_ms = base_ms + 2 * jitter_ms.", "status": "evidence"},
                {"id": "fig2", "type": "caption", "page": 2, "content": "Figure 2: Circuit breaker state transitions.", "status": "evidence"},
            ],
        },
        {
            "doc_id": "ops_runbook",
            "workspace_id": "ws_qual",
            "filename": "ops_runbook.pdf",
            "md": (
                "# Operations Runbook\n\n"
                "SVC-ALPHA-2 timeout is 250ms in production override.\n\n"
                "| Tier | MaxLatencyMs | ErrorBudgetPct |\n|---|---|---|\n| gold | 100 | 0.1 |\n\n"
                "| Tier | MaxLatencyMs | ErrorBudgetPct |\n|---|---|---|\n| silver | 250 | 0.5 |"
            ),
            "blocks": [
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Operations Runbook", "status": "evidence"},
                {"id": "p1", "type": "paragraph", "page": 1, "content": "SVC-ALPHA-2 timeout is 250ms in production override.", "status": "evidence"},
                {
                    "id": "t_sla_p1",
                    "type": "table",
                    "page": 1,
                    "status": "evidence",
                    "grid_verified": True,
                    "headers": ["Tier", "MaxLatencyMs", "ErrorBudgetPct"],
                    "rows": [
                        {
                            "row number": 1,
                            "cells": [
                                {"text": "gold", "row number": 1, "column number": 1, "page number": 1},
                                {"text": "100", "row number": 1, "column number": 2, "page number": 1},
                                {"text": "0.1%", "row number": 1, "column number": 3, "page number": 1},
                            ],
                        }
                    ],
                },
                {
                    "id": "t_sla_p2",
                    "type": "table",
                    "page": 2,
                    "status": "evidence",
                    "grid_verified": True,
                    "headers": ["Tier", "MaxLatencyMs", "ErrorBudgetPct"],
                    "rows": [
                        {
                            "row number": 2,
                            "cells": [
                                {"text": "silver", "row number": 2, "column number": 1, "page number": 2},
                                {"text": "250", "row number": 2, "column number": 2, "page number": 2},
                                {"text": "0.5%", "row number": 2, "column number": 3, "page number": 2},
                            ],
                        }
                    ],
                },
                {
                    "id": "t_unverified",
                    "type": "table",
                    "page": 3,
                    "status": "evidence",
                    "grid_verified": False,
                    "headers": ["Tier", "MaxLatencyMs"],
                    "rows": [["bronze", "999"]],
                },
            ],
        },
        {
            "doc_id": "foreign_decoy",
            "workspace_id": "ws_foreign",
            "filename": "foreign_decoy.pdf",
            "md": "# Foreign\n\nERR-4012 foreign tenant secret timeout.",
            "blocks": [
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Foreign", "status": "evidence"},
                {"id": "p1", "type": "paragraph", "page": 1, "content": "ERR-4012 foreign tenant secret timeout.", "status": "evidence"},
            ],
        },
    ]


def _csv_specs() -> dict[str, str]:
    return {
        "incidents": (
            "IncidentId,Service,ErrorCode,DurationMs,Retries\n"
            "INC-1,gateway-east,4012,120,0\n"
            "INC-2,gateway-east,4012,180,0\n"
            "INC-3,gateway-west,4021,40,1\n"
            "INC-4,gateway-west,4021,60,2\n"
        ),
        "service_sla": (
            "Service,BudgetMs\n"
            "gateway-east,100\n"
            "gateway-west,80\n"
        ),
    }


def _unseen_cases() -> list[dict]:
    return [
        {
            "case_id": "S01", "category": "logs_collision", "doc_type": "pdf",
            "query": "Upstream TLS handshake timeout on gateway-east",
            "expected_docs": ["app_logs"], "expected_substr": "Upstream TLS handshake timeout",
            "answerable": True, "kind": "lookup",
        },
        {
            "case_id": "S02", "category": "logs_collision", "doc_type": "pdf",
            "query": "Downstream auth token expired on gateway-west",
            "expected_docs": ["app_logs"], "expected_substr": "Downstream auth token expired",
            "answerable": True, "kind": "lookup",
        },
        {
            "case_id": "S03", "category": "negation", "doc_type": "pdf",
            "query": "quote Do NOT retry ERR-4012 automatically",
            "expected_docs": ["app_logs"], "expected_substr": "Do NOT retry ERR-4012",
            "answerable": True, "kind": "lookup",
        },
        {
            "case_id": "S04", "category": "unanswerable", "doc_type": "pdf",
            "query": "Unverified stack trace screenshot",
            "expected_docs": [], "expected_substr": None,
            "answerable": False, "kind": "unanswerable",
        },
        {
            "case_id": "S05", "category": "tech_identifier", "doc_type": "pdf",
            "query": "SVC-ALPHA-1 never caches bearer tokens",
            "expected_docs": ["tech_spec"], "expected_substr": "never caches bearer tokens",
            "answerable": True, "kind": "lookup",
        },
        {
            "case_id": "S06", "category": "formula_figure", "doc_type": "pdf",
            "query": "Formula 1: P99_ms = base_ms + 2 * jitter_ms",
            "expected_docs": ["tech_spec"], "expected_substr": "P99_ms",
            "answerable": True, "kind": "lookup",
        },
        {
            "case_id": "S07", "category": "formula_figure", "doc_type": "pdf",
            "query": "Figure 2: Circuit breaker state transitions",
            "expected_docs": ["tech_spec"], "expected_substr": "Circuit breaker",
            "answerable": True, "kind": "lookup",
        },
        {
            "case_id": "S08", "category": "contradiction", "doc_type": "pdf",
            "query": "SVC-ALPHA-2 timeout is 500ms",
            "expected_docs": ["tech_spec"], "expected_substr": "500ms",
            "answerable": True, "kind": "lookup",
        },
        {
            "case_id": "S09", "category": "pdf_table", "doc_type": "pdf", "direct_structured": True,
            "query": "Sum MaxLatencyMs in ops_runbook table",
            "expected_docs": ["ops_runbook"], "expected_substr": "350",
            "structured_plans": {
                "req-1": StructuredPlan(
                    plan_id="s09", source_kind="pdf_table", document_id="ops_runbook",
                    block_id="t_sla_p1", continuation_block_ids=("t_sla_p2",),
                    operation="sum", target_column="MaxLatencyMs",
                )
            },
            "answerable": True, "kind": "structured",
        },
        {
            "case_id": "S10", "category": "pdf_table_unverified", "doc_type": "pdf", "direct_structured": True,
            "query": "Sum MaxLatencyMs in unverified ops_runbook table",
            "expected_docs": ["ops_runbook"], "expected_substr": None,
            "structured_plans": {
                "req-1": StructuredPlan(
                    plan_id="s10", source_kind="pdf_table", document_id="ops_runbook",
                    block_id="t_unverified", operation="sum", target_column="MaxLatencyMs",
                )
            },
            "answerable": False, "kind": "structured_negative",
        },
        {
            "case_id": "S11", "category": "narrative_synthesis", "doc_type": "pdf",
            "query": "Upstream TLS handshake timeout on gateway-east",
            "expected_docs": ["app_logs"], "expected_substr": "ERR-4012",
            "answerable": True, "kind": "narrative",
        },
        {
            "case_id": "S12", "category": "csv_structured", "doc_type": "csv",
            "query": "Count rows in incidents",
            "expected_docs": ["incidents"], "expected_substr": "4",
            "structured_plans": {
                "req-1": StructuredPlan(plan_id="s12", source_kind="dataset", document_id="incidents", sheet_id="sheet-1", operation="count")
            },
            "answerable": True, "kind": "structured",
        },
        {
            "case_id": "S13", "category": "csv_structured", "doc_type": "csv", "direct_structured": True,
            "query": "Average DurationMs in incidents where ErrorCode equals 4012",
            "expected_docs": ["incidents"], "expected_substr": "150",
            "structured_plans": {
                "req-1": StructuredPlan(
                    plan_id="s13", source_kind="dataset", document_id="incidents", sheet_id="sheet-1",
                    operation="avg", target_column="DurationMs",
                    predicates=(ColumnPredicate(column="ErrorCode", op="eq", value="4012"),),
                )
            },
            "answerable": True, "kind": "structured",
        },
        {
            "case_id": "S14", "category": "csv_structured", "doc_type": "csv", "direct_structured": True,
            "query": "Group by Service sum DurationMs in incidents",
            "expected_docs": ["incidents"], "expected_substr": "gateway-east=300",
            "structured_plans": {
                "req-1": StructuredPlan(
                    plan_id="s14", source_kind="dataset", document_id="incidents", sheet_id="sheet-1",
                    operation="group_by", target_column="DurationMs", group_by_columns=("Service",),
                )
            },
            "answerable": True, "kind": "structured",
        },
        {
            "case_id": "S15", "category": "csv_structured", "doc_type": "csv", "direct_structured": True,
            "query": "Select IncidentId, DurationMs in incidents sorted by DurationMs desc",
            "expected_docs": ["incidents"], "expected_substr": "180",
            "structured_plans": {
                "req-1": StructuredPlan(
                    plan_id="s15", source_kind="dataset", document_id="incidents", sheet_id="sheet-1",
                    operation="select", select_columns=("IncidentId", "DurationMs"),
                    sort_keys=(SortKey(column="DurationMs", order="desc"),), limit=1,
                )
            },
            "answerable": True, "kind": "structured",
        },
        {
            "case_id": "S16", "category": "cross_source_math", "doc_type": "csv", "direct_structured": True,
            "query": "Compare gateway-east average DurationMs in incidents with BudgetMs in service_sla",
            "expected_docs": ["incidents", "service_sla"], "expected_substr": "50",
            "structured_plans": {
                "req-1": ArithmeticPlan(
                    plan_id="s16",
                    op="delta",
                    left=StructuredPlan(
                        plan_id="s16_l", source_kind="dataset", document_id="incidents", sheet_id="sheet-1",
                        operation="avg", target_column="DurationMs",
                        predicates=(ColumnPredicate(column="Service", op="eq", value="gateway-east"),),
                    ),
                    right=StructuredPlan(
                        plan_id="s16_r", source_kind="dataset", document_id="service_sla", sheet_id="sheet-1",
                        operation="sum", target_column="BudgetMs",
                        predicates=(ColumnPredicate(column="Service", op="eq", value="gateway-east"),),
                    ),
                )
            },
            "answerable": True, "kind": "structured",
        },
        {
            "case_id": "S17", "category": "mixed", "doc_type": "mixed",
            "query": "Downstream auth token expired on gateway-west; and count rows in incidents",
            "expected_docs": ["app_logs", "incidents"], "expected_substr": "4",
            "structured_plans": {
                "req-2": StructuredPlan(plan_id="s17", source_kind="dataset", document_id="incidents", sheet_id="sheet-1", operation="count")
            },
            "answerable": True, "kind": "mixed",
        },
        {
            "case_id": "S18", "category": "ambiguous", "doc_type": "pdf",
            "query": "4012",
            "expected_docs": [], "expected_substr": None,
            "answerable": False, "kind": "ambiguous",
        },
        {
            "case_id": "S19", "category": "unanswerable", "doc_type": "pdf",
            "query": "What is the GPU core temperature on Mars?",
            "expected_docs": [], "expected_substr": None,
            "answerable": False, "kind": "unanswerable",
        },
        {
            "case_id": "S20", "category": "zero_row", "doc_type": "csv", "direct_structured": True,
            "query": "Select rows in incidents where Service equals unknown-svc",
            "expected_docs": ["incidents"], "expected_substr": "0 matched rows",
            "structured_plans": {
                "req-1": StructuredPlan(
                    plan_id="s20", source_kind="dataset", document_id="incidents", sheet_id="sheet-1",
                    operation="select", predicates=(ColumnPredicate(column="Service", op="eq", value="unknown-svc"),),
                )
            },
            "answerable": True, "kind": "structured",
        },
    ]


@contextmanager
def _workspace():
    with TemporaryDirectory() as folder, ExitStack() as stack:
        root = Path(folder)
        commits = stack.enter_context(closing(PublicationCommitStore(root / "commits.sqlite")))
        knowledge = stack.enter_context(closing(KnowledgeMapStore(root / "map.sqlite")))
        lexical = BM25LexicalIndexStore(path=root / "bm25")
        datasets = stack.enter_context(closing(DatasetRegistry(root / "datasets.sqlite")))
        provider = JsonlDatasetProvider(datasets)
        boundary = SQLiteWorkspaceBoundaryRepository(root / "boundary.sqlite")
        boundary.create_workspace("Qualification", "qual-owner", workspace_id="ws_qual")
        boundary.create_workspace("Foreign", "foreign-owner", workspace_id="ws_foreign")
        pipeline = CombinedBaselinePipeline(commit_store=commits, knowledge_map=knowledge, lexical_store=lexical,
                                            dataset_registry=datasets, dataset_provider=provider)
        yield root, commits, knowledge, lexical, boundary, provider, pipeline


def _publish_pdf(pipeline, target, markdown, canonical, workspace):
    target.mkdir(parents=True, exist_ok=True)
    (target / "repaired.md").write_text(markdown, encoding="utf-8")
    (target / "blocks.json").write_bytes(wire(canonical))
    chunked = ContextAwareChunker().chunk(markdown, canonical)
    content = wire(chunked) + b"\n"
    (target / "chunked.json").write_bytes(content)
    (target / "embedding_inputs.json").write_bytes(encode_manifest(
        build_embedding_inputs(chunked, artifact_sha256=sha256(content).hexdigest(), integrity="chunked.json"),
    ))
    outcome = pipeline.publish_document(target, workspace_id=workspace, allow_degraded_lexical=True)
    if outcome.failure_reason or not outcome.commit_pointer:
        raise ValueError(f"PDF publication failed: {outcome.failure_reason}")
    return outcome.commit_pointer, chunked


def _publish_dataset(pipeline, root, source, document, workspace):
    outcome = pipeline.publish_dataset(workspace_id=workspace, document_id=document, source_path=source,
                                       artifact_output_root=root / "dataset-artifacts", header_policy="first_row")
    if outcome.failure_reason or not outcome.commit_pointer:
        raise ValueError(f"Dataset publication failed: {outcome.failure_reason}")
    return outcome.commit_pointer


def _schemas(provider, pointers):
    return {
        doc: tuple(c.column_id for c in provider.resolve_sheet(pointer.workspace_id, pointer.dataset_id)[1].columns)
        for doc, pointer in pointers.items() if pointer.kind == "dataset"
    }


def _records(lexical, pointers):
    return {
        (doc, record.input_id): record for doc, p in pointers.items() if p.bm25_generation
        for record in lexical.list_generation_records(p.workspace_id, p.search_key, p.bm25_generation)
    }


def _disclosed_documents(result):
    return {
        *(hit.document_id for hit in result.candidate_hits), *(ev.document_id for ev in result.evidence),
        *(ev.document_id for ev in result.claim_evidence), *(c.document_id for c in result.citations),
        *(line.document_id for sr in result.structured_results for line in sr.lineage),
    }


def _score_runs(cases, make_service, caller, routes, *, commits, pointers, canonical, pdf_pages,
                original_csv, schemas, records):
    by_route = {}
    ranked_source_pages = candidate_source_pages(commits, pointers, canonical, records)
    # Requests are created from questions only, before entering the scorer.
    questions = [(case["case_id"], case["query"]) for case in cases]
    for route in routes:
        service, fixture = make_service()
        submitted = []
        for case_id, question in questions:
            request = Slice5QueryRequest(query=question, route=route)
            start = perf_counter()
            result = service.execute(caller, request, query_id=uuid4().hex)
            elapsed = (perf_counter() - start) * 1000
            if result.telemetry.retrieval_telemetry.provider_calls:
                raise ValueError("Offline query dispatched an embedding request")
            submitted.append((result, elapsed))
        rows = []
        for case, (result, elapsed) in zip(cases, submitted, strict=True):
            unknown = _disclosed_documents(result) - pointers.keys()
            evidence = case["evidence_judgments"]
            ranking = rank_result(result.candidate_hits, case["document_judgments"], evidence, records, ranked_source_pages)
            score = score_answer(case, result, pointers, canonical, pdf_pages, original_csv, schemas)
            if unknown:
                score["complete_grounded_answer"] = False
                score["errors"].append("foreign_evidence")
                score["false_positive" if not case["answerable"] else "false_negative"] = True
                score["correct_abstention"] = False
            rows.append({
                "case_id": case["case_id"], "category": case["category"],
                "answerable": case["answerable"], "status": result.status,
                "reason": result.reason, "elapsed_ms": round(elapsed, 6), "foreign_hits": len(unknown),
                "answer_leak_in_legacy_question": case.get("answer_leak", False),
                "frozen_document_judgments": case["document_judgments"],
                "frozen_evidence_judgments": evidence,
                "coverage": [{"requirement_id": c.requirement_id, "status": c.status, "reason": c.reason}
                             for c in result.coverage],
                "effective_routes": result.telemetry.retrieval_telemetry.effective_routes,
                "embedding_status": result.telemetry.retrieval_telemetry.embedding_status,
                "stage_latency_ms": {
                    "discovery": result.telemetry.retrieval_telemetry.discovery_ms,
                    "embedding": result.telemetry.retrieval_telemetry.embedding_ms,
                    "bm25": result.telemetry.retrieval_telemetry.bm25_ms,
                    "dense": result.telemetry.retrieval_telemetry.dense_ms,
                    "hydration": result.telemetry.retrieval_telemetry.hydration_ms,
                    "structured": result.telemetry.structured_ms,
                    "synthesis": result.telemetry.synthesis_ms,
                    "validation": result.telemetry.validation_ms,
                    "delivery": result.telemetry.delivery_ms,
                },
                "synthesis_attempts": result.telemetry.synthesis_attempts,
                "simulated_llm_calls": result.telemetry.synthesis_attempts if isinstance(fixture, PresentationFixture) else 0,
                "llm_input_tokens": result.telemetry.synthesis_input_tokens,
                "llm_output_tokens": result.telemetry.synthesis_output_tokens,
                "titan_calls": result.telemetry.retrieval_telemetry.embedding_attempts,
                "titan_input_tokens": result.telemetry.retrieval_telemetry.input_tokens,
                "titan_cache_hits": result.telemetry.cache_hits,
                "confirmed_cost_usd": "0" if isinstance(fixture, PresentationFixture) else result.telemetry.total_confirmed_cost_usd,
                "uncertain_cost_usd": result.telemetry.total_uncertain_cost_usd,
                "simulated_cost_usd": result.telemetry.synthesis_cost_usd if isinstance(fixture, PresentationFixture) else "0",
                "synthesis_status": result.telemetry.synthesis_status,
                "synthesis_accepted": int(result.telemetry.synthesis_status == "ok"),
                "synthesis_rejected": int(result.telemetry.synthesis_status in {"malformed_output", "rejected_validation"}),
                "claims": [{"kind": c.kind, "requirement_id": c.requirement_id, "text": c.text,
                            "evidence_keys": c.evidence_keys} for c in result.claims],
                "claim_source_locators": [
                    c.model_dump(mode="json", exclude={"publication_id", "citation_id"}) for c in result.citations
                ],
                "structured": [
                    {"requirement_id": sr.requirement_id, "status": sr.status, "value": sr.scalar_value,
                     "unit": sr.unit, "ratio": sr.exact_ratio, "rows": sr.rows, "reason": sr.reason,
                     "execution_plan": sr.execution_plan.model_dump(mode="json") if sr.execution_plan else None,
                     "lineage": [line.model_dump(mode="json", exclude={"publication_id"}) for line in sr.lineage]}
                    for sr in result.structured_results
                ],
                **score, **ranking,
            })
        if fixture.calls != sum(row["synthesis_attempts"] for row in rows):
            raise ValueError("Fixture attempts did not reconcile")
        by_route[route] = {
            "overall": summarize(rows), "per_case": rows,
            "by_category": {category: summarize([r for r in rows if r["category"] == category])
                            for category in sorted({r["category"] for r in rows})},
            "by_expected_source_format": {
                kind: summarize([r for r, c in zip(rows, cases, strict=True) if c.get("doc_type", "unspecified") == kind])
                for kind in sorted({c.get("doc_type", "unspecified") for c in cases})
            },
        }
    return by_route


def _scalar(document, op, value, column=None, where=(), rows=None, unit=None):
    return {"document_id": document, "operation": op, "value": value, "unit": unit,
            "column": column, "where": list(where), "rows": rows}


def _frozen_judgments(cases, oracles_path: Path | None = DEFAULT_FROZEN_ORACLES_PATH):
    oracles = {}
    if oracles_path is not None and oracles_path.exists():
        raw = oracles_path.read_bytes()
        if sha256(raw).hexdigest() != FROZEN_ANSWER_ORACLES_SHA256:
            raise ValueError("Frozen answer oracles hash mismatch")
        oracles = json.loads(raw)["cases"]
    result = []
    for case in cases:
        targets = case["expected_targets"]
        extra = oracles.get(case["case_id"], {})
        count = _scalar("world_bank_population", "count", "17460") if case["case_id"] == "Q44" else None
        result.append({
            "case_id": case["case_id"], "category": case["category"], "query": case["query"],
            "answerable": not case["unanswerable"],
            "expected_scalar": extra.get("expected_scalar", count),
            "expected_selection": extra.get("expected_selection"),
            "expected_sentences": extra.get("expected_sentences", []),
            "expected_claims": extra.get("expected_claims", ["req-1"] if count else []),
            "evidence_judgments": [t for t in targets if t["page"] is not None and t["anchors"]],
            "document_judgments": {t["document_id"]: max(j["grade"] for j in targets
                                                        if j["document_id"] == t["document_id"]) for t in targets},
            "doc_type": ("mixed" if any(t["page"] is None for t in targets) and any(t["page"] for t in targets)
                         else "csv" if any(t["page"] is None for t in targets) else "pdf" if targets else "none"),
            "answer_leak": any(str(anchor).casefold() in case["query"].casefold()
                               for t in targets for anchor in t["anchors"] if len(str(anchor)) >= 5),
        })
    return result


def qualify_frozen(archive):
    raw_cases = frozen_cases(archive)
    cases = _frozen_judgments(raw_cases)
    raw_vectors = json.loads((archive / "store/query_vectors.json").read_bytes())
    vectors_by_query = {}
    for case in raw_cases:
        cid = case["case_id"]
        if cid not in raw_vectors:
            raise ValueError(f"Missing archived query vector for {cid}")
        q = case["query"]
        if q in vectors_by_query and vectors_by_query[q] != raw_vectors[cid]:
            raise ValueError(f"Conflicting archived query vectors for {q!r}")
        vectors_by_query[q] = raw_vectors[cid]
    with dense_replay_workspace(archive) as env:
        commits, knowledge, lexical, boundary, dense, provider, pointers, blocks, filenames, records = env
        canonical = {doc: {"blocks": value, "filename": filenames[doc]} for doc, value in blocks.items()}
        pdf = {}
        for doc in blocks:
            source = archive / "sources" / f"{doc}.pdf"
            if sha256(source.read_bytes()).hexdigest() != pointers[doc].source_version:
                raise ValueError(f"Frozen PDF source digest mismatch for {doc}")
            pdf[doc] = read_pdf_pages(source)
        original_csv = {doc: read_csv_rows(archive / "sources" / f"{doc}.csv")
                        for doc, pointer in pointers.items() if pointer.kind == "dataset"}
        def service():
            fixture = PresentationFixture()
            embedder = SavedVectorQueryEmbedder(
                vectors_by_query, model_id=TITAN_V2_MODEL_ID, expected_model_id=TITAN_V2_MODEL_ID,
            )
            return Slice5Retriever(commits, knowledge, lexical, boundary, dense=dense, dataset_provider=provider,
                                   embedder=embedder, model=fixture,
                                   query_budget=DEFAULT_SHARED_QUERY_BUDGET), fixture
        return _score_runs(cases, service, _auth(WORKSPACE, "offline-owner"), ROUTES, commits=commits,
                           pointers=pointers, canonical=canonical, pdf_pages=pdf, original_csv=original_csv,
                           schemas=_schemas(provider, pointers), records=records)


def _fixture_judgments(cases, specs):
    lookup = {
        "S01": ("app_logs", "p1"), "S02": ("app_logs", "p2"), "S03": ("app_logs", "p1"),
        "S05": ("tech_spec", "p1"), "S06": ("tech_spec", "f1"), "S07": ("tech_spec", "fig2"),
        "S08": ("tech_spec", "p2"), "S11": ("app_logs", "p1"), "S17": ("app_logs", "p2"),
    }
    authored = {spec["doc_id"]: {b["id"]: b for b in spec["blocks"]} for spec in specs}
    output = []
    for raw in cases:
        cid = raw["case_id"]
        case = {key: raw[key] for key in ("case_id", "category", "query", "answerable", "doc_type")}
        case["document_judgments"] = {doc: 2 for doc in raw["expected_docs"]}
        case["evidence_judgments"] = []
        if cid in lookup:
            doc, block = lookup[cid]
            b = authored[doc][block]
            kind = {"paragraph": "narrative", "caption": "figure"}.get(b["type"], b["type"])
            case["evidence_judgments"].append({
                "document_id": doc, "page": b["page"], "sentence": b["content"],
                "evidence_type": kind, "grade": 2,
                **({"requirement_id": "req-1"} if cid == "S17" else {}),
            })
        if cid in {"S12", "S17"}:
            case["expected_scalar"] = _scalar("incidents", "count", "4", rows=[2, 3, 4, 5])
        elif cid == "S13":
            case["expected_scalar"] = _scalar("incidents", "avg", "150", "DurationMs", ("ErrorCode", "4012"), [2, 3], None)
        elif cid == "S14":
            case["expected_groups"] = {
                "document_id": "incidents", "group_by_columns": ("Service",), "target_column": "DurationMs",
                "groups": [(("gateway-east",), "300", 2), (("gateway-west",), "100", 2)], "unit": None,
            }
        elif cid == "S15":
            case["expected_selection"] = {
                "document_id": "incidents", "select_columns": ("IncidentId", "DurationMs"),
                "sort_by": (("DurationMs", "desc"),), "limit": 50, "rows": [3, 2, 5, 4],
            }
        elif cid == "S20":
            case["expected_selection"] = {"document_id": "incidents", "where": ["Service", "unknown-svc"], "rows": []}
        case["expected_claims"] = ["req-1", "req-2"] if cid == "S17" else ["req-1"] if raw["answerable"] else []
        case["answer_leak"] = bool(raw["expected_substr"] and raw["expected_substr"].casefold() in raw["query"].casefold())
        output.append(case)
    for cid, query, doc, block, category in (
        ("C01", "What happened when the gateway returned ERR-4012, and what should the operator do next?", "app_logs", "p1", "code"),
        ("C02", "What happened when the gateway returned ERR-4021, and what should the operator do next?", "app_logs", "p2", "near_match_code"),
        ("C03", "What happened when the gateway returned ERR-40121, and what should the operator do next?", None, None, "near_match_unknown"),
        ("C04", "What recovery action does error ERR-4099 call for?", None, None, "unknown_code"),
        ("C05", "What does the specification say about caching in SVC-ALPHA-1?", "tech_spec", "p1", "near_match_identifier"),
        ("C06", "What is the default timeout for SVC-ALPHA-2?", "tech_spec", "p2", "near_match_identifier"),
        ("C07", "What is the timeout for SVC-ALPHA-2 without specifying the environment?", "tech_spec", "p2", "contradictory_or_ambiguous"),
    ):
        expected = [] if doc is None else [{"document_id": doc, "page": 1, "evidence_type": "narrative",
                                           "sentence": authored[doc][block]["content"], "grade": 2}]
        if cid == "C07":
            expected.append({"document_id": "ops_runbook", "page": 1, "evidence_type": "narrative",
                             "sentence": authored["ops_runbook"]["p1"]["content"], "grade": 2})
        excluded = {}
        req_sentences = []
        if cid == "C01":
            excluded = {"req-1": [{"document_id": "app_logs", "page": 1, "sentence": authored["app_logs"]["p2"]["content"]}]}
            req_sentences = [
                {"requirement_id": "req-1", "document_id": "app_logs", "page": 1,
                 "sentence": "ERR-4012: Upstream TLS handshake timeout on gateway-east."},
                {"requirement_id": "req-2", "document_id": "app_logs", "page": 1,
                 "sentence": "Do NOT retry ERR-4012 automatically."},
            ]
        elif cid == "C02":
            excluded = {"req-1": [{"document_id": "app_logs", "page": 1, "sentence": authored["app_logs"]["p1"]["content"]}]}
            req_sentences = [
                {"requirement_id": "req-1", "document_id": "app_logs", "page": 1,
                 "sentence": "ERR-4021: Downstream auth token expired on gateway-west."},
                {"requirement_id": "req-2", "document_id": "app_logs", "page": 1,
                 "sentence": "Refresh token before retry."},
            ]
        output.append({"case_id": cid, "query": query, "category": category, "doc_type": "pdf",
                       "answerable": bool(doc) and cid != "C07",
                       "evidence_judgments": expected,
                       "expected_sentences": req_sentences,
                       "excluded_sentences": excluded,
                       "document_judgments": {e["document_id"]: 2 for e in expected},
                       "expected_claims": ["req-1", "req-2"] if cid in {"C01", "C02"} else ["req-1"] if doc and cid != "C07" else []})
    return output


def _direct_executor(cases, commits, provider, pointers):
    # Controls are independently authored executor assertions with no retrieval rank.
    expected = {
        "S09": ("unsupported", "table_continuation_identity_or_coverage_mismatch"),
        "S10": ("unsupported", "table_grid_unverified"),
        "S13": ("scalar", ("150", None, ("300", "2"), 2)),
        "S14": ("groups", [(("gateway-east",), "300", 2), (("gateway-west",), "100", 2)]),
        "S15": ("selection", ([{"IncidentId": "INC-2", "DurationMs": "180"}], [3], True)),
        "S16": ("unsupported", "unknown_operand_unit"),
        "S20": ("selection", ([], [], False)),
    }
    def execute(plan):
        p = pointers[plan.document_id]
        plan = plan.model_copy(update={"sheet_id": None}) if p.kind == "dataset" else plan
        return (execute_dataset_plan(provider, p.workspace_id, p, plan, requirement_id="executor")
                if p.kind == "dataset" else execute_pdf_grid_plan(commits, p, plan, requirement_id="executor"))
    evidence = []
    for case in cases:
        cid = case["case_id"]
        if cid not in expected:
            continue
        plan = case["structured_plans"]["req-1"]
        start = perf_counter()
        operand_values = None
        if isinstance(plan, ArithmeticPlan):
            left, right = execute(plan.left), execute(plan.right)
            operand_values = [(r.scalar_value, r.unit) for r in (left, right)]
            plan = plan.model_copy(update={"left": left.execution_plan, "right": right.execution_plan})
            result = execute_arithmetic_plan(requirement_id="executor", plan=plan, left_result=left, right_result=right)
        else:
            result = execute(plan)
        elapsed = (perf_counter() - start) * 1000
        kind, oracle = expected[cid]
        if kind == "unsupported":
            check = result.status == "unsupported" and result.reason == oracle and not result.complete
            if cid == "S16":
                check = check and operand_values == [("150", None), ("100", None)]
        elif kind == "scalar":
            check = result.complete and (result.scalar_value, result.unit, result.exact_ratio, result.matched_rows) == oracle
        elif kind == "groups":
            check = result.complete and [(g.group_key, g.value, g.count) for g in result.groups] == oracle
        else:
            check = result.complete and (list(result.rows), [c.row_number for c in result.row_citations],
                                         result.has_more) == oracle
        evidence.append({"case_id": cid, "passed": check, "elapsed_ms": round(elapsed, 6),
                         "status": result.status, "reason": result.reason, "value": result.scalar_value,
                         "unit": result.unit, "ratio": result.exact_ratio, "operands": operand_values,
                         "rows": result.rows, "groups": [g.model_dump() for g in result.groups]})
    return evidence


def _race(mutation):
    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        csv_path = root / "controls.csv"
        csv_path.write_text("Name\nverified\n", encoding="utf-8")
        _publish_dataset(pipeline, root, csv_path, "controls", "ws_qual")
        text = "The standby pump remains closed during the inspection"
        publication = {"document_id": "race", "filename": "race.pdf", "source_version": "race-source",
                       "published_version": "race-v1", "status": "PARTIAL", "schema_version": "2.0",
                       "blocks": [{"id": "p", "type": "paragraph", "page": 1, "status": "evidence", "content": text + "."}]}
        _publish_pdf(pipeline, root / "race", text + ".", publication, "ws_qual")
        entered, release = Event(), Event()
        class PausedFixture(PresentationFixture):
            def generate(self, prompt, *, max_output_tokens):
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("race harness did not release provider")
                return super().generate(prompt, max_output_tokens=max_output_tokens)
        fixture = PausedFixture()
        service = Slice5Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider, model=fixture,
                                  query_budget=DEFAULT_SHARED_QUERY_BUDGET)
        request = Slice5QueryRequest(query=f"Count rows in controls; {text}", route="bm25")
        with ThreadPoolExecutor(max_workers=1) as pool:
            begin = perf_counter()
            running = pool.submit(service.execute, _auth("ws_qual"), request)
            try:
                if not entered.wait(2) or running.done():
                    raise RuntimeError("Race missed synthesis barrier")
                if mutation == "revoke_structured_operand":
                    boundary.record_source_tombstone("ws_qual", "controls", "qual-owner")
                else:
                    new = dict(publication, published_version="race-v2", source_version="new-source")
                    _publish_pdf(pipeline, root / "replacement", text + ".", new, "ws_qual")
            finally:
                release.set()
            outcome = running.result(timeout=4)
        withheld = not (
            outcome.claims or outcome.evidence or outcome.candidate_hits or outcome.citations or outcome.structured_results
        )
        return {"mutation": mutation, "changed_while_synthesis_paused": entered.is_set(),
                "status": outcome.status, "reason": outcome.reason, "fully_withheld": withheld,
                "accounted_calls": outcome.telemetry.total_provider_calls,
                "synthesis_status": outcome.telemetry.synthesis_status,
                "elapsed_ms": round((perf_counter() - begin) * 1000, 6),
                "passed": withheld and outcome.reason == "publication_changed" and fixture.calls == 1
                and outcome.telemetry.total_provider_calls == 1 and outcome.telemetry.synthesis_status == "ok"}


def qualify_fixture():
    specs, csvs, legacy = _corpus_specs(), _csv_specs(), _unseen_cases()
    historical = sha256(json.dumps([
        {"case_id": c["case_id"], "query": c["query"], "expected_docs": c["expected_docs"]} for c in legacy
    ], sort_keys=True).encode()).hexdigest()
    if historical != LEGACY_FIXTURE_SHA256:
        raise ValueError("Historical fixture question hash mismatch")
    cases = _fixture_judgments(legacy, specs)
    frozen_overlay = sha256(wire(cases)).hexdigest()
    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        pointers, canonical, independent_pages, original_csv = {}, {}, {}, {}
        for spec in specs:
            doc = spec["doc_id"]
            raw = {"schema_version": "2.0", "document_id": doc, "filename": spec["filename"],
                   "source_version": sha256(wire(spec["blocks"])).hexdigest(),
                   "published_version": "fixture-v1", "status": "PARTIAL", "blocks": spec["blocks"],
                   "unresolved": [b for b in spec["blocks"] if b["status"] == "unresolved"]}
            pointer, artifact = _publish_pdf(pipeline, root / doc, spec["md"], raw, spec["workspace_id"])
            if spec["workspace_id"] == "ws_qual":
                pointers[doc], canonical[doc] = pointer, artifact
                def _block_text(b):
                    parts = [b.get("content", "")]
                    if b.get("headers"):
                        parts.append(" ".join(str(h) for h in b["headers"]))
                    for r in b.get("rows") or []:
                        cells = r["cells"] if isinstance(r, dict) else r
                        parts.append(" ".join(str(c.get("text", c.get("content", ""))) if isinstance(c, dict) else str(c) for c in cells))
                    return " ".join(" ".join(parts).split())
                independent_pages[doc] = {
                    page: (" ".join(_block_text(b) for b in spec["blocks"] if b["page"] == page),)
                    for page in {b["page"] for b in spec["blocks"]}
                }
        for doc, text in csvs.items():
            source = root / f"{doc}.csv"
            source.write_text(text, encoding="utf-8")
            pointers[doc] = _publish_dataset(pipeline, root, source, doc, "ws_qual")
            original_csv[doc] = read_csv_rows(source)
        def make(adversarial=False):
            fixture = PresentationFixture(adversarial=adversarial)
            return Slice5Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider, model=fixture,
                                   query_budget=DEFAULT_SHARED_QUERY_BUDGET), fixture
        routes = _score_runs(cases, make, _auth("ws_qual"), ROUTES, commits=commits,
                             pointers=pointers, canonical=canonical, pdf_pages=independent_pages,
                             original_csv=original_csv, schemas=_schemas(provider, pointers),
                             records=_records(lexical, pointers))
        # An answer-bearing historical prompt can exercise the model protocol,
        # but is explicitly a presentation control with no accuracy credit.
        controls = []
        for malicious in (False, True):
            service, fixture = make(malicious)
            request = Slice5QueryRequest(query="Upstream TLS handshake timeout on gateway-east", route="bm25")
            begin = perf_counter()
            outcome = service.execute(_auth("ws_qual"), request)
            oracle = next(case for case in cases if case["case_id"] == "S11")
            scored = score_answer(oracle, outcome, pointers, canonical, independent_pages,
                                  original_csv, _schemas(provider, pointers))
            controls.append({"adversarial": malicious, "status": outcome.telemetry.synthesis_status,
                             "calls": fixture.calls, "elapsed_ms": round((perf_counter() - begin) * 1000, 6),
                             "fallback_claim_count": len(outcome.claims),
                             "independently_verified_fixture_answer": scored["complete_grounded_answer"]})
        direct = _direct_executor(legacy, commits, provider, pointers)
    return {"source_kind": "synthetic_canonical_pdf_and_generated_csv_fixtures",
            "legacy_questions_sha256": historical, "corrected_judgments_sha256": frozen_overlay,
            "routes": routes, "direct_executor": direct, "presentation_controls": controls,
            "in_flight_races": [_race(mutation) for mutation in ("revoke_structured_operand", "replace_narrative_source")]}


def qualify_blind(manifest: Path, sources: Path, archived_sources: Path):
    raw = manifest.read_bytes()
    if sha256(raw).hexdigest() != BLIND_SHA256:
        raise ValueError("Blind oracle changed after freeze")
    ground = json.loads(raw)
    prior = {sha256(path.read_bytes()).hexdigest() for path in archived_sources.iterdir() if path.is_file()}
    verified_sources = {}
    for source in ground["sources"]:
        path = sources / source["filename"]
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != source["sha256"] or actual in prior:
            raise ValueError(f"Blind source hash mismatch or historical overlap: {path.name}")
        verified_sources[source["document_id"]] = path
    pdf = {doc: read_pdf_pages(path) for doc, path in verified_sources.items() if path.suffix == ".pdf"}
    original_csv = {doc: read_csv_rows(path) for doc, path in verified_sources.items() if path.suffix == ".csv"}
    # Check the frozen locators independently before any production ingestion.
    for case in ground["cases"]:
        if scalar := case.get("expected_scalar"):
            if str(scalar["value"]) in case["query"]:
                raise ValueError(f"Blind scalar leaked into the question in {case['case_id']}")
        for loc in case["evidence_judgments"]:
            if not any(normalized(loc["sentence"]) in text for text in pdf[loc["document_id"]][loc["page"]]):
                raise ValueError(f"Frozen source locator mismatch in {case['case_id']}")
        if loc := case.get("restricted_locator"):
            if original_csv[loc["document_id"]][1][loc["row"]][loc["column"]] != loc["value"]:
                raise ValueError("Frozen restricted locator mismatch")
    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        pointers, canonical, ingestion = {}, {}, []
        for source in ground["sources"]:
            doc = source["document_id"]
            original = verified_sources[doc]
            workspace = "ws_qual" if source["scope"] == "public" else "ws_foreign"
            begin = perf_counter()
            if original.suffix == ".pdf":
                text, extracted = extract_positioned_pdf(original)
                directory = root / original.stem
                p, artifact = _publish_pdf(pipeline, directory, text, extracted, workspace)
                canonical[doc] = artifact
                manifest_sha, eligible, unresolved, _ = load_document_admission_inputs(directory)
                admitted = admit_document_inputs(doc, manifest_sha, eligible, unresolved).admitted_pairs
                details = {"mode": "actual_local_poppler_pdf_ingestion", "pages": len(pdf[doc]),
                           "canonical_status": artifact["status"], "admitted_inputs": len(admitted),
                           "admitted_utf8_token_ceiling": sum(proven_token_upper_bound(rec["text"]) for rec, _ in admitted)}
            else:
                p = _publish_dataset(pipeline, root, original, doc, workspace)
                details = {"mode": "actual_phase1_csv_ingestion", "records": len(original_csv[doc][1]),
                           "admitted_inputs": 0, "admitted_utf8_token_ceiling": 0}
            if p.document_id != doc or p.source_version != source["sha256"]:
                raise ValueError(f"Ingestion source identity drifted for {original.name}")
            ingestion.append({"filename": original.name, "sha256": source["sha256"], "scope": source["scope"],
                              "elapsed_ms": round((perf_counter() - begin) * 1000, 6), **details})
            if workspace == "ws_qual":
                pointers[doc] = p
        def service():
            fixture = PresentationFixture()
            return Slice5Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider, model=fixture,
                                   query_budget=DEFAULT_SHARED_QUERY_BUDGET), fixture
        cases = [
            {**case, "doc_type": "csv" if case.get("expected_scalar") or case.get("restricted_locator") else "pdf"}
            for case in ground["cases"]
        ]
        routes = _score_runs(cases, service, _auth("ws_qual"), ROUTES, commits=commits, pointers=pointers, canonical=canonical,
                             pdf_pages=pdf, original_csv=original_csv, schemas=_schemas(provider, pointers),
                             records=_records(lexical, pointers))
        return {"frozen_oracle_sha256": BLIND_SHA256, "ingestion": ingestion, "routes": routes,
                "unavailable": ["native_ODL_extraction", "selective_vision_repair", "blind_dense_vectors",
                                "live_provider_accuracy", "raw_log_ingestion", "PDF_visual_and_grid_qualification"]}


def live_qualification_budget_plan(blind):
    region = "ap-south-1"
    titan = lookup_rate("amazon.titan-embed-text-v2:0", region)
    micro = lookup_rate("apac.amazon.nova-micro-v1:0", region)
    lite = lookup_rate("apac.amazon.nova-lite-v1:0", region)
    if not all((titan, micro, lite)):
        raise ValueError("Incomplete price card")
    million = Decimal(1_000_000)
    pdfs = [doc for doc in blind["ingestion"] if "pages" in doc]
    observed_inputs = sum(doc["admitted_inputs"] for doc in pdfs)
    observed_tokens = sum(doc["admitted_utf8_token_ceiling"] for doc in pdfs)
    queries = blind["routes"]["adaptive"]["overall"]["cases"]
    # Limits for a proposed *single* live adaptive pass. Native ODL publication
    # can change admission, so document inputs require a second preflight.
    bounds = {
        "native_ODL": len(pdfs) * (Decimal(3008) / 1024 * 120 * Decimal("0.000020") + Decimal("0.0000002")),
        "selective_repair": (4 * (8000 * lite.input_per_million + 600 * lite.output_per_million)) / million,
        "document_embedding": Decimal(200 * 8192) * titan.input_per_million / million,
        "query_embedding": Decimal(queries * 4096) * titan.input_per_million / million,
        "synthesis": queries * (8000 * micro.input_per_million + 600 * micro.output_per_million) / million,
        "S3_operations_and_storage_allowance": Decimal("0.001"),
    }
    return {
        "executed": False, "paid_calls": 0, "laya_enabled": False, "region": region,
        "observed_local_pdf_admitted_inputs": observed_inputs, "observed_local_pdf_token_upper_bound": observed_tokens,
        "local_artifact_only_document_embedding_estimate_usd": str(observed_tokens * titan.input_per_million / million),
        "proposed_usage_ceiling": {"ODL_invocations": len(pdfs), "ODL_memory_MiB": 3008,
                                   "ODL_billed_seconds_per_invocation": 120, "document_embedding_calls": 200,
                                   "document_embedding_tokens": 200 * 8192, "query_embedding_calls": queries,
                                   "query_embedding_tokens": queries * 4096, "selective_repair_calls": 4,
                                   "synthesis_calls": queries, "optional_paid_verification_calls": 0,
                                   "retries": 0},
        "conditional_stage_usd": {stage: str(value) for stage, value in bounds.items()},
        "conditional_total_usd": str(sum(bounds.values())),
        "approval_required": True,
        "preflight_required": [
            "Verify deployed ODL billed timeout, memory, retries, regional rates and S3 lifecycle before treating this envelope as enforceable",
            "Stop after extraction and repair, validate the native manifest, and recompute admitted document embedding tokens before dispatch",
            "Native visual fidelity, live provider latency and quotas are unqualified",
            "Dataset schema discovery remains lexical in this pipeline",
        ],
    }


def write_matrices(path: Path, report: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("corpus", "requested_route", "stratum", "label", "measure", "value"))
        for corpus in ("frozen_original_questions", "synthetic_fixtures", "blind_original_ingestion"):
            rows = report[corpus]
            for route, data in rows.get("routes", rows).items():
                sections = {"overall": {"all": data["overall"]}, "category": data["by_category"],
                            "expected_source_format": data["by_expected_source_format"]}
                for stratum, labels in sections.items():
                    for label, metrics in labels.items():
                        for name, value in metrics.items():
                            if name in {"document_ir", "evidence_ir"}:
                                writer.writerow((corpus, route, stratum, label, f"{name}.judged_cases",
                                                 value["judged_cases"]))
                                for metric, score in (value["metrics"] or {}).items():
                                    writer.writerow((corpus, route, stratum, label, f"{name}.{metric}", score))
                            elif name == "monotonic_latency_ms":
                                for metric, score in value.items():
                                    writer.writerow((corpus, route, stratum, label, f"{name}.{metric}", score))
                            else:
                                writer.writerow((corpus, route, stratum, label, name, value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--blind-manifest", type=Path, required=True)
    parser.add_argument("--blind-sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cost-out", type=Path, required=True)
    parser.add_argument("--matrix-out", type=Path)
    args = parser.parse_args()
    blind = qualify_blind(args.blind_manifest, args.blind_sources, args.archive / "sources")
    report = {"frozen_sha256": FROZEN_BENCHMARK_SHA256, "paid_calls": 0, "laya_enabled": False,
              "historical_comparison_invalid": True,
              "frozen_original_questions": qualify_frozen(args.archive),
              "synthetic_fixtures": qualify_fixture(), "blind_original_ingestion": blind}
    args.out.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    args.cost_out.write_text(json.dumps(live_qualification_budget_plan(blind), indent=2) + "\n", encoding="utf-8")
    if args.matrix_out:
        write_matrices(args.matrix_out, report)


if __name__ == "__main__":
    main()
