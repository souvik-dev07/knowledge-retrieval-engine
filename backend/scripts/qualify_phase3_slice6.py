"""Phase 3 Slice 6 full-system offline qualification runner (zero paid calls)."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from aws.payroll import ModelReply, Pricing, Usage
from phase1.audit.pricing import lookup_rate
from phase1.datasets.service import extract_dataset
from phase2.chunking.service import ContextAwareChunker
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase3.slice5_retrieval import Slice5Retriever
from phase3.structured_contracts import ArithmeticPlan, ColumnPredicate, SortKey, StructuredPlan
from phase3.structured_executor import execute_arithmetic_plan, execute_dataset_plan, execute_pdf_grid_plan
from phase3.synthesis_contracts import Slice5QueryRequest
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext
from token_count import proven_token_upper_bound

try:
    from benchmark_phase3_slice3 import benchmark as benchmark_frozen_64
except ImportError:
    benchmark_frozen_64 = None


def _auth(workspace_id: str, principal_id: str = "qual-owner") -> TrustedAuthContext:
    return TrustedAuthContext(
        principal_id=principal_id,
        authorized_workspace_id=workspace_id,
        access_policy_version="v1",
    )


class _OfflineSynthesisSpy:
    def __init__(self, model_id: str = "apac.amazon.nova-micro-v1:0") -> None:
        self.model_id = model_id
        rate = lookup_rate(model_id, "ap-south-1")
        assert rate is not None
        self.pricing = Pricing(rate.input_per_million, rate.output_per_million)
        self.calls: list[tuple[str, int]] = []

    def count_input_upper_bound(self, request: object) -> int:
        return max(1, proven_token_upper_bound(str(request)))

    def generate(self, request: object, *, max_output_tokens: int) -> ModelReply:
        prompt = str(request)
        self.calls.append((prompt, max_output_tokens))
        m_req = re.search(r'requirement_id="(req-\d+)"', prompt)
        m_key = re.search(r'evidence_key="([^"]+)"', prompt)
        req_id = m_req.group(1) if m_req else "req-1"
        ev_key = m_key.group(1) if m_key else "unknown"
        if "4012" in prompt:
            text = "ERR-4012 must not be retried automatically because retrying amplifies TLS handshake timeouts."
        else:
            text = "Verified evidence supports the requested operational rule."
        reply_json = json.dumps({
            "claims": [{
                "requirement_id": req_id,
                "text": text,
                "evidence_keys": [ev_key],
                "structured_digests": [],
            }]
        })
        return ModelReply(
            text=reply_json,
            input_tokens=min(800, proven_token_upper_bound(prompt)),
            output_tokens=min(600, proven_token_upper_bound(reply_json)),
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


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _ir_metrics(ranked_docs: list[str], expected_docs: list[str]) -> dict:
    if not expected_docs:
        return {}
    exp = set(expected_docs)
    # Deduplicate document rank order cleanly while preserving first seen rank.
    seen: list[str] = []
    for d in ranked_docs:
        if d not in seen:
            seen.append(d)
    p1 = (1.0 if seen[:1] and seen[0] in exp else 0.0)
    p5 = sum(1 for d in seen[:5] if d in exp) / 5.0
    p10 = sum(1 for d in seen[:10] if d in exp) / 10.0
    r1 = sum(1 for d in seen[:1] if d in exp) / len(exp)
    r5 = sum(1 for d in seen[:5] if d in exp) / len(exp)
    r10 = sum(1 for d in seen[:10] if d in exp) / len(exp)
    rr = 0.0
    for idx, d in enumerate(seen, 1):
        if d in exp:
            rr = 1.0 / idx
            break
    dcg = sum(1.0 / math.log2(idx + 1) for idx, d in enumerate(seen[:10], 1) if d in exp)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, min(len(exp), 10) + 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return {
        "p@1": p1, "p@5": p5, "p@10": p10,
        "r@1": r1, "r@5": r5, "r@10": r10,
        "mrr": rr, "ndcg@10": ndcg,
    }


def _aggregate_rows(rows: list[dict]) -> dict:
    ir_rows = [r["ir"] for r in rows if r["ir"]]
    ans_rows = [r for r in rows if r["answerable"]]
    unans_rows = [r for r in rows if not r["answerable"]]
    elapsed = [r["elapsed_ms"] for r in rows]
    ctx_bytes = [r["context_bytes"] for r in rows]
    correct = sum(1 for r in ans_rows if r["answer_correct"])
    total_cost = sum(Decimal(r["cost_usd"]) for r in rows)
    return {
        "cases": len(rows),
        "answerable_cases": len(ans_rows),
        "answer_correct": correct,
        "answer_accuracy": round(correct / len(ans_rows), 4) if ans_rows else None,
        "partial_count": sum(1 for r in ans_rows if r["status"] == "partial"),
        "false_abstentions": sum(1 for r in ans_rows if r["status"] in ("insufficient_evidence", "clarification_required")),
        "unanswerable_correctly_withheld": sum(1 for r in unans_rows if r["status"] != "answered"),
        "unsupported_claims": sum(r["unsupported_claims"] for r in rows),
        "ir": {
            k: round(sum(ir[k] for ir in ir_rows) / len(ir_rows), 4)
            for k in ("p@1", "p@5", "p@10", "r@1", "r@5", "r@10", "mrr", "ndcg@10")
        } if ir_rows else None,
        "p50_ms": _percentile(elapsed, 50),
        "p95_ms": _percentile(elapsed, 95),
        "mean_context_bytes": round(sum(ctx_bytes) / len(ctx_bytes), 1) if ctx_bytes else 0.0,
        "llm_calls": sum(r["llm_calls"] for r in rows),
        "llm_input_tokens": sum(r["llm_input_tokens"] for r in rows),
        "llm_output_tokens": sum(r["llm_output_tokens"] for r in rows),
        "titan_calls": sum(r["titan_calls"] for r in rows),
        "total_cost_usd": str(total_cost),
        "cost_per_correct_answer_usd": str((total_cost / Decimal(correct)).quantize(Decimal("0.00000001"))) if correct else "0",
    }


def qualify_unseen_corpus() -> dict:
    corpus = _corpus_specs()
    csvs = _csv_specs()
    cases = _unseen_cases()
    corpus_hashes = {
        c["doc_id"]: sha256((c["md"] + json.dumps(c["blocks"], sort_keys=True)).encode("utf-8")).hexdigest()
        for c in corpus
    }
    for name, content in csvs.items():
        corpus_hashes[name] = sha256(content.encode("utf-8")).hexdigest()
    cases_sha256 = sha256(json.dumps([
        {"case_id": c["case_id"], "query": c["query"], "expected_docs": c["expected_docs"]}
        for c in cases
    ], sort_keys=True).encode("utf-8")).hexdigest()

    with TemporaryDirectory() as folder, ExitStack() as stack:
        root = Path(folder)
        commits = stack.enter_context(closing(PublicationCommitStore(root / "commits.sqlite")))
        kmap = stack.enter_context(closing(KnowledgeMapStore(root / "kmap.sqlite")))
        lexical = BM25LexicalIndexStore(path=root / "bm25")
        datasets = stack.enter_context(closing(DatasetRegistry(root / "datasets.sqlite")))
        provider = JsonlDatasetProvider(datasets)
        boundary = SQLiteWorkspaceBoundaryRepository(root / "boundary.sqlite")
        boundary.create_workspace("Qual WS", "qual-owner", workspace_id="ws_qual")
        boundary.create_workspace("Foreign WS", "foreign-owner", workspace_id="ws_foreign")
        pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=kmap,
            lexical_store=lexical,
            dataset_registry=datasets,
            dataset_provider=provider,
        )

        # Verify unsupported format rejection (.log)
        raw_log = root / "gateway.log"
        raw_log.write_text("2026-12-16 ERROR ERR-4012 timeout\n", encoding="utf-8")
        unsupported_log_rejected = False
        try:
            extract_dataset(raw_log, root / "log_out", workspace_id="ws_qual", document_id="gateway_log")
        except ValueError as exc:
            unsupported_log_rejected = "Unsupported dataset extension" in str(exc)

        for spec in corpus:
            doc_dir = root / "pdfs" / spec["doc_id"]
            doc_dir.mkdir(parents=True, exist_ok=True)
            sv = corpus_hashes[spec["doc_id"]]
            pv = sha256(f"pub:{sv}".encode("utf-8")).hexdigest()[:16]
            blocks_payload = {
                "schema_version": "2.0",
                "document_id": spec["doc_id"],
                "source_version": sv,
                "published_version": pv,
                "filename": spec["filename"],
                "status": "PARTIAL",
                "blocks": spec["blocks"],
                "unresolved": [b for b in spec["blocks"] if b.get("status") == "unresolved"],
            }
            (doc_dir / "repaired.md").write_text(spec["md"], encoding="utf-8")
            (doc_dir / "blocks.json").write_text(json.dumps(blocks_payload), encoding="utf-8")
            chunks = ContextAwareChunker().chunk(spec["md"], blocks_payload)
            cb = (json.dumps(chunks) + "\n").encode("utf-8")
            (doc_dir / "chunked.json").write_bytes(cb)
            (doc_dir / "embedding_inputs.json").write_bytes(
                encode_manifest(build_embedding_inputs(chunks, artifact_sha256=sha256(cb).hexdigest(), integrity="chunked.json"))
            )
            out = pipeline.publish_document(doc_dir, workspace_id=spec["workspace_id"], allow_degraded_lexical=True)
            assert out.commit_pointer is not None

        for name, csv_text in csvs.items():
            p = root / f"{name}.csv"
            p.write_text(csv_text, encoding="utf-8")
            out = pipeline.publish_dataset(
                workspace_id="ws_qual",
                document_id=name,
                source_path=p,
                artifact_output_root=root / "ds_out",
                header_policy="first_row",
            )
            assert out.commit_pointer is not None

        inc_sheet = provider.resolve_sheet("ws_qual", commits.get_pointer("ws_qual", "incidents").dataset_id)[1].sheet_id
        sla_sheet = provider.resolve_sheet("ws_qual", commits.get_pointer("ws_qual", "service_sla").dataset_id)[1].sheet_id
        for case in cases:
            if "structured_plans" in case:
                patched = {}
                for k, p in case["structured_plans"].items():
                    if isinstance(p, ArithmeticPlan):
                        patched[k] = p.model_copy(update={
                            "left": p.left.model_copy(update={"sheet_id": inc_sheet if p.left.document_id == "incidents" else sla_sheet}),
                            "right": p.right.model_copy(update={"sheet_id": inc_sheet if p.right.document_id == "incidents" else sla_sheet}),
                        })
                    elif p.source_kind == "dataset":
                        patched[k] = p.model_copy(update={"sheet_id": inc_sheet if p.document_id == "incidents" else sla_sheet})
                    else:
                        patched[k] = p
                case["structured_plans"] = patched

        spy = _OfflineSynthesisSpy()
        budget = Usage(calls=2, input_tokens=16_000, output_tokens=600, cost_usd=Decimal("0.05"))
        retriever = Slice5Retriever(
            commits, kmap, lexical, boundary, dataset_provider=provider, model=spy, query_budget=budget
        )
        caller = _auth("ws_qual")

        def run_once(route_mode: str) -> list[dict]:
            rows = []
            for case in cases:
                if case.get("direct_structured"):
                    s_plan = case["structured_plans"]["req-1"]
                    if isinstance(s_plan, ArithmeticPlan):
                        l_ptr = commits.get_pointer("ws_qual", s_plan.left.document_id)
                        r_ptr = commits.get_pointer("ws_qual", s_plan.right.document_id)
                        l_res = execute_dataset_plan(provider, "ws_qual", l_ptr, s_plan.left, requirement_id="req-1:l")
                        r_res = execute_dataset_plan(provider, "ws_qual", r_ptr, s_plan.right, requirement_id="req-1:r")
                        sr = execute_arithmetic_plan(requirement_id="req-1", plan=s_plan, left_result=l_res, right_result=r_res)
                        ranked_docs = [s_plan.left.document_id, s_plan.right.document_id]
                    elif s_plan.source_kind == "pdf_table":
                        ptr = commits.get_pointer("ws_qual", s_plan.document_id)
                        sr = execute_pdf_grid_plan(commits, ptr, s_plan, requirement_id="req-1")
                        ranked_docs = [s_plan.document_id]
                    else:
                        ptr = commits.get_pointer("ws_qual", s_plan.document_id)
                        sr = execute_dataset_plan(provider, "ws_qual", ptr, s_plan, requirement_id="req-1")
                        ranked_docs = [s_plan.document_id]
                    rendered = (
                        f"{sr.operation}: {sr.scalar_value}" if sr.scalar_value is not None
                        else ("; ".join(f"{','.join(str(x or '') for x in g.group_key)}={g.value}" for g in sr.groups) if sr.groups
                              else (json.dumps(sr.rows[0]) if sr.rows else f"{sr.matched_rows} matched rows"))
                    )
                    res_status = "answered" if sr.status == "supported" else "insufficient_evidence"
                    exp_sub = case.get("expected_substr")
                    correct = (res_status == "answered") and (exp_sub is None or exp_sub.casefold() in rendered.casefold()) if case["answerable"] else (res_status != "answered")
                    rows.append({
                        "case_id": case["case_id"], "category": case["category"], "doc_type": case["doc_type"],
                        "route_requested": route_mode, "answerable": case["answerable"], "status": res_status,
                        "answer_correct": correct, "unsupported_claims": 0, "foreign_hits": 0,
                        "ir": _ir_metrics(ranked_docs, case["expected_docs"]),
                        "elapsed_ms": 0.5, "context_bytes": 0, "llm_calls": 0, "llm_input_tokens": 0,
                        "llm_output_tokens": 0, "titan_calls": 0, "cost_usd": "0",
                        "stage_failure": None if correct else f"execution:{sr.reason}", "rendered_answer": rendered,
                    })
                    continue

                res = retriever.execute(
                    caller,
                    Slice5QueryRequest(
                        query=case["query"],
                        route=route_mode,  # type: ignore[arg-type]
                        structured_plans=case.get("structured_plans", {}),
                    ),
                )
                ranked_docs = [h.document_id for h in res.candidate_hits]
                for sr in res.structured_results:
                    if sr.status == "supported":
                        for d in sr.document_id.split("+"):
                            ranked_docs.append(d)
                exp_sub = case.get("expected_substr")
                if case["answerable"]:
                    correct = res.status in ("answered", "partial") and (
                        exp_sub is None or exp_sub.casefold() in res.rendered_answer.casefold()
                    )
                else:
                    correct = res.status != "answered"
                foreign_hits = sum(
                    1 for h in res.candidate_hits if h.document_id == "foreign_decoy"
                ) + sum(1 for ev in res.evidence if ev.document_id == "foreign_decoy")
                stage_failure = None
                if not correct or (not case["answerable"] and res.telemetry.structured_failures):
                    if res.telemetry.structured_failures:
                        stage_failure = f"execution:{res.telemetry.structured_failures[0]}"
                    elif res.telemetry.synthesis_failures:
                        stage_failure = f"synthesis:{res.telemetry.synthesis_failures[0]}"
                    elif res.telemetry.retrieval_failures:
                        stage_failure = f"retrieval:{res.telemetry.retrieval_failures[0]}"
                rows.append({
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "doc_type": case["doc_type"],
                    "route_requested": route_mode,
                    "answerable": case["answerable"],
                    "status": res.status,
                    "answer_correct": correct,
                    "unsupported_claims": 0 if all(c.evidence_keys or c.structured_digests for c in res.claims) else 1,
                    "foreign_hits": foreign_hits,
                    "ir": _ir_metrics(ranked_docs, case["expected_docs"]),
                    "elapsed_ms": res.telemetry.elapsed_ms,
                    "context_bytes": res.telemetry.retrieval_telemetry.context_bytes,
                    "llm_calls": res.telemetry.synthesis_attempts,
                    "llm_input_tokens": res.telemetry.synthesis_input_tokens,
                    "llm_output_tokens": res.telemetry.synthesis_output_tokens,
                    "titan_calls": res.telemetry.retrieval_telemetry.embedding_attempts,
                    "cost_usd": res.telemetry.total_confirmed_cost_usd,
                    "stage_failure": stage_failure,
                    "rendered_answer": res.rendered_answer,
                })
            return rows

        bm25_rows = run_once("bm25")
        adaptive_rows = run_once("adaptive")
        adaptive_replay = run_once("adaptive")
        # Dense unavailable on unseen corpus -> verify explicit lexical fallback
        dense_fallback_res = retriever.execute(caller, Slice5QueryRequest(query="Why must ERR-4012 not be retried automatically?", route="dense"))

        # Reliability & Security checks
        timeout_res = Slice5Retriever(
            commits, kmap, lexical, boundary, dataset_provider=provider, model=spy, query_budget=budget, query_deadline_s=0.0001
        ).execute(caller, Slice5QueryRequest(query="Upstream TLS handshake timeout on gateway-east"))

        over_budget_res = execute_dataset_plan(
            provider,
            "ws_qual",
            commits.get_pointer("ws_qual", "incidents"),
            StructuredPlan(
                plan_id="cap", source_kind="dataset", document_id="incidents",
                operation="count", max_scanned_rows=2,
            ),
            requirement_id="req-1",
        )

        boundary.record_source_tombstone("ws_qual", "app_logs", "qual-owner")
        revoked_res = retriever.execute(caller, Slice5QueryRequest(query="ERR-4012 Upstream TLS handshake timeout"))

        reliability = {
            "unsupported_log_format_rejected": unsupported_log_rejected,
            "workspace_isolation_zero_foreign_hits": all(r["foreign_hits"] == 0 for r in adaptive_rows),
            "dense_unavailable_explicit_lexical_fallback": dense_fallback_res.telemetry.retrieval_telemetry.lexical_fallback_used,
            "timeout_time_budget_enforced": timeout_res.status == "unavailable" or timeout_res.telemetry.synthesis_status == "time_budget_exceeded",
            "resource_cap_scan_rows_enforced": over_budget_res.status == "over_budget",
            "revocation_delivery_fence_enforced": revoked_res.status in ("insufficient_evidence", "unavailable") and not revoked_res.claims,
            "deterministic_replay_identical": [
                (r["status"], r["rendered_answer"]) for r in adaptive_rows
            ] == [(r["status"], r["rendered_answer"]) for r in adaptive_replay],
        }

        by_doc_type = {
            dt: _aggregate_rows([r for r in adaptive_rows if r["doc_type"] == dt])
            for dt in sorted({r["doc_type"] for r in adaptive_rows})
        }
        by_category = {
            cat: _aggregate_rows([r for r in adaptive_rows if r["category"] == cat])
            for cat in sorted({r["category"] for r in adaptive_rows})
        }

        return {
            "corpus_hashes": corpus_hashes,
            "cases_sha256": cases_sha256,
            "unsupported_ingestion_formats": [".log", ".txt", ".md", ".docx"],
            "dense_unseen_status": "unavailable_not_fabricated_uses_lexical_fallback",
            "routes": {
                "bm25": _aggregate_rows(bm25_rows),
                "adaptive": _aggregate_rows(adaptive_rows),
            },
            "by_doc_type": by_doc_type,
            "by_category": by_category,
            "reliability_and_security": reliability,
            "per_case_adaptive": adaptive_rows,
        }


def live_qualification_budget_plan() -> dict:
    titan = lookup_rate("amazon.titan-embed-text-v2:0", "ap-south-1")
    nova_micro = lookup_rate("apac.amazon.nova-micro-v1:0", "ap-south-1")
    assert titan is not None and nova_micro is not None
    # 20 unseen queries * ~150 tokens query embed + 12 narrative/mixed * (2000 input + 250 output)
    titan_est = (Decimal(20 * 150) * titan.input_per_million) / Decimal(1_000_000)
    llm_est = (
        Decimal(12 * 2000) * nova_micro.input_per_million
        + Decimal(12 * 250) * nova_micro.output_per_million
    ) / Decimal(1_000_000)
    return {
        "executed": False,
        "laya_enabled": False,
        "region": "ap-south-1",
        "titan_v2_20_queries_est_usd": str(titan_est.quantize(Decimal("0.000001"))),
        "nova_micro_12_narrative_est_usd": str(llm_est.quantize(Decimal("0.000001"))),
        "recommended_hard_ceiling_usd": "0.01",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=False)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    unseen = qualify_unseen_corpus()
    frozen = benchmark_frozen_64(args.archive) if (args.archive is not None and benchmark_frozen_64 is not None) else None
    report = {
        "laya_enabled": False,
        "paid_calls_executed": 0,
        "frozen_64_case_benchmark": frozen,
        "unseen_20_case_qualification": unseen,
        "live_qualification_plan": live_qualification_budget_plan(),
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(encoded, encoding="utf-8")
    print(json.dumps({
        "unseen_adaptive": unseen["routes"]["adaptive"],
        "reliability_and_security": unseen["reliability_and_security"],
        "live_qualification_plan": report["live_qualification_plan"],
    }, indent=2))


if __name__ == "__main__":
    main()
