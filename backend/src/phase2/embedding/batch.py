"""Bounded document-level and workspace-level Titan V2 batch embedding orchestration."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from threading import Event
from typing import Any

from aws.payroll import BudgetExceeded, Pricing, Scope, Usage, UsageLedger
from phase1.audit.pricing import calculate_token_cost_usd, lookup_rate
from phase2.embedding.admission import (
    admit_document_inputs,
    evaluate_evidence_admission,
    load_document_admission_inputs,
    load_document_rejections,
)
from phase2.embedding.cache import EmbeddingCache, EmbeddingCacheEntry, embedding_cache_key
from phase2.embedding.contracts import (
    ApprovedApprovalRecord,
    ApprovedInputGate,
    DocumentEmbeddingResult,
    EmbeddingRecordOutcome,
    EvidenceRejectionSet,
    ReadinessStatus,
    RejectionRecord,
    WorkspaceEmbeddingReport,
)
from phase2.embedding.persistence import (
    PersistentUsageLedger,
    persist_cache_for_execution,
    publish_document_artifacts,
)
from phase2.embedding.readiness import build_document_result, build_workspace_report
from phase2.embedding.titan import (
    AttemptOutcome,
    TitanEmbeddingCancelled,
    TitanEmbeddingClient,
    TitanEmbeddingConfig,
    TitanEmbeddingError,
    validate_embedding_vector,
)

__all__ = [
    "ApprovedApprovalRecord",
    "ApprovedInputGate",
    "DocumentEmbeddingResult",
    "EmbeddingRecordOutcome",
    "EvidenceRejectionSet",
    "ReadinessStatus",
    "RejectionRecord",
    "WorkspaceEmbeddingReport",
    "embed_document",
    "embed_workspace",
    "evaluate_evidence_admission",
]


def estimate_titan_tokens(text: str) -> tuple[int, int]:
    """Forecast the request and return a separate UTF-8 reservation."""
    size = len(text.encode("utf-8"))
    digits = sum("0" <= char <= "9" for char in text)
    estimate = size / 4
    # Saved provider telemetry has a different slope for dense numeric rows.
    if digits >= .35 * size:
        estimate += .55 * digits
    return max(1, math.ceil(estimate)), size


def _execute_dedup_group(
    key: str,
    pairs: list[tuple[dict[str, Any], str]],
    *,
    workspace_id: str,
    cfg: TitanEmbeddingConfig,
    execute: bool,
    active_cache: EmbeddingCache,
    active_client: TitanEmbeddingClient | None,
    active_ledger: UsageLedger,
    scope: Scope,
    pricing: Pricing | None,
    rate: Any,
    deadline: float,
    cancel_event: Event | None,
) -> tuple[str, EmbeddingRecordOutcome]:
    primary, tier = pairs[0]
    text = primary["text"]
    csha = primary["content_sha256"]
    orig_csha = primary.get("original_content_sha256", csha)
    was_sanitized = bool(primary.get("sanitized", False))
    sver = str(primary.get("source", {}).get("source_version", ""))
    est, res = estimate_titan_tokens(text)

    cached = active_cache.get(key)
    if cached is not None:
        validate_embedding_vector(list(cached.vector), expected_dimensions=cfg.dimensions, normalize=cfg.normalize)
        return key, EmbeddingRecordOutcome(
            input_id=primary["id"], type=primary["type"], admission_tier=tier,
            original_content_sha256=orig_csha, payload_sha256=csha, sanitized=was_sanitized,
            source_version=sver, cache_key=key,
            status="cached", estimated_tokens=est, reserved_tokens=0,
        )

    if not execute or active_client is None:
        return key, EmbeddingRecordOutcome(
            input_id=primary["id"], type=primary["type"], admission_tier=tier,
            original_content_sha256=orig_csha, payload_sha256=csha, sanitized=was_sanitized,
            source_version=sver, cache_key=key,
            status="planned", estimated_tokens=est, reserved_tokens=res,
        )

    attempt_outcomes: list[tuple[int | None, AttemptOutcome | bool]] = []

    def before_attempt(_idx: int) -> Callable[[int | None, AttemptOutcome | bool], None]:
        if pricing is None:
            raise BudgetExceeded(f"Unknown rate for model={cfg.model_id} region={cfg.region}")
        ticket = active_ledger._reserve(scope, pricing.usage(res, 0))

        def finish(in_tok: int | None, outcome: AttemptOutcome | bool) -> None:
            attempt_outcomes.append((in_tok, outcome))
            if outcome == "not_dispatched":
                actual = Usage()
            elif outcome == "throttled":
                actual = pricing.usage(0, 0)
            elif outcome in ("ok", False) and in_tok is not None:
                actual = pricing.usage(in_tok, 0)
            else:
                actual = None
            active_ledger._settle(scope, ticket, actual)

        return finish

    try:
        vec_res = active_client.embed(text, deadline=deadline, cancel_event=cancel_event, before_attempt=before_attempt)
        thr = sum(1 for _, o in attempt_outcomes if o == "throttled")
        unc = sum(1 for t, o in attempt_outcomes if o not in ("throttled", "not_dispatched") and (o == "uncertain" or o is True or t is None))
        conf_in = sum(t for t, o in attempt_outcomes if o in ("ok", False) and t is not None)
        conf_cost = calculate_token_cost_usd(conf_in, 0, rate) or Decimal(0)
        active_cache.put(EmbeddingCacheEntry(
            cache_key=key, workspace_id=workspace_id, model_id=cfg.model_id,
            dimensions=cfg.dimensions, normalize=cfg.normalize,
            content_sha256=csha, source_version=sver,
            vector=vec_res.vector, input_tokens=vec_res.input_tokens,
        ))
        return key, EmbeddingRecordOutcome(
            input_id=primary["id"], type=primary["type"], admission_tier=tier,
            original_content_sha256=orig_csha, payload_sha256=csha, sanitized=was_sanitized,
            source_version=sver, cache_key=key,
            status="embedded", estimated_tokens=est, reserved_tokens=res,
            actual_input_tokens=conf_in if unc == 0 else None,
            attempts=len(attempt_outcomes), retries=max(0, len(attempt_outcomes) - 1),
            throttled_calls=thr, uncertain_calls=unc, confirmed_cost_usd=str(conf_cost),
            request_id=vec_res.request_id,
        )
    except (TitanEmbeddingError, BudgetExceeded, ValueError) as exc:
        thr = sum(1 for _, o in attempt_outcomes if o == "throttled")
        unc = sum(1 for t, o in attempt_outcomes if o not in ("throttled", "not_dispatched") and (o == "uncertain" or o is True or t is None))
        conf_in = sum(t for t, o in attempt_outcomes if o in ("ok", False) and t is not None)
        conf_cost = calculate_token_cost_usd(conf_in, 0, rate) or Decimal(0)
        return key, EmbeddingRecordOutcome(
            input_id=primary["id"], type=primary["type"], admission_tier=tier,
            original_content_sha256=orig_csha, payload_sha256=csha, sanitized=was_sanitized,
            source_version=sver, cache_key=key,
            status="failed", estimated_tokens=est, reserved_tokens=res,
            actual_input_tokens=conf_in if attempt_outcomes and unc == 0 else None,
            attempts=len(attempt_outcomes), retries=max(0, len(attempt_outcomes) - 1),
            throttled_calls=thr, uncertain_calls=unc, confirmed_cost_usd=str(conf_cost), reason=str(exc),
        )


def embed_document(
    doc_dir: Path,
    *,
    workspace_id: str,
    gate: ApprovedInputGate | None = None,
    rejections: EvidenceRejectionSet | None = None,
    require_manual_gate: bool = False,
    execute: bool = False,
    config: TitanEmbeddingConfig | None = None,
    client: TitanEmbeddingClient | None = None,
    cache: EmbeddingCache | None = None,
    cache_path: Path | None = None,
    ledger: UsageLedger | None = None,
    budget_state_path: Path | None = None,
    doc_budget: Usage | None = None,
    global_budget: Usage | None = None,
    readiness_dir: Path | None = None,
    max_workers: int = 2,
    timeout_s: float = 120.0,
    deadline: float | None = None,
    cancel_event: Event | None = None,
) -> DocumentEmbeddingResult:
    """Orchestrate bounded, idempotent embedding generation for a single document."""
    cfg = config or TitanEmbeddingConfig()
    if execute and (doc_budget is None or doc_budget.calls <= 0 or doc_budget.input_tokens <= 0 or doc_budget.cost_usd <= 0):
        raise ValueError("Explicit positive doc_budget is required for live execution")
    if execute and readiness_dir is not None and cache_path is None:
        raise ValueError("cache_path is required to publish embedding readiness")

    manifest_sha, eligible, unresolved, coverage_blockers = load_document_admission_inputs(doc_dir)
    doc_rejections = rejections if rejections is not None else load_document_rejections(doc_dir)
    admission = admit_document_inputs(
        doc_dir.name, manifest_sha, eligible, unresolved,
        gate=gate, rejections=doc_rejections, require_manual_gate=require_manual_gate,
    )

    active_cache = cache if cache is not None else EmbeddingCache()
    active_ledger = (
        ledger if ledger is not None
        else (PersistentUsageLedger(budget_state_path) if budget_state_path is not None else UsageLedger())
    )
    scope = Scope(workspace_id, doc_dir.name)
    if global_budget is not None:
        active_ledger.configure_global(global_budget)
    if doc_budget is not None:
        active_ledger.configure(scope, doc_budget)
    rate = lookup_rate(cfg.model_id, cfg.region)
    pricing = Pricing(rate.input_per_million, rate.output_per_million) if rate is not None else None
    active_client = client if client is not None else (TitanEmbeddingClient(config=cfg) if execute else None)

    dedup: dict[str, list[tuple[dict[str, Any], str]]] = {}
    for rec, tier in admission.admitted_pairs:
        sver = str(rec.get("source", {}).get("source_version", ""))
        key = embedding_cache_key(
            workspace_id=workspace_id, model_id=cfg.model_id, dimensions=cfg.dimensions,
            normalize=cfg.normalize, content_sha256=rec["content_sha256"], source_version=sver,
        )
        dedup.setdefault(key, []).append((rec, tier))

    eff_deadline = deadline if deadline is not None else (time.perf_counter() + timeout_s)
    group_results: dict[str, EmbeddingRecordOutcome] = {}
    if dedup:
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(dedup)))) as pool:
            for key, outcome in pool.map(
                lambda kv: _execute_dedup_group(
                    kv[0], kv[1], workspace_id=workspace_id, cfg=cfg, execute=execute,
                    active_cache=active_cache, active_client=active_client,
                    active_ledger=active_ledger, scope=scope, pricing=pricing,
                    rate=rate, deadline=eff_deadline, cancel_event=cancel_event,
                ),
                dedup.items(),
            ):
                group_results[key] = outcome

    outcomes: list[EmbeddingRecordOutcome] = []
    for rec, tier in admission.admitted_pairs:
        sver = str(rec.get("source", {}).get("source_version", ""))
        key = embedding_cache_key(
            workspace_id=workspace_id, model_id=cfg.model_id, dimensions=cfg.dimensions,
            normalize=cfg.normalize, content_sha256=rec["content_sha256"], source_version=sver,
        )
        base = group_results[key]
        if base.input_id == rec["id"]:
            outcomes.append(base)
        else:
            outcomes.append(EmbeddingRecordOutcome(
                input_id=rec["id"], type=rec["type"], admission_tier=tier,
                original_content_sha256=rec.get("original_content_sha256", rec["content_sha256"]),
                payload_sha256=rec["content_sha256"], sanitized=bool(rec.get("sanitized", False)),
                source_version=sver, cache_key=key,
                status="cached" if base.status in ("embedded", "cached") else base.status,
                estimated_tokens=base.estimated_tokens, reserved_tokens=0, reason=base.reason,
            ))

    result = build_document_result(
        doc_name=doc_dir.name, workspace_id=workspace_id, cfg=cfg, manifest_sha=manifest_sha,
        eligible_count=len(eligible), unresolved_count=len(unresolved), admission=admission,
        outcomes=outcomes, group_results=group_results,
        deduplicated_count=max(0, len(admission.admitted_pairs) - len(dedup)),
        rate=rate, execute=execute,
        coverage_blockers=coverage_blockers,
    )
    if execute:
        persist_cache_for_execution(
            active_cache, cache_path, readiness_dir=readiness_dir,
            embedded_count=result.embedded_count, cached_count=result.cached_count,
        )
        if readiness_dir is not None:
            publish_document_artifacts(readiness_dir, doc_dir.name, admission.admitted_pairs, result)
    return result


def embed_workspace(
    output_dir: Path,
    *,
    workspace_id: str = "default",
    gate: ApprovedInputGate | None = None,
    require_manual_gate: bool = False,
    execute: bool = False,
    config: TitanEmbeddingConfig | None = None,
    client: TitanEmbeddingClient | None = None,
    cache: EmbeddingCache | None = None,
    cache_path: Path | None = None,
    ledger: UsageLedger | None = None,
    budget_state_path: Path | None = None,
    workspace_budget: Usage | None = None,
    doc_budget: Usage | None = None,
    readiness_dir: Path | None = None,
    max_workers: int = 2,
    timeout_s: float = 120.0,
    deadline: float | None = None,
    cancel_event: Event | None = None,
) -> WorkspaceEmbeddingReport:
    """Orchestrate bounded batch embedding generation across all documents in output_dir."""
    cfg = config or TitanEmbeddingConfig()
    if execute:
        for name, b in (("workspace_budget", workspace_budget), ("doc_budget", doc_budget)):
            if b is None or b.calls <= 0 or b.input_tokens <= 0 or b.cost_usd <= 0:
                raise ValueError(f"Explicit positive {name} is required for live execution")

    active_ledger = (
        ledger if ledger is not None
        else (PersistentUsageLedger(budget_state_path) if budget_state_path is not None else UsageLedger())
    )
    if workspace_budget is not None:
        active_ledger.configure_global(workspace_budget)
    active_cache = cache if cache is not None else EmbeddingCache()
    active_client = client if client is not None else (TitanEmbeddingClient(config=cfg) if execute else None)
    workspace_deadline = deadline if deadline is not None else (time.perf_counter() + timeout_s)

    doc_dirs = sorted(p.parent for p in output_dir.glob("*/embedding_inputs.json"))
    results: list[DocumentEmbeddingResult] = []
    for d in doc_dirs:
        if cancel_event is not None and cancel_event.is_set():
            break
        if execute and time.perf_counter() >= workspace_deadline:
            break
        results.append(embed_document(
            d, workspace_id=workspace_id, gate=gate, require_manual_gate=require_manual_gate,
            execute=execute, config=cfg, client=active_client, cache=active_cache,
            cache_path=cache_path, ledger=active_ledger, doc_budget=doc_budget,
            readiness_dir=readiness_dir, max_workers=max_workers, timeout_s=timeout_s,
            deadline=workspace_deadline, cancel_event=cancel_event,
        ))
    return build_workspace_report(execute=execute, workspace_id=workspace_id, cfg=cfg, results=results)
