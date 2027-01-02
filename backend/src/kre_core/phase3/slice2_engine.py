"""Phase 3 Slice 2 engine: planning, capability-aware routing, and structured execution."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

from src.kre_core.phase2 import (
    CommittedSnapshotReader,
    EvidenceSupportStatus,
    ExecutionResult,
    Phase3DeliveryGate,
    detect_and_parse_logs,
    execute_structured_plan,
)

from .contracts import (
    BudgetUsage,
    FailureKind,
    HydratedEvidence,
    QueryBudget,
    QueryOutcomeStatus,
    StageName,
    StageStatus,
    StageTrace,
)
from .exact_lookup import run_exact_lookup
from .hydrator import hydrate_chunk_record, hydrate_region_record, validate_citations_and_gate
from .planner import QueryPlanResult, decompose_query
from .query_parser import normalize_query_text, parse_exact_references
from .router import CapabilityRouteDecision, RegisteredDatasetEntry, route_requirements

__all__ = [
    "Phase3Slice2Engine",
    "RequirementExecutionResult",
    "Slice2QueryRequest",
    "Slice2QueryResult",
]


@dataclass(frozen=True)
class RequirementExecutionResult:
    requirement_id: str
    capability: str
    status: Literal["resolved", "partial", "ambiguous", "unsupported", "incomplete", "unresolved", "no_evidence", "rejected"]
    structured_result: ExecutionResult | None = None
    evidence: tuple[HydratedEvidence, ...] = ()
    quarantined_inspection: tuple[HydratedEvidence, ...] = ()
    ambiguous_candidates: tuple[dict, ...] = ()
    failure_kind: FailureKind | None = None
    reason: str = ""


@dataclass(frozen=True)
class Slice2QueryRequest:
    workspace_id: str
    query: str
    explicit_source_ids: tuple[str, ...] | None = None
    top_k: int = 10
    include_uncertain: bool = True
    include_quarantined_for_inspection: bool = False
    budget: QueryBudget = field(default_factory=QueryBudget)


@dataclass(frozen=True)
class Slice2QueryResult:
    status: QueryOutcomeStatus
    workspace_id: str
    pinned_generation: str
    live_generation: str
    query: str
    plan_result: QueryPlanResult | None
    route_decisions: tuple[CapabilityRouteDecision, ...]
    requirement_results: tuple[RequirementExecutionResult, ...]
    missing_operands: tuple[str, ...]
    incomplete_parse: bool
    planner_invocation_required: bool
    stages: tuple[StageTrace, ...]
    budget_usage: BudgetUsage
    delivery_gate: Phase3DeliveryGate
    failure_kind: FailureKind | None = None
    failure_reason: str = ""
    total_elapsed_ms: float = 0.0
    provider_calls: int = 0
    tokens_used: int = 0
    semantic_verified: bool = False
    delivery_scope: Literal["evidence_retrieval_only", "answer_verified"] = "evidence_retrieval_only"


def _denied_gate(ws_id: str, pinned_gen: str, live_gen: str, reason: str, unmet: tuple[str, ...] = ("R1",)) -> Phase3DeliveryGate:
    return Phase3DeliveryGate(
        workspace_id=ws_id,
        pinned_generation=pinned_gen,
        live_generation=live_gen,
        authorized=False,
        revoked_source_ids=(),
        support_status=EvidenceSupportStatus.INSUFFICIENT,
        unmet_requirement_ids=unmet,
        contradictions_detected=False,
        deliverable=False,
        reason=reason,
    )


class Phase3Slice2Engine:
    """Slice 2 engine: deterministic planning, capability routing, and restricted structured execution."""

    def __init__(
        self,
        reader_factory: Callable[[str], CommittedSnapshotReader],
        *,
        registered_datasets: Sequence[RegisteredDatasetEntry] = (),
    ) -> None:
        self._reader_factory = reader_factory
        self._registered_datasets = tuple(registered_datasets)

    def execute(self, request: Slice2QueryRequest) -> Slice2QueryResult:
        t_start = time.perf_counter()
        ws_id = request.workspace_id.strip()
        stages: list[StageTrace] = []

        def _finish(
            status: QueryOutcomeStatus,
            *,
            pinned_gen: str = "none",
            live_gen: str = "none",
            plan_res: QueryPlanResult | None = None,
            routes: tuple[CapabilityRouteDecision, ...] = (),
            req_results: tuple[RequirementExecutionResult, ...] = (),
            gate: Phase3DeliveryGate | None = None,
            fk: FailureKind | None = None,
            reason: str = "",
        ) -> Slice2QueryResult:
            ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            ev_count = sum(len(rr.evidence) for rr in req_results)
            return Slice2QueryResult(
                status=status,
                workspace_id=ws_id,
                pinned_generation=pinned_gen,
                live_generation=live_gen,
                query=request.query,
                plan_result=plan_res,
                route_decisions=routes,
                requirement_results=req_results,
                missing_operands=plan_res.missing_operands if plan_res else (),
                incomplete_parse=plan_res.incomplete_parse if plan_res else False,
                planner_invocation_required=bool(
                    (plan_res and plan_res.requires_optional_planner)
                    or any(rr.status in {"unresolved", "incomplete"} for rr in req_results)
                ),
                stages=tuple(stages),
                budget_usage=BudgetUsage(elapsed_ms=ms, candidates_returned=ev_count, citations_returned=ev_count),
                delivery_gate=gate or _denied_gate(ws_id, pinned_gen, live_gen, reason),
                failure_kind=fk,
                failure_reason=reason,
                total_elapsed_ms=ms,
                provider_calls=0,
                tokens_used=0,
            )

        # Stage 1: Auth & snapshot pinning.
        t0 = time.perf_counter()
        if not ws_id:
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.UNAUTHORIZED, 0.0, failure_kind=FailureKind.AUTH_FAILURE, failure_reason="empty_workspace_id"))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, fk=FailureKind.AUTH_FAILURE, reason="empty_workspace_id")
        try:
            reader = self._reader_factory(ws_id)
            snap = reader.assert_active_and_authorized(source_ids=request.explicit_source_ids)
        except PermissionError as exc:
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.UNAUTHORIZED, round((time.perf_counter() - t0) * 1000.0, 3), failure_kind=FailureKind.REVOKED_SOURCE, failure_reason=str(exc)))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, fk=FailureKind.REVOKED_SOURCE, reason=str(exc))
        except (LookupError, ValueError) as exc:
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.UNAUTHORIZED, round((time.perf_counter() - t0) * 1000.0, 3), failure_kind=FailureKind.AUTH_FAILURE, failure_reason=str(exc)))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, fk=FailureKind.AUTH_FAILURE, reason=str(exc))
        except RuntimeError as exc:
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.FAILED, round((time.perf_counter() - t0) * 1000.0, 3), failure_kind=FailureKind.STALE_SNAPSHOT, failure_reason=str(exc)))
            return _finish(QueryOutcomeStatus.STALE_SNAPSHOT, fk=FailureKind.STALE_SNAPSHOT, reason=str(exc))
        pinned_gen = snap.generation
        stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.OK, round((time.perf_counter() - t0) * 1000.0, 3), source_ids=request.explicit_source_ids if request.explicit_source_ids is not None else snap.source_ids))

        # Stage 2: Deterministic query decomposition.
        t1 = time.perf_counter()
        sources = reader.list_sources()
        km = reader.get_knowledge_map()
        plan_res = decompose_query(
            request.query,
            workspace_id=ws_id,
            pinned_generation=pinned_gen,
            available_sources=sources,
            km=km,
            explicit_source_ids=request.explicit_source_ids,
        )
        if not plan_res.planned_requirements:
            stages.append(StageTrace(StageName.QUERY_ANALYSIS, StageStatus.FAILED, round((time.perf_counter() - t1) * 1000.0, 3), failure_kind=FailureKind.PLANNING_FAILURE, failure_reason=plan_res.unresolved_reason))
            return _finish(QueryOutcomeStatus.ERROR, pinned_gen=pinned_gen, live_gen=pinned_gen, plan_res=plan_res, fk=FailureKind.PLANNING_FAILURE, reason=plan_res.unresolved_reason)
        qa_status = StageStatus.PARTIAL if plan_res.incomplete_parse else StageStatus.OK
        stages.append(StageTrace(StageName.QUERY_ANALYSIS, qa_status, round((time.perf_counter() - t1) * 1000.0, 3), detail=f"reqs={len(plan_res.planned_requirements)}:cmp={plan_res.is_comparison}:incomplete={plan_res.incomplete_parse}"))

        # Stage 3: Capability-aware routing.
        t2 = time.perf_counter()
        routes = route_requirements(
            plan_res,
            reader,
            registered_datasets=self._registered_datasets,
            explicit_source_ids=request.explicit_source_ids,
        )
        stages.append(StageTrace(StageName.ROUTING, StageStatus.OK, round((time.perf_counter() - t2) * 1000.0, 3), detail=",".join(f"{r.requirement_id}:{r.capability}:{r.status}" for r in routes)))

        # Stages 4, 5, 7: Execute each routed requirement independently.
        t3 = time.perf_counter()
        regions = reader.get_regions()
        chunks = reader.get_chunks()
        region_by_id = {str(r.get("evidence_id", "")): r for r in regions}
        chunk_by_id = {str(c.get("chunk_id", "")): c for c in chunks}
        req_results: list[RequirementExecutionResult] = []
        all_hydrated: list[HydratedEvidence] = []
        struct_ran = False

        for pr, rd in zip(plan_res.planned_requirements, routes):
            rid = pr.requirement.requirement_id
            if rd.status == "unsupported":
                req_results.append(RequirementExecutionResult(rid, rd.capability, "unsupported", failure_kind=FailureKind.UNSUPPORTED_SLICE, reason=rd.reason))
                continue
            if rd.status == "ambiguous":
                req_results.append(RequirementExecutionResult(rid, rd.capability, "ambiguous", ambiguous_candidates=rd.ambiguity_candidates, failure_kind=FailureKind.AMBIGUOUS_REFERENCE, reason=rd.reason))
                continue
            if rd.status == "unavailable":
                fk_unav = FailureKind.STALE_SNAPSHOT if rd.reason.startswith("stale_source_version:") else None
                req_results.append(RequirementExecutionResult(rid, rd.capability, "no_evidence", failure_kind=fk_unav, reason=rd.reason))
                continue

            if rd.structured_plan is not None and rd.matched_dataset is not None:
                struct_ran = True
                ex = execute_structured_plan(rd.matched_dataset, rd.structured_plan)
                if ex.status == "REJECTED_PLAN":
                    req_results.append(RequirementExecutionResult(rid, rd.capability, "rejected", structured_result=ex, failure_kind=FailureKind.EXECUTION_FAILURE, reason=ex.error or "rejected_plan"))
                elif ex.status == "INCOMPLETE_EXECUTION":
                    req_results.append(RequirementExecutionResult(rid, rd.capability, "incomplete", structured_result=ex, failure_kind=FailureKind.EXECUTION_FAILURE, reason=ex.error or "incomplete_execution"))
                elif ex.status == "EMPTY":
                    req_results.append(RequirementExecutionResult(rid, rd.capability, "no_evidence", structured_result=ex, reason="empty_selection"))
                else:
                    req_results.append(RequirementExecutionResult(rid, rd.capability, "resolved", structured_result=ex, reason=f"digest={ex.selection_digest[:12]}"))
                continue

            if rd.capability == "txt_log":
                q_toks = [t for t in normalize_query_text(pr.requirement.target).lower().split() if len(t) >= 2]
                matched_ev: list[HydratedEvidence] = []
                for sid in rd.candidate_source_ids:
                    src_regs = [r for r in regions if str(r.get("source_id", "")) == sid and r.get("disposition") != "excluded"]
                    parsed = detect_and_parse_logs([str(r.get("raw_text", "")) for r in src_regs])
                    for ev_log in parsed.events:
                        if any(tok in ev_log.message.lower() for tok in q_toks) and ev_log.line_start - 1 < len(src_regs):
                            reg = src_regs[ev_log.line_start - 1]
                            matched_ev.append(hydrate_region_record(reg, workspace_id=ws_id, matched_by="exact", score=1.0, rank=len(matched_ev) + 1, match_precision="exact_record"))
                all_hydrated.extend(matched_ev)
                req_results.append(RequirementExecutionResult(rid, "txt_log", "resolved" if matched_ev else "no_evidence", evidence=tuple(matched_ev)))
                continue

            # Exact reference lookup first for exact/formula/figure routes, then soft-boosted BM25 fallback.
            refs = parse_exact_references(pr.requirement.target, sources)
            ev_list: list[HydratedEvidence] = []
            q_list: list[HydratedEvidence] = []
            scope_tuple = tuple(rd.candidate_source_ids) if request.explicit_source_ids is not None else None
            if refs:
                ex_out = run_exact_lookup(reader, refs, explicit_source_ids=scope_tuple, include_uncertain=request.include_uncertain, query_text=pr.requirement.target)
                if ex_out.status == "ambiguous":
                    req_results.append(RequirementExecutionResult(rid, rd.capability, "ambiguous", ambiguous_candidates=ex_out.ambiguous_candidates, failure_kind=FailureKind.AMBIGUOUS_REFERENCE, reason=ex_out.detail))
                    continue
                if ex_out.status in {"found", "quarantined_only"}:
                    for i, h in enumerate(ex_out.active_hits[: request.budget.max_citations], start=1):
                        ev_list.append(
                            hydrate_region_record(h.record, workspace_id=ws_id, matched_by="exact", score=1.0, rank=i, match_precision=h.match_precision)
                            if h.record_kind == "region"
                            else hydrate_chunk_record(h.record, region_by_id, workspace_id=ws_id, matched_by="exact", score=1.0, rank=i, match_precision=h.match_precision)
                        )
                    if request.include_quarantined_for_inspection:
                        for i, h in enumerate(ex_out.quarantined_hits[: request.budget.max_citations], start=1):
                            q_list.append(hydrate_region_record(h.record, workspace_id=ws_id, matched_by="exact", score=0.0, rank=i, match_precision=h.match_precision))
                    all_hydrated.extend(ev_list)
                    st_r: Literal["resolved", "partial"] = "resolved" if ev_list else "partial"
                    req_results.append(RequirementExecutionResult(rid, rd.capability, st_r, evidence=tuple(ev_list), quarantined_inspection=tuple(q_list), reason=ex_out.detail))
                    continue

            bm_hits = reader.search_bm25(pr.requirement.target, top_k=min(request.top_k, request.budget.max_candidates), source_ids=scope_tuple, include_uncertain=request.include_uncertain)
            boosts = rd.km_soft_boosts or {}
            scored = sorted(
                [(bh.score + 0.5 * (boosts.get(f"section:{bh.chunk_id}", 0.0) + boosts.get(f"source:{bh.source_id}", 0.0)), bh) for bh in bm_hits],
                key=lambda x: -x[0],
            )
            for idx, (sc, bh) in enumerate(scored, start=1):
                ck = chunk_by_id.get(bh.chunk_id)
                if ck is not None:
                    ev_list.append(hydrate_chunk_record(ck, region_by_id, workspace_id=ws_id, matched_by="bm25", score=sc, rank=idx, match_precision="approximate_lexical"))
            all_hydrated.extend(ev_list)
            req_results.append(RequirementExecutionResult(rid, rd.capability, "resolved" if ev_list else "no_evidence", evidence=tuple(ev_list)))

        elapsed_ret = round((time.perf_counter() - t3) * 1000.0, 3)
        stages.append(StageTrace(StageName.RETRIEVAL, StageStatus.OK, elapsed_ret, detail=f"reqs_executed={len(req_results)}"))
        stages.append(StageTrace(StageName.STRUCTURED_EXECUTION, StageStatus.OK if struct_ran else StageStatus.SKIPPED, 0.0))
        stages.append(StageTrace(StageName.GRAPH_RESOLUTION, StageStatus.NOT_IMPLEMENTED, 0.0, detail="deferred_to_slice_3"))
        stages.append(StageTrace(StageName.HYDRATION, StageStatus.OK if all_hydrated else StageStatus.EMPTY, 0.0, detail=f"hydrated={len(all_hydrated)}"))
        stages.append(StageTrace(StageName.VERIFICATION, StageStatus.NOT_IMPLEMENTED, 0.0, detail="deferred_to_slice_4"))
        stages.append(StageTrace(StageName.PACKET_CONSTRUCTION, StageStatus.NOT_IMPLEMENTED, 0.0, detail="deferred_to_slice_4"))
        stages.append(StageTrace(StageName.GENERATION, StageStatus.NOT_IMPLEMENTED, 0.0, detail="deferred_to_slice_5"))

        # Aggregate outcome status honestly.
        statuses = [rr.status for rr in req_results]
        out_fk: FailureKind | None = None
        out_reason = ""
        if plan_res.incomplete_parse:
            out_status = QueryOutcomeStatus.PARTIAL
            support = EvidenceSupportStatus.INSUFFICIENT
            out_reason = plan_res.unresolved_reason
        elif all(s == "resolved" for s in statuses):
            out_status = QueryOutcomeStatus.RESOLVED
            support = EvidenceSupportStatus.VERIFIED
            out_reason = "slice2_routed_not_semantically_verified"
        elif all(s == "unsupported" for s in statuses):
            out_status = QueryOutcomeStatus.ERROR
            support = EvidenceSupportStatus.INSUFFICIENT
            out_fk = FailureKind.UNSUPPORTED_SLICE
            out_reason = ";".join(rr.reason for rr in req_results if rr.reason)
        elif any(rr.failure_kind is FailureKind.STALE_SNAPSHOT for rr in req_results):
            out_status = QueryOutcomeStatus.STALE_SNAPSHOT
            support = EvidenceSupportStatus.INSUFFICIENT
            out_fk = FailureKind.STALE_SNAPSHOT
            out_reason = ";".join(rr.reason for rr in req_results if rr.reason)
        elif any(s == "ambiguous" for s in statuses) and not any(s == "resolved" for s in statuses):
            out_status = QueryOutcomeStatus.AMBIGUOUS
            support = EvidenceSupportStatus.INSUFFICIENT
            out_fk = FailureKind.AMBIGUOUS_REFERENCE
        elif any(s == "resolved" for s in statuses):
            out_status = QueryOutcomeStatus.PARTIAL
            support = EvidenceSupportStatus.UNCERTAIN_INSPECTION_ONLY
        else:
            out_status = QueryOutcomeStatus.NO_EVIDENCE
            support = EvidenceSupportStatus.INSUFFICIENT

        gate, live_gen, gate_err = validate_citations_and_gate(
            reader, all_hydrated, pinned_generation=pinned_gen,
            explicit_source_ids=request.explicit_source_ids, support_status=support,
            reason=out_reason,
        )
        stages.append(StageTrace(StageName.CITATION_VALIDATION, StageStatus.OK if gate_err is None else StageStatus.UNAUTHORIZED, 0.0))
        if gate_err == "stale_snapshot":
            return _finish(QueryOutcomeStatus.STALE_SNAPSHOT, pinned_gen=pinned_gen, live_gen=live_gen, plan_res=plan_res, routes=routes, gate=gate, fk=FailureKind.STALE_SNAPSHOT, reason=gate.reason)
        if gate_err in {"revoked_source", "auth_failure"}:
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, pinned_gen=pinned_gen, live_gen=live_gen, plan_res=plan_res, routes=routes, gate=gate, fk=FailureKind.REVOKED_SOURCE, reason=gate.reason)
        return _finish(out_status, pinned_gen=pinned_gen, live_gen=live_gen, plan_res=plan_res, routes=routes, req_results=tuple(req_results), gate=gate, fk=out_fk, reason=out_reason)
