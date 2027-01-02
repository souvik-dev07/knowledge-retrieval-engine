"""Phase 3 Slice 3: multi-section/doc retrieval, selective dense, slot-aware fusion, and graph context."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Literal, Sequence

from src.kre_core.phase2 import (
    CandidateHit,
    CommittedSnapshotReader,
    DatasetValueIndex,
    EvidenceSupportStatus,
    ExecutionResult,
    FusionPolicyName,
    Phase3DeliveryGate,
    RemovedCandidate,
    TrustLevel,
    candidate_preserving_fusion,
    default_titan_v2_spec,
    detect_and_parse_logs,
    execute_structured_plan,
    normalize_identifier_tokens,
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
from .discovery import DocumentDiscoveryResult, adaptive_discover_for_requirement, discover_sources_with_km, should_expand_graph
from .exact_lookup import run_exact_lookup
from .table_candidates import labelled_table_candidates
from .rank_lanes import verified_date_table_candidates, overview_candidates, consensus_relevant
from .hydrator import hydrate_chunk_record, hydrate_region_record, validate_citations_and_gate
from .planner import QueryPlanResult, decompose_query
from .query_parser import normalize_query_text, parse_exact_references
from .router import CapabilityRouteDecision, RegisteredDatasetEntry, route_requirements
from .telemetry import (
    ContextFunnelMetrics,
    ContextStageMetrics,
    DetailedStageName,
    ProviderUsageRecord,
    QueryTelemetry,
    QueryUsageLedger,
    StageTiming,
    measure_texts,
)

__all__ = [
    "ConflictingEvidencePair",
    "Phase3Slice3Engine",
    "RequirementSlice3Result",
    "Slice3QueryRequest",
    "Slice3QueryResult",
]

_NEG_POLARITY_RE = re.compile(r"\b(?:does not|do not|cannot|never|no\s+\w+|without|fails?\s+to)\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z]{4,}")
_CONFLICT_STOPWORDS = frozenset({
    "also", "been", "both", "does", "each", "ended", "from", "given", "have", "here", "into",
    "item", "items", "many", "more", "most", "much", "only", "other", "over", "page", "pages",
    "same", "shown", "since", "some", "such", "table", "than", "that", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "time", "under", "until", "upon",
    "using", "very", "were", "what", "when", "where", "which", "while", "with", "within",
    "without", "would", "could", "should", "will", "based", "between", "after", "before",
    "during", "about", "above", "below", "against", "among", "however", "including",
    "following", "compared", "different", "number", "model", "models", "paper", "study",
    "results", "figure", "section", "research", "approach", "method", "methods", "needs",
    "need", "make", "used", "using", "well", "part", "form", "data", "work", "year", "years",
    "provide", "provided", "example", "examples", "analysis", "report", "company", "factors",
})


@dataclass(frozen=True)
class ConflictingEvidencePair:
    """Unverified lexical polarity hint between two retrieved passages (not an established contradiction)."""

    requirement_id: str
    evidence_id_a: str
    evidence_id_b: str
    source_id_a: str
    source_id_b: str
    shared_terms: tuple[str, ...]
    reason: str
    status: Literal["unverified_hint"] = "unverified_hint"
    is_established_contradiction: bool = False


@dataclass(frozen=True)
class RequirementSlice3Result:
    requirement_id: str
    capability: str
    status: Literal["resolved", "partial", "ambiguous", "unsupported", "incomplete", "unresolved", "no_evidence", "rejected"]
    dense_status: Literal["used", "unavailable_no_saved_query_vector", "unavailable_not_ready", "skipped_non_narrative", "disabled"]
    primary_evidence: tuple[HydratedEvidence, ...] = ()
    dependency_context: tuple[HydratedEvidence, ...] = ()
    dropped_primary_count: int = 0
    quarantined_inspection: tuple[HydratedEvidence, ...] = ()
    structured_result: ExecutionResult | None = None
    direct_structured_result: object | None = None
    structured_source_id: str | None = None
    ambiguous_candidates: tuple[dict, ...] = ()
    km_boost_applied: bool = False
    fusion_policy_used: str = ""
    initial_union_count: int = 0
    fusion_removed: tuple[RemovedCandidate, ...] = ()
    candidate_rank_traces: tuple[dict[str, object], ...] = ()
    graph_trigger_reason: str = ""
    warnings: tuple[str, ...] = ()
    failure_kind: FailureKind | None = None
    reason: str = ""


@dataclass(frozen=True)
class Slice3QueryRequest:
    """Slice 3 request (zero new embeddings; saved_query_vectors used only on exact text match)."""

    workspace_id: str
    query: str
    explicit_source_ids: tuple[str, ...] | None = None
    top_k: int = 10
    include_uncertain: bool = True
    include_quarantined_for_inspection: bool = False
    saved_query_vectors: dict[str, tuple[float, ...]] | None = None
    enable_selective_dense: bool = True
    enable_graph_context: bool = True
    selective_graph: bool = True
    allow_llm_structured_planner: bool = False
    fusion_policy: FusionPolicyName = "union_budget_interleave"
    reserve_lexical: int = 3
    reserve_dense: int = 3
    km_max_sources: int | None = None
    adaptive_discovery: bool = True
    independent_schema_lane: bool = True
    cold_run: bool = False
    graph_max_hops: int = 1
    graph_max_nodes: int = 8
    graph_max_tokens: int = 3000
    budget: QueryBudget = field(default_factory=QueryBudget)


@dataclass(frozen=True)
class Slice3QueryResult:
    status: QueryOutcomeStatus
    workspace_id: str
    pinned_generation: str
    live_generation: str
    query: str
    plan_result: QueryPlanResult | None
    route_decisions: tuple[CapabilityRouteDecision, ...]
    requirement_results: tuple[RequirementSlice3Result, ...]
    supported_requirement_ids: tuple[str, ...]
    missing_requirement_ids: tuple[str, ...]
    ambiguous_requirement_ids: tuple[str, ...]
    complete_coverage: bool  # Retrieval-level requirement presence only (not semantic verification).
    conflicting_evidence: tuple[ConflictingEvidencePair, ...]  # Unverified lexical polarity hints only.
    total_primary_evidence: int
    total_dependency_context: int
    total_dropped_primary: int
    missing_operands: tuple[str, ...]
    incomplete_parse: bool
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
    discovery: DocumentDiscoveryResult | None = None
    telemetry: QueryTelemetry | None = None


def _detect_conflicts(req_results: Sequence[RequirementSlice3Result]) -> tuple[ConflictingEvidencePair, ...]:
    """Flag explicit polarity differences across distinct evidence items sharing >=3 content terms."""
    pairs: list[ConflictingEvidencePair] = []
    seen: set[tuple[str, str]] = set()
    for rr in req_results:
        evs = rr.primary_evidence
        for i in range(len(evs)):
            for j in range(i + 1, len(evs)):
                a, b = evs[i], evs[j]
                if a.citation.evidence_id == b.citation.evidence_id:
                    continue
                neg_a = bool(_NEG_POLARITY_RE.search(a.text))
                neg_b = bool(_NEG_POLARITY_RE.search(b.text))
                if neg_a == neg_b:
                    continue
                wa = {t for t in _WORD_RE.findall(a.text.lower()) if t not in _CONFLICT_STOPWORDS}
                wb = {t for t in _WORD_RE.findall(b.text.lower()) if t not in _CONFLICT_STOPWORDS}
                shared = sorted(wa & wb)
                if len(shared) >= 5:
                    key = tuple(sorted((a.citation.evidence_id, b.citation.evidence_id)))
                    if key in seen:
                        continue
                    seen.add(key)  # type: ignore[arg-type]
                    pairs.append(
                        ConflictingEvidencePair(
                            requirement_id=rr.requirement_id,
                            evidence_id_a=a.citation.evidence_id,
                            evidence_id_b=b.citation.evidence_id,
                            source_id_a=a.citation.source_id,
                            source_id_b=b.citation.source_id,
                            shared_terms=tuple(shared[:6]),
                            reason="unverified_lexical_polarity_hint_requires_slice4_verification",
                            status="unverified_hint",
                            is_established_contradiction=False,
                        )
                    )
                    if len(pairs) >= 5:
                        return tuple(pairs)
    return tuple(pairs)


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


class Phase3Slice3Engine:
    """Complex multi-requirement retrieval engine preserving primary hits and strict zero paid calls."""

    def __init__(
        self,
        reader_factory: Callable[[str], CommittedSnapshotReader],
        *,
        registered_datasets: Sequence[RegisteredDatasetEntry] = (),
        value_index: DatasetValueIndex | None = None,
        structured_planner: object | None = None,
    ) -> None:
        self._reader_factory = reader_factory
        self._registered_datasets = tuple(registered_datasets)
        self._value_index = value_index
        self._structured_planner = structured_planner

    def execute(self, request: Slice3QueryRequest) -> Slice3QueryResult:
        t_start = time.perf_counter()
        ws_id = request.workspace_id.strip()
        stages: list[StageTrace] = []
        d_stages: list[StageTiming] = []
        spec = default_titan_v2_spec()
        saved_vecs = request.saved_query_vectors or {}
        usage_records: list[ProviderUsageRecord] = []
        discovery_res: DocumentDiscoveryResult | None = None
        fresh_embeds_needed = 0
        cached_embed_hits = 0
        ctx_discovery = ContextStageMetrics()
        ctx_fusion_texts: list[str] = []
        ctx_dedup_texts: list[str] = []
        ctx_graph_texts: list[str] = []

        def _finish(
            status: QueryOutcomeStatus,
            *,
            pinned_gen: str = "none",
            live_gen: str = "none",
            plan_res: QueryPlanResult | None = None,
            routes: tuple[CapabilityRouteDecision, ...] = (),
            req_results: tuple[RequirementSlice3Result, ...] = (),
            conflicts: tuple[ConflictingEvidencePair, ...] = (),
            gate: Phase3DeliveryGate | None = None,
            fk: FailureKind | None = None,
            reason: str = "",
        ) -> Slice3QueryResult:
            ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            supp = tuple(r.requirement_id for r in req_results if r.status == "resolved")
            miss = tuple(r.requirement_id for r in req_results if r.status in {"no_evidence", "unsupported", "incomplete", "unresolved", "rejected"})
            amb = tuple(r.requirement_id for r in req_results if r.status == "ambiguous")
            tot_p = sum(len(r.primary_evidence) for r in req_results)
            tot_d = sum(len(r.dependency_context) for r in req_results)
            tot_drop = sum(r.dropped_primary_count for r in req_results)
            complete_cov = (
                bool(req_results)
                and not miss
                and not amb
                and not (plan_res and (plan_res.incomplete_parse or plan_res.missing_operands))
                and len(supp) == len(req_results)
            )
            hydrated_texts = [ev.text for r in req_results for ev in r.primary_evidence]
            ctx_hyd = measure_texts(hydrated_texts)
            ctx_fus = measure_texts(ctx_fusion_texts) if ctx_fusion_texts else ctx_hyd
            ctx_ded = measure_texts(ctx_dedup_texts) if ctx_dedup_texts else ctx_hyd
            ctx_grp = measure_texts(hydrated_texts + ctx_graph_texts)
            usage_ledger = QueryUsageLedger(
                records=tuple(usage_records),
                estimated_context_tokens=ctx_grp.estimated_tokens,
                fresh_production_embeddings_required=fresh_embeds_needed,
            )
            funnel = ContextFunnelMetrics(
                after_source_discovery=ctx_discovery,
                after_fusion=ctx_fus,
                after_dedup=ctx_ded,
                after_hydration=ctx_hyd,
                after_graph_expansion=ctx_grp,
            )
            telemetry = QueryTelemetry(
                stages=tuple(d_stages),
                wall_clock_ms=ms,
                cold_run=request.cold_run,
                usage_ledger=usage_ledger,
                context_funnel=funnel,
                overlapping_parallel_stages=False,
            )
            return Slice3QueryResult(
                status=status,
                workspace_id=ws_id,
                pinned_generation=pinned_gen,
                live_generation=live_gen,
                query=request.query,
                plan_result=plan_res,
                route_decisions=routes,
                requirement_results=req_results,
                supported_requirement_ids=supp,
                missing_requirement_ids=miss,
                ambiguous_requirement_ids=amb,
                complete_coverage=complete_cov,
                conflicting_evidence=conflicts,
                total_primary_evidence=tot_p,
                total_dependency_context=tot_d,
                total_dropped_primary=tot_drop,
                missing_operands=plan_res.missing_operands if plan_res else (),
                incomplete_parse=plan_res.incomplete_parse if plan_res else False,
                stages=tuple(stages),
                budget_usage=BudgetUsage(
                    query_embeddings=usage_ledger.query_embedding_calls,
                    elapsed_ms=ms,
                    candidates_returned=tot_p,
                    citations_returned=tot_p + tot_d,
                ),
                delivery_gate=gate or _denied_gate(ws_id, pinned_gen, live_gen, reason, unmet=miss or amb or ("R1",)),
                failure_kind=fk,
                failure_reason=reason,
                total_elapsed_ms=ms,
                provider_calls=usage_ledger.total_new_provider_calls,
                tokens_used=usage_ledger.total_actual_input_tokens + usage_ledger.total_actual_output_tokens,
                discovery=discovery_res,
                telemetry=telemetry,
            )

        # Stage 1: Auth & snapshot pin.
        t0 = time.perf_counter()
        if not ws_id:
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.UNAUTHORIZED, dt, failure_kind=FailureKind.AUTH_FAILURE, failure_reason="empty_workspace_id"))
            d_stages.append(StageTiming(DetailedStageName.AUTH_PIN, StageStatus.UNAUTHORIZED, dt, dt, detail="empty_workspace_id"))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, fk=FailureKind.AUTH_FAILURE, reason="empty_workspace_id")
        try:
            reader = self._reader_factory(ws_id)
            snap = reader.assert_active_and_authorized(source_ids=request.explicit_source_ids)
        except PermissionError as exc:
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.UNAUTHORIZED, dt, failure_kind=FailureKind.REVOKED_SOURCE, failure_reason=str(exc)))
            d_stages.append(StageTiming(DetailedStageName.AUTH_PIN, StageStatus.UNAUTHORIZED, dt, dt, detail=str(exc)))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, fk=FailureKind.REVOKED_SOURCE, reason=str(exc))
        except (LookupError, ValueError) as exc:
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.UNAUTHORIZED, dt, failure_kind=FailureKind.AUTH_FAILURE, failure_reason=str(exc)))
            d_stages.append(StageTiming(DetailedStageName.AUTH_PIN, StageStatus.UNAUTHORIZED, dt, dt, detail=str(exc)))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, fk=FailureKind.AUTH_FAILURE, reason=str(exc))
        except RuntimeError as exc:
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.FAILED, dt, failure_kind=FailureKind.STALE_SNAPSHOT, failure_reason=str(exc)))
            d_stages.append(StageTiming(DetailedStageName.AUTH_PIN, StageStatus.FAILED, dt, dt, detail=str(exc)))
            return _finish(QueryOutcomeStatus.STALE_SNAPSHOT, fk=FailureKind.STALE_SNAPSHOT, reason=str(exc))

        pinned_gen = snap.generation
        dense_ready = ((reader.capabilities().get("dense") or {}).get(spec.slot) or {}).get("status") == "ready"
        auth_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.OK, auth_ms, source_ids=request.explicit_source_ids if request.explicit_source_ids is not None else snap.source_ids))
        d_stages.append(StageTiming(DetailedStageName.AUTH_PIN, StageStatus.OK, auth_ms, auth_ms, items_out=len(request.explicit_source_ids if request.explicit_source_ids is not None else snap.source_ids)))

        # Stage 2: Query normalization & Stage 3: Requirement planning.
        t_norm = time.perf_counter()
        norm_q = normalize_query_text(request.query)
        norm_ms = round((time.perf_counter() - t_norm) * 1000.0, 3)
        d_stages.append(StageTiming(DetailedStageName.QUERY_NORMALIZATION, StageStatus.OK, norm_ms, norm_ms, items_in=1, items_out=1 if norm_q else 0))

        t1 = time.perf_counter()
        sources = reader.list_sources()
        km = reader.get_knowledge_map()
        regions = reader.get_regions()
        chunks = reader.get_chunks()
        plan_res = decompose_query(request.query, workspace_id=ws_id, pinned_generation=pinned_gen, available_sources=sources, km=km, explicit_source_ids=request.explicit_source_ids)
        plan_ms = round((time.perf_counter() - t1) * 1000.0, 3)
        if not plan_res.planned_requirements:
            stages.append(StageTrace(StageName.QUERY_ANALYSIS, StageStatus.FAILED, plan_ms, failure_kind=FailureKind.PLANNING_FAILURE, failure_reason=plan_res.unresolved_reason))
            d_stages.append(StageTiming(DetailedStageName.REQUIREMENT_PLANNING, StageStatus.FAILED, plan_ms, plan_ms, detail=plan_res.unresolved_reason))
            return _finish(QueryOutcomeStatus.ERROR, pinned_gen=pinned_gen, live_gen=pinned_gen, plan_res=plan_res, fk=FailureKind.PLANNING_FAILURE, reason=plan_res.unresolved_reason)
        p_st = StageStatus.PARTIAL if plan_res.incomplete_parse else StageStatus.OK
        stages.append(StageTrace(StageName.QUERY_ANALYSIS, p_st, plan_ms, detail=f"reqs={len(plan_res.planned_requirements)}:cmp={plan_res.is_comparison}"))
        d_stages.append(StageTiming(DetailedStageName.REQUIREMENT_PLANNING, p_st, plan_ms, plan_ms, items_in=1, items_out=len(plan_res.planned_requirements)))

        # Stage 4: Adaptive requirement-aware Knowledge Map document/section discovery.
        auth_ids = tuple(request.explicit_source_ids) if request.explicit_source_ids is not None else tuple(snap.source_ids)
        t_km = time.perf_counter()
        if request.km_max_sources is not None:
            discovery_res = discover_sources_with_km(request.query, km, authorized_source_ids=auth_ids, all_chunks=chunks, max_sources=request.km_max_sources)
        elif request.adaptive_discovery:
            discovery_res = adaptive_discover_for_requirement(
                request.query, km, authorized_source_ids=auth_ids, all_chunks=chunks,
                is_multi_document=(plan_res.is_comparison or len(plan_res.planned_requirements) > 1),
                explicit_source_ids=request.explicit_source_ids,
            )
        else:
            discovery_res = discover_sources_with_km(request.query, km, authorized_source_ids=auth_ids, all_chunks=chunks, max_sources=None)
        km_ms = round((time.perf_counter() - t_km) * 1000.0, 3)
        sel_set = set(discovery_res.selected_source_ids)
        ctx_discovery = measure_texts([str(c.get("text", "")) for c in chunks if str(c.get("source_id", "")) in sel_set])
        d_stages.append(StageTiming(DetailedStageName.KM_DISCOVERY, StageStatus.OK, km_ms, km_ms, items_in=len(auth_ids), items_out=len(discovery_res.selected_source_ids), detail=f"reduction={discovery_res.candidate_space_reduction_ratio}:fallback={discovery_res.fallback_triggered}"))

        # Stage 5: Routing & source selection.
        t2 = time.perf_counter()
        routes = route_requirements(
            plan_res,
            reader,
            registered_datasets=self._registered_datasets,
            explicit_source_ids=request.explicit_source_ids,
            value_index=self._value_index,
        )
        route_ms = round((time.perf_counter() - t2) * 1000.0, 3)
        stages.append(StageTrace(StageName.ROUTING, StageStatus.OK, route_ms, detail=",".join(f"{r.requirement_id}:{r.capability}:{r.status}" for r in routes)))
        d_stages.append(StageTiming(DetailedStageName.ROUTING, StageStatus.OK, route_ms, route_ms, items_in=len(plan_res.planned_requirements), items_out=len(routes)))

        # Stages 6..12: Retrieval, embedding lookup, dense, fusion, graph, structured, hydration.
        t3 = time.perf_counter()
        region_by_id = {str(r.get("evidence_id", "")): r for r in regions}
        chunk_by_id = {str(c.get("chunk_id", "")): c for c in chunks}
        dense_eligible_ids = frozenset(
            str(c["chunk_id"])
            for c in chunks
            if c.get("embed_slot") == spec.slot and c.get("trust_level") != str(TrustLevel.REJECTED)
        )
        km_edges = km.get("links", ()) if request.selective_graph else ()
        req_results: list[RequirementSlice3Result] = []
        all_primary: list[HydratedEvidence] = []
        bm25_ms = emb_ms = dense_ms = fusion_ms = graph_ms = struct_ms = hyd_ms = 0.0
        bm25_ran = dense_ran = fusion_ran = struct_ran = graph_ran = False
        bm25_out = dense_out = fusion_in = fusion_out = graph_out = 0
        graph_skipped_reasons: list[str] = []

        for pr, rd in zip(plan_res.planned_requirements, routes):
            rid = pr.requirement.requirement_id
            scope_tuple = tuple(rd.candidate_source_ids) if request.explicit_source_ids is not None else None
            if rd.status == "unsupported":
                req_results.append(RequirementSlice3Result(rid, rd.capability, "unsupported", "skipped_non_narrative", failure_kind=FailureKind.UNSUPPORTED_SLICE, reason=rd.reason))
                continue
            allow_planner_disambig = (
                rd.status == "ambiguous"
                and rd.reason in {"multiple_matching_datasets_or_sheets", "unanchored_structured_query_requires_planner"}
                and request.allow_llm_structured_planner
                and self._structured_planner is not None
                and bool(self._registered_datasets)
                and pr.structured_spec is not None
            )
            if rd.status == "ambiguous" and not allow_planner_disambig:
                req_results.append(RequirementSlice3Result(rid, rd.capability, "ambiguous", "skipped_non_narrative", ambiguous_candidates=rd.ambiguity_candidates, failure_kind=FailureKind.AMBIGUOUS_REFERENCE, reason=rd.reason))
                continue
            if rd.status == "unavailable" or allow_planner_disambig:
                if rd.status == "unavailable" and not rd.reason.startswith("no_authorized_verified_dataset_or_column_match"):
                    fk_u = FailureKind.STALE_SNAPSHOT if rd.reason.startswith("stale_source_version:") else None
                    req_results.append(RequirementSlice3Result(rid, rd.capability, "no_evidence", "skipped_non_narrative", failure_kind=fk_u, reason=rd.reason))
                    continue
                # Guard bare "how many" narrative questions from being hijacked into unrelated CSVs
                # when no schema/column/value/explicit-tabular signal matches.
                _q_low = pr.requirement.target.lower()
                _has_explicit_tab_sig = bool(re.search(r"\b(?:table|row|rows|record|records|sheet|csv|xlsx|xls|dataset|column|series|period)\b", _q_low))
                _has_vidx_hit = False
                if self._value_index is not None and not _has_explicit_tab_sig:
                    _vr = self._value_index.discover_for_query(
                        pr.requirement.target,
                        workspace_id=ws_id,
                        allowed_source_ids=list(scope_tuple) if scope_tuple else None,
                    )
                    _has_vidx_hit = any(
                        not re.fullmatch(r"(?:19|20|21)\d{2}", str(c.normalized_value or ""))
                        for c in _vr.candidates
                    )
                # Also treat non-year column/header overlap against an authorized dataset as structured signal.
                _has_col_overlap = False
                if not _has_explicit_tab_sig and not _has_vidx_hit and self._registered_datasets:
                    _q_toks_col = {t for t in re.findall(r"[a-z]{4,}", _q_low)} - {"many", "were", "have", "what", "when", "where", "which", "from", "with", "that", "this", "does", "happened", "convened"}
                    for _ent in self._registered_datasets:
                        if _ent.workspace_id != ws_id:
                            continue
                        if scope_tuple and _ent.source_id not in scope_tuple:
                            continue
                        for _col in _ent.dataset.descriptor.columns:
                            _hdr_toks = {t for t in normalize_identifier_tokens(f"{_col.original_header} {_col.normalized_name}") if len(t) >= 4}
                            if _q_toks_col & _hdr_toks:
                                _has_col_overlap = True
                                break
                        if _has_col_overlap:
                            break
                _skip_planner_for_no_dataset_signal = (
                    rd.status == "unavailable"
                    and pr.structured_spec is not None
                    and not pr.structured_spec.filter_hints
                    and not _has_explicit_tab_sig
                    and not _has_vidx_hit
                    and not _has_col_overlap
                )
                # Production hybrid structured routing: delegate unresolved or multi-dataset tabular queries
                # to HybridStructuredPlanner only when an authorized dataset signal exists (never force unrelated CSVs).
                if (
                    not _skip_planner_for_no_dataset_signal
                    and request.allow_llm_structured_planner
                    and self._structured_planner is not None
                    and self._registered_datasets
                    and pr.structured_spec is not None
                ):
                    ts = time.perf_counter()
                    h_out = self._structured_planner.plan_and_execute(  # type: ignore[attr-defined]
                        query=pr.requirement.target,
                        workspace_id=ws_id,
                        reader=reader,
                        registered_datasets=self._registered_datasets,
                        explicit_source_ids=scope_tuple,
                        allow_llm=True,
                    )
                    struct_ms += (time.perf_counter() - ts) * 1000.0
                    struct_ran = True
                    if h_out.usage_record is not None:
                        usage_records.append(h_out.usage_record)
                    if h_out.direct_result is not None and h_out.status in {"executed", "rejected"}:
                        dr = h_out.direct_result
                        ex_bridge = ExecutionResult(
                            status=dr.status,  # type: ignore[arg-type]
                            schema_version="kre-tabular-v1",
                            dataset_id=dr.dataset_id,
                            sheet_id=dr.sheet_id,
                            source_version=dr.source_version,
                            examined_rows=len(dr.rows) or sum(dr.aggregate_matched_counts.values()),
                            eligible_rows=len(dr.rows) or sum(dr.aggregate_matched_counts.values()),
                            matched_rows=len(dr.rows) or sum(dr.aggregate_matched_counts.values()),
                            rejected_rows=0,
                            rows=dr.rows,
                            aggregates=dict(dr.computed_values),
                            aggregate_matched_counts=dict(dr.aggregate_matched_counts),
                            units=dict(dr.units),
                            null_counts=dict(dr.null_counts),
                            selection_digest=dr.selection_digest,
                            record_locators=dr.record_locators,
                            warnings=dr.warnings,
                            error=dr.error or None,
                        )
                        st_map = {"COMPLETE": "resolved", "EMPTY": "no_evidence", "REJECTED_PLAN": "rejected", "INCOMPLETE_EXECUTION": "incomplete"}
                        fk_s = FailureKind.EXECUTION_FAILURE if dr.status in {"REJECTED_PLAN", "INCOMPLETE_EXECUTION"} else None
                        req_results.append(RequirementSlice3Result(
                            rid, rd.capability, st_map.get(dr.status, "no_evidence"), "skipped_non_narrative",  # type: ignore[arg-type]
                            structured_result=ex_bridge,
                            direct_structured_result=dr,
                            structured_source_id=dr.source_id,
                            failure_kind=fk_s,
                            reason=dr.error or f"hybrid_digest={dr.selection_digest[:12]}",
                        ))
                        continue
                    if h_out.status == "rejected":
                        req_results.append(RequirementSlice3Result(rid, rd.capability, "rejected", "skipped_non_narrative", failure_kind=FailureKind.EXECUTION_FAILURE, reason=h_out.validation_error))
                        continue
                    if h_out.status == "clarification_required":
                        req_results.append(RequirementSlice3Result(rid, rd.capability, "ambiguous", "skipped_non_narrative", failure_kind=FailureKind.AMBIGUOUS_REFERENCE, reason=h_out.validation_error))
                        continue
                    # Do NOT silently fall back to narrative LLM arithmetic after structured planning fails
                    # on an explicit multi-dataset or calculation intent requirement.
                    if allow_planner_disambig or pr.structured_spec.agg_fn != "count_rows":
                        req_results.append(RequirementSlice3Result(
                            rid, rd.capability, "incomplete", "skipped_non_narrative",
                            failure_kind=FailureKind.EXECUTION_FAILURE,
                            reason=h_out.validation_error or f"structured_planner_{h_out.status}",
                        ))
                        continue
                # Generic fallback: when a speculative structured route matches no dataset/column
                # and no LLM planner ran, preserve broad authorized lexical discovery with explicit warnings.
                fb_list = ["structured_route_unmatched_fell_back_to_lexical"]
                if "table_load_errors=" in rd.reason:
                    fb_list.append("pdf_table_load_errors_present")
                fallback_warn: tuple[str, ...] = tuple(fb_list)
            else:
                fallback_warn = ()
            if rd.structured_plan is not None and rd.matched_dataset is not None:
                struct_ran = True
                ts = time.perf_counter()
                ex = execute_structured_plan(rd.matched_dataset, rd.structured_plan)
                struct_ms += (time.perf_counter() - ts) * 1000.0
                st_map = {"COMPLETE": "resolved", "EMPTY": "no_evidence", "REJECTED_PLAN": "rejected", "INCOMPLETE_EXECUTION": "incomplete"}
                fk_s = FailureKind.EXECUTION_FAILURE if ex.status in {"REJECTED_PLAN", "INCOMPLETE_EXECUTION"} else None
                det_src_id = rd.matched_dataset.descriptor.source_id
                req_results.append(RequirementSlice3Result(
                    rid, rd.capability, st_map[ex.status], "skipped_non_narrative",  # type: ignore[arg-type]
                    structured_result=ex,
                    structured_source_id=det_src_id,
                    failure_kind=fk_s,
                    reason=ex.error or f"digest={ex.selection_digest[:12]}",
                ))
                continue
            if rd.capability == "txt_log":
                toks = [t for t in normalize_query_text(pr.requirement.target).lower().split() if len(t) >= 2]
                matched_ev: list[HydratedEvidence] = []
                th = time.perf_counter()
                for sid in rd.candidate_source_ids:
                    src_regs = [r for r in regions if str(r.get("source_id", "")) == sid and r.get("disposition") != "excluded"]
                    parsed = detect_and_parse_logs([str(r.get("raw_text", "")) for r in src_regs])
                    for ev_log in parsed.events:
                        if any(tok in ev_log.message.lower() for tok in toks) and ev_log.line_start - 1 < len(src_regs):
                            matched_ev.append(hydrate_region_record(src_regs[ev_log.line_start - 1], workspace_id=ws_id, matched_by="exact", score=1.0, rank=len(matched_ev) + 1, match_precision="exact_record"))
                hyd_ms += (time.perf_counter() - th) * 1000.0
                all_primary.extend(matched_ev)
                req_results.append(RequirementSlice3Result(rid, "txt_log", "resolved" if matched_ev else "no_evidence", "skipped_non_narrative", primary_evidence=tuple(matched_ev)))
                continue

            # Exact lookup first for exact_reference / formula / figure.
            # When a speculative structured route fell back to lexical discovery, skip
            # exact_lookup short-circuiting so ambiguous table labels do not drop all evidence.
            refs = parse_exact_references(pr.requirement.target, sources)
            if refs and not fallback_warn:
                ex_out = run_exact_lookup(reader, refs, explicit_source_ids=scope_tuple, include_uncertain=request.include_uncertain, query_text=pr.requirement.target)
                if ex_out.status == "ambiguous":
                    req_results.append(RequirementSlice3Result(rid, rd.capability, "ambiguous", "skipped_non_narrative", ambiguous_candidates=ex_out.ambiguous_candidates, failure_kind=FailureKind.AMBIGUOUS_REFERENCE, reason=ex_out.detail))
                    continue
                if ex_out.status in {"found", "quarantined_only"}:
                    th = time.perf_counter()
                    p_ev = tuple(
                        hydrate_region_record(h.record, workspace_id=ws_id, matched_by="exact", score=1.0, rank=i, match_precision=h.match_precision)
                        if h.record_kind == "region"
                        else hydrate_chunk_record(h.record, region_by_id, workspace_id=ws_id, matched_by="exact", score=1.0, rank=i, match_precision=h.match_precision)
                        for i, h in enumerate(ex_out.active_hits[: request.budget.max_citations], start=1)
                    )
                    q_ev = tuple(
                        hydrate_region_record(h.record, workspace_id=ws_id, matched_by="exact", score=0.0, rank=i, match_precision=h.match_precision)
                        for i, h in enumerate(ex_out.quarantined_hits[: request.budget.max_citations], start=1)
                    ) if request.include_quarantined_for_inspection else ()
                    hyd_ms += (time.perf_counter() - th) * 1000.0
                    all_primary.extend(p_ev)
                    req_results.append(RequirementSlice3Result(rid, rd.capability, "resolved" if p_ev else "partial", "skipped_non_narrative", primary_evidence=p_ev, quarantined_inspection=q_ev, reason=ex_out.detail))
                    continue

            # Broad authorized BM25 baseline + optional KM soft boost + selective dense (saved vectors only).
            # One bounded shortlist for each requirement; the aggregate allocation
            # cannot exceed 20 for ordinary requests with <=20 requirements.
            total_pool = min(20, request.budget.max_candidates)
            pool_cap = max(1, total_pool // max(1, len(plan_res.planned_requirements)))
            top_k = max(1, min(10, request.top_k, pool_cap))
            retriever_k = min(20, max(pool_cap, 15))
            tb = time.perf_counter()
            bm_hits = list(reader.search_bm25(pr.requirement.target, top_k=retriever_k, source_ids=scope_tuple, include_uncertain=request.include_uncertain))
            # Generic document-grounded acronym expansion: if the query uses an acronym (e.g. "R&D", "EBITDA")
            # and an already-retrieved authorized chunk defines `Full Phrase ("ACRONYM")` inline, run one bounded
            # secondary BM25 pass with the expanded phrase in the same authorized scope.
            _q_acrs = set(re.findall(r"\b(?:[A-Za-z0-9]+&[A-Za-z0-9]+|[A-Z]{2,6})\b", pr.requirement.target))
            if _q_acrs and bm_hits:
                _acr_def_re = re.compile(
                    r"([A-Za-z][A-Za-z0-9]+(?:[ \t]+(?:and|of|for|in|the|&|[A-Za-z0-9]+)){1,5})[ \t]*[\(\[][ \t]*[\u201c\u201d\"']?([A-Za-z][A-Za-z0-9&\-]{1,10})[\u201c\u201d\"']?[ \t]*[\)\]]"
                )
                _expansions: dict[str, str] = {}
                for _bh in bm_hits[:10]:
                    _ck_t = str((chunk_by_id.get(_bh.chunk_id) or {}).get("text", ""))
                    for _dm in _acr_def_re.finditer(_ck_t):
                        _ac = _dm.group(2).strip()
                        if _ac.upper() in {a.upper() for a in _q_acrs} and _ac.upper() not in _expansions:
                            _expansions[_ac.upper()] = _dm.group(1).strip()
                if _expansions:
                    _exp_q = pr.requirement.target
                    for _ak, _av in _expansions.items():
                        _exp_q = re.sub(rf"\b{re.escape(_ak)}\b", _av, _exp_q, flags=re.IGNORECASE)
                    if _exp_q != pr.requirement.target:
                        _bm_by_id = {h.chunk_id: h for h in bm_hits}
                        _exp_hits = reader.search_bm25(_exp_q, top_k=retriever_k, source_ids=scope_tuple, include_uncertain=request.include_uncertain)
                        for _eh in _exp_hits:
                            _prev = _bm_by_id.get(_eh.chunk_id)
                            if _prev is None or float(_eh.score) > float(_prev.score):
                                _bm_by_id[_eh.chunk_id] = _eh
                        bm_hits = list(_bm_by_id.values())
                        # Re-sort merged original + acronym-expanded hits by BM25 score so exact expanded
                        # matches (e.g. table rows using full phrase) compete fairly with top hits.
                        bm_hits.sort(key=lambda h: float(h.score), reverse=True)
                        bm_hits = bm_hits[:retriever_k]
            # Re-rank lightly for per-page diversity: defer 3rd+ prose hit (or 5th+ distinct table_row)
            # from the same (source_id, pdf_page_number) so multi-chunk prose pages cannot crowd out
            # distinct pages while multi-row tables retain competing line items.
            _primary_div: list = []
            _overflow_div: list = []
            _pg_cnt: dict[tuple[str, int | None, bool], int] = {}
            for _bh in bm_hits:
                _ck_meta_d = chunk_by_id.get(_bh.chunk_id) or {}
                _loc_d = _ck_meta_d.get("locator") or {}
                _is_trow = str(_ck_meta_d.get("kind", "")) == "table_row"
                _pk = (_bh.source_id, _loc_d.get("pdf_page_number"), _is_trow)
                _cnt = _pg_cnt.get(_pk, 0)
                _cap = 4 if _is_trow else 2
                if _pk[1] is not None and _cnt >= _cap:
                    _overflow_div.append(_bh)
                else:
                    _primary_div.append(_bh)
                    _pg_cnt[_pk] = _cnt + 1
            bm_hits = _primary_div + _overflow_div
            bm25_ms += (time.perf_counter() - tb) * 1000.0
            bm25_ran = True
            bm25_out += len(bm_hits)
            boosts = rd.km_soft_boosts or {}
            km_used = bool(boosts)

            te = time.perf_counter()
            d_status: Literal["used", "unavailable_no_saved_query_vector", "unavailable_not_ready", "skipped_non_narrative", "disabled"]
            qv = saved_vecs.get(pr.requirement.target) or saved_vecs.get(request.query)
            if not request.enable_selective_dense:
                d_status = "disabled"
            elif rd.capability != "narrative" and not fallback_warn:
                d_status = "skipped_non_narrative"
            elif not dense_ready:
                d_status = "unavailable_not_ready"
            elif qv is None:
                d_status = "unavailable_no_saved_query_vector"
            else:
                d_status = "used"
                cached_embed_hits += 1
                fresh_embeds_needed += 1
            emb_ms += (time.perf_counter() - te) * 1000.0

            ranked_chunks_raw: list[tuple[dict, float, Literal["exact", "bm25"]]] = []
            fus_policy_used = ""
            init_union = 0
            fus_removed: tuple[RemovedCandidate, ...] = ()
            rank_traces: list[dict[str, object]] = []
            if d_status == "used" and qv is not None:
                td = time.perf_counter()
                dhits = reader.search_dense(spec=spec, query_vector=qv, top_k=retriever_k, source_ids=scope_tuple, include_uncertain=request.include_uncertain)
                dense_ms += (time.perf_counter() - td) * 1000.0
                dense_ran = True
                dense_out += len(dhits)

                tf = time.perf_counter()
                bm_rank_map = {bh.chunk_id: idx for idx, bh in enumerate(bm_hits, start=1)}
                dn_rank_map = {dh.chunk_id: idx for idx, dh in enumerate(dhits, start=1)}
                # Independent structured schema discovery lane: never force non-dense dataset_schema
                # chunks through narrative vector fusion where 1:1 alternation can evict them.
                schema_lane_hits: list[tuple[dict, float, str, dict[str, object]]] = []
                bm_for_fusion = list(bm_hits)
                if request.independent_schema_lane:
                    kept_bm: list = []
                    seen_schema_cids: set[str] = set()
                    for bh in bm_hits:
                        ck_meta = chunk_by_id.get(bh.chunk_id)
                        if ck_meta is not None and str(ck_meta.get("kind", "")) == "dataset_schema" and len(schema_lane_hits) < min(3, top_k):
                            seen_schema_cids.add(bh.chunk_id)
                            schema_lane_hits.append((ck_meta, bh.score, "bm25_schema_lane", {}))
                        else:
                            kept_bm.append(bh)
                    bm_for_fusion = kept_bm
                    if self._value_index is not None and len(schema_lane_hits) < min(3, top_k):
                        allowed_v = scope_tuple if scope_tuple is not None else auth_ids
                        v_res = self._value_index.discover_for_query(
                            pr.requirement.target,
                            workspace_id=ws_id,
                            allowed_source_ids=allowed_v,
                            datasets=tuple(e.dataset for e in self._registered_datasets if e.workspace_id == ws_id),
                        )
                        auth_v_set = set(allowed_v)
                        schema_by_src: dict[str, dict] = {}
                        for ck_cand in chunks:
                            csid = str(ck_cand.get("source_id", ""))
                            if (
                                str(ck_cand.get("kind", "")) == "dataset_schema"
                                and csid in auth_v_set
                                and ck_cand.get("trust_level") != str(TrustLevel.REJECTED)
                                and csid not in schema_by_src
                            ):
                                schema_by_src[csid] = ck_cand
                        for vsid, vscore in sorted(v_res.dataset_scores.items(), key=lambda kv: (-kv[1], kv[0])):
                            if len(schema_lane_hits) >= min(3, top_k):
                                break
                            sck = schema_by_src.get(vsid)
                            if sck is not None and sck["chunk_id"] not in seen_schema_cids:
                                seen_schema_cids.add(sck["chunk_id"])
                                schema_lane_hits.append((
                                    sck,
                                    float(vscore),
                                    "value_index_schema_lane",
                                    {
                                        "value_score": vscore,
                                        "matched_values": list(v_res.matched_values_by_dataset.get(vsid, ())),
                                    },
                                ))

                narrative_budget = max(1, top_k - len(schema_lane_hits))
                bcands = [CandidateHit(h.chunk_id, h.source_id, h.source_version, "bm25", idx, h.score, str(h.trust_level)) for idx, h in enumerate(bm_for_fusion, start=1)]
                dcands = [CandidateHit(h.chunk_id, h.source_id, h.source_version, "dense", idx, h.score, str(h.trust_level)) for idx, h in enumerate(dhits, start=1)]
                fres = candidate_preserving_fusion(
                    bcands, dcands, dense_eligible_ids=dense_eligible_ids,
                    policy=request.fusion_policy, reserve_lexical=request.reserve_lexical,
                    reserve_dense=request.reserve_dense, k=60, top_k=max(narrative_budget, pool_cap-len(schema_lane_hits)),
                )
                fusion_ms += (time.perf_counter() - tf) * 1000.0
                fusion_ran = True
                fus_policy_used = fres.policy_name
                init_union = fres.initial_union_count + len(schema_lane_hits)
                fus_removed = fres.removed
                fusion_in += init_union
                fusion_out += fres.kept_count + len(schema_lane_hits)
                seen_u: set[str] = set()
                for c in (*bcands, *dcands):
                    if c.chunk_id not in seen_u and c.chunk_id in chunk_by_id:
                        seen_u.add(c.chunk_id)
                        ctx_fusion_texts.append(str(chunk_by_id[c.chunk_id].get("text", "")))
                # Merge narrative_hybrid results with preserved schema_lane_hits at their
                # original BM25 rank positions (clamped to top_k) so strong schema hits stay #1
                # and tail schema hits are never evicted by 1:1 dense alternation.
                narrative_entries: list[tuple[dict, float, Literal["exact", "bm25"], dict[str, object]]] = []
                for fh in fres.fused_hits:
                    ck = chunk_by_id.get(fh.chunk_id)
                    if ck is not None:
                        narrative_entries.append((
                            ck,
                            fh.rrf_score,
                            "bm25",
                            {
                                "chunk_id": fh.chunk_id,
                                "source_id": fh.source_id,
                                "evidence_type": str(ck.get("kind", "")),
                                "lane": "narrative_hybrid",
                                "original_bm25_rank": bm_rank_map.get(fh.chunk_id),
                                "original_dense_rank": dn_rank_map.get(fh.chunk_id),
                                "retrievers": list(fh.contributing_retrievers),
                            },
                        ))
                # Consensus: make room for chunks supported by both retrievers that
                # interleaving would cut. Use RRF over the same bounded input lists;
                # only admit dual-source hits in its top final budget.
                if request.fusion_policy == "union_budget_interleave":
                    pool_ids = {entry[0]["chunk_id"] for entry in narrative_entries}
                    consensus = candidate_preserving_fusion(
                        [c for c in bcands if c.chunk_id in pool_ids],
                        [c for c in dcands if c.chunk_id in pool_ids],
                        dense_eligible_ids=dense_eligible_ids,
                        policy="rrf_legacy", k=60, top_k=narrative_budget,
                    )
                    retained_ids = {entry[0]["chunk_id"] for entry in narrative_entries[:narrative_budget]}
                    promoted = 0
                    for h in consensus.fused_hits:
                        if h.chunk_id in retained_ids or h.chunk_id not in bm_rank_map or h.chunk_id not in dn_rank_map:
                            continue
                        ck = chunk_by_id.get(h.chunk_id)
                        if ck is None or not consensus_relevant(pr.requirement.target, ck): continue
                        new_entry = (ck, h.rrf_score, "bm25", {
                            "chunk_id": h.chunk_id, "source_id": h.source_id,
                            "evidence_type": str(ck.get("kind", "")), "lane": "dual_retriever_consensus",
                            "original_bm25_rank": bm_rank_map[h.chunk_id], "original_dense_rank": dn_rank_map[h.chunk_id],
                            "retrievers": ["bm25", "dense"],
                        })
                        narrative_entries = [e for e in narrative_entries if e[0]["chunk_id"] != h.chunk_id]
                        narrative_entries.insert(min(5+promoted, max(0,narrative_budget-1)), new_entry)
                        retained_ids.add(h.chunk_id)
                        promoted += 1
                        if promoted >= 2: break
                narrative_entries = narrative_entries[:narrative_budget]
                schema_entries: list[tuple[int, dict, float, dict[str, object]]] = []
                val_only_offset = 0
                for sk_ck, sk_sc, sk_ret, sk_extra in schema_lane_hits:
                    orig_rk = bm_rank_map.get(sk_ck["chunk_id"])
                    if orig_rk is not None:
                        ins_pos = max(0, min(top_k - 1, orig_rk - 1))
                    else:
                        vsc = float(sk_extra.get("value_score", 0) or 0)
                        ins_pos = min(max(0, top_k - 1), (2 + val_only_offset) if vsc >= 4 else max(0, top_k - 1 - val_only_offset))
                        val_only_offset += 1
                    tr_obj: dict[str, object] = {
                        "chunk_id": sk_ck["chunk_id"],
                        "source_id": str(sk_ck.get("source_id", "")),
                        "evidence_type": "dataset_schema",
                        "lane": "structured_schema",
                        "original_bm25_rank": orig_rk,
                        "original_dense_rank": None,
                        "retrievers": [sk_ret],
                    }
                    tr_obj.update(sk_extra)
                    schema_entries.append((ins_pos, sk_ck, sk_sc, tr_obj))
                merged_entries = list(narrative_entries)
                for ins_idx, sk_ck, sk_sc, sk_trace in sorted(schema_entries, key=lambda x: x[0]):
                    pos = min(ins_idx, len(merged_entries))
                    merged_entries.insert(pos, (sk_ck, sk_sc, "bm25", sk_trace))
                for ck, sc_val, mb_val, tr in merged_entries:
                    ranked_chunks_raw.append((ck, sc_val, mb_val))
                    ctx_dedup_texts.append(str(ck.get("text", "")))
                    rank_traces.append(tr)
            else:
                bm_rank_map_only = {bh.chunk_id: idx for idx, bh in enumerate(bm_hits, start=1)}
                v_schema_extra: list[tuple[dict, float, dict[str, object]]] = []
                if request.independent_schema_lane and self._value_index is not None:
                    allowed_v = scope_tuple if scope_tuple is not None else auth_ids
                    v_res = self._value_index.discover_for_query(
                        pr.requirement.target,
                        workspace_id=ws_id,
                        allowed_source_ids=allowed_v,
                        datasets=tuple(e.dataset for e in self._registered_datasets if e.workspace_id == ws_id),
                    )
                    auth_v_set = set(allowed_v)
                    schema_by_src = {
                        str(c.get("source_id", "")): c
                        for c in chunks
                        if str(c.get("kind", "")) == "dataset_schema"
                        and str(c.get("source_id", "")) in auth_v_set
                        and c.get("trust_level") != str(TrustLevel.REJECTED)
                    }
                    bm_top_cids = {bh.chunk_id for bh in bm_hits[:top_k]}
                    for vsid, vscore in sorted(v_res.dataset_scores.items(), key=lambda kv: (-kv[1], kv[0])):
                        if len(v_schema_extra) >= min(3, top_k):
                            break
                        sck = schema_by_src.get(vsid)
                        if sck is not None and sck["chunk_id"] not in bm_top_cids:
                            v_schema_extra.append((
                                sck,
                                float(vscore),
                                {
                                    "chunk_id": sck["chunk_id"],
                                    "source_id": vsid,
                                    "evidence_type": "dataset_schema",
                                    "lane": "structured_schema",
                                    "original_bm25_rank": bm_rank_map_only.get(sck["chunk_id"]),
                                    "original_dense_rank": None,
                                    "retrievers": ["value_index_schema_lane"],
                                    "value_score": vscore,
                                    "matched_values": list(v_res.matched_values_by_dataset.get(vsid, ())),
                                },
                            ))
                scored_bm = sorted(
                    [(bh.score + 0.5 * (boosts.get(f"section:{bh.chunk_id}", 0.0) + boosts.get(f"source:{bh.source_id}", 0.0)), bh) for bh in bm_hits],
                    key=lambda x: -x[0],
                )[: max(1, top_k - len(v_schema_extra))]
                for sc, bh in scored_bm:
                    ck = chunk_by_id.get(bh.chunk_id)
                    if ck is not None:
                        ranked_chunks_raw.append((ck, sc, "bm25"))
                        ctx_dedup_texts.append(str(ck.get("text", "")))
                        rank_traces.append({
                            "chunk_id": bh.chunk_id,
                            "source_id": bh.source_id,
                            "evidence_type": str(ck.get("kind", "")),
                            "original_bm25_rank": bm_rank_map_only.get(bh.chunk_id),
                            "original_dense_rank": None,
                            "retrievers": ["bm25"],
                        })
                for idx_v, (sck, vsc, tr_v) in enumerate(v_schema_extra):
                    ins_pos = min(len(ranked_chunks_raw), 2 + idx_v if vsc >= 4 else len(ranked_chunks_raw))
                    ranked_chunks_raw.insert(ins_pos, (sck, vsc, "bm25"))
                    ctx_dedup_texts.append(str(sck.get("text", "")))
                    rank_traces.insert(ins_pos, tr_v)

            # A speculative structured route may fall back to broad lexical search.
            # Keep a small lane for physically adjacent, verified caption-labelled tables
            # rather than dropping a table solely because prose mentions its number more often.
            if fallback_warn and refs:
                table_lane = labelled_table_candidates(refs, regions, chunks, set(scope_tuple if scope_tuple is not None else auth_ids), pr.requirement.target)[:min(2, top_k)]
                if table_lane:
                    lane_ids = {c["chunk_id"] for c, _ in table_lane}
                    ranked_chunks_raw = [(c, score, "bm25") for c, score in table_lane] + [x for x in ranked_chunks_raw if x[0]["chunk_id"] not in lane_ids]
                    ranked_chunks_raw = ranked_chunks_raw[:top_k]
                    rank_traces = [{"chunk_id": c["chunk_id"], "source_id": c["source_id"], "evidence_type": "table", "lane": "labelled_verified_table", "retrievers": ["caption_adjacency"]} for c, _ in table_lane] + [x for x in rank_traces if x.get("chunk_id") not in lane_ids]
                    rank_traces = rank_traces[:top_k]

            # Match source-proven table row labels to their exact period header, or
            # bind overview comparison operands to actual document abstracts.
            # Candidate promotion changes rank only; it never upgrades trust.
            if not refs:
                allowed = set(scope_tuple if scope_tuple is not None else auth_ids)
                lanes = [(c,sc,"verified_date_table") for c,sc in verified_date_table_candidates(pr.requirement.target,chunks,allowed)]
                other_targets = [x.requirement.target for x in plan_res.planned_requirements if x.requirement.requirement_id != rid]
                lanes += [(c,sc,"operand_document_abstract") for c,sc in overview_candidates(request.query,pr.requirement.target,other_targets,chunks,allowed,comparison=plan_res.is_comparison)]
                if lanes:
                    lane_ids = {c["chunk_id"] for c,_,_ in lanes}
                    ranked_chunks_raw = ([(c,min(.9,sc),"bm25") for c,sc,_ in lanes] + [x for x in ranked_chunks_raw if x[0]["chunk_id"] not in lane_ids])[:top_k]
                    rank_traces = ([{"chunk_id":c["chunk_id"],"source_id":c["source_id"],"evidence_type":c["kind"],"lane":lane,"original_bm25_rank":None,"original_dense_rank":None,"retrievers":[lane]} for c,_,lane in lanes] + [tr for tr in rank_traces if tr.get("chunk_id") not in lane_ids])[:top_k]

            if d_status == "used" and qv is not None:
                final_ids = {c["chunk_id"] for c,_,_ in ranked_chunks_raw}
                for tr in rank_traces:
                    cid = tr["chunk_id"]
                    tr["original_bm25_rank"] = bm_rank_map.get(cid)
                    tr["original_dense_rank"] = dn_rank_map.get(cid)
                fus_removed = tuple(RemovedCandidate(
                    chunk_id=cid, source_id=chunk_by_id[cid]["source_id"],
                    retriever_ranks={k:v for k,v in (("bm25",bm_rank_map.get(cid)),("dense",dn_rank_map.get(cid))) if v is not None},
                    reason="exceeded_total_budget",
                ) for cid in sorted((bm_rank_map.keys() | dn_rank_map.keys()) - final_ids) if cid in chunk_by_id)
            # Bounded graph context resolution (selective when enabled) preserving primary hits (0 drops).
            dep_ev: list[HydratedEvidence] = []
            dropped = 0
            g_warns: tuple[str, ...] = ()
            g_reason = "disabled"
            run_graph = False
            if request.enable_graph_context and ranked_chunks_raw:
                if request.selective_graph:
                    run_graph, g_reason = should_expand_graph([item[0] for item in ranked_chunks_raw], km_edges)
                    if not run_graph:
                        graph_skipped_reasons.append(g_reason)
                else:
                    run_graph, g_reason = True, "universal_graph_enabled"

            if run_graph:
                graph_ran = True
                tg = time.perf_counter()
                asm, resolved = reader.resolve_context_preserved(
                    [item[0] for item in ranked_chunks_raw],
                    max_seeds=min(5, len(ranked_chunks_raw)),
                    max_primary=top_k,
                    max_dependencies=5,
                    max_hops=request.graph_max_hops,
                    max_nodes=request.graph_max_nodes,
                    max_tokens=request.graph_max_tokens,
                    source_ids=scope_tuple,
                    include_uncertain=request.include_uncertain,
                )
                graph_ms += (time.perf_counter() - tg) * 1000.0
                dropped = asm.dropped_primary_count
                g_warns = resolved.warnings
                graph_out += len(asm.dependency_context)
                th = time.perf_counter()
                for di, dck in enumerate(asm.dependency_context, start=1):
                    ctx_graph_texts.append(str(dck.get("text", "")))
                    dep_ev.append(hydrate_chunk_record(dck, region_by_id, workspace_id=ws_id, matched_by="bm25", score=0.0, rank=di, match_precision="approximate_lexical"))
                score_by_cid = {item[0]["chunk_id"]: item[1] for item in ranked_chunks_raw}
                p_ev = tuple(
                    hydrate_chunk_record(pck, region_by_id, workspace_id=ws_id, matched_by="bm25", score=score_by_cid.get(pck["chunk_id"], 0.0), rank=pi, match_precision="approximate_lexical")
                    for pi, pck in enumerate(asm.primary_ranked, start=1)
                )
                hyd_ms += (time.perf_counter() - th) * 1000.0
            else:
                th = time.perf_counter()
                p_ev = tuple(
                    hydrate_chunk_record(ck, region_by_id, workspace_id=ws_id, matched_by=mb, score=sc, rank=pi, match_precision="approximate_lexical")
                    for pi, (ck, sc, mb) in enumerate(ranked_chunks_raw, start=1)
                )
                hyd_ms += (time.perf_counter() - th) * 1000.0
            lane_by_chunk = {str(tr.get("chunk_id")): str(tr.get("lane") or "") for tr in rank_traces}
            p_ev = tuple(replace(ev, retrieval_lane=lane_by_chunk.get(str(ev.citation.chunk_id), "")) for ev in p_ev)
            all_primary.extend(p_ev)
            req_results.append(
                RequirementSlice3Result(
                    rid, rd.capability, "resolved" if p_ev else "no_evidence", d_status,
                    primary_evidence=p_ev, dependency_context=tuple(dep_ev), dropped_primary_count=dropped,
                    km_boost_applied=km_used, fusion_policy_used=fus_policy_used,
                    initial_union_count=init_union, fusion_removed=fus_removed,
                    candidate_rank_traces=tuple(rank_traces),
                    graph_trigger_reason=g_reason, warnings=fallback_warn + g_warns,
                    reason=rd.reason if fallback_warn else "",
                )
            )

        if cached_embed_hits > 0:
            usage_records.append(
                ProviderUsageRecord(
                    category="query_embedding",
                    model_id=spec.model_id,
                    attempts=0,
                    cache_reused=cached_embed_hits,
                    usage_source="none",
                    latency_ms=round(emb_ms, 3),
                    expense_phase="query_time",
                    detail="saved_query_vector_cache_replay_zero_new_calls",
                )
            )

        ret_total_ms = round((time.perf_counter() - t3) * 1000.0, 3)
        d_stages.extend([
            StageTiming(DetailedStageName.BM25_RETRIEVAL, StageStatus.OK if bm25_ran else StageStatus.SKIPPED, round(bm25_ms, 3) if bm25_ran else None, round(bm25_ms, 3) if bm25_ran else None, items_out=bm25_out),
            StageTiming(DetailedStageName.QUERY_EMBEDDING, StageStatus.OK if cached_embed_hits else StageStatus.SKIPPED, round(emb_ms, 3) if cached_embed_hits else None, round(emb_ms, 3) if cached_embed_hits else None, cache_hits=cached_embed_hits, detail="saved_vector_cache_reuse" if cached_embed_hits else "no_saved_query_vector_used"),
            StageTiming(DetailedStageName.DENSE_SEARCH, StageStatus.OK if dense_ran else StageStatus.SKIPPED, round(dense_ms, 3) if dense_ran else None, round(dense_ms, 3) if dense_ran else None, items_out=dense_out),
            StageTiming(DetailedStageName.CANDIDATE_FUSION, StageStatus.OK if fusion_ran else StageStatus.SKIPPED, round(fusion_ms, 3) if fusion_ran else None, round(fusion_ms, 3) if fusion_ran else None, items_in=fusion_in, items_out=fusion_out, detail=request.fusion_policy if fusion_ran else ""),
            StageTiming(DetailedStageName.GRAPH_RESOLUTION, StageStatus.OK if graph_ran else StageStatus.SKIPPED, round(graph_ms, 3) if graph_ran else None, round(graph_ms, 3) if graph_ran else None, items_out=graph_out, detail="selective_skip" if (not graph_ran and graph_skipped_reasons) else ""),
            StageTiming(DetailedStageName.STRUCTURED_EXECUTION, StageStatus.OK if struct_ran else StageStatus.SKIPPED, round(struct_ms, 3) if struct_ran else None, round(struct_ms, 3) if struct_ran else None),
            StageTiming(DetailedStageName.EVIDENCE_HYDRATION, StageStatus.OK if all_primary else StageStatus.EMPTY, round(hyd_ms, 3), round(hyd_ms, 3), items_out=len(all_primary)),
            StageTiming(DetailedStageName.EVIDENCE_VERIFICATION, StageStatus.NOT_IMPLEMENTED, None, None, detail="deferred_to_slice_4"),
            StageTiming(DetailedStageName.PACKET_CONSTRUCTION, StageStatus.NOT_IMPLEMENTED, None, None, detail="deferred_to_slice_4"),
            StageTiming(DetailedStageName.ANSWER_GENERATION, StageStatus.NOT_IMPLEMENTED, None, None, detail="deferred_to_slice_5"),
        ])

        stages.append(StageTrace(StageName.RETRIEVAL, StageStatus.OK, ret_total_ms, detail=f"reqs={len(req_results)}"))
        stages.append(StageTrace(StageName.STRUCTURED_EXECUTION, StageStatus.OK if struct_ran else StageStatus.SKIPPED, round(struct_ms, 3) if struct_ran else 0.0))
        stages.append(StageTrace(StageName.GRAPH_RESOLUTION, StageStatus.OK if graph_ran else StageStatus.SKIPPED, round(graph_ms, 3) if graph_ran else 0.0))
        stages.append(StageTrace(StageName.HYDRATION, StageStatus.OK if all_primary else StageStatus.EMPTY, round(hyd_ms, 3), detail=f"primary={len(all_primary)}"))
        stages.append(StageTrace(StageName.VERIFICATION, StageStatus.NOT_IMPLEMENTED, 0.0, detail="deferred_to_slice_4"))
        stages.append(StageTrace(StageName.PACKET_CONSTRUCTION, StageStatus.NOT_IMPLEMENTED, 0.0, detail="deferred_to_slice_4"))
        stages.append(StageTrace(StageName.GENERATION, StageStatus.NOT_IMPLEMENTED, 0.0, detail="deferred_to_slice_5"))

        conflicts = _detect_conflicts(req_results)
        statuses = [r.status for r in req_results]
        if plan_res.incomplete_parse or plan_res.missing_operands:
            out_status, support, out_fk = QueryOutcomeStatus.PARTIAL, EvidenceSupportStatus.INSUFFICIENT, None
        elif all(s == "resolved" for s in statuses):
            out_status, support, out_fk = QueryOutcomeStatus.RESOLVED, EvidenceSupportStatus.VERIFIED, None
        elif all(s == "unsupported" for s in statuses):
            out_status, support, out_fk = QueryOutcomeStatus.ERROR, EvidenceSupportStatus.INSUFFICIENT, FailureKind.UNSUPPORTED_SLICE
        elif any(r.failure_kind is FailureKind.STALE_SNAPSHOT for r in req_results):
            out_status, support, out_fk = QueryOutcomeStatus.STALE_SNAPSHOT, EvidenceSupportStatus.INSUFFICIENT, FailureKind.STALE_SNAPSHOT
        elif any(s == "ambiguous" for s in statuses) and not any(s == "resolved" for s in statuses):
            out_status, support, out_fk = QueryOutcomeStatus.AMBIGUOUS, EvidenceSupportStatus.INSUFFICIENT, FailureKind.AMBIGUOUS_REFERENCE
        elif any(s in {"resolved", "partial"} for s in statuses):
            out_status, support, out_fk = QueryOutcomeStatus.PARTIAL, EvidenceSupportStatus.UNCERTAIN_INSPECTION_ONLY, None
        else:
            out_status, support, out_fk = QueryOutcomeStatus.NO_EVIDENCE, EvidenceSupportStatus.INSUFFICIENT, None

        tc = time.perf_counter()
        gate, live_gen, gate_err = validate_citations_and_gate(
            reader, all_primary, pinned_generation=pinned_gen,
            explicit_source_ids=request.explicit_source_ids, support_status=support,
            reason="slice3_retrieved_not_semantically_verified" if out_status == QueryOutcomeStatus.RESOLVED else "",
        )
        cit_ms = round((time.perf_counter() - tc) * 1000.0, 3)
        cit_st = StageStatus.OK if gate_err is None else StageStatus.UNAUTHORIZED
        stages.append(StageTrace(StageName.CITATION_VALIDATION, cit_st, cit_ms))
        d_stages.append(StageTiming(DetailedStageName.CITATION_VALIDATION, cit_st, cit_ms, cit_ms, items_out=len(all_primary)))
        if gate_err == "stale_snapshot":
            return _finish(QueryOutcomeStatus.STALE_SNAPSHOT, pinned_gen=pinned_gen, live_gen=live_gen, plan_res=plan_res, routes=routes, gate=gate, fk=FailureKind.STALE_SNAPSHOT, reason=gate.reason)
        if gate_err in {"revoked_source", "auth_failure"}:
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, pinned_gen=pinned_gen, live_gen=live_gen, plan_res=plan_res, routes=routes, gate=gate, fk=FailureKind.REVOKED_SOURCE, reason=gate.reason)
        return _finish(out_status, pinned_gen=pinned_gen, live_gen=live_gen, plan_res=plan_res, routes=routes, req_results=tuple(req_results), conflicts=conflicts, gate=gate, fk=out_fk)
