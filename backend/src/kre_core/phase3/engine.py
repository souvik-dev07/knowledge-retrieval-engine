"""Phase 3 Slice 1 engine: auth/pin, exact lookup, BM25 baseline, hydration, and citation gate."""

from __future__ import annotations

import time
from typing import Callable, Literal

from src.kre_core.phase2 import CommittedSnapshotReader, EvidenceSupportStatus, Phase3DeliveryGate

from .contracts import (
    BudgetUsage,
    FailureKind,
    HydratedEvidence,
    QueryOutcomeStatus,
    Slice1QueryRequest,
    Slice1QueryResult,
    StageName,
    StageStatus,
    StageTrace,
)
from .exact_lookup import ExactLookupOutcome, run_exact_lookup
from .hydrator import hydrate_chunk_record, hydrate_region_record, validate_citations_and_gate
from .query_parser import normalize_query_text, parse_exact_references

__all__ = [
    "Phase3Slice1Engine",
]


def _denied_gate(workspace_id: str, pinned_gen: str, live_gen: str, reason: str) -> Phase3DeliveryGate:
    return Phase3DeliveryGate(
        workspace_id=workspace_id,
        pinned_generation=pinned_gen,
        live_generation=live_gen,
        authorized=False,
        revoked_source_ids=(),
        support_status=EvidenceSupportStatus.INSUFFICIENT,
        unmet_requirement_ids=("R1",),
        contradictions_detected=False,
        deliverable=False,
        reason=reason,
    )


def _deferred_stages() -> list[StageTrace]:
    return [
        StageTrace(stage=StageName.STRUCTURED_EXECUTION, status=StageStatus.NOT_IMPLEMENTED, elapsed_ms=0.0, detail="deferred_to_slice_2"),
        StageTrace(stage=StageName.GRAPH_RESOLUTION, status=StageStatus.NOT_IMPLEMENTED, elapsed_ms=0.0, detail="deferred_to_slice_3"),
        StageTrace(stage=StageName.VERIFICATION, status=StageStatus.NOT_IMPLEMENTED, elapsed_ms=0.0, detail="deferred_to_slice_4"),
        StageTrace(stage=StageName.PACKET_CONSTRUCTION, status=StageStatus.NOT_IMPLEMENTED, elapsed_ms=0.0, detail="deferred_to_slice_4"),
        StageTrace(stage=StageName.GENERATION, status=StageStatus.NOT_IMPLEMENTED, elapsed_ms=0.0, detail="deferred_to_slice_5"),
    ]


class Phase3Slice1Engine:
    """Zero-paid-call Slice 1 query engine wired strictly to CommittedSnapshotReader."""

    def __init__(self, reader_factory: Callable[[str], CommittedSnapshotReader]) -> None:
        self._reader_factory = reader_factory

    def execute(self, request: Slice1QueryRequest) -> Slice1QueryResult:
        t_total = time.perf_counter()
        deadline = t_total + max(0.05, request.budget.max_seconds)
        stages: list[StageTrace] = []
        ws_id = request.workspace_id.strip()

        def _finish(
            status: QueryOutcomeStatus,
            *,
            pinned_gen: str = "none",
            live_gen: str = "none",
            norm_q: str = "",
            route: Literal["exact_lookup", "bm25_baseline", "none"] = "none",
            evidence: tuple[HydratedEvidence, ...] = (),
            quarantined: tuple[HydratedEvidence, ...] = (),
            ambiguous: tuple[dict, ...] = (),
            gate: Phase3DeliveryGate | None = None,
            failure_kind: FailureKind | None = None,
            failure_reason: str = "",
        ) -> Slice1QueryResult:
            elapsed = (time.perf_counter() - t_total) * 1000.0
            citations = tuple(ev.citation for ev in evidence)
            sources = tuple(dict.fromkeys(c.source_id for c in citations))
            return Slice1QueryResult(
                status=status,
                workspace_id=ws_id,
                pinned_generation=pinned_gen,
                live_generation=live_gen,
                query=request.query,
                normalized_query=norm_q,
                route=route,
                resolved_sources=sources,
                evidence=evidence,
                citations=citations,
                quarantined_inspection=quarantined,
                ambiguous_candidates=ambiguous,
                stages=tuple(stages),
                budget_usage=BudgetUsage(
                    elapsed_ms=round(elapsed, 3),
                    candidates_returned=len(evidence),
                    citations_returned=len(citations),
                ),
                delivery_gate=gate or _denied_gate(ws_id, pinned_gen, live_gen, failure_reason),
                failure_kind=failure_kind,
                failure_reason=failure_reason,
                total_elapsed_ms=round(elapsed, 3),
                provider_calls=0,
                tokens_used=0,
            )

        # Stage 1: Authorization and snapshot pinning.
        t0 = time.perf_counter()
        if not ws_id:
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.UNAUTHORIZED, 0.0, failure_kind=FailureKind.AUTH_FAILURE, failure_reason="empty_workspace_id"))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, failure_kind=FailureKind.AUTH_FAILURE, failure_reason="empty_workspace_id")
        try:
            reader = self._reader_factory(ws_id)
            snap = reader.assert_active_and_authorized(source_ids=request.explicit_source_ids)
        except PermissionError as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.UNAUTHORIZED, round(ms, 3), failure_kind=FailureKind.REVOKED_SOURCE, failure_reason=str(exc)))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, failure_kind=FailureKind.REVOKED_SOURCE, failure_reason=str(exc))
        except (LookupError, ValueError) as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.UNAUTHORIZED, round(ms, 3), failure_kind=FailureKind.AUTH_FAILURE, failure_reason=str(exc)))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, failure_kind=FailureKind.AUTH_FAILURE, failure_reason=str(exc))
        except RuntimeError as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            stages.append(StageTrace(StageName.AUTH_PIN, StageStatus.FAILED, round(ms, 3), failure_kind=FailureKind.STALE_SNAPSHOT, failure_reason=str(exc)))
            return _finish(QueryOutcomeStatus.STALE_SNAPSHOT, failure_kind=FailureKind.STALE_SNAPSHOT, failure_reason=str(exc))

        pinned_gen = snap.generation
        stages.append(
            StageTrace(
                StageName.AUTH_PIN,
                StageStatus.OK,
                round((time.perf_counter() - t0) * 1000.0, 3),
                source_ids=request.explicit_source_ids if request.explicit_source_ids is not None else snap.source_ids,
                detail=f"pinned={pinned_gen}",
            )
        )

        # Stage 2: Deterministic query analysis.
        t1 = time.perf_counter()
        norm_q = normalize_query_text(request.query)
        if not norm_q:
            stages.append(StageTrace(StageName.QUERY_ANALYSIS, StageStatus.FAILED, round((time.perf_counter() - t1) * 1000.0, 3), failure_kind=FailureKind.PLANNING_FAILURE, failure_reason="empty_query"))
            return _finish(QueryOutcomeStatus.ERROR, pinned_gen=pinned_gen, live_gen=pinned_gen, failure_kind=FailureKind.PLANNING_FAILURE, failure_reason="empty_query")
        available_sources = reader.list_sources()
        refs = parse_exact_references(norm_q, available_sources)
        stages.append(
            StageTrace(
                StageName.QUERY_ANALYSIS,
                StageStatus.OK,
                round((time.perf_counter() - t1) * 1000.0, 3),
                detail=f"exact_refs={len(refs)}",
            )
        )

        # Stage 3: Policy-aware Slice 1 routing (BM25 baseline, equal-weight RRF disabled).
        t2 = time.perf_counter()
        policy = reader.retrieval_policy()
        route: Literal["exact_lookup", "bm25_baseline"] = "exact_lookup" if refs else "bm25_baseline"
        stages.append(
            StageTrace(
                StageName.ROUTING,
                StageStatus.OK,
                round((time.perf_counter() - t2) * 1000.0, 3),
                detail=f"route={route}:baseline={policy.default_baseline}:equal_rrf={policy.universal_equal_weight_rrf}",
            )
        )

        # Stage 4: Retrieval (exact lookup first; scoped BM25 baseline otherwise or on non-ID miss).
        if time.perf_counter() > deadline:
            stages.append(StageTrace(StageName.RETRIEVAL, StageStatus.FAILED, 0.0, failure_kind=FailureKind.BUDGET_EXCEEDED, failure_reason="deadline_exceeded"))
            return _finish(QueryOutcomeStatus.ERROR, pinned_gen=pinned_gen, live_gen=pinned_gen, norm_q=norm_q, route=route, failure_kind=FailureKind.BUDGET_EXCEEDED, failure_reason="deadline_exceeded")

        t3 = time.perf_counter()
        top_k = max(1, min(request.top_k, request.budget.max_candidates))
        exact_outcome: ExactLookupOutcome | None = None
        bm25_hits = []
        used_route: Literal["exact_lookup", "bm25_baseline"] = route

        if request.explicit_source_ids is not None and not request.explicit_source_ids:
            stages.append(StageTrace(StageName.RETRIEVAL, StageStatus.EMPTY, round((time.perf_counter() - t3) * 1000.0, 3), detail="empty_source_constraint"))
            stages.extend(_deferred_stages())
            stages.append(StageTrace(StageName.HYDRATION, StageStatus.SKIPPED, 0.0))
            stages.append(StageTrace(StageName.CITATION_VALIDATION, StageStatus.SKIPPED, 0.0))
            return _finish(QueryOutcomeStatus.NO_EVIDENCE, pinned_gen=pinned_gen, live_gen=pinned_gen, norm_q=norm_q, route=used_route, failure_reason="empty_source_constraint")

        if route == "exact_lookup":
            exact_outcome = run_exact_lookup(
                reader,
                refs,
                explicit_source_ids=request.explicit_source_ids,
                include_uncertain=request.include_uncertain,
                query_text=norm_q,
            )
            if exact_outcome.status == "ambiguous":
                stages.append(StageTrace(StageName.RETRIEVAL, StageStatus.AMBIGUOUS, round((time.perf_counter() - t3) * 1000.0, 3), detail=exact_outcome.detail, failure_kind=FailureKind.AMBIGUOUS_REFERENCE, failure_reason=exact_outcome.detail))
                return _finish(QueryOutcomeStatus.AMBIGUOUS, pinned_gen=pinned_gen, live_gen=pinned_gen, norm_q=norm_q, route="exact_lookup", ambiguous=exact_outcome.ambiguous_candidates, failure_kind=FailureKind.AMBIGUOUS_REFERENCE, failure_reason=exact_outcome.detail)
            if exact_outcome.status == "not_found" and not any(r.ref_kind in {"evidence_id", "chunk_id"} for r in refs):
                bm25_hits = reader.search_bm25(norm_q, top_k=top_k, source_ids=request.explicit_source_ids, include_uncertain=request.include_uncertain)
                used_route = "bm25_baseline"
                stages.append(StageTrace(StageName.RETRIEVAL, StageStatus.OK if bm25_hits else StageStatus.EMPTY, round((time.perf_counter() - t3) * 1000.0, 3), detail=f"exact_miss_fallback_bm25={len(bm25_hits)}"))
            else:
                st = StageStatus.OK if exact_outcome.status in {"found", "quarantined_only"} else StageStatus.EMPTY
                stages.append(StageTrace(StageName.RETRIEVAL, st, round((time.perf_counter() - t3) * 1000.0, 3), detail=exact_outcome.detail))
        else:
            bm25_hits = reader.search_bm25(norm_q, top_k=top_k, source_ids=request.explicit_source_ids, include_uncertain=request.include_uncertain)
            stages.append(StageTrace(StageName.RETRIEVAL, StageStatus.OK if bm25_hits else StageStatus.EMPTY, round((time.perf_counter() - t3) * 1000.0, 3), detail=f"bm25_hits={len(bm25_hits)}"))

        # Explicit deferred stages (Slices 2 to 5).
        stages.extend(_deferred_stages()[:2])

        # Stage 7: Canonical evidence hydration.
        t4 = time.perf_counter()
        hydrated: list[HydratedEvidence] = []
        quarantined_ev: list[HydratedEvidence] = []
        try:
            region_by_id = {str(r.get("evidence_id", "")): r for r in reader.get_regions()}
            chunk_by_id = {str(c.get("chunk_id", "")): c for c in reader.get_chunks()}
            if used_route == "exact_lookup" and exact_outcome is not None:
                for idx, h in enumerate(exact_outcome.active_hits[: request.budget.max_citations], start=1):
                    if h.record_kind == "region":
                        hydrated.append(hydrate_region_record(h.record, workspace_id=ws_id, matched_by="exact", score=1.0, rank=idx, match_precision=h.match_precision))
                    else:
                        hydrated.append(hydrate_chunk_record(h.record, region_by_id, workspace_id=ws_id, matched_by="exact", score=1.0, rank=idx, match_precision=h.match_precision))
                if request.include_quarantined_for_inspection:
                    for idx, h in enumerate(exact_outcome.quarantined_hits[: request.budget.max_citations], start=1):
                        if h.record_kind == "region":
                            quarantined_ev.append(hydrate_region_record(h.record, workspace_id=ws_id, matched_by="exact", score=0.0, rank=idx, match_precision=h.match_precision))
                        else:
                            quarantined_ev.append(hydrate_chunk_record(h.record, region_by_id, workspace_id=ws_id, matched_by="exact", score=0.0, rank=idx, match_precision=h.match_precision))
            else:
                for idx, bh in enumerate(bm25_hits[: request.budget.max_citations], start=1):
                    ck = chunk_by_id.get(bh.chunk_id)
                    if ck is not None:
                        hydrated.append(hydrate_chunk_record(ck, region_by_id, workspace_id=ws_id, matched_by="bm25", score=bh.score, rank=idx, match_precision="approximate_lexical"))
        except PermissionError as exc:
            stages.append(StageTrace(StageName.HYDRATION, StageStatus.UNAUTHORIZED, round((time.perf_counter() - t4) * 1000.0, 3), failure_kind=FailureKind.AUTH_FAILURE, failure_reason=str(exc)))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, pinned_gen=pinned_gen, live_gen=pinned_gen, norm_q=norm_q, route=used_route, failure_kind=FailureKind.AUTH_FAILURE, failure_reason=str(exc))

        stages.append(StageTrace(StageName.HYDRATION, StageStatus.OK if (hydrated or quarantined_ev) else StageStatus.EMPTY, round((time.perf_counter() - t4) * 1000.0, 3), source_ids=tuple(dict.fromkeys(e.citation.source_id for e in hydrated)), detail=f"hydrated={len(hydrated)}:quarantined={len(quarantined_ev)}"))
        stages.extend(_deferred_stages()[2:])

        # Stage 11: Citation validation and final live authorization gate.
        t5 = time.perf_counter()
        if exact_outcome is not None and exact_outcome.status == "quarantined_only":
            support = EvidenceSupportStatus.QUARANTINED_EXCLUDED
            status_out = QueryOutcomeStatus.QUARANTINED_ONLY
            f_kind: FailureKind | None = FailureKind.QUARANTINED_ONLY
            f_reason = exact_outcome.detail
        elif not hydrated:
            support = EvidenceSupportStatus.INSUFFICIENT
            status_out = QueryOutcomeStatus.NO_EVIDENCE
            f_kind = None
            f_reason = "no_matching_evidence"
        elif any(ev.citation.answer_eligible for ev in hydrated):
            support = EvidenceSupportStatus.VERIFIED
            status_out = QueryOutcomeStatus.RESOLVED
            f_kind = None
            f_reason = ""
        else:
            support = EvidenceSupportStatus.UNCERTAIN_INSPECTION_ONLY
            status_out = QueryOutcomeStatus.PARTIAL
            f_kind = None
            f_reason = "only_uncertain_evidence_found"

        gate, live_gen, gate_err = validate_citations_and_gate(
            reader,
            hydrated,
            pinned_generation=pinned_gen,
            explicit_source_ids=request.explicit_source_ids,
            support_status=support,
            reason=f_reason,
        )
        if gate_err == "stale_snapshot":
            stages.append(StageTrace(StageName.CITATION_VALIDATION, StageStatus.FAILED, round((time.perf_counter() - t5) * 1000.0, 3), failure_kind=FailureKind.STALE_SNAPSHOT, failure_reason=gate.reason))
            return _finish(QueryOutcomeStatus.STALE_SNAPSHOT, pinned_gen=pinned_gen, live_gen=live_gen, norm_q=norm_q, route=used_route, gate=gate, failure_kind=FailureKind.STALE_SNAPSHOT, failure_reason=gate.reason)
        if gate_err in {"revoked_source", "auth_failure"}:
            fk = FailureKind.REVOKED_SOURCE if gate_err == "revoked_source" else FailureKind.AUTH_FAILURE
            stages.append(StageTrace(StageName.CITATION_VALIDATION, StageStatus.UNAUTHORIZED, round((time.perf_counter() - t5) * 1000.0, 3), failure_kind=fk, failure_reason=gate.reason))
            return _finish(QueryOutcomeStatus.UNAUTHORIZED, pinned_gen=pinned_gen, live_gen=live_gen, norm_q=norm_q, route=used_route, gate=gate, failure_kind=fk, failure_reason=gate.reason)

        stages.append(StageTrace(StageName.CITATION_VALIDATION, StageStatus.OK if gate.deliverable else StageStatus.EMPTY, round((time.perf_counter() - t5) * 1000.0, 3), source_ids=tuple(dict.fromkeys(e.citation.source_id for e in hydrated)), detail=f"deliverable={gate.deliverable}:support={support}"))
        return _finish(status_out, pinned_gen=pinned_gen, live_gen=live_gen, norm_q=norm_q, route=used_route, evidence=tuple(hydrated), quarantined=tuple(quarantined_ev), gate=gate, failure_kind=f_kind, failure_reason=f_reason)
