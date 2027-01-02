"""Typed Phase 3 integration contracts and pure RRF helper (no Phase 3 orchestration or LLM calls)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Sequence

__all__ = [
    "CandidateAssemblyResult",
    "CandidateHit",
    "EvidenceSupportStatus",
    "Phase3DeliveryGate",
    "QueryRequirement",
    "RRFHit",
    "RequirementStatus",
    "RetrievalStrategyPolicy",
    "TypedQueryPlan",
    "assemble_primary_with_context",
    "evidence_type_aware_fusion",
    "reciprocal_rank_fusion",
]


class RequirementStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    MISSING = "missing"
    AMBIGUOUS = "ambiguous"
    CONTRADICTORY = "contradictory"
    UNAVAILABLE = "unavailable"


class EvidenceSupportStatus(StrEnum):
    VERIFIED = "verified"
    UNCERTAIN_INSPECTION_ONLY = "uncertain_inspection_only"
    QUARANTINED_EXCLUDED = "quarantined_excluded"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class QueryRequirement:
    """Single atomic information need inside a possibly multi-part query."""

    requirement_id: str
    target: str
    intent: str
    operation: Literal["lookup", "explain", "compare", "aggregate", "filter", "visual_inspect"]
    source_constraints: tuple[str, ...] = ()
    evidence_kinds: tuple[str, ...] = ()
    predicates: dict[str, Any] = field(default_factory=dict)
    status: RequirementStatus = RequirementStatus.MISSING
    supporting_evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TypedQueryPlan:
    """Pinned workspace query plan before retrieval/execution (no arbitrary code/SQL)."""

    workspace_id: str
    pinned_generation: str
    original_query: str
    normalized_query: str
    requirements: tuple[QueryRequirement, ...]
    explicit_source_ids: tuple[str, ...] = ()
    requires_query_embedding: bool = False
    max_llm_calls: int = 1
    max_tokens: int = 6000
    max_seconds: float = 15.0


@dataclass(frozen=True)
class CandidateHit:
    chunk_id: str
    source_id: str
    source_version: str
    retriever: Literal["exact", "bm25", "dense", "map_boost"]
    rank: int
    score: float
    trust_level: str


@dataclass(frozen=True)
class RRFHit:
    chunk_id: str
    source_id: str
    source_version: str
    rrf_score: float
    contributing_retrievers: tuple[str, ...]
    best_rank: int
    trust_level: str


@dataclass(frozen=True)
class Phase3DeliveryGate:
    """Mandatory pre-delivery check ensuring authorization, pinned generation, and support coverage."""

    workspace_id: str
    pinned_generation: str
    live_generation: str
    authorized: bool
    revoked_source_ids: tuple[str, ...]
    support_status: EvidenceSupportStatus
    unmet_requirement_ids: tuple[str, ...]
    contradictions_detected: bool
    deliverable: bool
    reason: str = ""


@dataclass(frozen=True)
class RetrievalStrategyPolicy:
    """Explicit default policy: BM25 baseline, universal equal-weight RRF disabled."""

    default_baseline: Literal["bm25"] = "bm25"
    universal_equal_weight_rrf: bool = False
    knowledge_map_enabled: bool = True
    dense_retrieval_enabled: bool = False
    graph_resolution_enabled: bool = True
    typed_evidence_enabled: bool = True
    evidence_type_aware_fusion_enabled: bool = False


@dataclass(frozen=True)
class CandidateAssemblyResult:
    """Separates primary ranked candidates from graph dependency context to prevent eviction."""

    primary_ranked: tuple[dict[str, Any], ...]
    dependency_context: tuple[dict[str, Any], ...]
    dropped_primary_count: int = 0


def assemble_primary_with_context(
    primary_ranked: Sequence[dict[str, Any]],
    dependency_chunks: Sequence[dict[str, Any]],
    *,
    max_primary: int = 10,
    max_dependencies: int = 5,
) -> CandidateAssemblyResult:
    """Keep primary hits intact in exact rank order; attach graph dependencies separately."""
    kept_primary: list[dict[str, Any]] = []
    seen_primary: set[str] = set()
    for ch in primary_ranked:
        cid = str(ch.get("chunk_id", ""))
        if not cid or cid in seen_primary:
            continue
        seen_primary.add(cid)
        kept_primary.append(ch)
        if len(kept_primary) >= max_primary:
            break
    deps: list[dict[str, Any]] = []
    seen_deps: set[str] = set()
    for ch in dependency_chunks:
        cid = str(ch.get("chunk_id", ""))
        if not cid or cid in seen_primary or cid in seen_deps:
            continue
        seen_deps.add(cid)
        deps.append(ch)
        if len(deps) >= max_dependencies:
            break
    return CandidateAssemblyResult(
        primary_ranked=tuple(kept_primary),
        dependency_context=tuple(deps),
        dropped_primary_count=0,
    )


def evidence_type_aware_fusion(
    bm25_hits: Sequence[CandidateHit],
    dense_hits: Sequence[CandidateHit],
    *,
    dense_eligible_ids: set[str] | frozenset[str],
    k: int = 60,
    top_k: int = 10,
) -> list[RRFHit]:
    """Fuse full-corpus BM25 with slot-restricted dense hits without penalizing non-dense chunks.

    Chunks inside `dense_eligible_ids` receive standard RRF across both retrievers.
    Chunks outside `dense_eligible_ids` (tables, rows, headings, equations, algorithms) receive
    a neutral self-rank vote (2 / (k + bm25_rank)) so intentional exclusion from narrative dense
    never demotes exact non-narrative hits.
    """
    if k < 1 or top_k < 1:
        raise ValueError("k and top_k must be positive.")
    bm25_rank: dict[str, int] = {}
    dense_rank: dict[str, int] = {}
    meta: dict[str, CandidateHit] = {}

    for hit in bm25_hits:
        if hit.chunk_id not in bm25_rank:
            bm25_rank[hit.chunk_id] = hit.rank
            meta.setdefault(hit.chunk_id, hit)
    for hit in dense_hits:
        if hit.chunk_id not in dense_rank:
            dense_rank[hit.chunk_id] = hit.rank
            meta.setdefault(hit.chunk_id, hit)

    scores: dict[str, float] = {}
    retrievers: dict[str, set[str]] = {}
    best_ranks: dict[str, int] = {}
    all_cids = set(bm25_rank.keys()) | set(dense_rank.keys())

    for cid in all_cids:
        br = bm25_rank.get(cid)
        dr = dense_rank.get(cid)
        contribs: set[str] = set()
        ranks: list[int] = []
        if cid not in dense_eligible_ids:
            if br is None:
                continue
            sc = 2.0 / (k + br)
            contribs.add("bm25")
            ranks.append(br)
        else:
            sc = 0.0
            if br is not None:
                sc += 1.0 / (k + br)
                contribs.add("bm25")
                ranks.append(br)
            if dr is not None:
                sc += 1.0 / (k + dr)
                contribs.add("dense")
                ranks.append(dr)
        if not ranks:
            continue
        scores[cid] = sc
        retrievers[cid] = contribs
        best_ranks[cid] = min(ranks)

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], best_ranks[kv[0]], kv[0]))[:top_k]
    return [
        RRFHit(
            chunk_id=cid,
            source_id=meta[cid].source_id,
            source_version=meta[cid].source_version,
            rrf_score=round(sc, 6),
            contributing_retrievers=tuple(sorted(retrievers[cid])),
            best_rank=best_ranks[cid],
            trust_level=meta[cid].trust_level,
        )
        for cid, sc in ordered
    ]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[CandidateHit]],
    *,
    k: int = 60,
    top_k: int = 10,
) -> list[RRFHit]:
    """Fuse compatible ranked chunk lists without comparing incomparable raw scores.

    Never pass structured execution results into RRF; keep them as separate typed evidence.
    """
    if k < 1 or top_k < 1:
        raise ValueError("k and top_k must be positive.")
    scores: dict[str, float] = {}
    meta: dict[str, CandidateHit] = {}
    retrievers: dict[str, set[str]] = {}
    best_ranks: dict[str, int] = {}

    for lst in ranked_lists:
        seen_in_list: set[str] = set()
        for hit in lst:
            if hit.chunk_id in seen_in_list:
                continue
            seen_in_list.add(hit.chunk_id)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + (1.0 / (k + hit.rank))
            meta.setdefault(hit.chunk_id, hit)
            retrievers.setdefault(hit.chunk_id, set()).add(hit.retriever)
            best_ranks[hit.chunk_id] = min(best_ranks.get(hit.chunk_id, hit.rank), hit.rank)

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], best_ranks[kv[0]], kv[0]))[:top_k]
    return [
        RRFHit(
            chunk_id=cid,
            source_id=meta[cid].source_id,
            source_version=meta[cid].source_version,
            rrf_score=round(sc, 6),
            contributing_retrievers=tuple(sorted(retrievers[cid])),
            best_rank=best_ranks[cid],
            trust_level=meta[cid].trust_level,
        )
        for cid, sc in ordered
    ]
