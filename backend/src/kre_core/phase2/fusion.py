"""Bounded candidate-preserving fusion strategies with explicit removal accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from .phase3_contract import CandidateHit, RRFHit, evidence_type_aware_fusion

__all__ = [
    "FusionPolicyName",
    "PreservingFusionResult",
    "RemovedCandidate",
    "candidate_preserving_fusion",
]

FusionPolicyName = Literal[
    "rrf_legacy",
    "typed_lanes",
    "reserved_union_rrf",
    "union_budget_interleave",
]


@dataclass(frozen=True)
class RemovedCandidate:
    """Candidate present in initial retriever lists but omitted from final bounded top_k."""

    chunk_id: str
    source_id: str
    retriever_ranks: dict[str, int]
    reason: Literal["exceeded_total_budget", "excluded_non_eligible"]


@dataclass(frozen=True)
class PreservingFusionResult:
    """Result of bounded fusion recording exact retention, deduplication, and removals."""

    fused_hits: tuple[RRFHit, ...]
    policy_name: FusionPolicyName
    initial_union_count: int
    deduplicated_count: int
    kept_count: int
    removed: tuple[RemovedCandidate, ...]
    reserve_lexical: int
    reserve_dense: int


def _make_hit(
    cid: str,
    meta: dict[str, CandidateHit],
    bm_rank: dict[str, int],
    dn_rank: dict[str, int],
    score: float,
) -> RRFHit:
    contribs: list[str] = []
    ranks: list[int] = []
    if cid in bm_rank:
        contribs.append("bm25")
        ranks.append(bm_rank[cid])
    if cid in dn_rank:
        contribs.append("dense")
        ranks.append(dn_rank[cid])
    m = meta[cid]
    return RRFHit(
        chunk_id=cid,
        source_id=m.source_id,
        source_version=m.source_version,
        rrf_score=round(score, 6),
        contributing_retrievers=tuple(contribs),
        best_rank=min(ranks) if ranks else m.rank,
        trust_level=m.trust_level,
    )


def candidate_preserving_fusion(
    bm25_hits: Sequence[CandidateHit],
    dense_hits: Sequence[CandidateHit],
    *,
    dense_eligible_ids: set[str] | frozenset[str],
    policy: FusionPolicyName = "reserved_union_rrf",
    reserve_lexical: int = 3,
    reserve_dense: int = 3,
    k: int = 60,
    top_k: int = 10,
) -> PreservingFusionResult:
    """Fuse compatible BM25 and dense chunk lists under a strict total budget `top_k`.

    Never pass exact references or structured execution results into fusion.
    Records every candidate removed due to budget exhaustion or slot ineligibility.
    """
    if k < 1 or top_k < 1:
        raise ValueError("k and top_k must be positive.")
    if reserve_lexical < 0 or reserve_dense < 0:
        raise ValueError("Reserve counts must be non-negative.")

    bm_rank: dict[str, int] = {}
    dn_rank: dict[str, int] = {}
    meta: dict[str, CandidateHit] = {}
    bm_ordered: list[str] = []
    dn_ordered: list[str] = []
    dup_count = 0

    for hit in bm25_hits:
        if hit.chunk_id in bm_rank:
            dup_count += 1
            continue
        bm_rank[hit.chunk_id] = hit.rank
        bm_ordered.append(hit.chunk_id)
        meta.setdefault(hit.chunk_id, hit)

    for hit in dense_hits:
        if hit.chunk_id in dn_rank:
            dup_count += 1
            continue
        if hit.chunk_id in bm_rank:
            dup_count += 1
        dn_rank[hit.chunk_id] = hit.rank
        dn_ordered.append(hit.chunk_id)
        meta.setdefault(hit.chunk_id, hit)

    all_cids = set(bm_rank.keys()) | set(dn_rank.keys())
    initial_union = len(all_cids)

    # Full RRF pool (unlimited within union) used for scoring and tail fill.
    rrf_full = evidence_type_aware_fusion(
        bm25_hits,
        dense_hits,
        dense_eligible_ids=dense_eligible_ids,
        k=k,
        top_k=max(1, initial_union),
    )
    rrf_score_by_id = {h.chunk_id: h.rrf_score for h in rrf_full}

    kept_ids: list[str] = []
    kept_set: set[str] = set()

    def _try_add(cid: str) -> bool:
        if cid in kept_set or len(kept_ids) >= top_k:
            return False
        kept_ids.append(cid)
        kept_set.add(cid)
        return True

    if policy == "rrf_legacy":
        for h in rrf_full[:top_k]:
            _try_add(h.chunk_id)
    elif policy == "typed_lanes":
        # Non-dense exact/structural lane first (bounded), then interleave narrative BM25 & dense.
        non_dense = [cid for cid in bm_ordered if cid not in dense_eligible_ids]
        for cid in non_dense[: min(3, top_k)]:
            _try_add(cid)
        bm_narr = [cid for cid in bm_ordered if cid in dense_eligible_ids]
        dn_narr = [cid for cid in dn_ordered if cid in dense_eligible_ids]
        i = j = 0
        while len(kept_ids) < top_k and (i < len(bm_narr) or j < len(dn_narr)):
            if i < len(bm_narr):
                _try_add(bm_narr[i])
                i += 1
            if len(kept_ids) >= top_k:
                break
            if j < len(dn_narr):
                _try_add(dn_narr[j])
                j += 1
        for h in rrf_full:
            if len(kept_ids) >= top_k:
                break
            _try_add(h.chunk_id)
    elif policy == "union_budget_interleave":
        i = j = 0
        while len(kept_ids) < top_k and (i < len(bm_ordered) or j < len(dn_ordered)):
            if i < len(bm_ordered):
                _try_add(bm_ordered[i])
                i += 1
            if len(kept_ids) >= top_k:
                break
            if j < len(dn_ordered):
                if dn_ordered[j] in dense_eligible_ids:
                    _try_add(dn_ordered[j])
                j += 1
    elif policy == "reserved_union_rrf":
        # Alternate reserving lexical and dense top ranks so neither lane starves under small top_k.
        bm_res = bm_ordered[:reserve_lexical]
        dn_res = [cid for cid in dn_ordered if cid in dense_eligible_ids][:reserve_dense]
        i = j = 0
        while len(kept_ids) < top_k and (i < len(bm_res) or j < len(dn_res)):
            if i < len(bm_res):
                _try_add(bm_res[i])
                i += 1
            if len(kept_ids) >= top_k:
                break
            if j < len(dn_res):
                _try_add(dn_res[j])
                j += 1
        for h in rrf_full:
            if len(kept_ids) >= top_k:
                break
            _try_add(h.chunk_id)
    else:
        raise ValueError(f"Unknown fusion policy: {policy!r}")

    fused_hits = tuple(
        _make_hit(cid, meta, bm_rank, dn_rank, rrf_score_by_id.get(cid, 0.0))
        for cid in kept_ids
    )

    removed: list[RemovedCandidate] = []
    for cid in sorted(all_cids - kept_set):
        ranks_map: dict[str, int] = {}
        if cid in bm_rank:
            ranks_map["bm25"] = bm_rank[cid]
        if cid in dn_rank:
            ranks_map["dense"] = dn_rank[cid]
        reason: Literal["exceeded_total_budget", "excluded_non_eligible"] = (
            "excluded_non_eligible"
            if cid not in dense_eligible_ids and cid not in bm_rank
            else "exceeded_total_budget"
        )
        removed.append(
            RemovedCandidate(
                chunk_id=cid,
                source_id=meta[cid].source_id,
                retriever_ranks=ranks_map,
                reason=reason,
            )
        )

    return PreservingFusionResult(
        fused_hits=fused_hits,
        policy_name=policy,
        initial_union_count=initial_union,
        deduplicated_count=dup_count,
        kept_count=len(fused_hits),
        removed=tuple(removed),
        reserve_lexical=reserve_lexical if policy == "reserved_union_rrf" else 0,
        reserve_dense=reserve_dense if policy == "reserved_union_rrf" else 0,
    )
