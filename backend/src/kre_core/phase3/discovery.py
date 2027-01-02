"""Knowledge Map document/section discovery (soft narrowing with fallback) and selective graph gating."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

from src.kre_core.phase2 import score_map_boost

__all__ = [
    "DocumentDiscoveryResult",
    "adaptive_discover_for_requirement",
    "discover_sources_with_km",
    "should_expand_graph",
]

_NON_ADJACENT_DEPENDENCY_TYPES = frozenset({
    "continuation",
    "explicit_reference",
    "figure_caption",
    "table_caption",
    "formula_explanation",
    "definition",
})


@dataclass(frozen=True)
class DocumentDiscoveryResult:
    """Knowledge Map discovery result respecting hard workspace/source authorization."""

    ranked_source_ids: tuple[str, ...]
    selected_source_ids: tuple[str, ...]
    source_scores: dict[str, float]
    section_chunk_ids: tuple[str, ...]
    eligible_chunk_count: int
    total_authorized_chunks: int
    candidate_space_reduction_ratio: float
    fallback_triggered: bool
    fallback_reason: str
    latency_ms: float


def discover_sources_with_km(
    query: str,
    km: dict[str, Any],
    *,
    authorized_source_ids: Sequence[str],
    all_chunks: Sequence[dict[str, Any]],
    max_sources: int | None = None,
    uncertainty_margin: float = 0.5,
) -> DocumentDiscoveryResult:
    """Rank authorized sources and sections using the Knowledge Map.

    Authorization (`authorized_source_ids`) is always a hard constraint.
    `max_sources` applies soft narrowing ONLY when top source score clearly separates from the rest;
    otherwise broad authorized fallback triggers automatically so necessary sources are never dropped.
    """
    t0 = time.perf_counter()
    auth_set = set(authorized_source_ids)
    chunk_by_id = {str(c.get("chunk_id", "")): c for c in all_chunks if str(c.get("source_id", "")) in auth_set}
    total_auth_chunks = len(chunk_by_id)

    boosts = score_map_boost(query, km)
    src_scores: dict[str, float] = {sid: 0.0 for sid in authorized_source_ids}
    sec_hits: list[tuple[float, str]] = []

    for key, val in boosts.items():
        if key.startswith("source:"):
            sid = key[len("source:") :]
            if sid in auth_set:
                src_scores[sid] = src_scores.get(sid, 0.0) + float(val)
        elif key.startswith("section:"):
            cid = key[len("section:") :]
            ck = chunk_by_id.get(cid)
            if ck is not None:
                sid = str(ck.get("source_id", ""))
                src_scores[sid] = src_scores.get(sid, 0.0) + 0.5 * float(val)
                sec_hits.append((float(val), cid))
        elif ":" in key:
            # Table/equation/figure/algorithm map entry: attribute to owning chunk's source when present.
            _, eid = key.split(":", 1)
            for ck in chunk_by_id.values():
                if eid in ck.get("source_evidence_ids", ()):
                    sid = str(ck.get("source_id", ""))
                    src_scores[sid] = src_scores.get(sid, 0.0) + 0.5 * float(val)
                    break

    ranked = sorted(src_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ranked_ids = tuple(sid for sid, _ in ranked)
    sec_hits.sort(key=lambda kv: (-kv[0], kv[1]))
    section_ids = tuple(dict.fromkeys(cid for _, cid in sec_hits))

    fallback = False
    fallback_reason = ""
    if max_sources is None or max_sources >= len(ranked_ids):
        selected = ranked_ids
        if not any(sc > 0.0 for _, sc in ranked):
            fallback = True
            fallback_reason = "no_km_signal_broad_fallback"
    elif not ranked or ranked[0][1] <= 0.0:
        selected = ranked_ids
        fallback = True
        fallback_reason = "zero_top_score_broad_fallback"
    else:
        top_sc = ranked[0][1]
        cutoff_sc = ranked[max_sources - 1][1]
        next_sc = ranked[max_sources][1] if max_sources < len(ranked) else 0.0
        # If the excluded source sits within uncertainty_margin of the top score, fall back broadly.
        if next_sc >= top_sc * uncertainty_margin or next_sc >= cutoff_sc:
            selected = ranked_ids
            fallback = True
            fallback_reason = "uncertain_source_margin_broad_fallback"
        else:
            selected = ranked_ids[:max_sources]

    sel_set = set(selected)
    eligible_chunks = sum(1 for c in chunk_by_id.values() if str(c.get("source_id", "")) in sel_set)
    reduction = 0.0 if total_auth_chunks == 0 else round(1.0 - (eligible_chunks / total_auth_chunks), 4)
    ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return DocumentDiscoveryResult(
        ranked_source_ids=ranked_ids,
        selected_source_ids=selected,
        source_scores={k: round(v, 4) for k, v in ranked},
        section_chunk_ids=section_ids,
        eligible_chunk_count=eligible_chunks,
        total_authorized_chunks=total_auth_chunks,
        candidate_space_reduction_ratio=reduction,
        fallback_triggered=fallback,
        fallback_reason=fallback_reason,
        latency_ms=ms,
    )


def adaptive_discover_for_requirement(
    query: str,
    km: dict[str, Any],
    *,
    authorized_source_ids: Sequence[str],
    all_chunks: Sequence[dict[str, Any]],
    is_multi_document: bool = False,
    explicit_source_ids: Sequence[str] | None = None,
    dominance_ratio: float = 2.0,
) -> DocumentDiscoveryResult:
    """Requirement-aware adaptive discovery working across 3..20+ authorized documents.

    - Explicit user-selected sources and workspace authorization are hard constraints.
    - Multi-document/comparison queries NEVER drop candidate sources via fixed max_sources.
    - Single-requirement queries narrow softly ONLY when the top source dominates #2 by >= dominance_ratio
      and scores > 0; otherwise broad authorized workspace search is preserved automatically.
    """
    hard_scope = tuple(
        sid for sid in authorized_source_ids
        if explicit_source_ids is None or sid in set(explicit_source_ids)
    )
    if is_multi_document or len(hard_scope) <= 1 or explicit_source_ids is not None:
        return discover_sources_with_km(
            query, km, authorized_source_ids=hard_scope, all_chunks=all_chunks, max_sources=None
        )
    broad = discover_sources_with_km(
        query, km, authorized_source_ids=hard_scope, all_chunks=all_chunks, max_sources=None
    )
    scores = [broad.source_scores.get(sid, 0.0) for sid in broad.ranked_source_ids]
    top_sc = scores[0] if scores else 0.0
    second_sc = scores[1] if len(scores) > 1 else 0.0
    if top_sc > 0.0 and (second_sc <= 0.0 or top_sc >= dominance_ratio * second_sc):
        return discover_sources_with_km(
            query,
            km,
            authorized_source_ids=hard_scope,
            all_chunks=all_chunks,
            max_sources=1,
            uncertainty_margin=1.0 / max(1.01, dominance_ratio),
        )
    return DocumentDiscoveryResult(
        ranked_source_ids=broad.ranked_source_ids,
        selected_source_ids=broad.ranked_source_ids,
        source_scores=broad.source_scores,
        section_chunk_ids=broad.section_chunk_ids,
        eligible_chunk_count=broad.total_authorized_chunks,
        total_authorized_chunks=broad.total_authorized_chunks,
        candidate_space_reduction_ratio=0.0,
        fallback_triggered=True,
        fallback_reason="ambiguous_or_low_dominance_broad_scope",
        latency_ms=broad.latency_ms,
    )


def should_expand_graph(
    primary_chunks: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
) -> tuple[bool, str]:
    """Selective graph gate: expand only when source-supported non-adjacency dependencies exist."""
    if not primary_chunks or not edges:
        return False, "no_candidates_or_edges"
    seed_ids = {str(c.get("chunk_id", "")) for c in primary_chunks[:5]}
    dep_types_found: set[str] = set()
    for e in edges:
        if not e.get("verified", True):
            continue
        et = str(e.get("link_type") or e.get("edge_type") or "")
        if et not in _NON_ADJACENT_DEPENDENCY_TYPES:
            continue
        src = str(e.get("src_chunk_id", ""))
        dst = str(e.get("dst_chunk_id", ""))
        if src in seed_ids or dst in seed_ids:
            dep_types_found.add(et)
    if dep_types_found:
        return True, f"typed_dependencies:{','.join(sorted(dep_types_found))}"
    return False, "no_verified_non_adjacent_dependencies"
