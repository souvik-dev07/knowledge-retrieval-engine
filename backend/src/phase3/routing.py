"""Deterministic capability-aware route selection and Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from collections.abc import Sequence

from phase2.indexing.contracts import DenseIndexSearchHit
from phase2.indexing.lexical_contracts import LexicalSearchHit

from .contracts import Requirement, RetrievalRoute, RouteDecision

SearchHit = LexicalSearchHit | DenseIndexSearchHit

_EXACT_REF_RE = re.compile(r"\b(?:table|figure|chart|section|appendix)\s+\d+", re.IGNORECASE)
_STRICT_CODE_RE = re.compile(r"\b(?:[A-Za-z]+[-_]\d+[A-Za-z0-9-]*|[A-Z]{2,}\d+[A-Z0-9-]*)\b")
_ACRONYM_OR_MIXED_RE = re.compile(r"\b[A-Z]{2,}[0-9A-Z-]*\b")


def _has_exact_anchor(req: Requirement) -> bool:
    if req.kind == "lookup":
        return True
    if '"' in req.text or "“" in req.text or "”" in req.text:
        return True
    if _STRICT_CODE_RE.search(req.text):
        return True
    if any(_STRICT_CODE_RE.search(ent) for ent in req.entity_constraints):
        return True
    return bool(_EXACT_REF_RE.search(req.text))


def _has_mixed_identifiers(req: Requirement) -> bool:
    return bool(_ACRONYM_OR_MIXED_RE.search(req.text))


def select_requirement_route(
    req: Requirement,
    *,
    mode: RetrievalRoute,
    dense_available: bool,
    has_pdfs: bool,
    has_datasets: bool,
    has_bm25: bool = True,
    has_canonical: bool = False,
) -> RouteDecision:
    """Deterministically choose the retrieval route from capability and requirement shape."""
    if not has_pdfs and has_datasets:
        return RouteDecision(
            requirement_id=req.id,
            requested_mode=mode,
            effective_route="dataset_discovery_only",
            reason="dataset_schema_discovery_only",
        )
    if mode == "bm25":
        if has_bm25:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="bm25",
                reason="explicit_bm25",
            )
        return RouteDecision(
            requirement_id=req.id,
            requested_mode=mode,
            effective_route="none",
            reason="bm25_unavailable",
        )
    if mode == "dense":
        if dense_available:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="dense",
                reason="explicit_dense",
            )
        if has_bm25:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="bm25",
                reason="lexical_fallback",
                fallback_reason="dense_unavailable",
            )
        return RouteDecision(
            requirement_id=req.id,
            requested_mode=mode,
            effective_route="none",
            reason="dense_unavailable",
        )
    if mode == "hybrid_rrf":
        if dense_available and has_bm25:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="hybrid_rrf",
                reason="explicit_hybrid_rrf",
            )
        if dense_available:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="dense",
                reason="dense_only_capability",
            )
        if has_bm25:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="bm25",
                reason="lexical_fallback",
                fallback_reason="dense_unavailable",
            )
        return RouteDecision(
            requirement_id=req.id,
            requested_mode=mode,
            effective_route="none",
            reason="dense_unavailable",
        )

    # Adaptive mode: exact identifiers/numbers/tables/quotes -> BM25;
    # conceptual paraphrases -> Dense; mixed narrative -> unweighted RRF.
    if _has_exact_anchor(req):
        if has_bm25:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="bm25",
                reason="exact_identifier_or_lookup",
            )
        if dense_available:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="dense",
                reason="dense_only_capability",
            )
        if has_canonical:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="canonical",
                reason="canonical_only_scope",
            )
        return RouteDecision(
            requirement_id=req.id,
            requested_mode=mode,
            effective_route="none",
            reason="bm25_unavailable",
        )
    if not dense_available:
        if has_bm25:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="bm25",
                reason="lexical_fallback",
                fallback_reason="dense_unavailable",
            )
        if has_canonical:
            return RouteDecision(
                requirement_id=req.id,
                requested_mode=mode,
                effective_route="canonical",
                reason="canonical_only_scope",
            )
        return RouteDecision(
            requirement_id=req.id,
            requested_mode=mode,
            effective_route="none",
            reason="dense_unavailable",
        )
    if _has_mixed_identifiers(req) and has_bm25:
        return RouteDecision(
            requirement_id=req.id,
            requested_mode=mode,
            effective_route="hybrid_rrf",
            reason="mixed_narrative_terms",
        )
    return RouteDecision(
        requirement_id=req.id,
        requested_mode=mode,
        effective_route="dense",
        reason="conceptual_paraphrase",
    )


def rrf_fuse(
    bm25_hits: Sequence[LexicalSearchHit],
    dense_hits: Sequence[DenseIndexSearchHit],
    *,
    k: int = 60,
    limit: int = 12,
    weights: tuple[float, float] | None = None,
) -> list[SearchHit]:
    """Reciprocal Rank Fusion (unweighted k=60 by default) deduplicated by (document, input_id)."""
    w_bm25, w_dense = weights if weights is not None else (1.0, 1.0)
    scores: dict[tuple[str, str], float] = {}
    chosen: dict[tuple[str, str], SearchHit] = {}
    seen_bm25: set[tuple[str, str]] = set()
    seen_dense: set[tuple[str, str]] = set()

    for rank, hit in enumerate(bm25_hits):
        key = (hit.document, hit.input_id)
        if key in seen_bm25:
            continue
        seen_bm25.add(key)
        scores[key] = scores.get(key, 0.0) + (w_bm25 / (k + rank + 1))
        chosen.setdefault(key, hit)

    for rank, hit in enumerate(dense_hits):
        key = (hit.document, hit.input_id)
        if key in seen_dense:
            continue
        seen_dense.add(key)
        scores[key] = scores.get(key, 0.0) + (w_dense / (k + rank + 1))
        chosen.setdefault(key, hit)

    ordered_keys = sorted(scores.keys(), key=lambda key: (-scores[key], key[0], key[1]))
    return [chosen[key] for key in ordered_keys[:limit]]
