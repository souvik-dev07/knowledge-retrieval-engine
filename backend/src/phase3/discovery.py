"""Workspace-wide Knowledge Map candidate discovery under one pinned view."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re

from phase2.knowledge_map import KnowledgeMapStore
from phase2.knowledge_map.contracts import DocumentMap
from phase2.pipeline.contracts import CommitPointer
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase

from .contracts import QueryPlan, Requirement
from .planner import can_discover

_MIN_SOFT_CONFIDENCE = 20


@dataclass(frozen=True)
class DiscoveryTrace:
    """Audit record for Knowledge Map candidate selection per requirement."""

    requirement_id: str
    scope_mode: str
    selected_keys: tuple[str, ...]
    candidate_scores: dict[str, int]
    matched_metadata: dict[str, tuple[str, ...]]
    excluded_keys: dict[str, str]
    fallback_reason: str | None = None


def _metadata_match(term: str, value: str) -> bool:
    # Separators in filenames and IDs delimit words; arbitrary substrings
    # (e.g. "no" in "notes") must not create confident document scopes.
    return bool(term and re.search(rf"(?<![^\W_]){re.escape(term)}(?![^\W_])", value))


def _score_document_with_reasons(
    doc: DocumentMap,
    req: Requirement,
) -> tuple[int, tuple[str, ...], str]:
    """Score a committed DocumentMap against a requirement with match reasons."""
    score = 0
    reasons: list[str] = []
    req_low = req.text.casefold()
    terms = set(req.terms)
    doc_name_low = doc.document_id.casefold()
    file_low = doc.filename.casefold()

    # Exact document ID or filename stem mention ranks highest
    stem = file_low.rsplit(".", 1)[0]
    if _metadata_match(doc_name_low, req_low) or _metadata_match(stem, req_low):
        score += 100
        reasons.append("document_id_or_filename")
    filename_term_hits = sum(1 for t in terms if _metadata_match(t, doc_name_low) or _metadata_match(t, file_low))
    if filename_term_hits:
        score += 20 * filename_term_hits
        reasons.append("filename_term")

    # Only the best-matching section contributes. Repeating headings or
    # adding many merely topical sections must not dominate body retrieval.
    section_scores: list[tuple[int, tuple[str, ...]]] = []
    for sec in doc.sections:
        section_score = 0
        section_reasons: list[str] = []
        title_low = sec.title.casefold()
        if _metadata_match(title_low, req_low):
            section_score += 40
            section_reasons.append("section_title")
        else:
            hits = sum(1 for t in terms if _metadata_match(t, title_low))
            if hits:
                section_score += 5 * hits
                section_reasons.append("section_title_term")
        heading_path = getattr(sec, "heading_path", ()) or ()
        if heading_path:
            path_low = " ".join(str(p).casefold() for p in heading_path)
            path_hits = sum(1 for t in terms if _metadata_match(t, path_low))
            if path_hits:
                section_score += 4 * path_hits
                section_reasons.append("heading_path_term")
        section_scores.append((section_score, tuple(section_reasons)))
    best_score, best_reasons = max(section_scores, key=lambda item: item[0], default=(0, ()))
    score += best_score
    reasons.extend(best_reasons)

    # Dataset sheet, column, and declared unit metadata matches
    for sheet in doc.sheets:
        if _metadata_match(sheet.name.casefold(), req_low):
            score += 25
            reasons.append("sheet_name")
        for col in sheet.columns:
            col_low = col.name.casefold()
            if _metadata_match(col_low, req_low):
                score += 25
                reasons.append("column_name")
            else:
                hits = sum(1 for t in terms if _metadata_match(t, col_low))
                if hits:
                    score += 4 * hits
                    reasons.append("column_term")
            # ColumnRef stores a tuple of declared units, not a "unit"
            # field. Count each column at most once.
            if any(_metadata_match(str(unit).casefold(), req_low) for unit in col.units):
                score += 10
                reasons.append("unit_match")

    # Generalizable evidence type hints
    if any(_metadata_match(w, req_low) for w in ("table", "row", "column", "cell")) and any(
        ev.type == "table" for ev in doc.evidence
    ):
        score += 5
        reasons.append("evidence_type:table")
    if any(_metadata_match(w, req_low) for w in ("figure", "chart", "plot", "diagram", "graph", "caption")) and any(
        ev.type in {"figure", "caption"} for ev in doc.evidence
    ):
        score += 5
        reasons.append("evidence_type:figure")

    return score, tuple(dict.fromkeys(reasons)), doc.document_id


def _score_document(doc: DocumentMap, req: Requirement) -> tuple[int, str]:
    """Score a committed DocumentMap against a requirement with deterministic tie-breaking."""
    score, _reasons, doc_id = _score_document_with_reasons(doc, req)
    return score, doc_id


def discover_candidates_with_trace(
    workspace_id: str,
    pointers: Sequence[CommitPointer],
    knowledge: KnowledgeMapStore,
    boundary: WorkspaceBoundaryRepositoryBase,
    plan: QueryPlan,
    *,
    max_soft_candidates: int = 8,
) -> tuple[
    dict[str, tuple[CommitPointer, DocumentMap]],
    dict[str, list[str]],
    bool,
    dict[str, DiscoveryTrace],
]:
    """Discover eligible docs, advisory rankings, missing authority flag, and trace."""
    hard_set = set(plan.hard_document_ids)
    eligible: dict[str, tuple[CommitPointer, DocumentMap]] = {}

    for pointer in pointers:
        if not pointer.knowledge_map_digest:
            continue
        has_capability = bool(
            pointer.bm25_generation
            or pointer.dense_generation
            or pointer.canonical_digest
            or pointer.kind == "dataset"
        )
        if not has_capability:
            continue
        if hard_set and pointer.document_id not in hard_set:
            continue
        if boundary.has_tombstone(workspace_id, "source", pointer.document_id):
            continue
        doc = knowledge.get_snapshot_document(
            workspace_id,
            pointer.document_id,
            pointer.source_version,
            pointer.published_version,
            digest=pointer.knowledge_map_digest,
        )
        if doc is None:
            return {}, {}, True, {}
        eligible[pointer.search_key] = (pointer, doc)

    if not eligible:
        return {}, {}, False, {}

    soft_by_req: dict[str, list[str]] = {}
    traces: dict[str, DiscoveryTrace] = {}
    all_keys = sorted(eligible.keys(), key=lambda k: eligible[k][0].document_id)

    for req in plan.requirements:
        if not can_discover(req):
            continue
        scored = [
            (_score_document_with_reasons(doc, req), search_key)
            for search_key, (_ptr, doc) in eligible.items()
        ]
        candidate_scores = {sk: meta[0] for meta, sk in scored}
        matched_metadata = {sk: meta[1] for meta, sk in scored if meta[1]}
        # Metadata is advisory. Retain ALL authorized candidate keys even
        # when one or more scores are highly confident. A cap on metadata
        # ranking must never silently cap the search generation set.
        ordered = sorted(all_keys, key=lambda sk: -candidate_scores[sk])
        soft_by_req[req.id] = ordered
        traces[req.id] = DiscoveryTrace(
            requirement_id=req.id,
            scope_mode="full_authorized_scope",
            selected_keys=tuple(ordered),
            candidate_scores=candidate_scores,
            matched_metadata=matched_metadata,
            excluded_keys={},
            fallback_reason=(None if max(candidate_scores.values(), default=0) >= _MIN_SOFT_CONFIDENCE
                             else "insufficient_metadata_confidence"),
        )

    return eligible, soft_by_req, False, traces


def discover_candidates(
    workspace_id: str,
    pointers: Sequence[CommitPointer],
    knowledge: KnowledgeMapStore,
    boundary: WorkspaceBoundaryRepositoryBase,
    plan: QueryPlan,
    *,
    max_soft_candidates: int = 8,
) -> tuple[dict[str, tuple[CommitPointer, DocumentMap]], dict[str, list[str]], bool]:
    """Discover hard-scoped eligible docs and per-requirement advisory rank of the full eligible set.

    Returns (eligible_by_search_key, soft_keys_by_req_id, missing_authority).
    """
    eligible, soft_by_req, missing_authority, _traces = discover_candidates_with_trace(
        workspace_id,
        pointers,
        knowledge,
        boundary,
        plan,
        max_soft_candidates=max_soft_candidates,
    )
    return eligible, soft_by_req, missing_authority


def boost_tied_hits(hits, req: Requirement, eligible):
    """Optional conservative rerank: only reorder already-returned exact ties.

    Metadata cannot admit new evidence, displace a better body score, change
    search generations, or authorize a source. The caller validates hits.
    """
    scores = {
        hit.document: _score_document(eligible[hit.document][1], req)[0]
        for hit in hits
    }
    return sorted(hits, key=lambda h: (-h.score, -scores[h.document]))


def advisory_lexical_keys(req, eligible, *, limit: int = 8) -> tuple[str, ...]:
    """Optional supplemental lexical lane, never the primary search scope.

    Bounded confidence scoring here controls a second search only. The global
    lane must independently search all pinned authorized generations first.
    """
    scored = sorted(((-_score_document(doc, req)[0], key)
                     for key, (_, doc) in eligible.items()))
    return tuple(key for negative_score, key in scored if -negative_score >= _MIN_SOFT_CONFIDENCE)[:limit]
