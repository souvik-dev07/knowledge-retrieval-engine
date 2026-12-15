"""Workspace-wide Knowledge Map candidate discovery under one pinned view."""

from __future__ import annotations

from collections.abc import Sequence

from phase2.knowledge_map import KnowledgeMapStore
from phase2.knowledge_map.contracts import DocumentMap
from phase2.pipeline.contracts import CommitPointer
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase

from .contracts import QueryPlan, Requirement
from .planner import can_discover


def _score_document(doc: DocumentMap, req: Requirement) -> tuple[int, str]:
    """Score a committed DocumentMap against a requirement with deterministic tie-breaking."""
    score = 0
    req_low = req.text.casefold()
    terms = set(req.terms)
    doc_name_low = doc.document_id.casefold()
    file_low = doc.filename.casefold()

    # Exact document ID or filename stem mention ranks highest
    stem = file_low.rsplit(".", 1)[0]
    if doc_name_low in req_low or stem in req_low:
        score += 100
    for term in terms:
        if term in doc_name_low or term in file_low:
            score += 20

    # Section title matches
    for sec in doc.sections:
        title_low = sec.title.casefold()
        if title_low and title_low in req_low:
            score += 40
        else:
            score += 5 * sum(1 for t in terms if t in title_low)

    # Dataset sheet & column metadata matches
    for sheet in doc.sheets:
        if sheet.name.casefold() in req_low:
            score += 25
        for col in sheet.columns:
            col_low = col.name.casefold()
            if col_low in req_low:
                score += 25
            else:
                score += 4 * sum(1 for t in terms if t in col_low)

    # Evidence type hints
    if any(w in req_low for w in ("table", "row", "median", "tax")) and any(
        ev.type == "table" for ev in doc.evidence
    ):
        score += 5
    if any(w in req_low for w in ("figure", "chart", "plot")) and any(
        ev.type == "figure" for ev in doc.evidence
    ):
        score += 5

    return score, doc.document_id


def discover_candidates(
    workspace_id: str,
    pointers: Sequence[CommitPointer],
    knowledge: KnowledgeMapStore,
    boundary: WorkspaceBoundaryRepositoryBase,
    plan: QueryPlan,
    *,
    max_soft_candidates: int = 8,
) -> tuple[dict[str, tuple[CommitPointer, DocumentMap]], dict[str, list[str]], bool]:
    """Discover hard-scoped eligible docs and per-requirement soft candidate search keys.

    Returns (eligible_by_search_key, soft_keys_by_req_id, missing_authority).
    """
    hard_set = set(plan.hard_document_ids)
    eligible: dict[str, tuple[CommitPointer, DocumentMap]] = {}

    for pointer in pointers:
        if not pointer.bm25_generation or not pointer.knowledge_map_digest:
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
            return {}, {}, True
        eligible[pointer.search_key] = (pointer, doc)

    if not eligible:
        return {}, {}, False

    soft_by_req: dict[str, list[str]] = {}
    all_keys = sorted(eligible.keys(), key=lambda k: eligible[k][0].document_id)

    for req in plan.requirements:
        if not can_discover(req):
            continue
        scored = [
            (_score_document(doc, req), search_key)
            for search_key, (_ptr, doc) in eligible.items()
        ]
        positive = [item for item in scored if item[0][0] > 0]
        if positive:
            positive.sort(key=lambda item: (-item[0][0], item[0][1]))
            soft_by_req[req.id] = [sk for _, sk in positive[:max_soft_candidates]]
        else:
            # Weak or missing metadata: retain full hard scope for search
            soft_by_req[req.id] = all_keys[:max_soft_candidates]

    return eligible, soft_by_req, False
