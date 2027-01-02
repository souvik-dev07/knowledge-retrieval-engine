"""Per-item trust, citation, injection, and relevance classification for Phase 4."""

from __future__ import annotations

from typing import Any

from src.kre_core.phase2 import TrustLevel
from src.kre_core.phase3 import HydratedEvidence

from .checks import (
    compute_lexical_support,
    detect_prompt_injection,
    is_pure_injection_text,
    verify_citation_and_locator,
)
from .contracts import CitationCheckStatus, VerifiedEvidenceItem

__all__ = [
    "classify_evidence_item",
    "passes_relevance_gate",
]


def passes_relevance_gate(
    query: str,
    ev: HydratedEvidence,
    *,
    dense_used: bool,
) -> tuple[bool, float, str]:
    """Check whether hydrated evidence carries genuine query relevance (exact, dense, or lexical)."""
    overlap, matched = compute_lexical_support(query, ev.text, ev.heading_path)
    if ev.matched_by == "exact":
        return True, max(overlap, 0.5), "exact_reference_match"
    if dense_used and overlap >= 0.15:
        return True, overlap, "dense_plus_lexical_support"
    q_denom = max(1, round(len(matched) / overlap)) if overlap > 0 else 0
    if q_denom <= 2 and len(matched) >= 1 and overlap >= 0.5:
        return True, overlap, "short_query_lexical_match"
    if len(matched) >= 2 and overlap >= 0.25:
        return True, overlap, "multi_term_lexical_match"
    if overlap > 0.0:
        return False, overlap, f"weak_lexical_overlap:{overlap:.2f}"
    return False, 0.0, "no_query_term_overlap"


def classify_evidence_item(
    ev: HydratedEvidence,
    *,
    workspace_id: str,
    live_sources_by_id: dict[str, dict[str, Any]],
    explicit_source_ids: tuple[str, ...] | None,
    req_id: str,
    query: str,
    role_hint: str,
    dense_used: bool,
    recovered: bool = False,
) -> tuple[VerifiedEvidenceItem, bool]:
    """Classify one hydrated evidence item into verified, dependency, inspection, or rejected tier."""
    cit_status, warns_t = verify_citation_and_locator(
        ev,
        workspace_id=workspace_id,
        live_sources_by_id=live_sources_by_id,
        explicit_source_ids=explicit_source_ids,
    )
    warns = list(warns_t)
    inj_signals = detect_prompt_injection(ev.text)
    inj_flagged = bool(inj_signals)
    if inj_flagged:
        warns.extend(f"prompt_injection_signal:{s}" for s in inj_signals)

    c = ev.citation
    if cit_status in {
        CitationCheckStatus.CROSS_WORKSPACE,
        CitationCheckStatus.UNAUTHORIZED_SOURCE,
        CitationCheckStatus.HASH_MISMATCH,
        CitationCheckStatus.VERSION_MISMATCH,
        CitationCheckStatus.UNVERIFIED_SOURCE,
        CitationCheckStatus.INVALID_LOCATOR,
    }:
        role = "rejected_excluded"
    elif cit_status is CitationCheckStatus.QUARANTINED or c.trust_level == str(TrustLevel.REJECTED):
        role = "inspection_only" if c.disposition == "quarantined" or ev.is_quarantined else "rejected_excluded"
    elif inj_flagged:
        role = "rejected_excluded" if is_pure_injection_text(ev.text, inj_signals) else "inspection_only"
        warns.append("demoted_due_to_untrusted_instruction_pattern")
    elif c.trust_level != str(TrustLevel.VERIFIED) or not c.answer_eligible:
        role = "inspection_only"
        warns.append("non_verified_trust_inspection_only")
    elif role_hint == "dependency":
        role = "dependency_context"
    else:
        role = "primary_verified"

    overlap, _ = compute_lexical_support(query, ev.text, ev.heading_path)
    if role == "primary_verified":
        rel_ok, score_rel, rel_reason = passes_relevance_gate(query, ev, dense_used=dense_used)
        if not rel_ok:
            warns.append(rel_reason)
    else:
        score_rel = overlap

    item = VerifiedEvidenceItem(
        evidence_id=c.evidence_id,
        chunk_id=c.chunk_id,
        citation_id=c.citation_id,
        workspace_id=c.workspace_id,
        source_id=c.source_id,
        source_version=c.source_version,
        content_hash=c.content_hash,
        kind=c.kind,
        trust_level=c.trust_level,
        disposition=c.disposition,
        text=ev.text,
        heading_path=ev.heading_path,
        locator=dict(c.locator),
        citation_status=cit_status,
        match_precision=ev.match_precision,
        relevance_score=round(score_rel if ev.score <= 0 else (ev.score + score_rel) / 2.0, 4),
        support_role=role,  # type: ignore[arg-type]
        image_urls=ev.image_urls,
        warnings=tuple(dict.fromkeys(warns)),
        injection_detected=inj_flagged,
        recovered=recovered,
        requirement_ids=(req_id,),
        priority_requirement_ids=(req_id,) if role == "primary_verified" and ev.retrieval_lane in {"operand_document_abstract","verified_date_table","dual_retriever_consensus"} else (),
    )
    return item, inj_flagged
