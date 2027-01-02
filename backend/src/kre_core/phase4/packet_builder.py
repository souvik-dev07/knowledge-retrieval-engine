"""Compact, deduplicated, token-budgeted EvidencePacket builder for Phase 5 handoff."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Sequence

from src.kre_core.phase2 import estimate_tokens
from .bounded_context import priority_strength

from .contracts import (
    ContradictionAssessment,
    EvidencePacket,
    RecoveryTrace,
    RequirementVerification,
    StructuredVerificationResult,
    VerificationDecision,
    VerificationTelemetry,
    VerifiedEvidenceItem,
)

__all__ = ["build_evidence_packet"]


def _item_key(item: VerifiedEvidenceItem) -> tuple[str, str, str]:
    return (item.source_id, item.evidence_id, item.chunk_id or "")


def _merge_item(base: VerifiedEvidenceItem, extra: VerifiedEvidenceItem) -> VerifiedEvidenceItem:
    merged_rids = tuple(dict.fromkeys((*base.requirement_ids, *extra.requirement_ids)))
    merged_warns = tuple(dict.fromkeys((*base.warnings, *extra.warnings)))
    merged_priority = tuple(dict.fromkeys((*base.priority_requirement_ids, *extra.priority_requirement_ids)))
    best_chunk = base.chunk_id or extra.chunk_id
    best_score = max(float(base.relevance_score), float(extra.relevance_score))
    if (
        merged_rids == base.requirement_ids
        and merged_warns == base.warnings
        and merged_priority == base.priority_requirement_ids
        and best_chunk == base.chunk_id
        and best_score == float(base.relevance_score)
    ):
        return base
    return replace(
        base,
        chunk_id=best_chunk,
        requirement_ids=merged_rids,
        priority_requirement_ids=merged_priority,
        warnings=merged_warns,
        relevance_score=best_score,
    )


def _dedupe_items(items: Sequence[VerifiedEvidenceItem]) -> list[VerifiedEvidenceItem]:
    """Deduplicate items while merging requirement_ids, warnings, and missing chunk_ids.

    Prevents a duplicate hit from silently dropping a second requirement_id association.
    """
    out: list[VerifiedEvidenceItem] = []
    idx_by_exact: dict[tuple[str, str, str], int] = {}
    idx_by_region: dict[tuple[str, str], int] = {}
    for item in items:
        exact_k = _item_key(item)
        region_k = (item.source_id, item.evidence_id)
        if exact_k in idx_by_exact:
            pos = idx_by_exact[exact_k]
            out[pos] = _merge_item(out[pos], item)
            continue
        # Collapse (src, eid, None) with (src, eid, ck_...) for the exact same region.
        if region_k in idx_by_region:
            pos = idx_by_region[region_k]
            existing = out[pos]
            if not existing.chunk_id or not item.chunk_id:
                merged = _merge_item(existing, item)
                out[pos] = merged
                idx_by_exact[_item_key(merged)] = pos
                idx_by_exact[exact_k] = pos
                continue
        pos = len(out)
        out.append(item)
        idx_by_exact[exact_k] = pos
        idx_by_region.setdefault(region_k, pos)
    return out


def _estimate_item_tokens(item: VerifiedEvidenceItem) -> int:
    header = " > ".join(item.heading_path)
    return estimate_tokens(f"{header}\n{item.text}") + 16


def _estimate_structured_tokens(sr: StructuredVerificationResult) -> int:
    return estimate_tokens(
        f"{sr.source_id} {sr.dataset_id} {sr.computed_values} {sr.rows[:10]} {sr.units}"
    ) + 24


def build_evidence_packet(
    *,
    workspace_id: str,
    pinned_generation: str,
    live_generation: str,
    query: str,
    decision: VerificationDecision,
    abstention_reason: str,
    clarification_prompt: str,
    primary_verified: Sequence[VerifiedEvidenceItem],
    dependency_context: Sequence[VerifiedEvidenceItem],
    structured_results: Sequence[StructuredVerificationResult],
    inspection_only: Sequence[VerifiedEvidenceItem],
    rejected_or_excluded: Sequence[VerifiedEvidenceItem],
    requirement_verifications: Sequence[RequirementVerification],
    contradictions: Sequence[ContradictionAssessment],
    warnings: Sequence[str],
    token_budget: int,
    recovery: RecoveryTrace,
    telemetry: VerificationTelemetry,
    semantic_provider_used: bool = False,
    semantic_cleared_hints: bool = False,
    accepted_evidence_ids: Sequence[str] = (),
    verified_claim_mappings: Sequence[dict[str, Any]] = (),
    requirement_targets: Sequence[tuple[str, str]] = (),
) -> EvidencePacket:
    """Assemble an immutable, token-bounded EvidencePacket strictly separating trust tiers."""
    budget = max(256, int(token_budget))
    # Defense in depth: never retain non-verified, invalid, or injection-flagged items in primary_verified.
    safe_primary: list[VerifiedEvidenceItem] = []
    extra_insp: list[VerifiedEvidenceItem] = []
    extra_rej: list[VerifiedEvidenceItem] = []
    for item in primary_verified:
        if item.citation_status.value not in {"valid"} or item.injection_detected:
            (extra_rej if item.citation_status.value != "valid" and item.citation_status.value != "quarantined" else extra_insp).append(item)
        elif item.trust_level != "verified" or item.disposition in {"quarantined", "excluded"}:
            extra_insp.append(item)
        else:
            safe_primary.append(item)

    dedup_primary = _dedupe_items(safe_primary)
    primary_keys = {_item_key(i) for i in dedup_primary}
    dedup_deps = [i for i in _dedupe_items(dependency_context) if _item_key(i) not in primary_keys and i.trust_level == "verified" and not i.injection_detected]
    used_keys = primary_keys | {_item_key(i) for i in dedup_deps}
    dedup_insp = [i for i in _dedupe_items([*inspection_only, *extra_insp]) if _item_key(i) not in used_keys]
    dedup_rej = _dedupe_items([*rejected_or_excluded, *extra_rej])

    # Reserve tokens for verified structured outputs first (never truncate numeric provenance).
    kept_struct = tuple(structured_results)
    used_tokens = sum(_estimate_structured_tokens(sr) for sr in kept_struct)
    truncated_ids: list[str] = []

    # Build effective requirement -> evidence IDs map from BOTH item.requirement_ids and requirement_verifications.
    req_ev_map: dict[str, set[str]] = {}
    for rv in requirement_verifications:
        if rv.verified_evidence_ids:
            req_ev_map.setdefault(rv.requirement_id, set()).update(rv.verified_evidence_ids)
    for item in dedup_primary:
        for rid in item.requirement_ids:
            req_ev_map.setdefault(rid, set()).add(item.evidence_id)

    # Prioritize: (1) contradiction operands, (2) ALL accepted verifier evidence IDs (multi-item support),
    # (3) best distinctive-token item per requirement, (4) remaining verified items by relevance.
    ordered_primary: list[VerifiedEvidenceItem] = []
    picked_keys: set[tuple[str, str, str]] = set()
    mandatory_keys: set[tuple[str, str, str]] = set()
    accepted_set = {str(e).strip() for e in accepted_evidence_ids if str(e).strip()}

    if decision is VerificationDecision.CONTRADICTORY:
        ctr_eids = {ca.evidence_id_a for ca in contradictions} | {ca.evidence_id_b for ca in contradictions}
        for item in dedup_primary:
            if item.evidence_id in ctr_eids:
                k = _item_key(item)
                if k not in picked_keys:
                    picked_keys.add(k)
                    mandatory_keys.add(k)
                    ordered_primary.append(item)

    if accepted_set:
        for item in dedup_primary:
            if item.evidence_id in accepted_set:
                k = _item_key(item)
                if k not in picked_keys:
                    picked_keys.add(k)
                    mandatory_keys.add(k)
                    ordered_primary.append(item)

    _q_toks = {t for t in re.findall(r"[a-z0-9]{3,}", query.lower()) if t not in {"the", "and", "for", "with", "from", "what", "that", "this", "are", "was", "were", "how", "which", "who", "name", "give", "relevant", "compare", "contrast", "different", "differently"}}
    _req_tgt_dict = {str(rid): str(tgt) for rid, tgt in requirement_targets if rid}
    _req_stop = {"the", "and", "for", "with", "from", "what", "that", "this", "are", "was", "were", "how", "which", "who", "compare", "contrast", "different", "differently"}
    _req_tok_sets = {
        rid: {t for t in re.findall(r"[a-z0-9][a-z0-9\-]{1,}", tgt.lower()) if t not in _req_stop and len(t) >= 2}
        for rid, tgt in _req_tgt_dict.items()
    }
    _shared_toks = set.intersection(*_req_tok_sets.values()) if len(_req_tok_sets) >= 2 else set()
    _distinct_toks = {rid: (ts - _shared_toks) or ts for rid, ts in _req_tok_sets.items()}

    def _pkt_sort_key(item: VerifiedEvidenceItem) -> tuple[int, int, float]:
        txt_low = f"{' '.join(item.heading_path)} {item.text}".lower()
        ov = sum(1 for t in _q_toks if t in txt_low)
        return (priority_strength(item), ov, float(item.relevance_score))

    def _req_item_score(item: VerifiedEvidenceItem, rid: str) -> tuple[int, int, int, float]:
        txt_low = f"{' '.join(item.heading_path)} {item.text}".lower()
        dt = _distinct_toks.get(rid, set())
        at = _req_tok_sets.get(rid, _q_toks)
        return (priority_strength(item,rid), sum(1 for t in dt if t in txt_low), sum(1 for t in at if t in txt_low), float(item.relevance_score))

    all_rids = sorted(set(req_ev_map.keys()) | {rv.requirement_id for rv in requirement_verifications if rv.requirement_id})
    for rid in all_rids:
        eligible = [i for i in dedup_primary if i.evidence_id in req_ev_map.get(rid, set()) or rid in i.requirement_ids]
        if not eligible:
            continue
        best = max(eligible, key=lambda i: _req_item_score(i, rid))
        k = _item_key(best)
        if k not in picked_keys:
            picked_keys.add(k)
            mandatory_keys.add(k)
            ordered_primary.append(best)
        else:
            mandatory_keys.add(k)

    for item in sorted(dedup_primary, key=_pkt_sort_key, reverse=True):
        k = _item_key(item)
        if k not in picked_keys:
            picked_keys.add(k)
            ordered_primary.append(item)

    kept_primary: list[VerifiedEvidenceItem] = []
    dropped_mandatory_eids: list[str] = []
    for item in ordered_primary:
        k = _item_key(item)
        cost = _estimate_item_tokens(item)
        if kept_primary and used_tokens + cost > budget:
            truncated_ids.append(item.evidence_id)
            if k in mandatory_keys:
                dropped_mandatory_eids.append(item.evidence_id)
            continue
        kept_primary.append(item)
        used_tokens += cost

    kept_deps: list[VerifiedEvidenceItem] = []
    for item in dedup_deps:
        cost = _estimate_item_tokens(item)
        if used_tokens + cost > budget:
            truncated_ids.append(item.evidence_id)
            continue
        kept_deps.append(item)
        used_tokens += cost

    # Build deduplicated citation manifest only for items actually present in the packet.
    manifest: list[dict[str, Any]] = []
    seen_cits: set[str] = set()
    for item in (*kept_primary, *kept_deps, *dedup_insp):
        if item.citation_id in seen_cits:
            continue
        seen_cits.add(item.citation_id)
        manifest.append({
            "citation_id": item.citation_id,
            "source_id": item.source_id,
            "source_version": item.source_version,
            "content_hash": item.content_hash,
            "evidence_id": item.evidence_id,
            "chunk_id": item.chunk_id,
            "kind": item.kind,
            "locator": item.locator,
            "trust_level": item.trust_level,
            "support_role": item.support_role,
            "citation_status": item.citation_status.value,
        })
    for sr in kept_struct:
        manifest.append({
            "citation_id": f"struct_{sr.selection_digest[:12] or sr.requirement_id}",
            "source_id": sr.source_id,
            "source_version": sr.source_version,
            "content_hash": "",
            "evidence_id": f"{sr.dataset_id}:{sr.sheet_id}",
            "chunk_id": None,
            "kind": "structured_execution",
            "locator": {"kind": sr.locator_kind, "record_count": len(sr.record_locators)},
            "trust_level": "verified" if sr.verified else "rejected",
            "support_role": "primary_verified" if sr.verified else "rejected_excluded",
            "citation_status": "valid" if sr.verified else "invalid_locator",
        })

    # Recompute requirement retention from what ACTUALLY survived deduplication and token truncation.
    kept_eids = {i.evidence_id for i in kept_primary}
    retained_req_ids: set[str] = set()
    for item in kept_primary:
        for rid in item.requirement_ids:
            retained_req_ids.add(rid)
    for rid, eids_for_req in req_ev_map.items():
        if eids_for_req & kept_eids:
            retained_req_ids.add(rid)
    for sr in kept_struct:
        if sr.verified:
            retained_req_ids.add(sr.requirement_id)

    all_warns = list(warnings)
    dropped_supported_reqs: list[str] = []
    unmet_list: list[str] = []
    for rv in requirement_verifications:
        if rv.coverage_status != "supported":
            unmet_list.append(rv.requirement_id)
        elif rv.requirement_id not in retained_req_ids:
            dropped_supported_reqs.append(rv.requirement_id)
            unmet_list.append(rv.requirement_id)
            all_warns.append(f"packet_truncated_required_evidence:{rv.requirement_id}")

    final_decision = decision
    final_abstention = abstention_reason
    if dropped_mandatory_eids and final_decision in {
        VerificationDecision.VERIFIED,
        VerificationDecision.VERIFIED_WITH_WARNINGS,
    }:
        all_warns.append(f"packet_truncated_mandatory_evidence:{len(dropped_mandatory_eids)}")
    if (dropped_supported_reqs or dropped_mandatory_eids) and final_decision in {
        VerificationDecision.VERIFIED,
        VerificationDecision.VERIFIED_WITH_WARNINGS,
    }:
        final_decision = VerificationDecision.INSUFFICIENT
        final_abstention = (
            f"packet_truncated_required_evidence:{','.join(dropped_supported_reqs)}"
            if dropped_supported_reqs
            else f"packet_truncated_mandatory_evidence:{','.join(dropped_mandatory_eids[:4])}"
        )

    unmet = tuple(dict.fromkeys(unmet_list))
    retained_eids = {i.evidence_id for i in kept_primary}
    unresolved_retained = (
        0
        if semantic_cleared_hints
        else sum(
            1
            for ca in contradictions
            if ca.requires_semantic_review
            and ca.evidence_id_a in retained_eids
            and ca.evidence_id_b in retained_eids
        )
    )
    if unresolved_retained > 0 and final_decision is VerificationDecision.VERIFIED:
        final_decision = VerificationDecision.VERIFIED_WITH_WARNINGS
    if unresolved_retained > 0:
        all_warns.append(f"unresolved_material_contradiction_requires_review:{unresolved_retained}")

    has_verified_support = bool(kept_primary) or any(sr.verified for sr in kept_struct)
    ready = (
        final_decision in {VerificationDecision.VERIFIED, VerificationDecision.VERIFIED_WITH_WARNINGS}
        and has_verified_support
        and not dropped_supported_reqs
        and not dropped_mandatory_eids
    )
    has_partial_req = any(rv.coverage_status == "partial" for rv in requirement_verifications)
    if not ready:
        delivery_mode = "abstain"
    elif unresolved_retained > 0 or has_partial_req:
        delivery_mode = "partial_restricted"
    else:
        delivery_mode = "unrestricted"

    if truncated_ids:
        all_warns.append(f"packet_token_budget_truncated:{len(truncated_ids)}")

    return EvidencePacket(
        workspace_id=workspace_id,
        pinned_generation=pinned_generation,
        live_generation=live_generation,
        query=query,
        decision=final_decision,
        ready_for_phase5=ready,
        abstention_reason=final_abstention,
        clarification_prompt=clarification_prompt,
        verified_evidence=tuple(kept_primary),
        dependency_context=tuple(kept_deps),
        structured_results=kept_struct,
        inspection_only_evidence=tuple(dedup_insp),
        rejected_or_excluded=tuple(dedup_rej),
        requirement_verifications=tuple(requirement_verifications),
        contradictions=tuple(contradictions),
        citation_manifest=tuple(manifest),
        unmet_requirement_ids=unmet,
        warnings=tuple(dict.fromkeys(all_warns)),
        estimated_tokens=used_tokens,
        token_budget=budget,
        truncated=bool(truncated_ids),
        truncated_evidence_ids=tuple(truncated_ids),
        recovery=recovery,
        telemetry=telemetry,
        semantic_provider_used=semantic_provider_used,
        delivery_mode=delivery_mode,  # type: ignore[arg-type]
        unresolved_contradiction_count=unresolved_retained,
        accepted_evidence_ids=tuple(dict.fromkeys(e for e in accepted_evidence_ids if e in kept_eids)),
        verified_claim_mappings=tuple(verified_claim_mappings),
        requirement_targets=tuple(requirement_targets),
    )
