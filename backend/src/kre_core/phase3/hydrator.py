"""Canonical evidence hydration, locator integrity checks, and final citation/delivery gating."""

from __future__ import annotations

import hashlib
from typing import Any, Literal, Sequence

from src.kre_core.phase2 import (
    CommittedSnapshotReader,
    EvidenceSupportStatus,
    Phase3DeliveryGate,
    TrustLevel,
)

from .contracts import HydratedCitation, HydratedEvidence

__all__ = [
    "hydrate_chunk_record",
    "hydrate_region_record",
    "validate_citations_and_gate",
]


def _citation_id(workspace_id: str, source_id: str, source_version: str, evidence_id: str, chunk_id: str | None) -> str:
    digest = hashlib.sha256(
        f"{workspace_id}|{source_id}|{source_version}|{evidence_id}|{chunk_id or ''}".encode("utf-8")
    ).hexdigest()[:14]
    return f"cit_{digest}"


def _sanitize_locator(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Preserve exact source locator without ever fabricating missing bbox/coord_convention."""
    src = dict(raw or {})
    bbox_raw = src.get("bbox")
    valid_bbox = (
        isinstance(bbox_raw, (list, tuple))
        and len(bbox_raw) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox_raw)
        and bbox_raw[2] > bbox_raw[0]
        and bbox_raw[3] > bbox_raw[1]
    )
    if valid_bbox:
        bbox: list[float] | None = [float(v) for v in bbox_raw]
        conv = src.get("coord_convention") or "pdf_bottom_left_pt"
    else:
        bbox = None
        conv = None
    return {
        "kind": str(src.get("kind", "document")),
        "pdf_page_number": src.get("pdf_page_number"),
        "printed_page_label": src.get("printed_page_label"),
        "bbox": bbox,
        "coord_convention": conv,
        "region_ids": list(src.get("region_ids", ())),
        "sheet_id": src.get("sheet_id"),
        "sheet_name": src.get("sheet_name"),
        "row_number": src.get("row_number"),
        "column_id": src.get("column_id"),
        "line_start": src.get("line_start"),
        "line_end": src.get("line_end"),
        "s3_url": src.get("s3_url"),
        "local_artifact_path": src.get("local_artifact_path"),
    }


def _is_answer_eligible(trust_level: str, disposition: str) -> bool:
    return trust_level == str(TrustLevel.VERIFIED) and disposition not in {"quarantined", "excluded"}


def hydrate_region_record(
    region: dict[str, Any],
    *,
    workspace_id: str,
    matched_by: Literal["exact", "bm25"],
    score: float,
    rank: int,
    match_precision: Literal["exact_record", "exact_caption_only", "approximate_lexical"] = "exact_record",
) -> HydratedEvidence:
    """Hydrate a canonical Phase 2 region dict into immutable citation-bound evidence."""
    rec_ws = str(region.get("workspace_id", ""))
    if rec_ws != workspace_id:
        raise PermissionError(f"Cross-workspace hydration rejected: {rec_ws!r} != {workspace_id!r}")
    sid = str(region["source_id"])
    sver = str(region["source_version"])
    chash = str(region["content_hash"])
    eid = str(region["evidence_id"])
    trust = str(region.get("trust_level", ""))
    disp = str(region.get("disposition", ""))
    quarantined = trust == str(TrustLevel.REJECTED) or disp == "quarantined"
    reasons = tuple(str(r) for r in region.get("trust_reasons", ()))
    raw_txt = str(region.get("raw_text", "") or "")
    rep_txt = region.get("repaired_text")
    active_txt = raw_txt if quarantined else (str(rep_txt) if isinstance(rep_txt, str) and rep_txt.strip() else raw_txt)
    warnings: list[str] = []
    if quarantined:
        warnings.append("quarantined_inspection_only")
    elif trust == str(TrustLevel.UNCERTAIN):
        warnings.append("uncertain_evidence_requires_source_inspection")
    if match_precision == "exact_caption_only":
        warnings.append("caption_only_not_complete_table_or_figure_records")

    cit = HydratedCitation(
        citation_id=_citation_id(workspace_id, sid, sver, eid, None),
        workspace_id=workspace_id,
        source_id=sid,
        source_version=sver,
        content_hash=chash,
        evidence_id=eid,
        chunk_id=None,
        kind=str(region.get("kind", "")),
        locator=_sanitize_locator(region.get("locator")),
        trust_level=trust,
        trust_reasons=reasons,
        disposition=disp,
        answer_eligible=_is_answer_eligible(trust, disp),
    )
    return HydratedEvidence(
        citation=cit,
        text=active_txt,
        raw_text=raw_txt,
        heading_path=tuple(str(h) for h in region.get("heading_path", ())),
        image_urls=tuple(str(u) for u in region.get("image_urls", ())),
        structured_data=dict(region.get("structured_data", {})),
        matched_by=matched_by,
        score=round(float(score), 6),
        rank=rank,
        is_quarantined=quarantined,
        match_precision=match_precision,
        warnings=tuple(warnings),
    )


def hydrate_chunk_record(
    chunk: dict[str, Any],
    region_by_id: dict[str, dict[str, Any]],
    *,
    workspace_id: str,
    matched_by: Literal["exact", "bm25"],
    score: float,
    rank: int,
    match_precision: Literal["exact_record", "exact_caption_only", "approximate_lexical"] = "approximate_lexical",
) -> HydratedEvidence:
    """Hydrate a retrieved chunk back to its canonical source evidence ID and locator."""
    rec_ws = str(chunk.get("workspace_id", ""))
    if rec_ws != workspace_id:
        raise PermissionError(f"Cross-workspace hydration rejected: {rec_ws!r} != {workspace_id!r}")
    sid = str(chunk["source_id"])
    sver = str(chunk["source_version"])
    chash = str(chunk["content_hash"])
    cid = str(chunk["chunk_id"])
    src_eids = [str(e) for e in chunk.get("source_evidence_ids", ())]
    primary_reg = next((region_by_id[e] for e in src_eids if e in region_by_id), None)
    if primary_reg is not None and str(primary_reg.get("workspace_id", "")) != workspace_id:
        raise PermissionError("Cross-workspace canonical region rejected during hydration.")
    primary_eid = str(primary_reg["evidence_id"]) if primary_reg is not None else (src_eids[0] if src_eids else cid)
    chunk_trust = str(chunk.get("trust_level", ""))
    reg_trust = str(primary_reg.get("trust_level", "")) if primary_reg is not None else chunk_trust
    trust = str(TrustLevel.REJECTED) if reg_trust == str(TrustLevel.REJECTED) else chunk_trust
    disp = str(primary_reg.get("disposition", "indexed")) if primary_reg is not None else "indexed"
    quarantined = trust == str(TrustLevel.REJECTED) or disp == "quarantined"
    reasons = tuple(str(r) for r in chunk.get("trust_reasons", ()))
    raw_txt = str(primary_reg.get("raw_text", "")) if primary_reg is not None else str(chunk.get("text", ""))
    loc_src = chunk.get("locator") or (primary_reg.get("locator") if primary_reg is not None else {})
    warnings: list[str] = []
    if quarantined:
        warnings.append("quarantined_inspection_only")
    elif trust == str(TrustLevel.UNCERTAIN):
        warnings.append("uncertain_evidence_requires_source_inspection")
    if match_precision == "exact_caption_only":
        warnings.append("caption_only_not_complete_table_or_figure_records")

    cit = HydratedCitation(
        citation_id=_citation_id(workspace_id, sid, sver, primary_eid, cid),
        workspace_id=workspace_id,
        source_id=sid,
        source_version=sver,
        content_hash=chash,
        evidence_id=primary_eid,
        chunk_id=cid,
        kind=str(chunk.get("kind", "")),
        locator=_sanitize_locator(loc_src),
        trust_level=trust,
        trust_reasons=reasons,
        disposition=disp,
        answer_eligible=_is_answer_eligible(trust, disp),
    )
    return HydratedEvidence(
        citation=cit,
        text=str(chunk.get("text", "")),
        raw_text=raw_txt,
        heading_path=tuple(str(h) for h in chunk.get("heading_path", ())),
        image_urls=tuple(str(u) for u in (primary_reg or {}).get("image_urls", ())),
        structured_data=dict(chunk.get("structured_data", {})),
        matched_by=matched_by,
        score=round(float(score), 6),
        rank=rank,
        is_quarantined=quarantined,
        match_precision=match_precision,
        warnings=tuple(warnings),
    )


def validate_citations_and_gate(
    reader: CommittedSnapshotReader,
    evidence: Sequence[HydratedEvidence],
    *,
    pinned_generation: str,
    explicit_source_ids: tuple[str, ...] | None,
    support_status: EvidenceSupportStatus,
    reason: str = "",
) -> tuple[Phase3DeliveryGate, str, str | None]:
    """Re-verify live snapshot, authorization, and citation invariants immediately before delivery."""
    cited_sources = tuple(dict.fromkeys(ev.citation.source_id for ev in evidence))
    check_sources: tuple[str, ...] | None
    if explicit_source_ids is not None:
        check_sources = tuple(dict.fromkeys(list(explicit_source_ids) + list(cited_sources)))
    elif cited_sources:
        check_sources = cited_sources
    else:
        check_sources = None

    try:
        live_snap = reader.assert_active_and_authorized(source_ids=check_sources)
    except RuntimeError as exc:
        live_obj = reader._commit_store.get_active(reader.workspace_id)
        live_gen = live_obj.generation if live_obj is not None else "none"
        return (
            Phase3DeliveryGate(
                workspace_id=reader.workspace_id,
                pinned_generation=pinned_generation,
                live_generation=live_gen,
                authorized=False,
                revoked_source_ids=(),
                support_status=EvidenceSupportStatus.INSUFFICIENT,
                unmet_requirement_ids=("R1",),
                contradictions_detected=False,
                deliverable=False,
                reason=str(exc),
            ),
            live_gen,
            "stale_snapshot",
        )
    except PermissionError as exc:
        revoked = tuple(s for s in (check_sources or ()))
        return (
            Phase3DeliveryGate(
                workspace_id=reader.workspace_id,
                pinned_generation=pinned_generation,
                live_generation=pinned_generation,
                authorized=False,
                revoked_source_ids=revoked,
                support_status=EvidenceSupportStatus.INSUFFICIENT,
                unmet_requirement_ids=("R1",),
                contradictions_detected=False,
                deliverable=False,
                reason=str(exc),
            ),
            pinned_generation,
            "revoked_source",
        )

    for ev in evidence:
        c = ev.citation
        if c.workspace_id != reader.workspace_id:
            return (
                Phase3DeliveryGate(
                    workspace_id=reader.workspace_id,
                    pinned_generation=pinned_generation,
                    live_generation=live_snap.generation,
                    authorized=False,
                    revoked_source_ids=(),
                    support_status=EvidenceSupportStatus.INSUFFICIENT,
                    unmet_requirement_ids=("R1",),
                    contradictions_detected=False,
                    deliverable=False,
                    reason="cross_workspace_citation_blocked",
                ),
                live_snap.generation,
                "auth_failure",
            )
        if explicit_source_ids is not None and c.source_id not in set(explicit_source_ids):
            return (
                Phase3DeliveryGate(
                    workspace_id=reader.workspace_id,
                    pinned_generation=pinned_generation,
                    live_generation=live_snap.generation,
                    authorized=False,
                    revoked_source_ids=(),
                    support_status=EvidenceSupportStatus.INSUFFICIENT,
                    unmet_requirement_ids=("R1",),
                    contradictions_detected=False,
                    deliverable=False,
                    reason=f"unauthorized_source_citation:{c.source_id}",
                ),
                live_snap.generation,
                "auth_failure",
            )

    deliverable = support_status in {EvidenceSupportStatus.VERIFIED, EvidenceSupportStatus.UNCERTAIN_INSPECTION_ONLY} and bool(evidence)
    gate_reason = reason or ("evidence_retrieved_not_semantically_verified" if deliverable else "")
    return (
        Phase3DeliveryGate(
            workspace_id=reader.workspace_id,
            pinned_generation=pinned_generation,
            live_generation=live_snap.generation,
            authorized=True,
            revoked_source_ids=(),
            support_status=support_status,
            unmet_requirement_ids=() if deliverable else ("R1",),
            contradictions_detected=False,
            deliverable=deliverable,
            reason=gate_reason,
        ),
        live_snap.generation,
        None,
    )
