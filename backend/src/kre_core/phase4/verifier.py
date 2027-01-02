"""Phase 4 Evidence Verification Engine consuming committed Phase 2/3 outputs directly."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Sequence

from src.kre_core.phase2 import CommittedSnapshotReader, DatasetValueIndex
from src.kre_core.phase3 import (
    DirectStructuredResult,
    HydratedEvidence,
    Phase3Slice3Engine,
    QueryOutcomeStatus,
    RegisteredDatasetEntry,
    RequirementSlice3Result,
    Slice3QueryRequest,
)

from .checks import (
    assess_contradictions,
    assess_query_clarity,
    find_missing_cooccurring_anchors,
    find_missing_query_anchors,
    is_ambiguous_unscoped_metric_query,
)
from .bounded_context import bounded_windows, priority_strength
from .contracts import (
    ContradictionAssessment,
    ContradictionVerdict,
    EvidencePacket,
    Phase4VerificationRequest,
    RecoveryTrace,
    RequirementVerification,
    SemanticVerificationRequest,
    SemanticVerifierProvider,
    StructuredVerificationResult,
    VerificationDecision,
    VerificationTelemetry,
    VerifiedEvidenceItem,
)
from .item_classifier import classify_evidence_item
from .packet_builder import build_evidence_packet
from .recovery import run_bounded_recovery
from .structured_verifier import verify_direct_structured_result, verify_execution_result

__all__ = ["Phase4VerifierEngine"]

_TABLE_VALUE_NEED_RE = re.compile(
    r"\b(?:value|row|column|cell|amount|cost|score|percent|rate|compare|sum|total|how\s+many|how\s+much)\b",
    re.IGNORECASE,
)


def _has_rel_warning(item: VerifiedEvidenceItem) -> bool:
    return any(w.startswith(("weak_lexical_overlap", "no_query_term_overlap")) for w in item.warnings)


def _evaluate_requirement(
    rr: RequirementSlice3Result,
    *,
    req_target: str,
    sr: StructuredVerificationResult | None,
    p_list: list[VerifiedEvidenceItem],
    i_list: list[VerifiedEvidenceItem],
    r_list: list[VerifiedEvidenceItem],
    contradictions: Sequence[ContradictionAssessment],
    confirmed_contradictions: Sequence[ContradictionAssessment],
) -> RequirementVerification:
    rid = rr.requirement_id
    rec_used = any(i.recovered for i in p_list)
    relevant_p = [i for i in p_list if not _has_rel_warning(i)]
    only_caption = bool(relevant_p) and all(i.match_precision == "exact_caption_only" for i in relevant_p)
    req_warns = list(rr.warnings)
    if only_caption:
        req_warns.append("caption_only_not_full_record")

    if rr.capability == "unsupported":
        return RequirementVerification(rid, rr.capability, VerificationDecision.UNSUPPORTED, "unsupported", reason=rr.reason or "unsupported_capability", warnings=tuple(req_warns))
    if rr.status == "ambiguous" and not relevant_p and not (sr and sr.verified):
        return RequirementVerification(rid, rr.capability, VerificationDecision.AMBIGUOUS, "ambiguous", reason=rr.reason or "ambiguous_reference", warnings=tuple(req_warns))
    if sr is not None:
        if sr.verified:
            return RequirementVerification(rid, rr.capability, VerificationDecision.VERIFIED, "supported", structured_verified=True, warnings=tuple(dict.fromkeys(req_warns + list(sr.warnings))), reason="structured_execution_verified")
        return RequirementVerification(rid, rr.capability, VerificationDecision.INSUFFICIENT, "missing", structured_verified=False, missing_aspects=sr.reasons, warnings=tuple(dict.fromkeys(req_warns + list(sr.warnings))), reason=";".join(sr.reasons))
    if any(ca.requirement_id == rid for ca in confirmed_contradictions):
        return RequirementVerification(rid, rr.capability, VerificationDecision.CONTRADICTORY, "contradictory", verified_evidence_ids=tuple(i.evidence_id for i in relevant_p), warnings=tuple(req_warns), reason="confirmed_contradiction_detected", recovery_used=rec_used)
    if relevant_p and not (only_caption and _TABLE_VALUE_NEED_RE.search(req_target)):
        # Enforce same source/page co-occurrence for explicit years, titles, and code identifiers.
        item_groups = [
            (f"{i.source_id}:{i.locator.get('pdf_page_number') or i.evidence_id}", f"{' '.join(i.heading_path)} {i.text}")
            for i in relevant_p
        ]
        missing_co = find_missing_cooccurring_anchors(req_target, item_groups)
        if missing_co:
            return RequirementVerification(
                rid, rr.capability, VerificationDecision.INSUFFICIENT, "missing",
                verified_evidence_ids=(), inspection_only_ids=tuple(i.evidence_id for i in i_list),
                rejected_ids=tuple(i.evidence_id for i in r_list),
                missing_aspects=tuple(f"missing_cooccurring_query_anchor:{a}" for a in missing_co[:3]),
                warnings=tuple(dict.fromkeys(req_warns + [f"missing_cooccurring_query_anchor:{','.join(missing_co[:3])}"])),
                reason=f"missing_cooccurring_query_anchor:{','.join(missing_co[:3])}", recovery_used=rec_used,
            )
        cov_dec = VerificationDecision.VERIFIED_WITH_WARNINGS if (i_list or r_list or only_caption or any(ca.requires_semantic_review for ca in contradictions)) else VerificationDecision.VERIFIED
        return RequirementVerification(rid, rr.capability, cov_dec, "supported", verified_evidence_ids=tuple(i.evidence_id for i in relevant_p), inspection_only_ids=tuple(i.evidence_id for i in i_list), rejected_ids=tuple(i.evidence_id for i in r_list), warnings=tuple(dict.fromkeys(req_warns)), reason="verified_source_support", recovery_used=rec_used)
    if only_caption and _TABLE_VALUE_NEED_RE.search(req_target):
        return RequirementVerification(rid, rr.capability, VerificationDecision.INSUFFICIENT, "partial", verified_evidence_ids=tuple(i.evidence_id for i in relevant_p), missing_aspects=("full_table_records_missing_caption_only",), warnings=tuple(dict.fromkeys(req_warns)), reason="caption_only_insufficient_for_table_value_query", recovery_used=rec_used)
    if i_list and not relevant_p:
        return RequirementVerification(rid, rr.capability, VerificationDecision.QUARANTINED_ONLY, "quarantined_only", inspection_only_ids=tuple(i.evidence_id for i in i_list), rejected_ids=tuple(i.evidence_id for i in r_list), missing_aspects=("verified_support_unavailable",), warnings=tuple(dict.fromkeys(req_warns)), reason="only_quarantined_or_uncertain_evidence", recovery_used=rec_used)
    return RequirementVerification(rid, rr.capability, VerificationDecision.INSUFFICIENT, "missing", inspection_only_ids=tuple(i.evidence_id for i in i_list), rejected_ids=tuple(i.evidence_id for i in r_list), missing_aspects=("sufficient_verified_evidence",), warnings=tuple(dict.fromkeys(req_warns)), reason="insufficient_verified_support", recovery_used=rec_used)


_AUTHOR_CUE_RE = re.compile(
    r"(?i)(?:@|\b(?:university|institute|department|college|school of|laboratory|labs?|research|foundation|centre|center)\b)"
)


def _extract_page1_author_by_source(regions: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Extract verifiable page-1 author/affiliation line generically (zero hardcoded names)."""
    out: dict[str, str] = {}
    for r in regions:
        sid = str(r.get("source_id", "")).strip()
        if not sid or sid in out:
            continue
        loc = r.get("locator") or {}
        if loc.get("pdf_page_number") != 1:
            continue
        if r.get("kind") != "narrative" or r.get("disposition") == "excluded":
            continue
        oi = int(r.get("order_index") or 999)
        if oi > 8:
            continue
        txt = " ".join(str(r.get("repaired_text") or r.get("raw_text") or "").split())
        if 10 <= len(txt) <= 280 and _AUTHOR_CUE_RE.search(txt) and not txt.lower().startswith("abstract"):
            out[sid] = txt
    return out


_DOC_BOILERPLATE_RE = re.compile(
    r"^(?:project\s+proposal\s+template|team\s+information|problem\s+statement|table\s+of\s+contents|abstract|introduction|contents|overview)$",
    re.IGNORECASE,
)


def extract_document_subject_by_source(
    regions: Sequence[dict[str, Any]],
    live_sources_by_id: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Extract a concise verifiable document subject/title line per source (zero hardcoding)."""
    out: dict[str, str] = {}
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in regions:
        sid = str(r.get("source_id", "")).strip()
        if not sid or r.get("disposition") == "excluded" or r.get("trust_level") != "verified":
            continue
        by_src.setdefault(sid, []).append(r)
    for sid, sregs in by_src.items():
        sregs.sort(key=lambda x: (int((x.get("locator") or {}).get("pdf_page_number") or 9999), int(x.get("order_index") or 9999)))
        chosen = ""
        # 1. Prefer explicit verified opening heading/title or slide-1 first line.
        for r in sregs[:12]:
            txt = str(r.get("repaired_text") or r.get("raw_text") or "").strip()
            if not txt:
                continue
            first_line = " ".join(txt.splitlines()[0].lstrip("#").strip().split())
            if 3 <= len(first_line) <= 100 and not _DOC_BOILERPLATE_RE.match(first_line):
                if r.get("kind") == "heading" or (r.get("locator") or {}).get("pdf_page_number") == 1:
                    chosen = first_line
                    break
        # 2. Fallback: explicit repository/project URL name in source metadata if present.
        if not chosen:
            for r in sregs:
                txt = str(r.get("repaired_text") or r.get("raw_text") or "")
                m_git = re.search(r"github\.com[:/][A-Za-z0-9_.\-]+/([A-Za-z0-9_.\-]+?)(?:\.git)?\b", txt)
                if m_git:
                    chosen = m_git.group(1)
                    break
        if not chosen:
            chosen = str((live_sources_by_id.get(sid) or {}).get("title") or "").strip()[:100]
        if chosen:
            out[sid] = chosen
    return out


def format_locator_label(locator: dict[str, Any]) -> str:
    """Human-readable locator label distinguishing PPTX slides, PDF pages, and DOCX blocks."""
    lbl = str(locator.get("printed_page_label") or "").strip()
    if lbl:
        return lbl
    kind = str(locator.get("kind") or "").lower()
    pg = locator.get("pdf_page_number") or locator.get("slide_number")
    if pg is not None:
        return f"Slide {pg}" if "pptx" in kind or "slide" in kind else f"Page {pg}"
    ln = locator.get("line_start")
    if ln is not None:
        return f"Block {ln}"
    return ""


def _structured_semantic_snippets(results, targets: dict[str, str]) -> tuple[dict[str, str], ...]:
    """Expose only independently verified execution results to mixed semantic review."""
    snippets = []
    for result in results:
        if not result.verified or not result.direct_answer_eligible:
            continue
        snippets.append({
            "evidence_id": f"structured:{result.requirement_id}:{result.dataset_id}:{result.sheet_id}",
            "requirement_id": result.requirement_id,
            "source_id": result.source_id,
            "kind": "verified_structured_execution",
            "text": json.dumps({"target": targets.get(result.requirement_id, ""), "computed_values": result.computed_values,
                                "units": result.units, "rows_preview": list(result.rows[:5]),
                                "rows_preview_truncated": len(result.rows) > 5}, ensure_ascii=False, default=str),
        })
    return tuple(snippets)


def _extract_relevant_window(text: str, query_toks: set[str], max_chars: int) -> str:
    """Requirement-aware windowing centered on the highest query-token-density span (never blind prefix cut)."""
    if len(text) <= max_chars or max_chars <= 40:
        return text[:max_chars]
    if not query_toks:
        return text[:max_chars]
    # Score sentence/line units so complete facts stay intact wherever possible.
    low = text.lower()
    hit_positions = [m.start() for tok in query_toks for m in re.finditer(re.escape(tok), low)]
    if not hit_positions:
        return text[:max_chars]
    best_center = hit_positions[0]
    best_score = -1
    half = max_chars // 2
    for pos in sorted(set(hit_positions)):
        w_start = max(0, pos - half)
        w_end = min(len(text), w_start + max_chars)
        chunk_low = low[w_start:w_end]
        sc = sum(1 for tok in query_toks if tok in chunk_low)
        if sc > best_score:
            best_score = sc
            best_center = pos
    start = max(0, best_center - half)
    end = min(len(text), start + max_chars)
    if end - start < max_chars and start > 0:
        start = max(0, end - max_chars)
    # Snap lightly to nearby whitespace so words are not chopped in half.
    if start > 0:
        sp = text.find(" ", start, min(len(text), start + 40))
        if sp != -1 and sp < end - 20:
            start = sp + 1
    if end < len(text):
        sp = text.rfind(" ", max(start + 20, end - 40), end)
        if sp != -1:
            end = sp
    prefix = "... " if start > 0 else ""
    suffix = " ..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


class Phase4VerifierEngine:
    """Deterministic-first evidence verification engine preparing grounded packets for Phase 5."""

    def __init__(
        self,
        reader_factory: Callable[[str], CommittedSnapshotReader],
        *,
        registered_datasets: Sequence[RegisteredDatasetEntry] = (),
        value_index: DatasetValueIndex | None = None,
        semantic_verifier: SemanticVerifierProvider | None = None,
        slice3_engine: Phase3Slice3Engine | None = None,
        structured_planner: Any | None = None,
    ) -> None:
        self._reader_factory = reader_factory
        self._semantic = semantic_verifier
        self._structured_planner = structured_planner
        self._registered_datasets = tuple(registered_datasets)
        self._slice3 = slice3_engine or Phase3Slice3Engine(
            reader_factory,
            registered_datasets=registered_datasets,
            value_index=value_index,
            structured_planner=structured_planner,
        )

    def _terminal_packet(
        self, request: Phase4VerificationRequest, *, decision: VerificationDecision, pinned_gen: str, live_gen: str,
        reason: str, clarification: str = "", t_start: float, auth_ms: float,
    ) -> EvidencePacket:
        return build_evidence_packet(
            workspace_id=request.workspace_id.strip(), pinned_generation=pinned_gen, live_generation=live_gen,
            query=request.query, decision=decision, abstention_reason=reason, clarification_prompt=clarification,
            primary_verified=(), dependency_context=(), structured_results=(), inspection_only=(),
            rejected_or_excluded=(), requirement_verifications=(), contradictions=(), warnings=(),
            token_budget=request.token_budget, recovery=RecoveryTrace(),
            telemetry=VerificationTelemetry(total_elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 3), auth_recheck_ms=auth_ms),
        )

    def verify(self, request: Phase4VerificationRequest) -> EvidencePacket:
        t_start = time.perf_counter()
        ws_id = request.workspace_id.strip()
        if not ws_id:
            return self._terminal_packet(request, decision=VerificationDecision.UNAUTHORIZED, pinned_gen="none", live_gen="none", reason="empty_workspace_id", t_start=t_start, auth_ms=0.0)

        s3 = request.slice3_result
        hybrid = request.hybrid_outcome
        direct_in: DirectStructuredResult | None = request.structured_direct_result or (hybrid.direct_result if hybrid is not None else None)
        if s3 is None and direct_in is None and hybrid is None:
            s3 = self._slice3.execute(Slice3QueryRequest(
                workspace_id=ws_id, query=request.query, explicit_source_ids=request.explicit_source_ids,
                top_k=request.top_k, include_uncertain=request.include_uncertain,
                include_quarantined_for_inspection=request.include_quarantined_for_inspection,
                saved_query_vectors=request.saved_query_vectors, fusion_policy=request.fusion_policy,  # type: ignore[arg-type]
                enable_graph_context=request.enable_graph_context, selective_graph=request.selective_graph,
                allow_llm_structured_planner=request.allow_llm_structured_planner,
            ))

        t_auth = time.perf_counter()
        try:
            reader = self._reader_factory(ws_id)
            snap = reader.assert_active_and_authorized(source_ids=request.explicit_source_ids)
        except (PermissionError, LookupError, ValueError) as exc:
            return self._terminal_packet(request, decision=VerificationDecision.UNAUTHORIZED, pinned_gen=s3.pinned_generation if s3 else "none", live_gen="none", reason=str(exc), t_start=t_start, auth_ms=round((time.perf_counter() - t_auth) * 1000.0, 3))
        except RuntimeError as exc:
            return self._terminal_packet(request, decision=VerificationDecision.STALE_SNAPSHOT, pinned_gen=s3.pinned_generation if s3 else "none", live_gen="none", reason=str(exc), t_start=t_start, auth_ms=round((time.perf_counter() - t_auth) * 1000.0, 3))

        pinned_gen = s3.pinned_generation if s3 is not None else snap.generation
        if s3 is not None and s3.status is QueryOutcomeStatus.UNAUTHORIZED:
            return self._terminal_packet(request, decision=VerificationDecision.UNAUTHORIZED, pinned_gen=pinned_gen, live_gen=snap.generation, reason=s3.failure_reason or "phase3_unauthorized", t_start=t_start, auth_ms=round((time.perf_counter() - t_auth) * 1000.0, 3))
        if s3 is not None and (s3.status is QueryOutcomeStatus.STALE_SNAPSHOT or s3.pinned_generation != snap.generation):
            return self._terminal_packet(request, decision=VerificationDecision.STALE_SNAPSHOT, pinned_gen=pinned_gen, live_gen=snap.generation, reason=f"snapshot_drift:{pinned_gen}!={snap.generation}", t_start=t_start, auth_ms=round((time.perf_counter() - t_auth) * 1000.0, 3))

        live_sources = reader.list_sources()
        live_sources_by_id = {str(s["source_id"]): s for s in live_sources}
        auth_ms = round((time.perf_counter() - t_auth) * 1000.0, 3)

        t_st = time.perf_counter()
        struct_results: list[StructuredVerificationResult] = []
        if direct_in is not None:
            struct_results.append(verify_direct_structured_result(direct_in, requirement_id="R1", query=request.query, reader=reader, live_sources_by_id=live_sources_by_id, explicit_source_ids=request.explicit_source_ids, hybrid_outcome=hybrid))
        elif hybrid is not None and hybrid.status in {"clarification_required", "rejected", "unresolved", "budget_exceeded"}:
            dec = VerificationDecision.CLARIFICATION_REQUIRED if hybrid.status == "clarification_required" else (VerificationDecision.UNSUPPORTED if hybrid.validation_error.startswith("unsupported_") else VerificationDecision.INSUFFICIENT)
            return self._terminal_packet(request, decision=dec, pinned_gen=pinned_gen, live_gen=snap.generation, reason=f"hybrid_planner_{hybrid.status}:{hybrid.validation_error}", clarification="Please clarify the dataset, column, or calculation requested." if dec is VerificationDecision.CLARIFICATION_REQUIRED else "", t_start=t_start, auth_ms=auth_ms)
        if s3 is not None:
            for rr in s3.requirement_results:
                if rr.direct_structured_result is not None:
                    struct_results.append(verify_direct_structured_result(
                        rr.direct_structured_result,  # type: ignore[arg-type]
                        requirement_id=rr.requirement_id,
                        query=request.query,
                        reader=reader,
                        live_sources_by_id=live_sources_by_id,
                        explicit_source_ids=request.explicit_source_ids,
                    ))
                elif rr.structured_result is not None:
                    # Bind strictly to executed canonical source_id; never guess candidate_source_ids[0].
                    bound_src = str(rr.structured_source_id or "").strip()
                    matching_rd = next(
                        (
                            rd for rd in s3.route_decisions
                            if rd.requirement_id == rr.requirement_id
                            and rd.matched_dataset_id == rr.structured_result.dataset_id
                            and len(rd.candidate_source_ids) == 1
                        ),
                        None,
                    )
                    if not bound_src:
                        bound_src = matching_rd.candidate_source_ids[0] if matching_rd is not None else ""
                    if not bound_src or bound_src not in live_sources_by_id:
                        struct_results.append(StructuredVerificationResult(
                            requirement_id=rr.requirement_id,
                            verified=False,
                            status=rr.structured_result.status,
                            direct_answer_eligible=False,
                            planning_mode="deterministic_zero_llm",
                            source_id=bound_src,
                            source_version=rr.structured_result.source_version,
                            dataset_id=rr.structured_result.dataset_id,
                            sheet_id=rr.structured_result.sheet_id,
                            computed_values=dict(rr.structured_result.aggregates),
                            rows=tuple(rr.structured_result.rows),
                            units=dict(rr.structured_result.units),
                            aggregate_matched_counts=dict(rr.structured_result.aggregate_matched_counts),
                            null_counts=dict(rr.structured_result.null_counts),
                            selection_digest=rr.structured_result.selection_digest,
                            record_locators=tuple(rr.structured_result.record_locators),
                            locator_kind="unknown",
                            reasons=("unresolved_canonical_source_binding",),
                        ))
                    else:
                        struct_results.append(verify_execution_result(
                            rr.structured_result,
                            requirement_id=rr.requirement_id,
                            source_id=bound_src,
                            query=request.query,
                            reader=reader,
                            live_sources_by_id=live_sources_by_id,
                            explicit_source_ids=request.explicit_source_ids,
                            dataset=matching_rd.matched_dataset if matching_rd is not None else None,
                        ))
        struct_ms = round((time.perf_counter() - t_st) * 1000.0, 3)

        req_tuple: tuple[RequirementSlice3Result, ...] = s3.requirement_results if s3 is not None else ()
        req_targets: dict[str, str] = (
            {pr.requirement.requirement_id: pr.requirement.target for pr in s3.plan_result.planned_requirements}
            if (s3 is not None and s3.plan_result is not None)
            else {}
        )
        clar_prompt = assess_query_clarity(request.query, live_sources, req_tuple) if not struct_results else None

        t_ev = time.perf_counter()
        primary_verified: list[VerifiedEvidenceItem] = []
        dep_items: list[VerifiedEvidenceItem] = []
        insp_items: list[VerifiedEvidenceItem] = []
        rej_items: list[VerifiedEvidenceItem] = []
        per_req_p: dict[str, list[VerifiedEvidenceItem]] = {}
        per_req_i: dict[str, list[VerifiedEvidenceItem]] = {}
        per_req_r: dict[str, list[VerifiedEvidenceItem]] = {}
        all_hydrated: list[HydratedEvidence] = []
        inj_count = 0

        for rr in req_tuple:
            rid = rr.requirement_id
            rq = req_targets.get(rid) or request.query
            per_req_p[rid], per_req_i[rid], per_req_r[rid] = [], [], []
            dense_used = rr.dense_status == "used"
            for ev in rr.primary_evidence:
                all_hydrated.append(ev)
                item, flagged = classify_evidence_item(ev, workspace_id=ws_id, live_sources_by_id=live_sources_by_id, explicit_source_ids=request.explicit_source_ids, req_id=rid, query=rq, role_hint="primary", dense_used=dense_used)
                inj_count += int(flagged)
                (primary_verified if item.support_role == "primary_verified" else insp_items if item.support_role == "inspection_only" else rej_items).append(item)
                (per_req_p[rid] if item.support_role == "primary_verified" else per_req_i[rid] if item.support_role == "inspection_only" else per_req_r[rid]).append(item)
            for ev in rr.dependency_context:
                all_hydrated.append(ev)
                item, flagged = classify_evidence_item(ev, workspace_id=ws_id, live_sources_by_id=live_sources_by_id, explicit_source_ids=request.explicit_source_ids, req_id=rid, query=rq, role_hint="dependency", dense_used=dense_used)
                inj_count += int(flagged)
                (dep_items if item.support_role == "dependency_context" else insp_items if item.support_role == "inspection_only" else rej_items).append(item)
            for ev in rr.quarantined_inspection:
                all_hydrated.append(ev)
                item, flagged = classify_evidence_item(ev, workspace_id=ws_id, live_sources_by_id=live_sources_by_id, explicit_source_ids=request.explicit_source_ids, req_id=rid, query=rq, role_hint="quarantined", dense_used=False)
                inj_count += int(flagged)
                insp_items.append(item)
                per_req_i[rid].append(item)
        ev_ms = round((time.perf_counter() - t_ev) * 1000.0, 3)

        # Bounded per-requirement deterministic recovery sharing remaining candidate/time budget.
        t_rec = time.perf_counter()
        rec_trace = RecoveryTrace()
        if request.enable_recovery and not clar_prompt and s3 is not None:
            rem_cands = request.max_recovery_candidates
            all_triggers: list[str] = []
            all_rec_ids: list[str] = []
            all_strats: list[str] = []
            tot_exam = 0
            any_capped = False
            for rr in req_tuple:
                if rr.capability == "unsupported" or rr.status in {"ambiguous", "rejected", "incomplete"} or any(sr.requirement_id == rr.requirement_id and sr.verified for sr in struct_results):
                    continue
                plist = per_req_p.get(rr.requirement_id, [])
                trig = (
                    f"{rr.requirement_id}:no_verified_primary" if not plist
                    else f"{rr.requirement_id}:caption_only_needs_full_record" if all(i.match_precision == "exact_caption_only" for i in plist) and _TABLE_VALUE_NEED_RE.search(request.query)
                    else f"{rr.requirement_id}:weak_relevance" if not any(not _has_rel_warning(i) for i in plist)
                    else ""
                )
                if not trig:
                    continue
                rem_ms = request.max_recovery_ms - ((time.perf_counter() - t_rec) * 1000.0)
                if rem_cands <= 0 or rem_ms <= 0:
                    any_capped = True
                    break
                all_triggers.append(trig)
                rq = req_targets.get(rr.requirement_id) or request.query
                rec_raw, rtr = run_bounded_recovery(reader, query=rq, existing_evidence=all_hydrated, live_sources=live_sources, explicit_source_ids=request.explicit_source_ids, triggers=(trig,), max_candidates=rem_cands, max_ms=rem_ms)
                rem_cands -= len(rec_raw)
                tot_exam += rtr.additional_candidates_examined
                any_capped = any_capped or rtr.budget_capped
                if rtr.strategy and rtr.strategy != "none":
                    all_strats.append(rtr.strategy)
                for rev in rec_raw:
                    all_hydrated.append(rev)
                    item, flagged = classify_evidence_item(rev, workspace_id=ws_id, live_sources_by_id=live_sources_by_id, explicit_source_ids=request.explicit_source_ids, req_id=rr.requirement_id, query=rq, role_hint="primary", dense_used=False, recovered=True)
                    inj_count += int(flagged)
                    if item.support_role == "primary_verified":
                        primary_verified.append(item)
                        per_req_p.setdefault(rr.requirement_id, []).append(item)
                        all_rec_ids.append(item.evidence_id)
                    elif item.support_role == "inspection_only":
                        insp_items.append(item)
                    else:
                        rej_items.append(item)
            if all_triggers:
                rec_trace = RecoveryTrace(attempted=True, strategy="+".join(dict.fromkeys(all_strats)) or "none", triggers=tuple(all_triggers), additional_candidates_examined=tot_exam, recovered_evidence_ids=tuple(all_rec_ids), elapsed_ms=round((time.perf_counter() - t_rec) * 1000.0, 3), budget_capped=any_capped, reason=f"recovered={len(all_rec_ids)};examined={tot_exam}")
        rec_ms = round((time.perf_counter() - t_rec) * 1000.0, 3)

        t_con = time.perf_counter()
        contradictions = assess_contradictions(s3.conflicting_evidence if s3 is not None else (), primary_verified)
        confirmed = [ca for ca in contradictions if ca.verdict in {ContradictionVerdict.CONFIRMED_NUMERIC, ContradictionVerdict.CONFIRMED_POLARITY}]
        con_ms = round((time.perf_counter() - t_con) * 1000.0, 3)

        struct_by_req = {sr.requirement_id: sr for sr in struct_results}
        req_verifications = [
            _evaluate_requirement(rr, req_target=(req_targets.get(rr.requirement_id) or request.query), sr=struct_by_req.get(rr.requirement_id), p_list=per_req_p.get(rr.requirement_id, []), i_list=per_req_i.get(rr.requirement_id, []), r_list=per_req_r.get(rr.requirement_id, []), contradictions=contradictions, confirmed_contradictions=confirmed)
            for rr in req_tuple
        ]
        if not req_verifications and struct_results:
            sr = struct_results[0]
            req_verifications.append(RequirementVerification(sr.requirement_id, "structured_csv_xlsx", VerificationDecision.VERIFIED if sr.verified else VerificationDecision.INSUFFICIENT, "supported" if sr.verified else "missing", structured_verified=sr.verified, missing_aspects=() if sr.verified else sr.reasons, warnings=sr.warnings, reason="structured_execution_verified" if sr.verified else ";".join(sr.reasons)))

        sem_calls = sem_in = sem_out = 0
        sem_used = False
        sem_cleared_hints = False
        sem_resp_outcome: Any | None = None
        global_warnings: list[str] = []
        # Reuse Phase 4 deterministic decisions: skip semantic review when evidence is already cleanly verified
        # or all requirements are validated direct structured executions; invoke only for unresolved contradictions,
        # uncertain/partial/ambiguous coverage, or item-level warnings.
        all_reqs_structured_verified = (
            bool(struct_results)
            and all(sr.verified and sr.direct_answer_eligible for sr in struct_results)
            and (not req_tuple or all((rr.direct_structured_result is not None or rr.structured_result is not None) for rr in req_tuple))
        )
        relevant_primary = [i for i in primary_verified if not _has_rel_warning(i)]
        has_unresolved_contradiction = any(ca.requires_semantic_review for ca in contradictions)
        has_uncertain_req = any(rv.coverage_status in {"partial", "ambiguous"} for rv in req_verifications)
        only_weak_primary = bool(primary_verified) and not relevant_primary
        needs_semantic_review = request.force_semantic_review or has_unresolved_contradiction or has_uncertain_req or only_weak_primary or (clar_prompt is not None)
        if request.enable_semantic_verifier and self._semantic is not None and primary_verified and not all_reqs_structured_verified and needs_semantic_review:
            # Deduplicate by evidence_id, prioritize best match per requirement, then diversify across
            # (source_id, page/slide) ordered by query term overlap and relevance score (bounded at 8).
            _sem_q_toks = {
                t for t in re.findall(r"[a-z0-9]{3,}", request.query.lower())
                if t not in {"the", "and", "for", "with", "from", "what", "that", "this", "are", "was", "were", "how", "which", "who", "does", "did", "compare", "contrast"}
            }

            def _sem_rank_key(pv_item: VerifiedEvidenceItem) -> tuple[int, float]:
                blob = f"{' '.join(pv_item.heading_path)} {pv_item.text}".lower()
                return (sum(1 for t in _sem_q_toks if t in blob), float(pv_item.relevance_score))

            seen_sem_eids: set[str] = set()
            unique_sem: list[VerifiedEvidenceItem] = []
            for pv_item in sorted(primary_verified, key=_sem_rank_key, reverse=True):
                if pv_item.evidence_id not in seen_sem_eids:
                    seen_sem_eids.add(pv_item.evidence_id)
                    unique_sem.append(pv_item)
            structured_snips = _structured_semantic_snippets(struct_results, req_targets)
            max_sem_items = max(0,(10 if len(req_verifications)>1 else 7)-len(structured_snips))
            dedup_sem_items: list[VerifiedEvidenceItem] = []
            picked_sem_eids: set[str] = set()
            seen_src_pg: set[tuple[str, str]] = set()
            # 1. One highest-relevance hit per decomposed requirement ID, scored against that
            #    requirement's distinctive tokens so shared comparison phrasing cannot crowd out one operand.
            _req_tok_stop = {"the", "and", "for", "with", "from", "what", "that", "this", "are", "was", "were", "how", "which", "who", "does", "did", "compare", "contrast", "different", "differently", "between", "into"}
            _req_tok_sets: dict[str, set[str]] = {}
            for _rid, _rtgt in req_targets.items():
                if _rtgt:
                    _req_tok_sets[_rid] = {
                        t for t in re.findall(r"[a-z0-9][a-z0-9\-]{1,}", _rtgt.lower())
                        if t not in _req_tok_stop and len(t) >= 2
                    }
            _shared_req_toks: set[str] = set()
            if len(_req_tok_sets) >= 2:
                _tok_lists = list(_req_tok_sets.values())
                _shared_req_toks = set.intersection(*_tok_lists) if _tok_lists else set()
            _distinct_req_toks: dict[str, set[str]] = {
                _rid: (_ts - _shared_req_toks) or _ts
                for _rid, _ts in _req_tok_sets.items()
            }

            def _req_match_key(pv_item: VerifiedEvidenceItem, rid: str) -> tuple[int, int, int, float]:
                blob = f"{' '.join(pv_item.heading_path)} {pv_item.text}".lower()
                dtoks = _distinct_req_toks.get(rid, set())
                all_toks = _req_tok_sets.get(rid, _sem_q_toks)
                return (
                    priority_strength(pv_item,rid),
                    sum(1 for t in dtoks if t in blob),
                    sum(1 for t in all_toks if t in blob),
                    float(pv_item.relevance_score),
                )

            covered_sem_rids: set[str] = set()
            for _rid in sorted(req_targets.keys() or [rv.requirement_id for rv in req_verifications]):
                if len(dedup_sem_items) >= max_sem_items:
                    break
                best_for_rid = max(
                    (pv for pv in unique_sem if pv.evidence_id not in picked_sem_eids and _rid in pv.requirement_ids),
                    key=lambda pv: _req_match_key(pv, _rid),
                    default=None,
                )
                if best_for_rid is not None:
                    priority, d_hits, _, _ = _req_match_key(best_for_rid, _rid)
                    if d_hits > 0 or _rid not in covered_sem_rids:
                        dedup_sem_items.append(best_for_rid)
                        picked_sem_eids.add(best_for_rid.evidence_id)
                        covered_sem_rids.add(_rid)
                        pg_key = str(best_for_rid.locator.get("pdf_page_number") or best_for_rid.locator.get("slide_number") or "")
                        seen_src_pg.add((best_for_rid.source_id, pg_key))
            # If multiple requirements exist, also reserve a 2nd distinctive hit per requirement before global fill.
            if len(_distinct_req_toks) >= 2:
                for _rid in sorted(_distinct_req_toks.keys()):
                    if len(dedup_sem_items) >= max_sem_items:
                        break
                    dtoks = _distinct_req_toks[_rid]
                    second_for_rid = max(
                        (
                            pv for pv in unique_sem
                            if pv.evidence_id not in picked_sem_eids
                            and sum(1 for t in dtoks if t in f"{' '.join(pv.heading_path)} {pv.text}".lower()) > 0
                        ),
                        key=lambda pv: _req_match_key(pv, _rid),
                        default=None,
                    )
                    if second_for_rid is not None:
                        dedup_sem_items.append(second_for_rid)
                        picked_sem_eids.add(second_for_rid.evidence_id)
                        pg_key = str(second_for_rid.locator.get("pdf_page_number") or second_for_rid.locator.get("slide_number") or "")
                        seen_src_pg.add((second_for_rid.source_id, pg_key))
            # 2. Diversify across distinct (source_id, page/slide) sorted by relevance.
            deferred: list[VerifiedEvidenceItem] = []
            for pv_item in unique_sem:
                if pv_item.evidence_id in picked_sem_eids:
                    continue
                pg_key = str(pv_item.locator.get("pdf_page_number") or pv_item.locator.get("slide_number") or "")
                sp_key = (pv_item.source_id, pg_key)
                if sp_key not in seen_src_pg and len(dedup_sem_items) < max_sem_items:
                    seen_src_pg.add(sp_key)
                    picked_sem_eids.add(pv_item.evidence_id)
                    dedup_sem_items.append(pv_item)
                else:
                    deferred.append(pv_item)
            for pv_item in deferred:
                if len(dedup_sem_items) >= max_sem_items:
                    break
                dedup_sem_items.append(pv_item)
            all_ws_regions = reader.get_regions()
            page1_authors = _extract_page1_author_by_source(all_ws_regions)
            doc_subjects = extract_document_subject_by_source(all_ws_regions, live_sources_by_id)
            max_sem_in_tokens = 4200
            structured_chars = len(json.dumps(structured_snips, ensure_ascii=False))
            # Dynamically allocate per-snippet text budget so every selected requirement fits inside the token ceiling.
            n_snips = max(1, len(dedup_sem_items))
            # Reserve ~1,200 tokens for system prompt, JSON keys, requirements, and contradiction candidates.
            avail_text_chars = max(320 * n_snips, (max_sem_in_tokens - 1200) * 3 - structured_chars)
            windows = bounded_windows(dedup_sem_items,_sem_q_toks,avail_text_chars,_extract_relevant_window,max_ordinary_chars=1200)
            sem_resp = self._semantic.verify(SemanticVerificationRequest(
                query=request.query, requirement_target=request.query,
                requirements=tuple(
                    {"requirement_id": rv.requirement_id, "target": req_targets.get(rv.requirement_id) or request.query}
                    for rv in req_verifications
                ),
                evidence_snippets=structured_snips + tuple(
                    {
                        "evidence_id": i.evidence_id,
                        "source_id": i.source_id,
                        "title": str((live_sources_by_id.get(i.source_id) or {}).get("title", "")),
                        "document_subject": doc_subjects.get(i.source_id, ""),
                        "author_metadata": page1_authors.get(i.source_id, ""),
                        "locator_label": format_locator_label(i.locator),
                        "page": str(i.locator.get("pdf_page_number") or i.locator.get("slide_number") or ""),
                        "kind": i.kind,
                        "text": windows[i.evidence_id],
                    }
                    for i in dedup_sem_items
                ),
                contradiction_candidates=tuple({"evidence_id_a": ca.evidence_id_a, "evidence_id_b": ca.evidence_id_b, "reason": ca.reason} for ca in contradictions if ca.requires_semantic_review)[:3],
                max_input_tokens=max_sem_in_tokens,
                max_output_tokens=800,
            ))
            sem_resp_outcome = sem_resp
            sem_calls, sem_in, sem_out, sem_used = max(1, int(sem_resp.attempts or 1)), sem_resp.input_tokens, sem_resp.output_tokens, True
            if sem_resp.error:
                global_warnings.append(f"semantic_verifier_error:{sem_resp.error}")
            elif sem_resp.contradiction_confirmed is True:
                global_warnings.append(f"semantic_verifier_flagged_contradiction:{sem_resp.reason}")
            elif sem_resp.supported is False:
                # Strict completeness guard before normalizing a contradictory top-level "partial" label:
                # every decomposed requirement, valid sent supporting ID, requested page/slide number,
                # and explicit query anchor must be covered with zero unsupported/partial/contradicted checks.
                _cks = list(sem_resp.checks or ())
                _sent_eids = {i.evidence_id for i in dedup_sem_items}
                _ev_by_eid = {i.evidence_id: i for i in dedup_sem_items}
                _sup_eids = {
                    str(eid).strip()
                    for ck in _cks
                    for eid in (ck.get("supporting_evidence_ids") or ())
                    if str(eid).strip()
                }
                _sup_items = [_ev_by_eid[e] for e in _sup_eids if e in _ev_by_eid]
                _req_nums = {
                    m.group(1)
                    for m in re.finditer(r"\b(?:slides?|pages?|p\.)\s*(\d+)(?:\s*(?:and|,|&)\s*(\d+))?", request.query, re.IGNORECASE)
                    for g_idx in (1, 2)
                    if (m.group(g_idx) is not None)
                }
                # Also capture bare second number in "slides 2 and 4" / "pages 3, 5".
                for _mm in re.finditer(r"\b(?:slides?|pages?)\s+(\d+)\s*(?:and|,|&)\s*(\d+)\b", request.query, re.IGNORECASE):
                    _req_nums.add(_mm.group(1))
                    _req_nums.add(_mm.group(2))
                _cov_nums = {
                    str(i.locator.get("pdf_page_number") or i.locator.get("slide_number") or "")
                    for i in _sup_items
                }
                _missing_sup_anchors = find_missing_query_anchors(
                    request.query,
                    [i.text for i in _sup_items],
                    [i.heading_path for i in _sup_items],
                )
                _expected_rids = {rv.requirement_id for rv in req_verifications if rv.requirement_id}
                _covered_rids = {
                    str(ck.get("requirement_id", "")).strip()
                    for ck in _cks
                    if str(ck.get("verdict", "")).lower() == "supported"
                    and bool(ck.get("supporting_evidence_ids"))
                    and all(str(eid).strip() in _sent_eids for eid in (ck.get("supporting_evidence_ids") or ()))
                }
                _req_sources = {
                    item.source_id
                    for rv in req_verifications
                    for eid in rv.verified_evidence_ids
                    if eid in _ev_by_eid
                    for item in (_ev_by_eid[eid],)
                }
                _sup_sources = {item.source_id for item in _sup_items}
                _all_checks_supported = (
                    sem_resp.decision == "partial"
                    and sem_resp.contradiction_confirmed is False
                    and not confirmed
                    and bool(_cks)
                    and bool(_expected_rids)
                    and _expected_rids.issubset(_covered_rids)
                    and all(rv.coverage_status == "supported" for rv in req_verifications)
                    and all(
                        str(ck.get("verdict", "")).lower() == "supported"
                        and bool(ck.get("supporting_evidence_ids"))
                        and all(str(eid).strip() in _sent_eids for eid in (ck.get("supporting_evidence_ids") or ()))
                        for ck in _cks
                    )
                    and (not _req_nums or _req_nums.issubset(_cov_nums))
                    and (len(_req_sources) <= 1 or _req_sources.issubset(_sup_sources))
                    and not _missing_sup_anchors
                )
                if _all_checks_supported:
                    sem_cleared_hints = True
                    global_warnings.append("semantic_verifier_normalized_all_checks_supported")
                else:
                    global_warnings.append(f"semantic_verifier_insufficient:{sem_resp.reason}")
            elif sem_resp.supported is True and sem_resp.contradiction_confirmed is False:
                sem_cleared_hints = True

        try:
            final_snap = reader.assert_active_and_authorized(source_ids=request.explicit_source_ids)
            if final_snap.generation != pinned_gen:
                return self._terminal_packet(request, decision=VerificationDecision.STALE_SNAPSHOT, pinned_gen=pinned_gen, live_gen=final_snap.generation, reason=f"snapshot_changed_during_verification:{pinned_gen}!={final_snap.generation}", t_start=t_start, auth_ms=auth_ms)
        except (PermissionError, RuntimeError) as exc:
            return self._terminal_packet(request, decision=VerificationDecision.UNAUTHORIZED if isinstance(exc, PermissionError) else VerificationDecision.STALE_SNAPSHOT, pinned_gen=pinned_gen, live_gen="none", reason=f"final_auth_recheck_failed:{exc}", t_start=t_start, auth_ms=auth_ms)

        abstention, clar_out = "", clar_prompt or ""
        if confirmed:
            overall, abstention = VerificationDecision.CONTRADICTORY, f"confirmed_contradiction:{confirmed[0].verdict.value}:{confirmed[0].source_id_a}_vs_{confirmed[0].source_id_b}"
        elif clar_prompt and not any(sr.verified for sr in struct_results):
            overall = VerificationDecision.AMBIGUOUS if any(rv.decision is VerificationDecision.AMBIGUOUS for rv in req_verifications) else VerificationDecision.CLARIFICATION_REQUIRED
            abstention = "query_requires_clarification"
        elif req_verifications and all(rv.decision is VerificationDecision.UNSUPPORTED for rv in req_verifications):
            overall, abstention = VerificationDecision.UNSUPPORTED, "unsupported_format_or_operation"
        elif req_verifications and all(rv.coverage_status == "supported" for rv in req_verifications):
            has_warn = bool(insp_items) or bool(rej_items) or inj_count > 0 or any(ca.requires_semantic_review for ca in contradictions) or any(rv.decision is VerificationDecision.VERIFIED_WITH_WARNINGS for rv in req_verifications) or bool(global_warnings)
            overall = VerificationDecision.VERIFIED_WITH_WARNINGS if has_warn else VerificationDecision.VERIFIED
        elif req_verifications and all(rv.decision is VerificationDecision.QUARANTINED_ONLY for rv in req_verifications):
            overall, abstention = VerificationDecision.QUARANTINED_ONLY, "only_quarantined_or_uncertain_evidence_available"
        elif req_verifications and any(rv.decision is VerificationDecision.AMBIGUOUS for rv in req_verifications) and not any(rv.coverage_status == "supported" for rv in req_verifications):
            overall, abstention = VerificationDecision.AMBIGUOUS, "ambiguous_reference_requires_disambiguation"
            clar_out = clar_out or "Multiple authorized sources match this reference. Please specify the document or section."
        else:
            overall = VerificationDecision.INSUFFICIENT
            missing_ids = [rv.requirement_id for rv in req_verifications if rv.coverage_status != "supported"]
            abstention = f"insufficient_verified_evidence:{','.join(missing_ids) or 'all'}"

        if inj_count > 0:
            global_warnings.append(f"prompt_injection_signals_flagged:{inj_count}")
        if s3 is not None and (s3.incomplete_parse or s3.missing_operands):
            global_warnings.append("incomplete_query_decomposition")
            if overall in {VerificationDecision.VERIFIED, VerificationDecision.VERIFIED_WITH_WARNINGS}:
                overall, abstention = VerificationDecision.INSUFFICIENT, "incomplete_query_decomposition_missing_operands"

        # If the semantic verifier explicitly confirmed support citing ONLY verified, authorized
        # primary evidence items (e.g. resolving a weak lexical overlap gap), promote those
        # requirements from quarantined_only/missing to verified_with_warnings without ever
        # promoting uncertain, rejected, or absent evidence.
        if (
            sem_resp_outcome is not None
            and not sem_resp_outcome.error
            and sem_resp_outcome.contradiction_confirmed is False
            and sem_resp_outcome.supported is True
            and not confirmed
            and overall in {VerificationDecision.QUARANTINED_ONLY, VerificationDecision.INSUFFICIENT}
        ):
            _pv_valid = {
                i.evidence_id: i
                for i in primary_verified
                if i.trust_level == "verified" and i.citation_status.value == "valid"
            }
            _sup_by_rid: dict[str, list[str]] = {}
            for _ck in (sem_resp_outcome.checks or ()):
                if str(_ck.get("verdict", "")).lower() == "supported":
                    _crid = str(_ck.get("requirement_id", "")).strip()
                    _csids = [str(e).strip() for e in (_ck.get("supporting_evidence_ids") or ()) if str(e).strip()]
                    if _crid and _csids and all(eid in _pv_valid for eid in _csids):
                        _sup_by_rid.setdefault(_crid, []).extend(_csids)
            if _sup_by_rid:
                _updated_rvs: list[RequirementVerification] = []
                for _rv in req_verifications:
                    _p_ids = tuple(dict.fromkeys(_sup_by_rid.get(_rv.requirement_id, ())))
                    if _rv.coverage_status in {"quarantined_only", "missing"} and _p_ids:
                        _updated_rvs.append(
                            RequirementVerification(
                                _rv.requirement_id,
                                _rv.capability,
                                VerificationDecision.VERIFIED_WITH_WARNINGS,
                                "supported",
                                verified_evidence_ids=_p_ids,
                                inspection_only_ids=_rv.inspection_only_ids,
                                rejected_ids=_rv.rejected_ids,
                                warnings=tuple(dict.fromkeys(list(_rv.warnings) + ["semantic_support_resolved_lexical_gap"])),
                                reason="verified_via_semantic_support_on_verified_primary",
                                recovery_used=_rv.recovery_used,
                            )
                        )
                    else:
                        _updated_rvs.append(_rv)
                req_verifications = _updated_rvs
                if req_verifications and all(rv.coverage_status == "supported" for rv in req_verifications):
                    overall = VerificationDecision.VERIFIED_WITH_WARNINGS
                    abstention = ""
                    global_warnings.append("semantic_support_resolved_lexical_gap")

        # Fail closed when an explicitly invoked semantic verifier rejects, confirms contradiction, or errors.
        if sem_resp_outcome is not None and overall in {VerificationDecision.VERIFIED, VerificationDecision.VERIFIED_WITH_WARNINGS}:
            if sem_resp_outcome.error:
                overall = VerificationDecision.INSUFFICIENT
                abstention = f"semantic_verifier_error:{sem_resp_outcome.error}"
            elif sem_resp_outcome.contradiction_confirmed is True:
                overall = VerificationDecision.CONTRADICTORY
                abstention = f"semantic_verifier_confirmed_contradiction:{sem_resp_outcome.reason}"
            elif sem_resp_outcome.supported is False and not sem_cleared_hints:
                overall = VerificationDecision.AMBIGUOUS if sem_resp_outcome.decision == "ambiguous" else VerificationDecision.INSUFFICIENT
                abstention = f"semantic_verifier_{sem_resp_outcome.decision or 'insufficient'}"

        # Fail closed on missing explicit year / uppercase entity / code anchors or brief unscoped multi-source metric queries.
        if overall in {VerificationDecision.VERIFIED, VerificationDecision.VERIFIED_WITH_WARNINGS} and not any(sr.verified for sr in struct_results):
            all_ver_texts = [i.text for i in (*primary_verified, *dep_items)]
            all_ver_heads = [i.heading_path for i in (*primary_verified, *dep_items)]
            missing_anchors = find_missing_query_anchors(request.query, all_ver_texts, all_ver_heads)
            all_matching_src_ids = [
                i.source_id
                for i in (*primary_verified, *insp_items)
                if not _has_rel_warning(i) and i.citation_status.value in {"valid", "quarantined"}
            ]
            if missing_anchors:
                overall = VerificationDecision.INSUFFICIENT
                abstention = f"missing_query_anchor:{','.join(missing_anchors[:3])}"
                global_warnings.append(abstention)
            elif not any(ev.matched_by == "exact" for ev in all_hydrated) and is_ambiguous_unscoped_metric_query(
                request.query, live_sources, all_matching_src_ids
            ):
                overall = VerificationDecision.CLARIFICATION_REQUIRED
                abstention = "ambiguous_unscoped_metric_query"
                clar_out = clar_out or "Please specify the document, entity, or time period for this metric."

        _accepted_eids: tuple[str, ...] = ()
        _claim_mappings: tuple[dict[str, Any], ...] = ()
        if sem_resp_outcome is not None and not sem_resp_outcome.error and (sem_resp_outcome.supported is True or sem_cleared_hints):
            _cks_acc = list(sem_resp_outcome.checks or ())
            _acc_list: list[str] = []
            _map_list: list[dict[str, Any]] = []
            for _ck in _cks_acc:
                if str(_ck.get("verdict", "")).lower() == "supported":
                    _sids = [str(e).strip() for e in (_ck.get("supporting_evidence_ids") or ()) if str(e).strip()]
                    _acc_list.extend(_sids)
                    _map_list.append({
                        "requirement_id": str(_ck.get("requirement_id", "")).strip(),
                        "verdict": "supported",
                        "supporting_evidence_ids": _sids,
                    })
            _accepted_eids = tuple(dict.fromkeys(_acc_list))
            _claim_mappings = tuple(_map_list)
        _req_tgt_pairs = tuple((rid, tgt) for rid, tgt in sorted(req_targets.items()))
        _accepted_set = set(_accepted_eids)
        verified_for_packet = (
            [i for i in primary_verified if (not _has_rel_warning(i)) or (i.evidence_id in _accepted_set)]
            if overall in {VerificationDecision.VERIFIED, VerificationDecision.VERIFIED_WITH_WARNINGS}
            else primary_verified
        )
        t_pkg = time.perf_counter()
        return build_evidence_packet(
            workspace_id=ws_id, pinned_generation=pinned_gen, live_generation=final_snap.generation,
            query=request.query, decision=overall, abstention_reason=abstention, clarification_prompt=clar_out,
            primary_verified=verified_for_packet, dependency_context=dep_items, structured_results=struct_results,
            inspection_only=insp_items, rejected_or_excluded=rej_items, requirement_verifications=req_verifications,
            contradictions=contradictions, warnings=global_warnings, token_budget=request.token_budget,
            recovery=rec_trace,
            telemetry=VerificationTelemetry(
                total_elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 3), auth_recheck_ms=auth_ms,
                evidence_check_ms=ev_ms, structured_check_ms=struct_ms, contradiction_check_ms=con_ms,
                recovery_ms=rec_ms, packet_build_ms=round((time.perf_counter() - t_pkg) * 1000.0, 3),
                semantic_provider_calls=sem_calls, input_tokens=sem_in, output_tokens=sem_out,
                prompt_injections_flagged=inj_count,
            ),
            semantic_provider_used=sem_used,
            semantic_cleared_hints=sem_cleared_hints,
            accepted_evidence_ids=_accepted_eids,
            verified_claim_mappings=_claim_mappings,
            requirement_targets=_req_tgt_pairs,
        )
