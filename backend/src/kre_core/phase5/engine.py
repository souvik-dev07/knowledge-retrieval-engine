"""Phase 5 Grounded Answer Engine reusing Phase 1-4 verification, routing, and structured execution."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Sequence

from src.kre_core.phase2 import (
    CommittedSnapshotReader,
    DatasetValueIndex,
    ScalarCalculationResult,
    bind_scalar_operand,
    execute_scalar_calculation,
)
from src.kre_core.phase3 import RegisteredDatasetEntry
from src.kre_core.phase3.scalar_planner import (
    ScalarCalcPlanProvider,
    ScalarCalcPlanRequest,
    detect_scalar_calc_intent,
)
from src.kre_core.phase4 import (
    Phase4VerificationRequest,
    Phase4VerifierEngine,
    SemanticVerifierProvider,
    VerificationDecision,
)
from src.kre_core.phase4.verifier import extract_document_subject_by_source, format_locator_label

from .bedrock_generator import parse_generator_output
from .citation_validator import (
    check_authoritative_values_preserved,
    check_magnitude_unit_consistency,
    format_deterministic_structured_answer,
    validate_answer_citations,
)
from src.kre_core.phase4.bounded_context import bounded_windows, priority_strength
from .contracts import (
    AnswerCitation,
    AnswerDeliveryState,
    AnswerGenerationRequest,
    AnswerGeneratorProvider,
    AnswerRequest,
    AnswerResponse,
    AnswerStatus,
    BoundedRecoveryConfig,
    BoundedRecoveryProvider,
    BoundedRecoveryRequest,
    SourceGuidanceEntry,
)
from .source_guidance import (
    build_source_guidance,
    collect_recovery_pages,
    format_source_guidance_text,
)

__all__ = ["Phase5AnswerEngine"]

_REQ_STOP = frozenset({
    "the", "and", "for", "with", "from", "what", "that", "this", "are", "was", "were",
    "how", "which", "who", "does", "did", "compare", "contrast", "different", "differently",
    "between", "into", "their", "its", "about", "explain", "describe", "method", "approach",
})
_UNAVAILABLE_CLAIM_RE = re.compile(
    r"\b(?:not\s+(?:explicitly\s+)?(?:mentioned|stated|provided|available|present|found|included)\s+in\s+(?:the\s+)?(?:provided\s+)?evidence"
    r"|no\s+information\s+(?:about|on|regarding)"
    r"|cannot\s+be\s+determined\s+from\s+(?:the\s+)?(?:provided\s+)?evidence)\b",
    re.IGNORECASE,
)


def _distinctive_tokens_by_req(pkt: Any) -> dict[str, set[str]]:
    tgt_map = {str(r): str(t) for r, t in (getattr(pkt, "requirement_targets", ()) or ()) if r and t}
    tok_sets = {
        rid: {t for t in re.findall(r"[a-z0-9][a-z0-9\-]{1,}", tgt.lower()) if t not in _REQ_STOP and len(t) >= 2}
        for rid, tgt in tgt_map.items()
    }
    shared = set.intersection(*tok_sets.values()) if len(tok_sets) >= 2 else set()
    return {rid: (ts - shared) or ts for rid, ts in tok_sets.items()}


def _build_generator_evidence_items(
    pkt: Any,
    *,
    doc_subjects: dict[str, str],
    max_input_tokens: int,
    window_fn: Callable[[str, set[str], int], str],
) -> tuple[tuple[dict[str, str], ...], str]:
    """Preserve all accepted verifier evidence and required support inside the generator token budget.

    Never blindly slices verified_evidence[:8]. Returns explicit overflow error if mandatory items
    cannot fit even at the minimum readable window size.
    """
    verified = list(pkt.verified_evidence)
    if not verified:
        return (), ""
    accepted_set = {str(e).strip() for e in (getattr(pkt, "accepted_evidence_ids", ()) or ()) if str(e).strip()}
    by_eid: dict[str, Any] = {}
    for item in verified:
        by_eid.setdefault(item.evidence_id, item)

    ordered: list[Any] = []
    mandatory_eids: set[str] = set()
    picked_eids: set[str] = set()

    # 1. All authoritative accepted evidence IDs from the semantic verifier (multi-item support).
    for item in verified:
        if item.evidence_id in accepted_set and item.evidence_id not in picked_eids:
            ordered.append(item)
            mandatory_eids.add(item.evidence_id)
            picked_eids.add(item.evidence_id)

    # 2. Ensure every supported requirement retains its best distinctive-token match.
    distinct = _distinctive_tokens_by_req(pkt)
    req_eids_map: dict[str, set[str]] = {}
    for rv in pkt.requirement_verifications:
        if rv.coverage_status == "supported":
            req_eids_map.setdefault(rv.requirement_id, set()).update(rv.verified_evidence_ids)
    for item in verified:
        for rid in item.requirement_ids:
            if rid in req_eids_map or any(rv.requirement_id == rid and rv.coverage_status == "supported" for rv in pkt.requirement_verifications):
                req_eids_map.setdefault(rid, set()).add(item.evidence_id)

    for rid in sorted(req_eids_map.keys()):
        if any(eid in picked_eids for eid in req_eids_map[rid]):
            continue
        cands = [by_eid[eid] for eid in req_eids_map[rid] if eid in by_eid]
        if not cands:
            continue
        dt = distinct.get(rid, set())
        best = max(
            cands,
            key=lambda i: (priority_strength(i,rid), sum(1 for t in dt if t in f"{' '.join(i.heading_path)} {i.text}".lower()), float(i.relevance_score)),
        )
        ordered.append(best)
        mandatory_eids.add(best.evidence_id)
        picked_eids.add(best.evidence_id)

    # Preserve mandatory support; fail closed instead of exceeding the 10-item
    # provider ceiling. Simple answers use 7 unless mandatory proof needs more.
    structured_count = sum(1 for x in getattr(pkt,"structured_results",()) if x.verified and x.direct_answer_eligible)
    hard_cap = max(0,10-structured_count)
    if len(mandatory_eids)>hard_cap:
        return (), f"generator_context_overflow_required_evidence:{len(mandatory_eids)}_items"
    target = 10 if len(pkt.requirement_verifications)>1 else 7
    max_items = min(hard_cap,max(len(mandatory_eids),target-structured_count))
    for item in verified:
        if len(ordered) >= max_items:
            break
        if item.evidence_id not in picked_eids:
            ordered.append(item)
            picked_eids.add(item.evidence_id)

    q_toks = {t for t in re.findall(r"[a-z0-9][a-z0-9\-]{1,}", pkt.query.lower()) if t not in _REQ_STOP and len(t) >= 2}
    # Reserve ~1,000 tokens for system prompt, JSON overhead, query, and structured summaries.
    avail_chars = max(200, (max_input_tokens - 1000) * 3)
    mandatory_items = [i for i in ordered if i.evidence_id in mandatory_eids]
    optional_items = [i for i in ordered if i.evidence_id not in mandatory_eids]
    # Include optional items only while every item retains a generous readable window (>= 1100 chars)
    # so low-relevance trailing chunks never clip primary/mandatory evidence in half.
    selected = list(mandatory_items)
    for opt in optional_items:
        if avail_chars // (len(selected) + 1) >= 1100:
            selected.append(opt)
        else:
            break
    per_snip = min(1400, avail_chars // max(1, len(selected)))
    if per_snip < 200 and mandatory_items:
        return (), f"generator_context_overflow_required_evidence:{len(mandatory_items)}_items"

    windows = bounded_windows(selected,q_toks,avail_chars,window_fn,max_ordinary_chars=1400)
    ev_items = tuple(
        {
            "evidence_id": item.evidence_id,
            "source_id": item.source_id,
            "document_subject": doc_subjects.get(item.source_id, ""),
            "locator_label": format_locator_label(item.locator),
            "page": str(item.locator.get("pdf_page_number") or item.locator.get("slide_number") or ""),
            "text": windows[item.evidence_id],
        }
        for item in selected
    )
    return ev_items, ""


def _validate_generated_answer_completeness(
    answer_text: str,
    pkt: Any,
    *,
    ev_items: Sequence[dict[str, str]],
    valid_cits: Sequence[Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Detect false 'missing evidence' denials and silently omitted verified requirements."""
    if not answer_text or not ev_items:
        return (), ()
    distinct = _distinctive_tokens_by_req(pkt)
    supported_rids = [
        rv.requirement_id for rv in pkt.requirement_verifications if rv.coverage_status == "supported"
    ]
    delivered_blob = " ".join(
        f"{e.get('document_subject', '')} {e.get('source_id', '')} {e.get('text', '')}" for e in ev_items
    ).lower()
    delivered_eids = {str(e.get("evidence_id", "")) for e in ev_items}
    cited_eids = {str(c.evidence_id) for c in valid_cits}
    ans_low = answer_text.lower()

    # Check A: answer claims a distinctive entity/term is absent from evidence even though delivered evidence contains it.
    false_missing: list[str] = []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer_text)
    all_distinct = set().union(*distinct.values()) if distinct else set()
    for sent in sentences:
        if not _UNAVAILABLE_CLAIM_RE.search(sent):
            continue
        s_low = sent.lower()
        for tok in sorted(all_distinct):
            if len(tok) < 3 or tok not in delivered_blob:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", s_low):
                if tok not in false_missing:
                    false_missing.append(tok)

    # Check B: multi-requirement answer omits an entire supported requirement (neither distinctive token nor citation).
    omitted_rids: list[str] = []
    if len(supported_rids) >= 2:
        # Prefer authoritative verifier claim mappings when present; otherwise only count citations
        # whose delivered evidence actually contains at least one distinctive token for that requirement.
        claim_eids_by_rid: dict[str, set[str]] = {}
        for cm in (getattr(pkt, "verified_claim_mappings", ()) or ()):
            if str(cm.get("verdict", "")).lower() == "supported":
                c_rid = str(cm.get("requirement_id", "")).strip()
                if c_rid:
                    claim_eids_by_rid.setdefault(c_rid, set()).update(
                        str(e).strip() for e in (cm.get("supporting_evidence_ids") or ()) if str(e).strip()
                    )
        ev_blob_by_eid = {
            str(e.get("evidence_id", "")): f"{e.get('document_subject', '')} {e.get('source_id', '')} {e.get('text', '')}".lower()
            for e in ev_items
        }
        for rid in supported_rids:
            dt = distinct.get(rid, set())
            if not dt:
                continue
            mentions_tok = any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", ans_low) for t in dt)
            if rid in claim_eids_by_rid:
                cites_req = bool((claim_eids_by_rid[rid] & delivered_eids) & cited_eids)
            else:
                cites_req = any(
                    any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", ev_blob_by_eid.get(cid, "")) for t in dt)
                    for cid in (cited_eids & delivered_eids)
                )
            if not mentions_tok and not cites_req:
                omitted_rids.append(rid)
    return tuple(false_missing), tuple(omitted_rids)


_DECISION_TO_STATUS: dict[VerificationDecision, AnswerStatus] = {
    VerificationDecision.CLARIFICATION_REQUIRED: AnswerStatus.CLARIFICATION_REQUIRED,
    VerificationDecision.AMBIGUOUS: AnswerStatus.CLARIFICATION_REQUIRED,
    VerificationDecision.CONTRADICTORY: AnswerStatus.CONTRADICTORY,
    VerificationDecision.UNSUPPORTED: AnswerStatus.UNSUPPORTED,
    VerificationDecision.UNAUTHORIZED: AnswerStatus.UNAUTHORIZED,
    VerificationDecision.STALE_SNAPSHOT: AnswerStatus.STALE_SNAPSHOT,
    VerificationDecision.INSUFFICIENT: AnswerStatus.ABSTAINED,
    VerificationDecision.QUARANTINED_ONLY: AnswerStatus.ABSTAINED,
}


class Phase5AnswerEngine:
    """Thin grounded answer orchestrator over Phase4VerifierEngine (zero duplicate retrieval)."""

    def __init__(
        self,
        reader_factory: Callable[[str], CommittedSnapshotReader],
        *,
        registered_datasets: Sequence[RegisteredDatasetEntry] = (),
        value_index: DatasetValueIndex | None = None,
        structured_planner: Any | None = None,
        semantic_verifier: SemanticVerifierProvider | None = None,
        answer_generator: AnswerGeneratorProvider | None = None,
        scalar_planner: ScalarCalcPlanProvider | None = None,
        verifier_engine: Phase4VerifierEngine | None = None,
        recovery_provider: BoundedRecoveryProvider | None = None,
        decision_orchestrator: Any | None = None,
    ) -> None:
        self._generator = answer_generator
        self._scalar_planner = scalar_planner
        self._recovery = recovery_provider
        self._decision_orchestrator = decision_orchestrator
        self._verifier = verifier_engine or Phase4VerifierEngine(
            reader_factory,
            registered_datasets=registered_datasets,
            value_index=value_index,
            structured_planner=structured_planner,
            semantic_verifier=semantic_verifier,
        )

    def _degrade_or_recover(
        self,
        request: AnswerRequest,
        pkt: Any,
        *,
        status: AnswerStatus,
        mode: str,
        p4_ms: float,
        t0: float,
        decision_trace: Any | None = None,
        skip_decision_hook: bool = False,
    ) -> AnswerResponse:
        # Never run guidance or recovery on auth, stale snapshot, unsupported, or confirmed contradictions.
        if status is AnswerStatus.CLARIFICATION_REQUIRED:
            msg = pkt.clarification_prompt or "Please clarify which document, entity, or period you mean."
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=status, answer_mode="clarification", delivery_mode="abstain",
                answer_text=msg, citations=(), decision=pkt.decision.value,
                abstention_reason=pkt.abstention_reason, clarification_prompt=pkt.clarification_prompt,
                warnings=pkt.warnings, invalid_citation_ids=(), ungrounded_numbers=(),
                packet=pkt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={"phase1_to_4_verify_ms": p4_ms},
                input_tokens=pkt.telemetry.input_tokens, output_tokens=pkt.telemetry.output_tokens,
                provider_calls=pkt.telemetry.semantic_provider_calls,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                delivery_state=AnswerDeliveryState.CLARIFICATION_REQUIRED,
                decision_trace=decision_trace,
            )
        if status in {AnswerStatus.UNAUTHORIZED, AnswerStatus.STALE_SNAPSHOT, AnswerStatus.UNSUPPORTED, AnswerStatus.CONTRADICTORY}:
            msg = f"Cannot answer reliably from authorized verified evidence ({pkt.abstention_reason or pkt.decision.value})."
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=status, answer_mode=mode, delivery_mode="abstain",
                answer_text=msg, citations=(), decision=pkt.decision.value,
                abstention_reason=pkt.abstention_reason, clarification_prompt=pkt.clarification_prompt,
                warnings=pkt.warnings, invalid_citation_ids=(), ungrounded_numbers=(),
                packet=pkt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={"phase1_to_4_verify_ms": p4_ms},
                input_tokens=pkt.telemetry.input_tokens, output_tokens=pkt.telemetry.output_tokens,
                provider_calls=pkt.telemetry.semantic_provider_calls,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                delivery_state=AnswerDeliveryState.INSUFFICIENT_EVIDENCE,
            )

        # Build authorized source guidance (0 LLM calls).
        guidance: tuple[SourceGuidanceEntry, ...] = ()
        live_sources: dict[str, dict[str, Any]] = {}
        reader: Any = None
        if request.enable_source_guidance or (request.enable_bounded_recovery and self._recovery is not None):
            try:
                reader = self._verifier._reader_factory(pkt.workspace_id)
                if reader is not None:
                    snap = reader.assert_active_and_authorized(source_ids=request.explicit_source_ids)
                    if snap.generation != pkt.pinned_generation:
                        return AnswerResponse(
                            workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=snap.generation,
                            query=pkt.query, status=AnswerStatus.STALE_SNAPSHOT, answer_mode="abstention", delivery_mode="abstain",
                            answer_text="Snapshot changed before source guidance could be built.",
                            citations=(), decision=pkt.decision.value, abstention_reason="stale_snapshot_before_guidance",
                            clarification_prompt="", warnings=pkt.warnings, invalid_citation_ids=(), ungrounded_numbers=(),
                            packet=pkt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                            stage_timings_ms={"phase1_to_4_verify_ms": p4_ms},
                            delivery_state=AnswerDeliveryState.INSUFFICIENT_EVIDENCE,
                        )
                    allowed_sids = set(request.explicit_source_ids) if request.explicit_source_ids is not None else None
                    for s in reader.list_sources():
                        sid = str(s.get("source_id", ""))
                        if sid and (allowed_sids is None or sid in allowed_sids):
                            live_sources[sid] = s
                    guidance = build_source_guidance(pkt, live_sources)
            except PermissionError:
                return AnswerResponse(
                    workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation="none",
                    query=pkt.query, status=AnswerStatus.UNAUTHORIZED, answer_mode="abstention", delivery_mode="abstain",
                    answer_text="Not authorized to access candidate sources.",
                    citations=(), decision=pkt.decision.value, abstention_reason="unauthorized_source_guidance",
                    clarification_prompt="", warnings=pkt.warnings, invalid_citation_ids=(), ungrounded_numbers=(),
                    packet=pkt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    stage_timings_ms={"phase1_to_4_verify_ms": p4_ms},
                    delivery_state=AnswerDeliveryState.INSUFFICIENT_EVIDENCE,
                )
            except Exception:
                guidance = ()

        # Optional LAYA typed decision hook (disabled by default; never runs on auth/stale/unsupported/contradiction).
        dec_trace: Any | None = decision_trace
        if not skip_decision_hook and self._decision_orchestrator is not None and live_sources:
            from src.kre_core.phase3.decision import DecisionRequest, DecisionSourceRef

            src_refs = tuple(
                DecisionSourceRef(
                    ref=f"s{idx}",
                    source_id=sid,
                    source_version=str(sm.get("source_version") or "v1"),
                    source_format=str(sm.get("source_format") or ""),
                    capabilities=("retrieve_narrative", "retrieve_exact", "execute_structured")
                    if str(sm.get("source_format") or "").lower() in {"csv", "xlsx", "xls"}
                    else ("retrieve_narrative", "retrieve_exact"),
                    title_hint=str(sm.get("title") or sid)[:100],
                )
                for idx, (sid, sm) in enumerate(sorted(live_sources.items())[:16], start=1)
            )
            _, dec_trace = self._decision_orchestrator.decide(
                DecisionRequest(
                    workspace_id=pkt.workspace_id,
                    pinned_generation=pkt.pinned_generation,
                    query=request.query,
                    unresolved_requirements=tuple(pkt.unmet_requirement_ids or ()),
                    authorized_sources=src_refs,
                    current_status=pkt.decision.value,
                    missing_requirements=tuple(pkt.unmet_requirement_ids or ()),
                    remaining_calls=1,
                    remaining_tokens=max(0, int(request.token_budget)),
                ),
                enabled_override=request.enable_laya,
                is_deterministic_fast_path=False,
                invocation_reason=pkt.abstention_reason or pkt.decision.value,
                coverage_before=f"verified={len(pkt.verified_evidence)},inspection={len(pkt.inspection_only_evidence)}",
            )

        # Optional single-shot bounded source recovery (explicitly opted in + injected provider).
        rec_warns = list(pkt.warnings)
        rec_calls = rec_in = rec_out = 0
        rec_cost = rec_ms = 0.0
        rec_used = False
        if request.enable_bounded_recovery and self._recovery is not None and guidance and reader is not None:
            rec_cfg = request.recovery_config or BoundedRecoveryConfig()
            pages, pngs = collect_recovery_pages(reader, guidance, live_sources, rec_cfg, query=request.query)
            if pages:
                rec_used = True
                tr = time.perf_counter()
                rec_resp = self._recovery.recover(BoundedRecoveryRequest(query=request.query, pages=pages, image_pngs=pngs, config=rec_cfg))
                rec_ms = round((time.perf_counter() - tr) * 1000.0, 3)
                rec_calls = max(0, int(rec_resp.attempts))
                rec_in = int(rec_resp.input_tokens)
                rec_out = int(rec_resp.output_tokens)
                rec_cost = float(rec_resp.cost_usd)

                # Post-recovery auth & pinned-generation recheck (fail closed on drift!).
                try:
                    post_snap = reader.assert_active_and_authorized(source_ids=request.explicit_source_ids)
                    if post_snap.generation != pkt.pinned_generation:
                        rec_warns.append("recovery_discarded_stale_snapshot")
                        rec_resp = None
                except Exception:
                    rec_warns.append("recovery_discarded_auth_recheck_failed")
                    rec_resp = None

                if rec_resp is not None and rec_resp.error:
                    rec_warns.append(f"bounded_recovery_error:{rec_resp.error}")
                elif rec_resp is not None and rec_resp.answer_text and rec_resp.cited_evidence_ids and rec_resp.verdict != "insufficient":
                    g_by_eid = {g.evidence_id: g for g in guidance}
                    page_trust_by_eid = {str(p.get("evidence_id", "")): str(p.get("trust_level", "uncertain")).lower() for p in pages}
                    cited_g = [g_by_eid[eid] for eid in rec_resp.cited_evidence_ids if eid in g_by_eid]
                    all_ver = bool(cited_g) and all(
                        g.trust_level == "verified" and page_trust_by_eid.get(g.evidence_id) == "verified"
                        for g in cited_g
                    )
                    cits_r = tuple(
                        AnswerCitation(
                            citation_id=f"rec_{g.evidence_id[:12]}",
                            evidence_id=g.evidence_id,
                            source_id=g.source_id,
                            source_version=g.source_version,
                            kind=g.kind,
                            locator={"label": g.locator_label, "page_or_slide": g.page_or_slide},
                            trust_level=g.trust_level,
                        )
                        for g in cited_g
                    )
                    if cited_g:
                        if rec_resp.warning:
                            rec_warns.append(f"recovery_warning:{rec_resp.warning}")
                        # Live ablation proved single-shot recovery models can return plausible wrong-page
                        # answers while self-reporting "verified_supported". Without an independent
                        # verifier or deterministic executor check, NEVER emit VERIFIED_ANSWER from recovery.
                        if rec_resp.verdict == "partial_support" and all_ver:
                            d_state = AnswerDeliveryState.PARTIAL_ANSWER
                            out_st = AnswerStatus.PARTIAL_ANSWER
                            out_dm = "partial_restricted"
                            out_txt = rec_resp.answer_text
                        else:
                            d_state = AnswerDeliveryState.UNVERIFIED_INTERPRETATION
                            out_st = AnswerStatus.PARTIAL_ANSWER
                            out_dm = "partial_restricted"
                            warn_note = rec_resp.warning or (
                                "Recovered without independent verification; confirm against the original page."
                            )
                            refs_str = "; ".join(f"{g.title} ({g.locator_label})" for g in cited_g)
                            out_txt = f"[Unverified interpretation — {warn_note}]\n{rec_resp.answer_text}\nSources inspected: {refs_str}"
                            rec_warns.append("unverified_interpretation_requires_manual_check")
                        return AnswerResponse(
                            workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                            query=pkt.query, status=out_st, answer_mode="bounded_recovery", delivery_mode=out_dm,
                            answer_text=out_txt, citations=cits_r, decision=pkt.decision.value,
                            abstention_reason="", clarification_prompt="",
                            warnings=tuple(dict.fromkeys(rec_warns)), invalid_citation_ids=(), ungrounded_numbers=(),
                            packet=pkt, model_id=rec_resp.model_id, prompt_version=rec_resp.prompt_version,
                            provider_calls=pkt.telemetry.semantic_provider_calls + rec_calls,
                            attempts=rec_calls, retries=rec_resp.retries,
                            input_tokens=pkt.telemetry.input_tokens + rec_in,
                            output_tokens=pkt.telemetry.output_tokens + rec_out,
                            semantic_calls=pkt.telemetry.semantic_provider_calls,
                            semantic_input_tokens=pkt.telemetry.input_tokens,
                            semantic_output_tokens=pkt.telemetry.output_tokens,
                            cost_usd=rec_cost, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                            stage_timings_ms={"phase1_to_4_verify_ms": p4_ms, "bounded_recovery_ms": rec_ms},
                            semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                            delivery_state=d_state, source_guidance=guidance,
                            recovery_used=True, recovery_calls=rec_calls,
                            recovery_input_tokens=rec_in, recovery_output_tokens=rec_out,
                            recovery_cost_usd=rec_cost, recovery_latency_ms=rec_ms,
                            decision_trace=dec_trace,
                        )

        if request.enable_source_guidance and guidance:
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=status, answer_mode="source_guidance", delivery_mode="abstain",
                answer_text=format_source_guidance_text(guidance, reason=pkt.abstention_reason or pkt.decision.value),
                citations=(), decision=pkt.decision.value,
                abstention_reason=pkt.abstention_reason, clarification_prompt=pkt.clarification_prompt,
                warnings=tuple(dict.fromkeys(rec_warns)), invalid_citation_ids=(), ungrounded_numbers=(),
                packet=pkt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={"phase1_to_4_verify_ms": p4_ms, **({"bounded_recovery_ms": rec_ms} if rec_used else {})},
                input_tokens=pkt.telemetry.input_tokens + rec_in,
                output_tokens=pkt.telemetry.output_tokens + rec_out,
                provider_calls=pkt.telemetry.semantic_provider_calls + rec_calls,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                cost_usd=rec_cost, delivery_state=AnswerDeliveryState.SOURCE_GUIDANCE,
                source_guidance=guidance, recovery_used=rec_used, recovery_calls=rec_calls,
                recovery_input_tokens=rec_in, recovery_output_tokens=rec_out,
                recovery_cost_usd=rec_cost, recovery_latency_ms=rec_ms,
                decision_trace=dec_trace,
            )

        msg = f"Cannot answer reliably from authorized verified evidence ({pkt.abstention_reason or pkt.decision.value})."
        return AnswerResponse(
            workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
            query=pkt.query, status=status, answer_mode=mode, delivery_mode="abstain",
            answer_text=msg, citations=(), decision=pkt.decision.value,
            abstention_reason=pkt.abstention_reason, clarification_prompt=pkt.clarification_prompt,
            warnings=tuple(dict.fromkeys(rec_warns)), invalid_citation_ids=(), ungrounded_numbers=(),
            packet=pkt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            stage_timings_ms={"phase1_to_4_verify_ms": p4_ms},
            input_tokens=pkt.telemetry.input_tokens + rec_in,
            output_tokens=pkt.telemetry.output_tokens + rec_out,
            provider_calls=pkt.telemetry.semantic_provider_calls + rec_calls,
            semantic_calls=pkt.telemetry.semantic_provider_calls,
            semantic_input_tokens=pkt.telemetry.input_tokens,
            semantic_output_tokens=pkt.telemetry.output_tokens,
            semantic_citation_support_checked=bool(pkt.semantic_provider_used),
            cost_usd=rec_cost, delivery_state=AnswerDeliveryState.INSUFFICIENT_EVIDENCE,
            recovery_used=rec_used, recovery_calls=rec_calls,
            recovery_input_tokens=rec_in, recovery_output_tokens=rec_out,
            recovery_cost_usd=rec_cost, recovery_latency_ms=rec_ms,
            decision_trace=dec_trace,
        )

    def _try_escalate_decision(
        self,
        request: AnswerRequest,
        pkt: Any,
    ) -> tuple[Any, Any | None]:
        """Bounded single-shot routing escalation when deterministic Phase 3/4 lacks full support.

        Never runs on auth, stale-snapshot, unsupported, contradictory, or clarification outcomes,
        never widens explicit_source_ids, and preserves the original packet unless verified support improves.
        """
        from dataclasses import replace as _dc_replace
        from src.kre_core.phase3.decision import DecisionActionKind, DecisionRequest, DecisionSourceRef

        blocked = {
            VerificationDecision.UNAUTHORIZED,
            VerificationDecision.STALE_SNAPSHOT,
            VerificationDecision.UNSUPPORTED,
            VerificationDecision.CONTRADICTORY,
            VerificationDecision.CLARIFICATION_REQUIRED,
        }
        if pkt.decision in blocked:
            return pkt, None
        needs_escalation = (not pkt.ready_for_phase5) or pkt.delivery_mode == "abstain" or bool(pkt.unmet_requirement_ids)
        if not needs_escalation:
            return pkt, None

        reader_factory = getattr(self._verifier, "_reader_factory", None)
        if reader_factory is None:
            return pkt, None
        try:
            reader = reader_factory(request.workspace_id)
            snap = reader.assert_active_and_authorized(source_ids=request.explicit_source_ids)
            if snap.generation != pkt.pinned_generation:
                return pkt, None
            allowed_sids = set(request.explicit_source_ids) if request.explicit_source_ids is not None else None
            live_sources: dict[str, dict[str, Any]] = {}
            for s in reader.list_sources():
                sid = str(s.get("source_id", ""))
                if sid and (allowed_sids is None or sid in allowed_sids):
                    live_sources[sid] = s
            pdf_table_sids = {
                str(r.get("source_id", ""))
                for r in reader.get_regions()
                if r.get("kind") == "table" and str(r.get("trust_level", "")).lower() == "verified"
            }
        except Exception:
            return pkt, None
        if not live_sources:
            return pkt, None

        ref_to_sid: dict[str, str] = {}
        src_refs_list: list[DecisionSourceRef] = []
        for idx, (sid, sm) in enumerate(sorted(live_sources.items())[:16], start=1):
            ref = f"s{idx}"
            ref_to_sid[ref] = sid
            fmt = str(sm.get("source_format") or "").lower()
            if fmt in {"csv", "xlsx", "xls"}:
                caps: tuple[str, ...] = ("execute_structured",)
            elif fmt == "pdf" and sid in pdf_table_sids:
                caps = ("retrieve_narrative", "retrieve_exact", "execute_structured")
            else:
                caps = ("retrieve_narrative", "retrieve_exact")
            src_refs_list.append(
                DecisionSourceRef(
                    ref=ref,
                    source_id=sid,
                    source_version=str(sm.get("source_version") or "v1"),
                    source_format=fmt,
                    capabilities=caps,
                    title_hint=str(sm.get("title") or sid)[:100],
                )
            )
        src_refs = tuple(src_refs_list)

        val, dec_trace = self._decision_orchestrator.decide(
            DecisionRequest(
                workspace_id=pkt.workspace_id,
                pinned_generation=pkt.pinned_generation,
                query=request.query,
                unresolved_requirements=tuple(pkt.unmet_requirement_ids or ()),
                authorized_sources=src_refs,
                current_status=pkt.decision.value,
                missing_requirements=tuple(pkt.unmet_requirement_ids or ()),
                remaining_calls=1,
                remaining_tokens=max(0, int(request.token_budget)),
            ),
            enabled_override=request.enable_laya,
            is_deterministic_fast_path=False,
            invocation_reason=pkt.abstention_reason or pkt.decision.value,
            coverage_before=f"verified={len(pkt.verified_evidence)},unmet={len(pkt.unmet_requirement_ids or ())}",
        )
        if not dec_trace.invoked or not val.accepted_actions:
            return pkt, dec_trace

        # Collect only validated, authorized target source IDs for bounded re-verification.
        target_kinds = {
            DecisionActionKind.EXECUTE_STRUCTURED,
            DecisionActionKind.RETRIEVE_EXACT,
            DecisionActionKind.RETRIEVE_NARRATIVE,
            DecisionActionKind.EXPAND_MISSING_EVIDENCE,
        }
        scoped_sids = tuple(
            dict.fromkeys(
                ref_to_sid[r]
                for act in val.accepted_actions
                if act.action in target_kinds
                for r in act.source_refs
                if r in ref_to_sid and (allowed_sids is None or ref_to_sid[r] in allowed_sids)
            )
        )
        if not scoped_sids:
            return pkt, dec_trace

        try:
            new_pkt = self._verifier.verify(
                Phase4VerificationRequest(
                    workspace_id=request.workspace_id,
                    query=request.query,
                    explicit_source_ids=scoped_sids,
                    top_k=request.top_k,
                    token_budget=request.token_budget,
                    fusion_policy=request.fusion_policy,
                    enable_graph_context=request.enable_graph_context,
                    selective_graph=request.selective_graph,
                    enable_recovery=True,
                    allow_llm_structured_planner=request.allow_llm_structured_planner,
                    enable_semantic_verifier=request.enable_semantic_verifier,
                    saved_query_vectors=request.saved_query_vectors,
                )
            )
        except Exception:
            return pkt, dec_trace

        # Never accept an escalation result that introduces hard blocks, drops baseline evidence,
        # bypasses semantic verification on a narrative upgrade, or fails to strictly improve support.
        if new_pkt.decision in {VerificationDecision.UNAUTHORIZED, VerificationDecision.STALE_SNAPSHOT, VerificationDecision.CONTRADICTORY}:
            return pkt, dec_trace
        orig_ev_keys = {(e.source_id, e.evidence_id) for e in pkt.verified_evidence}
        new_ev_keys = {(e.source_id, e.evidence_id) for e in new_pkt.verified_evidence}
        orig_sr_keys = {(sr.source_id, sr.dataset_id, sr.sheet_id) for sr in pkt.structured_results if sr.verified}
        new_sr_keys = {(sr.source_id, sr.dataset_id, sr.sheet_id) for sr in new_pkt.structured_results if sr.verified}
        if not orig_ev_keys.issubset(new_ev_keys) or not orig_sr_keys.issubset(new_sr_keys):
            return pkt, dec_trace
        orig_ready = bool(pkt.ready_for_phase5 and pkt.delivery_mode != "abstain")
        new_ready = bool(new_pkt.ready_for_phase5 and new_pkt.delivery_mode != "abstain")
        if not orig_ready and not new_ready:
            return pkt, dec_trace
        has_verified_struct_only = bool(new_pkt.structured_results) and all(sr.verified for sr in new_pkt.structured_results) and not new_pkt.verified_evidence
        if (
            not orig_ready
            and new_ready
            and request.enable_semantic_verifier
            and not has_verified_struct_only
            and not bool(getattr(new_pkt, "semantic_provider_used", False))
        ):
            return pkt, dec_trace
        orig_score = (
            1 if orig_ready else 0,
            -len(pkt.unmet_requirement_ids or ()),
            len(orig_sr_keys),
            len(orig_ev_keys),
        )
        new_score = (
            1 if new_ready else 0,
            -len(new_pkt.unmet_requirement_ids or ()),
            len(new_sr_keys),
            len(new_ev_keys),
        )
        if new_score > orig_score:
            updated_trace = _dc_replace(
                dec_trace,
                coverage_after=f"verified={len(new_pkt.verified_evidence)},unmet={len(new_pkt.unmet_requirement_ids or ())}",
                baseline_preserved=False,
            )
            return new_pkt, updated_trace
        return pkt, dec_trace

    def answer(self, request: AnswerRequest) -> AnswerResponse:
        t0 = time.perf_counter()
        pkt = self._verifier.verify(
            Phase4VerificationRequest(
                workspace_id=request.workspace_id,
                query=request.query,
                explicit_source_ids=request.explicit_source_ids,
                top_k=request.top_k,
                token_budget=request.token_budget,
                fusion_policy=request.fusion_policy,
                enable_graph_context=request.enable_graph_context,
                selective_graph=request.selective_graph,
                enable_recovery=request.enable_recovery,
                allow_llm_structured_planner=request.allow_llm_structured_planner,
                enable_semantic_verifier=request.enable_semantic_verifier,
                saved_query_vectors=request.saved_query_vectors,
            )
        )
        dec_trace: Any | None = None
        if self._decision_orchestrator is not None:
            pkt, dec_trace = self._try_escalate_decision(request, pkt)
        p4_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # 1. Fail-closed abstention / clarification / contradiction / auth gates + optional graceful degradation/recovery.
        if not pkt.ready_for_phase5 or pkt.delivery_mode == "abstain":
            status = _DECISION_TO_STATUS.get(pkt.decision, AnswerStatus.ABSTAINED)
            mode = "clarification" if status is AnswerStatus.CLARIFICATION_REQUIRED else "abstention"
            return self._degrade_or_recover(
                request, pkt, status=status, mode=mode, p4_ms=p4_ms, t0=t0,
                decision_trace=dec_trace, skip_decision_hook=(dec_trace is not None),
            )

        # 2. Direct validated structured results bypass answer-generation LLM calls completely!
        if pkt.structured_results and all(sr.verified and sr.direct_answer_eligible for sr in pkt.structured_results) and not pkt.verified_evidence:
            ans_txt, cits = format_deterministic_structured_answer(pkt)
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=AnswerStatus.ANSWERED, answer_mode="deterministic_structured",
                delivery_mode=pkt.delivery_mode, answer_text=ans_txt, citations=cits,
                decision=pkt.decision.value, abstention_reason="", clarification_prompt="",
                warnings=pkt.warnings, invalid_citation_ids=(), ungrounded_numbers=(),
                packet=pkt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={
                    "phase1_to_4_verify_ms": p4_ms,
                    "answer_generation_ms": 0.0,
                    "zero_llm_query": 1.0 if pkt.telemetry.semantic_provider_calls == 0 else 0.0,
                    "calculation_verified": 1.0,
                },
                input_tokens=pkt.telemetry.input_tokens, output_tokens=pkt.telemetry.output_tokens,
                provider_calls=pkt.telemetry.semantic_provider_calls,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                delivery_state=AnswerDeliveryState.VERIFIED_ANSWER,
                decision_trace=dec_trace,
            )

        # 2b. Verified narrative/table scalar calculation path (automatic NL JSON planner OR explicit typed plan).
        # The LLM describes operands and operation only; Python validates verbatim spans and computes Decimal result.
        scalar_req = request.scalar_calc_request
        scalar_plan_calls = scalar_plan_in = scalar_plan_out = 0
        scalar_plan_cost = 0.0
        scalar_plan_ms = 0.0
        if (
            scalar_req is None
            and request.allow_llm_scalar_planner
            and self._scalar_planner is not None
            and not pkt.structured_results
            and pkt.verified_evidence
            and detect_scalar_calc_intent(request.query)
        ):
            sc_items = tuple(
                {
                    "evidence_id": item.evidence_id,
                    "source_id": item.source_id,
                    "page": str(item.locator.get("pdf_page_number") or item.locator.get("slide_number") or ""),
                    "text": item.text[:1600],
                }
                for item in pkt.verified_evidence[:6]
            )
            tsp = time.perf_counter()
            sp_resp = self._scalar_planner.propose_scalar_plan(
                ScalarCalcPlanRequest(query=request.query, evidence_items=sc_items)
            )
            scalar_plan_ms = round((time.perf_counter() - tsp) * 1000.0, 3)
            scalar_plan_calls = max(1, int(sp_resp.attempts or 1))
            scalar_plan_in, scalar_plan_out, scalar_plan_cost = sp_resp.input_tokens, sp_resp.output_tokens, sp_resp.cost_usd
            if sp_resp.status != "plan" or sp_resp.plan is None:
                st_sc = AnswerStatus.CLARIFICATION_REQUIRED if sp_resp.status == "clarification_required" else AnswerStatus.ABSTAINED
                return AnswerResponse(
                    workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                    query=pkt.query, status=st_sc,
                    answer_mode="clarification" if st_sc is AnswerStatus.CLARIFICATION_REQUIRED else "abstention",
                    delivery_mode="abstain",
                    answer_text=f"Cannot compute reliably from verified evidence ({sp_resp.error or sp_resp.reason or sp_resp.status}).",
                    citations=(), decision=pkt.decision.value,
                    abstention_reason=f"scalar_planner_{sp_resp.status}:{sp_resp.error or sp_resp.reason}",
                    clarification_prompt=sp_resp.reason if st_sc is AnswerStatus.CLARIFICATION_REQUIRED else "",
                    warnings=pkt.warnings, invalid_citation_ids=(), ungrounded_numbers=(), packet=pkt,
                    model_id=sp_resp.model_id, prompt_version=sp_resp.prompt_version,
                    provider_calls=pkt.telemetry.semantic_provider_calls + scalar_plan_calls,
                    attempts=sp_resp.attempts, retries=sp_resp.retries,
                    input_tokens=pkt.telemetry.input_tokens + scalar_plan_in,
                    output_tokens=pkt.telemetry.output_tokens + scalar_plan_out,
                    semantic_calls=pkt.telemetry.semantic_provider_calls,
                    semantic_input_tokens=pkt.telemetry.input_tokens,
                    semantic_output_tokens=pkt.telemetry.output_tokens,
                    scalar_plan_calls=scalar_plan_calls,
                    scalar_plan_input_tokens=scalar_plan_in,
                    scalar_plan_output_tokens=scalar_plan_out,
                    semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                    cost_usd=scalar_plan_cost, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    stage_timings_ms={"phase1_to_4_verify_ms": p4_ms, "scalar_planning_ms": scalar_plan_ms, "answer_generation_ms": 0.0, "zero_llm_query": 0.0},
                )
            scalar_req = (sp_resp.plan, sp_resp.raw_bindings)

        if scalar_req is not None:
            sc_plan, raw_bindings = scalar_req
            ev_by_id = {item.evidence_id: item for item in pkt.verified_evidence if item.trust_level == "verified"}
            bound_ops = []
            bind_errors: list[str] = []
            for rb in raw_bindings:
                eid = str(rb.get("evidence_id", "")).strip()
                item = ev_by_id.get(eid)
                if item is None:
                    bind_errors.append(f"operand_evidence_not_in_verified_packet:{eid}")
                    continue
                b_op, b_err = bind_scalar_operand(
                    alias=str(rb.get("alias", "")),
                    raw_text_span=str(rb.get("raw_text_span", "")),
                    evidence_id=item.evidence_id,
                    source_id=item.source_id,
                    source_version=item.source_version,
                    evidence_text=item.text,
                    locator=item.locator,
                    trust_level=item.trust_level,
                    explicit_unit=rb.get("explicit_unit"),
                    role=rb.get("role"),
                )
                if b_err or b_op is None:
                    bind_errors.append(b_err or "operand_bind_failed")
                else:
                    bound_ops.append(b_op)
            if bind_errors:
                return AnswerResponse(
                    workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                    query=pkt.query, status=AnswerStatus.ABSTAINED, answer_mode="abstention", delivery_mode="abstain",
                    answer_text="Scalar calculation aborted because operands could not be bound to verified evidence.",
                    citations=(), decision=pkt.decision.value,
                    abstention_reason=f"scalar_operand_binding_failed:{';'.join(bind_errors[:3])}",
                    clarification_prompt="", warnings=pkt.warnings + tuple(bind_errors),
                    invalid_citation_ids=(), ungrounded_numbers=(), packet=pkt,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    stage_timings_ms={"phase1_to_4_verify_ms": p4_ms, "answer_generation_ms": 0.0, "zero_llm_query": 1.0 if pkt.telemetry.semantic_provider_calls == 0 else 0.0},
                    input_tokens=pkt.telemetry.input_tokens + scalar_plan_in, output_tokens=pkt.telemetry.output_tokens + scalar_plan_out,
                    provider_calls=pkt.telemetry.semantic_provider_calls + scalar_plan_calls,
                    semantic_calls=pkt.telemetry.semantic_provider_calls,
                    semantic_input_tokens=pkt.telemetry.input_tokens,
                    semantic_output_tokens=pkt.telemetry.output_tokens,
                    scalar_plan_calls=scalar_plan_calls,
                    scalar_plan_input_tokens=scalar_plan_in,
                    scalar_plan_output_tokens=scalar_plan_out,
                    semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                )
            sc_res: ScalarCalculationResult = execute_scalar_calculation(sc_plan, bound_ops)
            if sc_res.status != "COMPLETE":
                return AnswerResponse(
                    workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                    query=pkt.query, status=AnswerStatus.ABSTAINED, answer_mode="abstention", delivery_mode="abstain",
                    answer_text=f"Scalar calculation could not complete ({sc_res.error or ';'.join(sc_res.warnings)}).",
                    citations=(), decision=pkt.decision.value,
                    abstention_reason=sc_res.error or (sc_res.warnings[0] if sc_res.warnings else "scalar_calc_incomplete"),
                    clarification_prompt="", warnings=pkt.warnings + sc_res.warnings,
                    invalid_citation_ids=(), ungrounded_numbers=(), packet=pkt,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    stage_timings_ms={"phase1_to_4_verify_ms": p4_ms, "answer_generation_ms": 0.0, "zero_llm_query": 1.0 if pkt.telemetry.semantic_provider_calls == 0 else 0.0},
                    input_tokens=pkt.telemetry.input_tokens + scalar_plan_in, output_tokens=pkt.telemetry.output_tokens + scalar_plan_out,
                    provider_calls=pkt.telemetry.semantic_provider_calls + scalar_plan_calls,
                    semantic_calls=pkt.telemetry.semantic_provider_calls,
                    semantic_input_tokens=pkt.telemetry.input_tokens,
                    semantic_output_tokens=pkt.telemetry.output_tokens,
                    scalar_plan_calls=scalar_plan_calls,
                    scalar_plan_input_tokens=scalar_plan_in,
                    scalar_plan_output_tokens=scalar_plan_out,
                    semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                    scalar_calculations=(sc_res,),
                )
            from .contracts import AnswerCitation
            seen_sc_eids: set[str] = set()
            used_cits_list: list[AnswerCitation] = []
            for b in sc_res.operand_bindings:
                if b.evidence_id in seen_sc_eids:
                    continue
                seen_sc_eids.add(b.evidence_id)
                used_cits_list.append(
                    AnswerCitation(
                        citation_id=ev_by_id[b.evidence_id].citation_id,
                        evidence_id=b.evidence_id,
                        source_id=b.source_id,
                        source_version=b.source_version,
                        kind=ev_by_id[b.evidence_id].kind,
                        locator=dict(b.locator),
                        trust_level=b.trust_level,
                    )
                )
            used_cits = tuple(used_cits_list)
            cite_str = " ".join(f"[cite:{c.evidence_id}]" for c in used_cits)
            unit_sfx = f" {sc_res.unit}" if sc_res.unit else ""
            round_note = f" (rounded {sc_res.rounding_policy}, scale={sc_res.scale}, exact={sc_res.exact_value})" if sc_res.is_rounded else ""
            ans_sc = f"{sc_res.operation}={sc_res.formatted_value}{unit_sfx}{round_note} {cite_str}".strip()
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=AnswerStatus.ANSWERED, answer_mode="deterministic_structured",
                delivery_mode=pkt.delivery_mode, answer_text=ans_sc, citations=used_cits,
                decision=pkt.decision.value, abstention_reason="", clarification_prompt="",
                warnings=pkt.warnings + sc_res.warnings, invalid_citation_ids=(), ungrounded_numbers=(),
                packet=pkt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={
                    "phase1_to_4_verify_ms": p4_ms,
                    "scalar_planning_ms": scalar_plan_ms,
                    "answer_generation_ms": 0.0,
                    "zero_llm_query": 1.0 if (pkt.telemetry.semantic_provider_calls + scalar_plan_calls) == 0 else 0.0,
                    "calculation_verified": 1.0,
                },
                input_tokens=pkt.telemetry.input_tokens + scalar_plan_in,
                output_tokens=pkt.telemetry.output_tokens + scalar_plan_out,
                provider_calls=pkt.telemetry.semantic_provider_calls + scalar_plan_calls,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                scalar_plan_calls=scalar_plan_calls,
                scalar_plan_input_tokens=scalar_plan_in,
                scalar_plan_output_tokens=scalar_plan_out,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                cost_usd=scalar_plan_cost,
                scalar_calculations=(sc_res,),
                delivery_state=AnswerDeliveryState.VERIFIED_ANSWER,
            )

        # 3. Grounded narrative generation (disabled unless caller explicitly enables + injects provider).
        if not request.enable_answer_generation or self._generator is None:
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=AnswerStatus.PARTIAL_ANSWER if pkt.delivery_mode == "partial_restricted" else AnswerStatus.ABSTAINED,
                answer_mode="abstention", delivery_mode=pkt.delivery_mode,
                answer_text="Answer generation disabled; verified evidence packet is ready for synthesis.",
                citations=(), decision=pkt.decision.value,
                abstention_reason="answer_generation_disabled", clarification_prompt="",
                warnings=pkt.warnings, invalid_citation_ids=(), ungrounded_numbers=(),
                packet=pkt, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={"phase1_to_4_verify_ms": p4_ms},
                input_tokens=pkt.telemetry.input_tokens, output_tokens=pkt.telemetry.output_tokens,
                provider_calls=pkt.telemetry.semantic_provider_calls,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
            )

        doc_subjects: dict[str, str] = {}
        try:
            _rdr = self._verifier._reader_factory(pkt.workspace_id)
            _live_srcs = {str(s["source_id"]): s for s in _rdr.list_sources()}
            doc_subjects = extract_document_subject_by_source(_rdr.get_regions(), _live_srcs)
        except Exception:
            doc_subjects = {}
        from src.kre_core.phase4.verifier import _extract_relevant_window
        ev_items, gen_overflow_err = _build_generator_evidence_items(
            pkt,
            doc_subjects=doc_subjects,
            max_input_tokens=3600,
            window_fn=_extract_relevant_window,
        )
        if gen_overflow_err:
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=AnswerStatus.ABSTAINED, answer_mode="abstention", delivery_mode="abstain",
                answer_text="Cannot answer reliably because mandatory verified evidence exceeds generation context budget.",
                citations=(), decision=pkt.decision.value,
                abstention_reason=gen_overflow_err, clarification_prompt="",
                warnings=tuple(dict.fromkeys(list(pkt.warnings) + [gen_overflow_err])),
                invalid_citation_ids=(), ungrounded_numbers=(), packet=pkt,
                provider_calls=pkt.telemetry.semantic_provider_calls,
                input_tokens=pkt.telemetry.input_tokens + scalar_plan_in,
                output_tokens=pkt.telemetry.output_tokens + scalar_plan_out,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                scalar_plan_calls=scalar_plan_calls,
                scalar_plan_input_tokens=scalar_plan_in,
                scalar_plan_output_tokens=scalar_plan_out,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={"phase1_to_4_verify_ms": p4_ms, "answer_generation_ms": 0.0, "zero_llm_query": 0.0},
            )
        struct_sums = tuple(
            {
                "evidence_id": f"{sr.dataset_id}:{sr.sheet_id}",
                "source_id": sr.source_id,
                "computed_values": sr.computed_values,
                "rows_preview": list(sr.rows[:5]),
                "units": sr.units,
            }
            for sr in pkt.structured_results
            if sr.verified and sr.direct_answer_eligible
        )
        tg = time.perf_counter()
        gen_resp = self._generator.generate(
            AnswerGenerationRequest(
                query=request.query,
                evidence_items=ev_items,
                structured_summaries=struct_sums,
                delivery_mode=pkt.delivery_mode,
                restriction_warnings=pkt.warnings,
                max_output_tokens=request.max_output_tokens,
            )
        )
        gen_ms = round((time.perf_counter() - tg) * 1000.0, 3)

        if gen_resp.error:
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=AnswerStatus.ERROR, answer_mode="error", delivery_mode="abstain",
                answer_text="", citations=(), decision=pkt.decision.value,
                abstention_reason=f"answer_generation_error:{gen_resp.error}", clarification_prompt="",
                warnings=pkt.warnings, invalid_citation_ids=(), ungrounded_numbers=(),
                packet=pkt, model_id=gen_resp.model_id, prompt_version=gen_resp.prompt_version,
                provider_calls=pkt.telemetry.semantic_provider_calls + max(1, gen_resp.attempts),
                attempts=gen_resp.attempts, retries=gen_resp.retries,
                input_tokens=pkt.telemetry.input_tokens + gen_resp.input_tokens,
                output_tokens=pkt.telemetry.output_tokens + gen_resp.output_tokens,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                scalar_plan_calls=scalar_plan_calls,
                scalar_plan_input_tokens=scalar_plan_in,
                scalar_plan_output_tokens=scalar_plan_out,
                generation_calls=max(1, gen_resp.attempts),
                generation_input_tokens=gen_resp.input_tokens,
                generation_output_tokens=gen_resp.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                cost_usd=gen_resp.cost_usd, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={
                "phase1_to_4_verify_ms": p4_ms,
                "answer_generation_ms": gen_ms,
                "zero_llm_query": 0.0,
                "narrative_arithmetic_fallback": 1.0 if any("structured_route_unmatched_fell_back_to_lexical" in w for w in pkt.warnings) else 0.0,
            },
                error=gen_resp.error,
            )

        if re.sub(r"[^A-Z_]", "", gen_resp.answer_text.strip().upper()) == "INSUFFICIENT_EVIDENCE":
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=AnswerStatus.ABSTAINED, answer_mode="abstention", delivery_mode="abstain",
                answer_text="Insufficient verified evidence to answer this question.", citations=(),
                decision=pkt.decision.value, abstention_reason="generator_reported_insufficient_evidence",
                clarification_prompt="", warnings=pkt.warnings, invalid_citation_ids=(), ungrounded_numbers=(),
                packet=pkt, model_id=gen_resp.model_id, prompt_version=gen_resp.prompt_version,
                provider_calls=pkt.telemetry.semantic_provider_calls + max(1, gen_resp.attempts),
                attempts=gen_resp.attempts, retries=gen_resp.retries,
                input_tokens=pkt.telemetry.input_tokens + gen_resp.input_tokens,
                output_tokens=pkt.telemetry.output_tokens + gen_resp.output_tokens,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                scalar_plan_calls=scalar_plan_calls,
                scalar_plan_input_tokens=scalar_plan_in,
                scalar_plan_output_tokens=scalar_plan_out,
                generation_calls=max(1, gen_resp.attempts),
                generation_input_tokens=gen_resp.input_tokens,
                generation_output_tokens=gen_resp.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                cost_usd=gen_resp.cost_usd, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={
                "phase1_to_4_verify_ms": p4_ms,
                "answer_generation_ms": gen_ms,
                "zero_llm_query": 0.0,
                "narrative_arithmetic_fallback": 1.0 if any("structured_route_unmatched_fell_back_to_lexical" in w for w in pkt.warnings) else 0.0,
            },
            )

        cleaned_gen_text, parse_err = parse_generator_output(gen_resp.answer_text)
        if parse_err:
            warns_p = tuple(dict.fromkeys(list(pkt.warnings) + [parse_err]))
            det_text, det_cits = format_deterministic_structured_answer(pkt)
            if det_text and det_cits:
                return AnswerResponse(
                    workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                    query=pkt.query, status=AnswerStatus.PARTIAL_ANSWER, answer_mode="deterministic_structured",
                    delivery_mode="partial_restricted",
                    answer_text=f"{det_text}\n(Narrative portion withheld because provider returned malformed output.)",
                    citations=det_cits, decision=pkt.decision.value,
                    abstention_reason=parse_err, clarification_prompt="",
                    warnings=warns_p, invalid_citation_ids=(), ungrounded_numbers=(), packet=pkt,
                    model_id=gen_resp.model_id, prompt_version=gen_resp.prompt_version,
                    provider_calls=pkt.telemetry.semantic_provider_calls + max(1, gen_resp.attempts),
                    attempts=gen_resp.attempts, retries=gen_resp.retries,
                    input_tokens=pkt.telemetry.input_tokens + scalar_plan_in + gen_resp.input_tokens,
                    output_tokens=pkt.telemetry.output_tokens + scalar_plan_out + gen_resp.output_tokens,
                    semantic_calls=pkt.telemetry.semantic_provider_calls,
                    semantic_input_tokens=pkt.telemetry.input_tokens,
                    semantic_output_tokens=pkt.telemetry.output_tokens,
                    scalar_plan_calls=scalar_plan_calls,
                    scalar_plan_input_tokens=scalar_plan_in,
                    scalar_plan_output_tokens=scalar_plan_out,
                    generation_calls=max(1, gen_resp.attempts),
                    generation_input_tokens=gen_resp.input_tokens,
                    generation_output_tokens=gen_resp.output_tokens,
                    semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                    cost_usd=gen_resp.cost_usd, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    stage_timings_ms={"phase1_to_4_verify_ms": p4_ms, "answer_generation_ms": gen_ms, "zero_llm_query": 0.0},
                )
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=AnswerStatus.ABSTAINED, answer_mode="abstention", delivery_mode="abstain",
                answer_text="Generated response violated the plain-prose answer contract.",
                citations=(), decision=pkt.decision.value,
                abstention_reason=parse_err, clarification_prompt="",
                warnings=warns_p, invalid_citation_ids=(), ungrounded_numbers=(), packet=pkt,
                model_id=gen_resp.model_id, prompt_version=gen_resp.prompt_version,
                provider_calls=pkt.telemetry.semantic_provider_calls + max(1, gen_resp.attempts),
                attempts=gen_resp.attempts, retries=gen_resp.retries,
                input_tokens=pkt.telemetry.input_tokens + scalar_plan_in + gen_resp.input_tokens,
                output_tokens=pkt.telemetry.output_tokens + scalar_plan_out + gen_resp.output_tokens,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                scalar_plan_calls=scalar_plan_calls,
                scalar_plan_input_tokens=scalar_plan_in,
                scalar_plan_output_tokens=scalar_plan_out,
                generation_calls=max(1, gen_resp.attempts),
                generation_input_tokens=gen_resp.input_tokens,
                generation_output_tokens=gen_resp.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                cost_usd=gen_resp.cost_usd, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={"phase1_to_4_verify_ms": p4_ms, "answer_generation_ms": gen_ms, "zero_llm_query": 0.0},
            )

        valid_cits, invalid_ids, ungrounded_nums = validate_answer_citations(cleaned_gen_text, pkt)
        auth_mismatches = check_authoritative_values_preserved(cleaned_gen_text, pkt)
        mag_unit_issues = check_magnitude_unit_consistency(cleaned_gen_text, pkt)
        false_missing_toks, omitted_rids = _validate_generated_answer_completeness(
            cleaned_gen_text, pkt, ev_items=ev_items, valid_cits=valid_cits,
        )
        warns = list(pkt.warnings)
        answer_text_out = cleaned_gen_text
        if mag_unit_issues:
            warns.extend(mag_unit_issues)
        # If the model answered all verified requirements with valid citations and authoritative values
        # preserved, remove a contradictory trailing INSUFFICIENT_EVIDENCE sentinel line (never strip
        # when any requirement is omitted, unverified, or mismatched).
        _trailing_sentinel_re = re.compile(r"(?:\n+\s*INSUFFICIENT_EVIDENCE\b[^\n]*)+$", re.IGNORECASE)
        if (
            valid_cits
            and not auth_mismatches
            and not false_missing_toks
            and not omitted_rids
            and _trailing_sentinel_re.search(answer_text_out.strip())
        ):
            cleaned_tail = _trailing_sentinel_re.sub("", answer_text_out.strip()).strip()
            if cleaned_tail:
                answer_text_out = cleaned_tail
                warns.append("generator_trailing_sentinel_removed")
        if invalid_ids:
            warns.append(f"invalid_citations_rejected:{','.join(invalid_ids[:5])}")
        if ungrounded_nums:
            warns.append(f"ungrounded_numbers_flagged:{','.join(ungrounded_nums[:5])}")
        if auth_mismatches:
            warns.append(f"authoritative_value_mismatch:{','.join(auth_mismatches[:5])}")
        if false_missing_toks:
            warns.append(f"generator_false_missing_evidence:{','.join(false_missing_toks[:3])}")
        if omitted_rids:
            warns.append(f"generator_omitted_requirement:{','.join(omitted_rids[:4])}")

        # Fail closed on rejected LLM prose, but preserve any verified Python-computed
        # deterministic structured results so mixed queries never lose authoritative values.
        if false_missing_toks or auth_mismatches:
            reject_reason = (
                f"post_generation_false_missing_evidence:{','.join(false_missing_toks[:3])}"
                if false_missing_toks
                else f"post_generation_authoritative_value_mismatch:{','.join(auth_mismatches[:3])}"
            )
            det_text, det_cits = format_deterministic_structured_answer(pkt)
            if det_text and det_cits:
                warns.append(f"generator_rejected_preserved_deterministic:{reject_reason}")
                return AnswerResponse(
                    workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                    query=pkt.query, status=AnswerStatus.PARTIAL_ANSWER, answer_mode="deterministic_structured",
                    delivery_mode="partial_restricted",
                    answer_text=f"{det_text}\n(Narrative portion withheld because generated prose failed verification.)",
                    citations=det_cits, decision=pkt.decision.value,
                    abstention_reason=reject_reason, clarification_prompt="",
                    warnings=tuple(dict.fromkeys(warns)),
                    invalid_citation_ids=invalid_ids, ungrounded_numbers=ungrounded_nums, packet=pkt,
                    model_id=gen_resp.model_id, prompt_version=gen_resp.prompt_version,
                    provider_calls=pkt.telemetry.semantic_provider_calls + max(1, gen_resp.attempts),
                    attempts=gen_resp.attempts, retries=gen_resp.retries,
                    input_tokens=pkt.telemetry.input_tokens + scalar_plan_in + gen_resp.input_tokens,
                    output_tokens=pkt.telemetry.output_tokens + scalar_plan_out + gen_resp.output_tokens,
                    semantic_calls=pkt.telemetry.semantic_provider_calls,
                    semantic_input_tokens=pkt.telemetry.input_tokens,
                    semantic_output_tokens=pkt.telemetry.output_tokens,
                    scalar_plan_calls=scalar_plan_calls,
                    scalar_plan_input_tokens=scalar_plan_in,
                    scalar_plan_output_tokens=scalar_plan_out,
                    generation_calls=max(1, gen_resp.attempts),
                    generation_input_tokens=gen_resp.input_tokens,
                    generation_output_tokens=gen_resp.output_tokens,
                    semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                    cost_usd=gen_resp.cost_usd, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    stage_timings_ms={"phase1_to_4_verify_ms": p4_ms, "answer_generation_ms": gen_ms, "zero_llm_query": 0.0},
                    delivery_state=AnswerDeliveryState.PARTIAL_ANSWER,
                )
            fail_text = (
                "Generated answer contradicted verified evidence availability."
                if false_missing_toks
                else "Generated answer failed authoritative calculation preservation check."
            )
            fail_timings = (
                {"phase1_to_4_verify_ms": p4_ms, "answer_generation_ms": gen_ms, "zero_llm_query": 0.0}
                if false_missing_toks
                else {"phase1_to_4_verify_ms": p4_ms, "answer_generation_ms": gen_ms, "narrative_arithmetic_fallback": 1.0}
            )
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=AnswerStatus.ABSTAINED, answer_mode="abstention", delivery_mode="abstain",
                answer_text=fail_text,
                citations=(), decision=pkt.decision.value,
                abstention_reason=reject_reason,
                clarification_prompt="", warnings=tuple(dict.fromkeys(warns)),
                invalid_citation_ids=invalid_ids, ungrounded_numbers=ungrounded_nums, packet=pkt,
                model_id=gen_resp.model_id, prompt_version=gen_resp.prompt_version,
                provider_calls=pkt.telemetry.semantic_provider_calls + max(1, gen_resp.attempts),
                attempts=gen_resp.attempts, retries=gen_resp.retries,
                input_tokens=pkt.telemetry.input_tokens + scalar_plan_in + gen_resp.input_tokens,
                output_tokens=pkt.telemetry.output_tokens + scalar_plan_out + gen_resp.output_tokens,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                scalar_plan_calls=scalar_plan_calls,
                scalar_plan_input_tokens=scalar_plan_in,
                scalar_plan_output_tokens=scalar_plan_out,
                generation_calls=max(1, gen_resp.attempts),
                generation_input_tokens=gen_resp.input_tokens,
                generation_output_tokens=gen_resp.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                cost_usd=gen_resp.cost_usd, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms=fail_timings,
            )

        # Fail closed if the generated answer emitted zero valid citations or cited disallowed IDs exclusively.
        if not valid_cits and invalid_ids:
            return AnswerResponse(
                workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
                query=pkt.query, status=AnswerStatus.ABSTAINED, answer_mode="abstention", delivery_mode="abstain",
                answer_text="Generated answer failed citation validation against verified evidence.",
                citations=(), decision=pkt.decision.value,
                abstention_reason="post_generation_citation_validation_failed", clarification_prompt="",
                warnings=tuple(dict.fromkeys(warns)), invalid_citation_ids=invalid_ids,
                ungrounded_numbers=ungrounded_nums, packet=pkt,
                model_id=gen_resp.model_id, prompt_version=gen_resp.prompt_version,
                provider_calls=pkt.telemetry.semantic_provider_calls + max(1, gen_resp.attempts),
                attempts=gen_resp.attempts, retries=gen_resp.retries,
                input_tokens=pkt.telemetry.input_tokens + gen_resp.input_tokens,
                output_tokens=pkt.telemetry.output_tokens + gen_resp.output_tokens,
                semantic_calls=pkt.telemetry.semantic_provider_calls,
                semantic_input_tokens=pkt.telemetry.input_tokens,
                semantic_output_tokens=pkt.telemetry.output_tokens,
                scalar_plan_calls=scalar_plan_calls,
                scalar_plan_input_tokens=scalar_plan_in,
                scalar_plan_output_tokens=scalar_plan_out,
                generation_calls=max(1, gen_resp.attempts),
                generation_input_tokens=gen_resp.input_tokens,
                generation_output_tokens=gen_resp.output_tokens,
                semantic_citation_support_checked=bool(pkt.semantic_provider_used),
                cost_usd=gen_resp.cost_usd, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                stage_timings_ms={
                "phase1_to_4_verify_ms": p4_ms,
                "answer_generation_ms": gen_ms,
                "zero_llm_query": 0.0,
                "narrative_arithmetic_fallback": 1.0 if any("structured_route_unmatched_fell_back_to_lexical" in w for w in pkt.warnings) else 0.0,
            },
            )

        final_status = AnswerStatus.PARTIAL_ANSWER if (pkt.delivery_mode == "partial_restricted" or invalid_ids or ungrounded_nums or mag_unit_issues or omitted_rids) else AnswerStatus.ANSWERED
        partial_guidance: tuple[SourceGuidanceEntry, ...] = ()
        if final_status is AnswerStatus.PARTIAL_ANSWER and request.enable_source_guidance:
            try:
                _prdr = self._verifier._reader_factory(pkt.workspace_id)
                if _prdr is not None:
                    _allow = set(request.explicit_source_ids) if request.explicit_source_ids is not None else None
                    _psrcs = {
                        str(s.get("source_id", "")): s
                        for s in _prdr.list_sources()
                        if s.get("source_id") and (_allow is None or str(s.get("source_id")) in _allow)
                    }
                    partial_guidance = build_source_guidance(pkt, _psrcs)
            except Exception:
                partial_guidance = ()

        return AnswerResponse(
            workspace_id=pkt.workspace_id, pinned_generation=pkt.pinned_generation, live_generation=pkt.live_generation,
            query=pkt.query, status=final_status, answer_mode="grounded_narrative",
            delivery_mode=pkt.delivery_mode, answer_text=answer_text_out,
            citations=valid_cits, decision=pkt.decision.value, abstention_reason="",
            clarification_prompt="", warnings=tuple(dict.fromkeys(warns)),
            invalid_citation_ids=invalid_ids, ungrounded_numbers=ungrounded_nums,
            packet=pkt, model_id=gen_resp.model_id, prompt_version=gen_resp.prompt_version,
            provider_calls=pkt.telemetry.semantic_provider_calls + max(1, gen_resp.attempts),
            attempts=gen_resp.attempts, retries=gen_resp.retries,
            input_tokens=pkt.telemetry.input_tokens + scalar_plan_in + gen_resp.input_tokens,
            output_tokens=pkt.telemetry.output_tokens + scalar_plan_out + gen_resp.output_tokens,
            semantic_calls=pkt.telemetry.semantic_provider_calls,
            semantic_input_tokens=pkt.telemetry.input_tokens,
            semantic_output_tokens=pkt.telemetry.output_tokens,
            scalar_plan_calls=scalar_plan_calls,
            scalar_plan_input_tokens=scalar_plan_in,
            scalar_plan_output_tokens=scalar_plan_out,
            generation_calls=max(1, gen_resp.attempts),
            generation_input_tokens=gen_resp.input_tokens,
            generation_output_tokens=gen_resp.output_tokens,
            semantic_citation_support_checked=bool(pkt.semantic_provider_used),
            cost_usd=gen_resp.cost_usd, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            stage_timings_ms={
                "phase1_to_4_verify_ms": p4_ms,
                "answer_generation_ms": gen_ms,
                "zero_llm_query": 0.0,
                "narrative_arithmetic_fallback": 1.0 if any("structured_route_unmatched_fell_back_to_lexical" in w for w in pkt.warnings) else 0.0,
            },
            delivery_state=AnswerDeliveryState.PARTIAL_ANSWER if final_status is AnswerStatus.PARTIAL_ANSWER else AnswerDeliveryState.VERIFIED_ANSWER,
            source_guidance=partial_guidance,
            decision_trace=dec_trace,
        )
