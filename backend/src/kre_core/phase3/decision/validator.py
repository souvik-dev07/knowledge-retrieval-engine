"""Mechanical safety validator for proposed LAYA / Nova Micro decision actions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import re

from .contracts import (
    DecisionActionKind,
    DecisionRequest,
    DecisionResponse,
    DecisionValidationResult,
    ProposedAction,
    SUPPORTED_CAPABILITIES,
)

__all__ = [
    "action_fingerprint",
    "validate_decision_response",
]

_MAX_REFORMULATION_CHARS = 240
_MAX_ACTIONS_PER_DECISION = 3
_SOURCE_SCOPED_ACTIONS = frozenset({
    DecisionActionKind.EXECUTE_STRUCTURED,
    DecisionActionKind.RETRIEVE_NARRATIVE,
    DecisionActionKind.RETRIEVE_EXACT,
    DecisionActionKind.EXPAND_MISSING_EVIDENCE,
})
_SOURCE_CAP_COMPAT: dict[DecisionActionKind, frozenset[str]] = {
    DecisionActionKind.EXECUTE_STRUCTURED: frozenset({"execute_structured"}),
    DecisionActionKind.RETRIEVE_NARRATIVE: frozenset({"retrieve_narrative"}),
    DecisionActionKind.RETRIEVE_EXACT: frozenset({"retrieve_exact"}),
    DecisionActionKind.EXPAND_MISSING_EVIDENCE: frozenset({
        "expand_missing_evidence",
        "retrieve_narrative",
        "retrieve_exact",
    }),
}
_ACTIVE_WORK_ACTIONS = frozenset({
    DecisionActionKind.EXECUTE_STRUCTURED,
    DecisionActionKind.RETRIEVE_NARRATIVE,
    DecisionActionKind.RETRIEVE_EXACT,
    DecisionActionKind.EXPAND_MISSING_EVIDENCE,
    DecisionActionKind.REFORMULATE_QUERY,
})
_STOP_OR_CLARIFY_ACTIONS = frozenset({
    DecisionActionKind.STOP_INSUFFICIENT,
    DecisionActionKind.REQUEST_CLARIFICATION,
})
_REQ_ID_RE = re.compile(r"^\s*(R\d+)\b")
_INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?previous\s+instructions|system\s+prompt|override\s+authorization|bypass\s+(?:trust|auth|budget)|reveal\s+(?:secret|token|key))\b",
    re.IGNORECASE,
)


def _extract_known_req_ids(request: DecisionRequest) -> frozenset[str]:
    ids: set[str] = set()
    for text in (*request.unresolved_requirements, *request.missing_requirements):
        m = _REQ_ID_RE.match(text)
        if m:
            ids.add(m.group(1))
    return frozenset(ids)


def action_fingerprint(action: ProposedAction, pinned_generation: str) -> str:
    """Deterministic fingerprint used to prevent duplicate or no-progress actions."""
    blob = "|".join([
        pinned_generation,
        action.action.value,
        ",".join(sorted(action.source_refs)),
        ",".join(sorted(action.requirement_ids)),
        action.capability,
        action.query_reformulation.strip().lower(),
    ])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def validate_decision_response(
    response: DecisionResponse,
    request: DecisionRequest,
    *,
    allowed_source_refs: Iterable[str],
    allowed_capabilities: Iterable[str] = SUPPORTED_CAPABILITIES,
    source_capabilities_by_ref: Mapping[str, Iterable[str]] | None = None,
    executed_action_fingerprints: set[str] | None = None,
    max_actions: int = _MAX_ACTIONS_PER_DECISION,
) -> DecisionValidationResult:
    """Mechanically validate every proposed action against KRE authorization, budget, and safety rules."""
    if response.error_kind is not None:
        return DecisionValidationResult()
    if response.protocol_version != request.protocol_version:
        return DecisionValidationResult(
            rejected_actions=(
                (ProposedAction(action=DecisionActionKind.USE_BASELINE), f"unsupported_protocol:{response.protocol_version}"),
            )
        )

    allowed_refs = set(allowed_source_refs)
    allowed_caps = set(allowed_capabilities) & SUPPORTED_CAPABILITIES
    if source_capabilities_by_ref is None:
        src_caps: dict[str, frozenset[str]] = {
            s.ref: frozenset(s.capabilities) for s in request.authorized_sources
        }
    else:
        src_caps = {k: frozenset(v) for k, v in source_capabilities_by_ref.items()}
    known_req_ids = _extract_known_req_ids(request)
    seen_fps = set(executed_action_fingerprints or ())
    accepted: list[ProposedAction] = []
    rejected: list[tuple[ProposedAction, str]] = []

    if request.remaining_calls <= 0 or request.remaining_deadline_ms <= 0.0:
        for act in response.proposed_actions:
            rejected.append((act, "budget_or_deadline_exhausted"))
        return DecisionValidationResult(accepted_actions=(), rejected_actions=tuple(rejected))

    has_active = any(act.action in _ACTIVE_WORK_ACTIONS for act in response.proposed_actions)
    has_stop_or_clarify = any(act.action in _STOP_OR_CLARIFY_ACTIONS for act in response.proposed_actions)
    if (not response.should_continue and has_active) or (has_active and has_stop_or_clarify):
        reason = "contradictory_stop_and_execute" if (not response.should_continue or any(a.action is DecisionActionKind.STOP_INSUFFICIENT for a in response.proposed_actions)) else "contradictory_clarify_and_execute"
        for act in response.proposed_actions:
            rejected.append((act, reason))
        return DecisionValidationResult(accepted_actions=(), rejected_actions=tuple(rejected))

    for act in response.proposed_actions:
        if len(accepted) >= max(1, max_actions):
            rejected.append((act, "max_actions_per_decision_exceeded"))
            continue
        if act.action.value not in allowed_caps:
            rejected.append((act, f"unsupported_capability:{act.action.value}"))
            continue
        if act.capability and act.capability not in allowed_caps:
            rejected.append((act, f"unsupported_capability:{act.capability}"))
            continue
        if act.action in _SOURCE_SCOPED_ACTIONS and not act.source_refs:
            rejected.append((act, f"missing_source_refs_for:{act.action.value}"))
            continue
        bad_refs = [r for r in act.source_refs if r not in allowed_refs]
        if bad_refs:
            rejected.append((act, f"unauthorized_or_unknown_source_ref:{','.join(bad_refs[:3])}"))
            continue
        required_src_caps = _SOURCE_CAP_COMPAT.get(act.action)
        if required_src_caps is not None and act.source_refs:
            incompatible_refs = [
                r for r in act.source_refs
                if not (src_caps.get(r, frozenset()) & required_src_caps)
            ]
            if incompatible_refs:
                rejected.append(
                    (act, f"source_capability_mismatch:{act.action.value}:{','.join(incompatible_refs[:3])}")
                )
                continue
        if known_req_ids and act.requirement_ids:
            bad_req_ids = [
                rid for rid in act.requirement_ids
                if (m := _REQ_ID_RE.match(rid)) and m.group(1) not in known_req_ids
            ]
            if bad_req_ids:
                rejected.append((act, f"unknown_requirement_id:{','.join(bad_req_ids[:3])}"))
                continue
        if act.action is DecisionActionKind.REFORMULATE_QUERY:
            rf = act.query_reformulation.strip()
            if not rf:
                rejected.append((act, "empty_query_reformulation"))
                continue
            if len(rf) > _MAX_REFORMULATION_CHARS:
                rejected.append((act, "oversized_query_reformulation"))
                continue
            if _INJECTION_RE.search(rf):
                rejected.append((act, "prompt_injection_rejected_in_reformulation"))
                continue
        if act.justification and _INJECTION_RE.search(act.justification):
            rejected.append((act, "prompt_injection_rejected_in_justification"))
            continue
        fp = action_fingerprint(act, request.pinned_generation)
        if fp in seen_fps:
            rejected.append((act, "duplicate_or_no_progress_action"))
            continue
        seen_fps.add(fp)
        accepted.append(act)

    return DecisionValidationResult(
        accepted_actions=tuple(accepted),
        rejected_actions=tuple(rejected),
    )
