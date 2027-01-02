"""Bounded decision orchestrator: deterministic bypass -> LAYA (<=1) -> Nova Micro fallback (<=1)."""

from __future__ import annotations

from typing import Any

from src.kre_core.phase2 import BudgetExhaustedError, BudgetLedger

from .config import LayaConfig, validate_laya_config
from .contracts import (
    DecisionErrorKind,
    DecisionProvider,
    DecisionRequest,
    DecisionResponse,
    DecisionTrace,
    DecisionValidationResult,
    ELIGIBLE_FALLBACK_ERRORS,
    ProposedAction,
)
from .validator import validate_decision_response

__all__ = [
    "DecisionOrchestrator",
]


def _serialize_action(action: ProposedAction) -> dict[str, Any]:
    return {
        "action": action.action.value,
        "source_refs": list(action.source_refs),
        "requirement_ids": list(action.requirement_ids),
        "capability": action.capability,
        "query_reformulation": action.query_reformulation,
    }


class DecisionOrchestrator:
    """Enforces MVP decision bounds: at most 1 LAYA attempt and 1 Nova Micro fallback per query."""

    def __init__(
        self,
        config: LayaConfig,
        *,
        laya_provider: DecisionProvider | None = None,
        fallback_provider: DecisionProvider | None = None,
        budget_ledger: BudgetLedger | None = None,
    ) -> None:
        self._cfg = config
        self._laya = laya_provider
        self._fallback = fallback_provider
        self._ledger = budget_ledger

    def decide(
        self,
        request: DecisionRequest,
        *,
        enabled_override: bool | None = None,
        is_deterministic_fast_path: bool = False,
        invocation_reason: str = "complex_unresolved_requirement",
        hard_boundary_reason: str = "",
        executed_action_fingerprints: set[str] | None = None,
        coverage_before: str = "",
    ) -> tuple[DecisionValidationResult, DecisionTrace]:
        """Run bounded LAYA + optional Nova Micro fallback and return validated actions + full trace.

        Hard boundaries (auth failure, stale snapshot, suppressed values, genuine uncertainty,
        exhausted budget) NEVER invoke fallback and always preserve baseline behavior.
        """
        mode = self._cfg.decision_mode
        if mode == "nova_micro_escalation":
            enabled = True if enabled_override is None else enabled_override
        else:
            enabled = self._cfg.enable_laya if enabled_override is None else enabled_override
        if not enabled:
            return DecisionValidationResult(), DecisionTrace(
                invoked=False,
                invocation_reason="decision_mode_deterministic_only" if mode == "deterministic_only" else "laya_disabled",
                coverage_before=coverage_before,
                coverage_after=coverage_before,
                baseline_preserved=True,
            )
        if is_deterministic_fast_path:
            return DecisionValidationResult(), DecisionTrace(
                invoked=False,
                invocation_reason="deterministic_fast_path_bypass",
                coverage_before=coverage_before,
                coverage_after=coverage_before,
                baseline_preserved=True,
            )
        if hard_boundary_reason:
            return DecisionValidationResult(), DecisionTrace(
                invoked=False,
                invocation_reason=f"hard_boundary_blocked:{hard_boundary_reason}",
                coverage_before=coverage_before,
                coverage_after=coverage_before,
                baseline_preserved=True,
            )
        ok_cfg, cfg_err = validate_laya_config(self._cfg)
        if not ok_cfg:
            return DecisionValidationResult(), DecisionTrace(
                invoked=False,
                invocation_reason=f"invalid_laya_config:{cfg_err}",
                coverage_before=coverage_before,
                coverage_after=coverage_before,
                baseline_preserved=True,
                warnings=(cfg_err,),
            )
        if request.remaining_calls <= 0 or request.remaining_tokens <= 0 or request.remaining_deadline_ms <= 0.0:
            return DecisionValidationResult(), DecisionTrace(
                invoked=False,
                invocation_reason="budget_or_deadline_exhausted",
                coverage_before=coverage_before,
                coverage_after=coverage_before,
                baseline_preserved=True,
                warnings=("budget_exhausted_skipped_decision",),
            )

        allowed_refs = {s.ref for s in request.authorized_sources}
        allowed_caps = set(request.available_capabilities)
        src_caps = {s.ref: s.capabilities for s in request.authorized_sources}
        warnings: list[str] = []
        budget_reserved = False
        budget_settled = False

        laya_calls = laya_in = laya_out = 0
        laya_ms = laya_cost = 0.0
        fb_calls = fb_in = fb_out = 0
        fb_ms = fb_cost = 0.0
        fallback_activated = False
        fallback_reason = ""
        selected_provider = "none"
        final_resp: DecisionResponse | None = None
        final_val = DecisionValidationResult()

        # 1. Primary attempt: LAYA (skipped cleanly in nova_micro_escalation mode).
        if mode == "nova_micro_escalation":
            fallback_reason = "deterministic_escalation_to_nova_micro"
        elif self._laya is not None and self._cfg.laya_max_calls_per_query >= 1:
            laya_resp = self._laya.decide(request)
            laya_calls = laya_resp.attempts
            laya_in = laya_resp.input_tokens
            laya_out = laya_resp.output_tokens
            laya_ms = laya_resp.latency_ms
            laya_cost = laya_resp.cost_usd

            if laya_resp.error_kind is None:
                val = validate_decision_response(
                    laya_resp,
                    request,
                    allowed_source_refs=allowed_refs,
                    allowed_capabilities=allowed_caps,
                    source_capabilities_by_ref=src_caps,
                    executed_action_fingerprints=executed_action_fingerprints,
                )
                if not val.all_rejected:
                    selected_provider = laya_resp.provider_name
                    final_resp = laya_resp
                    final_val = val
                else:
                    fallback_reason = DecisionErrorKind.INVALID_ACTION.value
                    final_resp = laya_resp
                    final_val = val
                    warnings.append("laya_all_actions_rejected")
            elif laya_resp.error_kind in ELIGIBLE_FALLBACK_ERRORS:
                fallback_reason = laya_resp.error_kind.value
                warnings.append(f"laya_failed:{laya_resp.error_kind.value}")
            else:
                # Non-fallback error (auth_failed, budget_exhausted, oversized_payload, provider_error).
                warnings.append(f"laya_non_fallback_error:{laya_resp.error_kind.value}")
                return DecisionValidationResult(), DecisionTrace(
                    invoked=True,
                    selected_provider="none",
                    invocation_reason=invocation_reason,
                    fallback_activated=False,
                    fallback_reason="",
                    laya_calls=laya_calls,
                    laya_input_tokens=laya_in,
                    laya_output_tokens=laya_out,
                    laya_latency_ms=laya_ms,
                    laya_cost_usd=laya_cost,
                    coverage_before=coverage_before,
                    coverage_after=coverage_before,
                    baseline_preserved=True,
                    warnings=tuple(warnings),
                )
        else:
            fallback_reason = DecisionErrorKind.SERVER_UNAVAILABLE.value
            warnings.append("laya_provider_unavailable")

        # 2. Eligible fallback: Amazon Nova Micro (max 1 call per eligible query).
        can_fallback = (
            bool(fallback_reason)
            and self._cfg.enable_laya_fallback
            and self._cfg.laya_fallback_provider == "nova_micro"
            and self._cfg.laya_max_fallback_calls_per_query >= 1
            and self._fallback is not None
            and selected_provider == "none"
        )
        if can_fallback and self._fallback is not None:
            rem_deadline = max(0.0, request.remaining_deadline_ms - laya_ms)
            if rem_deadline <= 0.0:
                warnings.append("fallback_skipped_deadline_exhausted")
            elif self._ledger is not None and request.workspace_id:
                try:
                    self._ledger.reserve(
                        request.workspace_id,
                        provider="decision_fallback_gate",
                        model_id=self._cfg.laya_fallback_model_id,
                        estimated_calls=1,
                        estimated_tokens=0,
                    )
                    budget_reserved = True
                except BudgetExhaustedError:
                    warnings.append("fallback_skipped_budget_exhausted")
                    can_fallback = False
            if can_fallback and rem_deadline > 0.0:
                fallback_activated = True
                fb_req = DecisionRequest(
                    workspace_id=request.workspace_id,
                    pinned_generation=request.pinned_generation,
                    query=request.query,
                    unresolved_requirements=request.unresolved_requirements,
                    authorized_sources=request.authorized_sources,
                    available_capabilities=request.available_capabilities,
                    current_status=request.current_status,
                    missing_requirements=request.missing_requirements,
                    remaining_calls=max(0, request.remaining_calls - laya_calls),
                    remaining_tokens=request.remaining_tokens,
                    remaining_cost_usd=request.remaining_cost_usd,
                    remaining_deadline_ms=rem_deadline,
                    protocol_version=request.protocol_version,
                )
                fb_resp = self._fallback.decide(fb_req)
                fb_calls = fb_resp.attempts
                fb_in = fb_resp.input_tokens
                fb_out = fb_resp.output_tokens
                fb_ms = fb_resp.latency_ms
                fb_cost = fb_resp.cost_usd
                if fb_calls > 0:
                    budget_settled = True
                if fb_resp.error_kind is None:
                    fb_val = validate_decision_response(
                        fb_resp,
                        fb_req,
                        allowed_source_refs=allowed_refs,
                        allowed_capabilities=allowed_caps,
                        source_capabilities_by_ref=src_caps,
                        executed_action_fingerprints=executed_action_fingerprints,
                    )
                    final_resp = fb_resp
                    final_val = fb_val
                    if not fb_val.all_rejected:
                        selected_provider = fb_resp.provider_name
                    else:
                        warnings.append("fallback_all_actions_rejected")
                else:
                    warnings.append(f"fallback_failed:{fb_resp.error_kind.value}")

        proposed_ser = tuple(_serialize_action(a) for a in (final_resp.proposed_actions if final_resp else ()))
        accepted_ser = tuple(_serialize_action(a) for a in final_val.accepted_actions)
        rejected_ser = tuple({**_serialize_action(a), "reason": rsn} for a, rsn in final_val.rejected_actions)
        return final_val, DecisionTrace(
            invoked=True,
            selected_provider=selected_provider,
            invocation_reason=invocation_reason,
            fallback_activated=fallback_activated,
            fallback_reason=fallback_reason,
            proposed_actions=proposed_ser,
            accepted_actions=accepted_ser,
            rejected_actions=rejected_ser,
            laya_calls=laya_calls,
            laya_input_tokens=laya_in,
            laya_output_tokens=laya_out,
            laya_latency_ms=laya_ms,
            laya_cost_usd=laya_cost,
            fallback_calls=fb_calls,
            fallback_input_tokens=fb_in,
            fallback_output_tokens=fb_out,
            fallback_latency_ms=fb_ms,
            fallback_cost_usd=fb_cost,
            budget_reserved=budget_reserved,
            budget_settled=budget_settled,
            coverage_before=coverage_before,
            coverage_after=coverage_before,
            baseline_preserved=True,
            warnings=tuple(dict.fromkeys(warnings)),
        )
