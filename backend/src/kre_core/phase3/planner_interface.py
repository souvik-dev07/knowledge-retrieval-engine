"""Bounded, validated optional LLM planner contract (no live/paid calls in Slice 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

__all__ = [
    "ALLOWED_PLANNER_OPERATIONS",
    "LLMPlannerProposal",
    "OptionalLLMPlanner",
    "PlannerBudget",
    "validate_planner_proposal",
]

ALLOWED_PLANNER_OPERATIONS: frozenset[str] = frozenset(
    {"lookup", "explain", "compare", "aggregate", "filter", "visual_inspect"}
)


@dataclass(frozen=True)
class PlannerBudget:
    """Strict call, token, and latency ceilings for an optional LLM planner."""

    max_calls: int = 1
    max_input_tokens: int = 2000
    max_output_tokens: int = 600
    max_seconds: float = 5.0


@dataclass(frozen=True)
class LLMPlannerProposal:
    """Untrusted structured plan proposal returned by an optional LLM planner."""

    requirements: tuple[dict[str, Any], ...]
    source_ids: tuple[str, ...] = ()
    dataset_ids: tuple[str, ...] = ()
    justification: str = ""
    estimated_calls: int = 1
    estimated_tokens: int = 0


class OptionalLLMPlanner(Protocol):
    """Interface for future approved LLM-assisted planning on unresolved complex queries."""

    def propose_plan(
        self,
        *,
        query: str,
        workspace_summary: dict[str, Any],
        budget: PlannerBudget,
    ) -> LLMPlannerProposal:
        ...


def validate_planner_proposal(
    proposal: LLMPlannerProposal,
    *,
    authorized_source_ids: set[str] | frozenset[str],
    valid_dataset_ids: set[str] | frozenset[str],
    budget: PlannerBudget,
    allowed_operations: frozenset[str] = ALLOWED_PLANNER_OPERATIONS,
) -> tuple[bool, str]:
    """Fail-closed boundary validator rejecting unauthorized or unsafe planner proposals."""
    if not proposal.requirements:
        return False, "empty_requirements"
    if proposal.estimated_calls > budget.max_calls:
        return False, f"planner_call_budget_exceeded:{proposal.estimated_calls}>{budget.max_calls}"
    max_total_tok = budget.max_input_tokens + budget.max_output_tokens
    if proposal.estimated_tokens > max_total_tok:
        return False, f"planner_token_budget_exceeded:{proposal.estimated_tokens}>{max_total_tok}"

    for sid in proposal.source_ids:
        if sid not in authorized_source_ids:
            return False, f"unauthorized_source:{sid}"
    for did in proposal.dataset_ids:
        if did not in valid_dataset_ids:
            return False, f"unknown_dataset:{did}"

    for idx, req in enumerate(proposal.requirements, start=1):
        if not isinstance(req, dict):
            return False, f"invalid_requirement_type:{idx}"
        op = str(req.get("operation", "")).strip()
        if op not in allowed_operations:
            return False, f"disallowed_operation:{op}"
        target = str(req.get("target", "")).strip()
        if not target:
            return False, f"missing_target:{idx}"
        req_sources = req.get("source_ids") or ()
        if not isinstance(req_sources, Sequence) or isinstance(req_sources, (str, bytes)):
            return False, f"invalid_source_ids:{idx}"
        for sid in req_sources:
            if str(sid) not in authorized_source_ids:
                return False, f"unauthorized_source:{sid}"

    return True, "ok"
