"""Shared typed decision provider contracts for LAYA and Amazon Nova Micro fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol

from .config import DECISION_PROTOCOL_VERSION

__all__ = [
    "DecisionActionKind",
    "DecisionErrorKind",
    "DecisionProvider",
    "DecisionRequest",
    "DecisionResponse",
    "DecisionSourceRef",
    "DecisionTrace",
    "DecisionValidationResult",
    "ELIGIBLE_FALLBACK_ERRORS",
    "ProposedAction",
    "SUPPORTED_CAPABILITIES",
]

SUPPORTED_CAPABILITIES: frozenset[str] = frozenset({
    "retrieve_narrative",
    "retrieve_exact",
    "execute_structured",
    "expand_missing_evidence",
    "reformulate_query",
    "stop_insufficient",
    "request_clarification",
    "use_baseline",
})


class DecisionActionKind(StrEnum):
    """Restricted routing/discovery actions a decision provider may propose (never execute directly)."""

    RETRIEVE_NARRATIVE = "retrieve_narrative"
    RETRIEVE_EXACT = "retrieve_exact"
    EXECUTE_STRUCTURED = "execute_structured"
    EXPAND_MISSING_EVIDENCE = "expand_missing_evidence"
    REFORMULATE_QUERY = "reformulate_query"
    STOP_INSUFFICIENT = "stop_insufficient"
    REQUEST_CLARIFICATION = "request_clarification"
    USE_BASELINE = "use_baseline"


class DecisionErrorKind(StrEnum):
    """Closed error classification controlling fallback eligibility."""

    SERVER_UNAVAILABLE = "server_unavailable"
    TIMEOUT = "timeout"
    INVALID_JSON = "invalid_json"
    INVALID_SCHEMA = "invalid_schema"
    INVALID_ACTION = "invalid_action"
    UNSUPPORTED_PROTOCOL = "unsupported_protocol"
    OVERSIZED_PAYLOAD = "oversized_payload"
    BUDGET_EXHAUSTED = "budget_exhausted"
    AUTH_FAILED = "auth_failed"
    PROVIDER_ERROR = "provider_error"


# Errors eligible for Nova Micro fallback. Hard boundaries (auth, budget, stale, uncertainty) are EXCLUDED.
ELIGIBLE_FALLBACK_ERRORS: frozenset[DecisionErrorKind] = frozenset({
    DecisionErrorKind.SERVER_UNAVAILABLE,
    DecisionErrorKind.TIMEOUT,
    DecisionErrorKind.INVALID_JSON,
    DecisionErrorKind.INVALID_SCHEMA,
    DecisionErrorKind.INVALID_ACTION,
    DecisionErrorKind.UNSUPPORTED_PROTOCOL,
})


@dataclass(frozen=True)
class DecisionSourceRef:
    """Compact request-scoped authorized source descriptor (no full documents or secrets)."""

    ref: str
    source_id: str
    source_version: str
    source_format: str
    capabilities: tuple[str, ...] = ()
    title_hint: str = ""

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "format": self.source_format,
            "capabilities": list(self.capabilities),
            "title_hint": self.title_hint[:120],
        }


@dataclass(frozen=True)
class DecisionRequest:
    """Minimal logical decision input shared identically by LAYA and Nova Micro."""

    workspace_id: str
    pinned_generation: str
    query: str
    unresolved_requirements: tuple[str, ...] = ()
    authorized_sources: tuple[DecisionSourceRef, ...] = ()
    available_capabilities: tuple[str, ...] = tuple(sorted(SUPPORTED_CAPABILITIES))
    current_status: str = ""
    missing_requirements: tuple[str, ...] = ()
    remaining_calls: int = 1
    remaining_tokens: int = 4000
    remaining_cost_usd: float = 0.01
    remaining_deadline_ms: float = 10000.0
    protocol_version: str = DECISION_PROTOCOL_VERSION

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize strictly necessary logical fields (omits credentials, full docs, raw workspace dumps)."""
        return {
            "protocol_version": self.protocol_version,
            "query": self.query[:600],
            "unresolved_requirements": [r[:180] for r in self.unresolved_requirements[:8]],
            "authorized_sources": [s.to_wire_dict() for s in self.authorized_sources[:16]],
            "available_capabilities": list(self.available_capabilities),
            "current_status": self.current_status[:80],
            "missing_requirements": [m[:180] for m in self.missing_requirements[:8]],
            "budget": {
                "remaining_calls": max(0, int(self.remaining_calls)),
                "remaining_tokens": max(0, int(self.remaining_tokens)),
                "remaining_cost_usd": round(max(0.0, float(self.remaining_cost_usd)), 6),
                "remaining_deadline_ms": round(max(0.0, float(self.remaining_deadline_ms)), 1),
            },
        }


@dataclass(frozen=True)
class ProposedAction:
    """Single typed action proposed by a decision provider (must pass mechanical validation)."""

    action: DecisionActionKind
    source_refs: tuple[str, ...] = ()
    requirement_ids: tuple[str, ...] = ()
    capability: str = ""
    query_reformulation: str = ""
    justification: str = ""


@dataclass(frozen=True)
class DecisionResponse:
    """Typed decision output returned identically by LAYA and Nova Micro."""

    provider_name: str
    provider_kind: Literal["local_laya", "bedrock_fallback"]
    protocol_version: str = DECISION_PROTOCOL_VERSION
    should_continue: bool = False
    proposed_actions: tuple[ProposedAction, ...] = ()
    stop_reason: str = ""
    model_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    attempts: int = 0
    retries: int = 0
    usage_source: Literal["provider_reported", "estimated", "none"] = "none"
    error_kind: DecisionErrorKind | None = None
    error_detail: str = ""
    raw_status_code: int | None = None


@dataclass(frozen=True)
class DecisionValidationResult:
    """Result of mechanically validating proposed actions against KRE safety boundaries."""

    accepted_actions: tuple[ProposedAction, ...] = ()
    rejected_actions: tuple[tuple[ProposedAction, str], ...] = ()

    @property
    def all_rejected(self) -> bool:
        return not self.accepted_actions and bool(self.rejected_actions)


@dataclass(frozen=True)
class DecisionTrace:
    """Complete per-query observability record separating local LAYA and Bedrock fallback usage."""

    invoked: bool
    selected_provider: str = "none"
    invocation_reason: str = ""
    fallback_activated: bool = False
    fallback_reason: str = ""
    proposed_actions: tuple[dict[str, Any], ...] = ()
    accepted_actions: tuple[dict[str, Any], ...] = ()
    rejected_actions: tuple[dict[str, str], ...] = ()
    laya_calls: int = 0
    laya_input_tokens: int = 0
    laya_output_tokens: int = 0
    laya_latency_ms: float = 0.0
    laya_cost_usd: float = 0.0
    fallback_calls: int = 0
    fallback_input_tokens: int = 0
    fallback_output_tokens: int = 0
    fallback_latency_ms: float = 0.0
    fallback_cost_usd: float = 0.0
    budget_reserved: bool = False
    budget_settled: bool = False
    coverage_before: str = ""
    coverage_after: str = ""
    baseline_preserved: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)


class DecisionProvider(Protocol):
    """Common seam implemented by LayaDecisionProvider and NovaMicroDecisionProvider."""

    def decide(self, request: DecisionRequest) -> DecisionResponse:
        ...

    def health_check(self) -> tuple[bool, str]:
        ...
