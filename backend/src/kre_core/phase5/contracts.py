"""Typed contracts for Phase 5 grounded answer generation and fail-closed citation delivery."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol

from src.kre_core.phase2 import ScalarCalculationPlan, ScalarCalculationResult
from src.kre_core.phase4 import EvidencePacket

__all__ = [
    "ANSWER_RESPONSE_VERSION",
    "AnswerCitation",
    "AnswerDeliveryState",
    "AnswerGenerationRequest",
    "AnswerGenerationResponse",
    "AnswerGeneratorProvider",
    "AnswerMode",
    "AnswerRequest",
    "AnswerResponse",
    "AnswerStatus",
    "BoundedRecoveryConfig",
    "BoundedRecoveryProvider",
    "BoundedRecoveryRequest",
    "BoundedRecoveryResponse",
    "SourceGuidanceEntry",
]

ANSWER_RESPONSE_VERSION = "kre-answer-v2"

AnswerMode = Literal[
    "deterministic_structured",
    "grounded_narrative",
    "bounded_recovery",
    "source_guidance",
    "abstention",
    "clarification",
    "error",
]


class AnswerDeliveryState(StrEnum):
    """Explicit epistemic delivery state separating verified answers from graceful degradation."""

    VERIFIED_ANSWER = "verified_answer"
    PARTIAL_ANSWER = "partial_answer"
    UNVERIFIED_INTERPRETATION = "unverified_interpretation"
    SOURCE_GUIDANCE = "source_guidance"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CLARIFICATION_REQUIRED = "clarification_required"


@dataclass(frozen=True)
class SourceGuidanceEntry:
    """Single authorized candidate source location returned when verified answer is unavailable."""

    source_id: str
    source_version: str
    title: str
    source_format: str
    locator_label: str
    page_or_slide: str
    heading_path: tuple[str, ...]
    kind: str
    trust_level: str
    evidence_id: str
    note: str


@dataclass(frozen=True)
class BoundedRecoveryConfig:
    """Hard bounds for optional single-shot source recovery (never unlimited retries)."""

    max_pages: int = 2
    max_input_tokens: int = 4000
    max_output_tokens: int = 450
    max_cost_usd: float = 0.01
    timeout_ms: float = 15000.0
    model_id: str = ""
    enable_page_render: bool = False


@dataclass(frozen=True)
class BoundedRecoveryRequest:
    """Bounded authorized full-page/section recovery input handed to an optional recovery provider."""

    query: str
    pages: tuple[dict[str, Any], ...]
    image_pngs: tuple[bytes, ...] = ()
    config: BoundedRecoveryConfig = field(default_factory=BoundedRecoveryConfig)


@dataclass(frozen=True)
class BoundedRecoveryResponse:
    """Structured untrusted result returned by an optional single-shot bounded recovery provider."""

    verdict: Literal["verified_supported", "partial_support", "unverified_interpretation", "insufficient"] = "insufficient"
    answer_text: str = ""
    cited_evidence_ids: tuple[str, ...] = ()
    warning: str = ""
    model_id: str = ""
    prompt_version: str = ""
    input_tokens: int = 0
    estimated_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    attempts: int = 0
    retries: int = 0
    error: str = ""
    usage_source: Literal["provider_reported", "estimated", "none"] = "none"


class BoundedRecoveryProvider(Protocol):
    """Optional single-shot bounded recovery seam (invoked at most once per query on abstention)."""

    def recover(self, request: BoundedRecoveryRequest) -> BoundedRecoveryResponse:
        ...


class AnswerStatus(StrEnum):
    """Explicit final answer status returned by Phase 5."""

    ANSWERED = "answered"
    PARTIAL_ANSWER = "partial_answer"
    ABSTAINED = "abstained"
    CLARIFICATION_REQUIRED = "clarification_required"
    CONTRADICTORY = "contradictory"
    UNSUPPORTED = "unsupported"
    UNAUTHORIZED = "unauthorized"
    STALE_SNAPSHOT = "stale_snapshot"
    ERROR = "error"


@dataclass(frozen=True)
class AnswerCitation:
    """Verified citation attached to a final Phase 5 answer."""

    citation_id: str
    evidence_id: str
    source_id: str
    source_version: str
    kind: str
    locator: dict[str, Any]
    trust_level: str


@dataclass(frozen=True)
class AnswerGenerationRequest:
    """Bounded prompt input sent only to an explicitly enabled answer generator."""

    query: str
    evidence_items: tuple[dict[str, str], ...]
    structured_summaries: tuple[dict[str, Any], ...] = ()
    delivery_mode: Literal["unrestricted", "partial_restricted", "abstain"] = "unrestricted"
    restriction_warnings: tuple[str, ...] = ()
    max_input_tokens: int = 3600
    max_output_tokens: int = 450


@dataclass(frozen=True)
class AnswerGenerationResponse:
    """Raw untrusted output returned by an answer generation provider."""

    answer_text: str = ""
    model_id: str = ""
    prompt_version: str = ""
    input_tokens: int = 0
    estimated_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    attempts: int = 0
    retries: int = 0
    stop_reason: str = ""
    error: str = ""
    usage_source: Literal["provider_reported", "estimated", "none"] = "none"


class AnswerGeneratorProvider(Protocol):
    """Single-shot bounded answer generation seam (never called for direct structured or abstained queries)."""

    def generate(self, request: AnswerGenerationRequest) -> AnswerGenerationResponse:
        ...


@dataclass(frozen=True)
class AnswerRequest:
    """Production Phase 5 query request (no expected answers, sources, or route hints)."""

    workspace_id: str
    query: str
    explicit_source_ids: tuple[str, ...] | None = None
    top_k: int = 10
    token_budget: int = 4000
    fusion_policy: str = "union_budget_interleave"
    enable_graph_context: bool = True
    selective_graph: bool = True
    enable_recovery: bool = True
    allow_llm_structured_planner: bool = False
    enable_semantic_verifier: bool = False
    enable_answer_generation: bool = False
    saved_query_vectors: dict[str, tuple[float, ...]] | None = None
    max_output_tokens: int = 450
    allow_llm_scalar_planner: bool = False
    scalar_calc_request: tuple[ScalarCalculationPlan, tuple[dict[str, Any], ...]] | None = None
    enable_source_guidance: bool = True
    enable_bounded_recovery: bool = False
    recovery_config: BoundedRecoveryConfig | None = None
    enable_laya: bool | None = None


@dataclass(frozen=True)
class AnswerResponse:
    """Final grounded answer bundle with full provenance, telemetry, and verification status."""

    workspace_id: str
    pinned_generation: str
    live_generation: str
    query: str
    status: AnswerStatus
    answer_mode: AnswerMode
    delivery_mode: Literal["unrestricted", "partial_restricted", "abstain"]
    answer_text: str
    citations: tuple[AnswerCitation, ...]
    decision: str
    abstention_reason: str
    clarification_prompt: str
    warnings: tuple[str, ...]
    invalid_citation_ids: tuple[str, ...]
    ungrounded_numbers: tuple[str, ...]
    packet: EvidencePacket
    model_id: str = ""
    prompt_version: str = ""
    provider_calls: int = 0
    attempts: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    error: str = ""
    scalar_calculations: tuple[ScalarCalculationResult, ...] = ()
    semantic_calls: int = 0
    semantic_input_tokens: int = 0
    semantic_output_tokens: int = 0
    scalar_plan_calls: int = 0
    scalar_plan_input_tokens: int = 0
    scalar_plan_output_tokens: int = 0
    generation_calls: int = 0
    generation_input_tokens: int = 0
    generation_output_tokens: int = 0
    semantic_citation_support_checked: bool = False
    response_version: str = ANSWER_RESPONSE_VERSION
    delivery_state: AnswerDeliveryState = AnswerDeliveryState.INSUFFICIENT_EVIDENCE
    source_guidance: tuple[SourceGuidanceEntry, ...] = ()
    recovery_used: bool = False
    recovery_calls: int = 0
    recovery_input_tokens: int = 0
    recovery_output_tokens: int = 0
    recovery_cost_usd: float = 0.0
    recovery_latency_ms: float = 0.0
    decision_trace: Any | None = None
