"""Typed contracts for Phase 3 Slice 5 bounded synthesis and telemetry."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aws.payroll import Usage

from .contracts import (
    CandidateHit,
    HydratedEvidence,
    QueryPlan,
    RequirementCoverage,
    RetrievalRoute,
    RouteDecision,
    Slice3Telemetry,
)
from .exact_evidence import CitationRef
from .structured_contracts import ArithmeticPlan, StructuredExecutionResult, StructuredPlan

MAX_SYNTHESIS_PROMPT_TOKENS = 8_000
MAX_SYNTHESIS_OUTPUT_TOKENS = 600

SynthesisAttemptStatus = Literal[
    "not_needed",
    "ok",
    "rejected_validation",
    "malformed_output",
    "budget_exceeded",
    "time_budget_exceeded",
    "provider_error",
    "unavailable",
]
QueryResultStatus = Literal[
    "answered",
    "partial",
    "clarification_required",
    "insufficient_evidence",
    "unavailable",
]


class SynthesizedClaim(BaseModel, frozen=True):
    """Server-minted claim atom. A provider can only reference its identity."""

    claim_id: str
    requirement_id: str
    text: str
    kind: Literal["excerpt", "selection", "calculation", "comparison"] = "excerpt"
    evidence_keys: tuple[str, ...] = ()
    structured_digests: tuple[str, ...] = ()
    citation_ids: tuple[str, ...] = ()


class ContextPacket(BaseModel, frozen=True):
    query_id: str
    original_query: str
    atoms: tuple[SynthesizedClaim, ...] = ()
    prompt_text: str = ""
    prompt_tokens_bound: int = 0
    omitted_atom_ids: tuple[str, ...] = ()


class Slice5QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1024)
    document_ids: tuple[str, ...] = ()
    max_requirements: int = Field(default=6, ge=1, le=6)
    hydrate_context: bool = True
    route: RetrievalRoute = "adaptive"
    structured_plans: dict[str, StructuredPlan | ArithmeticPlan] = Field(default_factory=dict)
    allow_synthesis: bool = True


class Slice5Telemetry(BaseModel, frozen=True):
    elapsed_ms: float
    structured_ms: float
    retrieval_telemetry: Slice3Telemetry
    synthesis_ms: float = 0.0
    validation_ms: float = 0.0
    delivery_ms: float = 0.0
    synthesis_attempts: int = 0
    synthesis_status: SynthesisAttemptStatus = "not_needed"
    synthesis_input_tokens: int = 0
    synthesis_output_tokens: int = 0
    synthesis_cost_usd: str = "0"
    synthesis_cost_uncertain: bool = False
    synthesis_confirmed: Usage = Field(default_factory=Usage)
    synthesis_uncertain: Usage = Field(default_factory=Usage)
    semantic_decisions: dict[str, dict[str, str]] = Field(default_factory=dict)
    semantic_calls: int = 0
    semantic_ms: float = 0.0
    semantic_input_tokens: int = 0
    semantic_output_tokens: int = 0
    semantic_confirmed_cost_usd: str = "0"
    semantic_uncertain_cost_usd: str = "0"
    total_provider_calls: int = 0
    total_confirmed_input_tokens: int = 0
    total_uncertain_input_tokens: int = 0
    total_confirmed_output_tokens: int = 0
    total_uncertain_output_tokens: int = 0
    total_confirmed_cost_usd: str = "0"
    total_uncertain_cost_usd: str = "0"
    cache_hits: int = 0
    context_packet_tokens: int = 0
    retrieval_failures: tuple[str, ...] = ()
    structured_failures: tuple[str, ...] = ()
    synthesis_failures: tuple[str, ...] = ()


class Slice5QueryResult(BaseModel, frozen=True):
    execution_id: str
    status: QueryResultStatus
    rendered_answer: str
    claims: tuple[SynthesizedClaim, ...] = ()
    plan: QueryPlan
    route_decisions: tuple[RouteDecision, ...] = ()
    candidate_hits: tuple[CandidateHit, ...] = ()
    evidence: tuple[HydratedEvidence, ...] = ()
    claim_evidence: tuple[HydratedEvidence, ...] = ()
    structured_results: tuple[StructuredExecutionResult, ...] = ()
    coverage: tuple[RequirementCoverage, ...] = ()
    citations: tuple[CitationRef, ...] = ()
    limitations: tuple[str, ...] = ()
    reason: str | None = None
    telemetry: Slice5Telemetry
