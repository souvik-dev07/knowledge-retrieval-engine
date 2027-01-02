"""Typed contracts for Phase 3 Slice 1 query lifecycle, citations, budgets, and failures."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from src.kre_core.phase2 import Phase3DeliveryGate

__all__ = [
    "BudgetUsage",
    "ExactReference",
    "ExactRefKind",
    "FailureKind",
    "HydratedCitation",
    "HydratedEvidence",
    "QueryBudget",
    "QueryOutcomeStatus",
    "Slice1QueryRequest",
    "Slice1QueryResult",
    "StageName",
    "StageStatus",
    "StageTrace",
]

ExactRefKind = Literal[
    "source_id",
    "evidence_id",
    "chunk_id",
    "equation_tag",
    "table_number",
    "figure_number",
    "section_number",
    "slide_number",
    "page_number",
    "quoted_passage",
]


class StageName(StrEnum):
    """Explicit separately testable stages of the KRE Phase 3 query lifecycle."""

    AUTH_PIN = "auth_pin"
    QUERY_ANALYSIS = "query_analysis"
    ROUTING = "routing"
    RETRIEVAL = "retrieval"
    STRUCTURED_EXECUTION = "structured_execution"
    GRAPH_RESOLUTION = "graph_resolution"
    HYDRATION = "hydration"
    VERIFICATION = "verification"
    PACKET_CONSTRUCTION = "packet_construction"
    GENERATION = "generation"
    CITATION_VALIDATION = "citation_validation"


class StageStatus(StrEnum):
    OK = "ok"
    SKIPPED = "skipped"
    EMPTY = "empty"
    PARTIAL = "partial"
    AMBIGUOUS = "ambiguous"
    FAILED = "failed"
    UNAUTHORIZED = "unauthorized"
    NOT_IMPLEMENTED = "not_implemented"


class FailureKind(StrEnum):
    """Explicit failure classes distinguishing auth, planning, retrieval, hydration, and citations."""

    AUTH_FAILURE = "auth_failure"
    STALE_SNAPSHOT = "stale_snapshot"
    REVOKED_SOURCE = "revoked_source"
    PLANNING_FAILURE = "planning_failure"
    RETRIEVAL_FAILURE = "retrieval_failure"
    EXECUTION_FAILURE = "execution_failure"
    HYDRATION_FAILURE = "hydration_failure"
    VERIFICATION_FAILURE = "verification_failure"
    GENERATION_FAILURE = "generation_failure"
    CITATION_FAILURE = "citation_failure"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    QUARANTINED_ONLY = "quarantined_only"
    BUDGET_EXCEEDED = "budget_exceeded"
    UNSUPPORTED_SLICE = "unsupported_slice"


class QueryOutcomeStatus(StrEnum):
    RESOLVED = "resolved"
    PARTIAL = "partial"
    AMBIGUOUS = "ambiguous"
    NO_EVIDENCE = "no_evidence"
    QUARANTINED_ONLY = "quarantined_only"
    UNAUTHORIZED = "unauthorized"
    STALE_SNAPSHOT = "stale_snapshot"
    ERROR = "error"


@dataclass(frozen=True)
class StageTrace:
    """Immutable execution record for one lifecycle stage."""

    stage: StageName
    status: StageStatus
    elapsed_ms: float
    source_ids: tuple[str, ...] = ()
    detail: str = ""
    failure_kind: FailureKind | None = None
    failure_reason: str = ""


@dataclass(frozen=True)
class ExactReference:
    """Deterministic reference parsed directly from the user query."""

    ref_kind: ExactRefKind
    raw_value: str
    normalized_value: str
    source_hint: str | None = None
    page_hint: int | None = None


@dataclass(frozen=True)
class QueryBudget:
    """Explicit per-query execution ceilings (Slice 1 defaults enforce zero paid calls)."""

    max_llm_calls: int = 0
    max_query_embeddings: int = 0
    max_input_tokens: int = 0
    max_output_tokens: int = 0
    max_retries: int = 0
    max_seconds: float = 5.0
    max_candidates: int = 20
    max_citations: int = 20


@dataclass(frozen=True)
class BudgetUsage:
    llm_calls: int = 0
    query_embeddings: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0
    elapsed_ms: float = 0.0
    candidates_returned: int = 0
    citations_returned: int = 0


@dataclass(frozen=True)
class HydratedCitation:
    """Immutable source-grounded citation bound to versioned evidence and verified locator."""

    citation_id: str
    workspace_id: str
    source_id: str
    source_version: str
    content_hash: str
    evidence_id: str
    chunk_id: str | None
    kind: str
    locator: dict[str, Any]
    trust_level: str
    trust_reasons: tuple[str, ...]
    disposition: str
    answer_eligible: bool


@dataclass(frozen=True)
class HydratedEvidence:
    """Canonical source evidence with raw/active text, provenance, and trust restrictions."""

    citation: HydratedCitation
    text: str
    raw_text: str
    heading_path: tuple[str, ...]
    image_urls: tuple[str, ...]
    structured_data: dict[str, Any]
    matched_by: Literal["exact", "bm25"]
    score: float
    rank: int
    is_quarantined: bool
    match_precision: Literal["exact_record", "exact_caption_only", "approximate_lexical"] = "approximate_lexical"
    warnings: tuple[str, ...] = ()
    retrieval_lane: str = ""


@dataclass(frozen=True)
class Slice1QueryRequest:
    """Authorized Slice 1 query input (no LLM/embedding provider injection)."""

    workspace_id: str
    query: str
    explicit_source_ids: tuple[str, ...] | None = None
    top_k: int = 10
    include_uncertain: bool = True
    include_quarantined_for_inspection: bool = False
    budget: QueryBudget = field(default_factory=QueryBudget)


@dataclass(frozen=True)
class Slice1QueryResult:
    """Typed end-to-end result emitted by Phase3Slice1Engine."""

    status: QueryOutcomeStatus
    workspace_id: str
    pinned_generation: str
    live_generation: str
    query: str
    normalized_query: str
    route: Literal["exact_lookup", "bm25_baseline", "none"]
    resolved_sources: tuple[str, ...]
    evidence: tuple[HydratedEvidence, ...]
    citations: tuple[HydratedCitation, ...]
    quarantined_inspection: tuple[HydratedEvidence, ...]
    ambiguous_candidates: tuple[dict[str, Any], ...]
    stages: tuple[StageTrace, ...]
    budget_usage: BudgetUsage
    delivery_gate: Phase3DeliveryGate
    failure_kind: FailureKind | None = None
    failure_reason: str = ""
    total_elapsed_ms: float = 0.0
    provider_calls: int = 0
    tokens_used: int = 0
    semantic_verified: bool = False
    delivery_scope: Literal["evidence_retrieval_only", "answer_verified"] = "evidence_retrieval_only"
