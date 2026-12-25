"""Typed contracts for Phase 3 Slice 2 retrieval, hydration, and coverage."""

from __future__ import annotations

from typing import Literal

from aws.payroll import Usage
from pydantic import BaseModel, ConfigDict, Field

from phase2.contracts import EvidenceType

from .exact_evidence import CitationRef

RequirementKind = Literal["lookup", "narrative", "compare", "structured", "unbound"]
RequirementIntent = Literal["lookup", "definition", "cause", "action", "numeric", "comparison", "list", "unspecified"]
CoverageStatus = Literal["supported", "missing", "unavailable", "unsupported", "ambiguous", "over_budget", "conflicting"]
QueryStatus = Literal["answered", "partial", "insufficient_evidence", "unavailable"]
RetrievalRoute = Literal["bm25", "dense", "hybrid_rrf", "adaptive"]
EffectiveRoute = Literal["bm25", "dense", "hybrid_rrf", "dense_with_bm25_fallback", "canonical", "dataset_discovery_only", "none"]
EmbeddingStatus = Literal["not_needed", "ok", "cached", "budget_exceeded", "throttled", "unavailable", "invalid"]


class Slice2QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1024)
    document_ids: tuple[str, ...] = ()
    max_requirements: int = Field(default=6, ge=1, le=6)
    hydrate_context: bool = True


class Requirement(BaseModel, frozen=True):
    id: str
    text: str
    offset_start: int
    offset_end: int
    kind: RequirementKind
    terms: tuple[str, ...]
    document_hints: tuple[str, ...] = ()
    section_hint: str | None = None
    expected_roles: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    required: bool = True
    planning_reason: str | None = None
    intent: RequirementIntent = "unspecified"
    entity_constraints: tuple[str, ...] = ()
    requested_predicate: str | None = None
    qualifiers: tuple[str, ...] = ()
    shared_entity: str | None = None
    # Two requested value slots can be filled by one canonical proposition.
    value_slots: tuple[str, ...] = ()


class QueryPlan(BaseModel, frozen=True):
    query_id: str
    original_query: str
    hard_document_ids: tuple[str, ...] = ()
    requirements: tuple[Requirement, ...]
    topological_order: tuple[str, ...]


class CandidateHit(BaseModel, frozen=True):
    """A ranked locator with no assertion of canonical integrity or support."""

    requirement_id: str
    document_id: str
    input_id: str


class EvidencePassage(BaseModel, frozen=True):
    text: str
    citation: CitationRef
    role: Literal["primary", "parent_section", "caption", "continuation"] = "primary"
    grid_verified: bool = False
    proof_scope: Literal["claim", "literal_only"] = "claim"
    # Canonical-block sentence boundaries relative to this passage. None is
    # retained for legacy/manual passages; an empty tuple is a clipped span.
    source_sentence_ranges: tuple[tuple[int, int], ...] | None = None


class SourceLocalAnchor(BaseModel, frozen=True):
    """Exact canonical raw subspan and physical lineage; never model-authored text."""
    role: Literal["subject", "predicate", "value", "qualifier", "proposition", "antecedent"]
    text: str
    citation: CitationRef


class SourceLocalProof(BaseModel, frozen=True):
    version: Literal["source-local-v1"] = "source-local-v1"
    family: Literal["temporal", "spatial"]
    subject: SourceLocalAnchor
    predicate: SourceLocalAnchor
    value: SourceLocalAnchor
    qualifiers: tuple[SourceLocalAnchor, ...] = ()
    proposition: SourceLocalAnchor
    antecedent: SourceLocalAnchor | None = None


class HydratedEvidence(BaseModel, frozen=True):
    requirement_id: str
    document_id: str
    evidence_id: str
    input_id: str
    evidence_type: EvidenceType
    pages: tuple[int, ...]
    section_path: tuple[str, ...] = ()
    text: str
    citations: tuple[CitationRef, ...]
    hydrated_from: tuple[str, ...] = ("canonical_hit",)
    passages: tuple[EvidencePassage, ...] = ()
    source_local_proof: SourceLocalProof | None = None


class RequirementCoverage(BaseModel, frozen=True):
    requirement_id: str
    status: CoverageStatus
    evidence_ids: tuple[str, ...] = ()
    reason: str | None = None
    candidate_evidence_ids: tuple[str, ...] = ()


class Slice2Telemetry(BaseModel, frozen=True):
    elapsed_ms: float
    discovery_ms: float
    retrieval_ms: float
    hydration_ms: float
    fallback_used: bool
    hydrated_anchors: int
    context_bytes: int
    provider_calls: Literal[0] = 0
    input_tokens: Literal[0] = 0
    output_tokens: Literal[0] = 0
    cost_usd: Literal["0"] = "0"


class Slice2QueryResult(BaseModel, frozen=True):
    execution_id: str
    status: QueryStatus
    plan: QueryPlan
    candidate_hits: tuple[CandidateHit, ...] = ()
    evidence: tuple[HydratedEvidence, ...] = ()
    claim_evidence: tuple[HydratedEvidence, ...] = ()
    coverage: tuple[RequirementCoverage, ...] = ()
    citations: tuple[CitationRef, ...] = ()
    reason: str | None = None
    telemetry: Slice2Telemetry


class RouteDecision(BaseModel, frozen=True):
    requirement_id: str
    requested_mode: RetrievalRoute
    effective_route: EffectiveRoute
    reason: str
    fallback_reason: str | None = None
    fallback_reasons: tuple[str, ...] = ()
    bm25_searched: bool = False
    dense_searched: bool = False
    first_pass_document_ids: tuple[str, ...] = ()
    wider_pass_document_ids: tuple[str, ...] = ()


class Slice3QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1024)
    document_ids: tuple[str, ...] = ()
    max_requirements: int = Field(default=6, ge=1, le=6)
    hydrate_context: bool = True
    route: RetrievalRoute = "adaptive"
    experimental_rrf_weights: tuple[float, float] | None = None


class Slice3Telemetry(BaseModel, frozen=True):
    elapsed_ms: float
    discovery_ms: float
    embedding_ms: float
    bm25_ms: float
    dense_ms: float
    retrieval_ms: float
    hydration_ms: float
    fallback_used: bool
    lexical_fallback_used: bool
    hydrated_anchors: int
    context_bytes: int
    embedding_attempts: int = 0
    embedding_status: EmbeddingStatus = "not_needed"
    provider_calls: int = 0
    input_tokens: int = 0
    output_tokens: Literal[0] = 0
    cost_usd: str = "0"
    cost_uncertain: bool = False
    embedding_confirmed: Usage = Field(default_factory=Usage)
    embedding_uncertain: Usage = Field(default_factory=Usage)
    effective_routes: dict[str, EffectiveRoute] = Field(default_factory=dict)


class Slice3QueryResult(BaseModel, frozen=True):
    execution_id: str
    status: QueryStatus
    plan: QueryPlan
    route_decisions: tuple[RouteDecision, ...] = ()
    candidate_hits: tuple[CandidateHit, ...] = ()
    evidence: tuple[HydratedEvidence, ...] = ()
    claim_evidence: tuple[HydratedEvidence, ...] = ()
    coverage: tuple[RequirementCoverage, ...] = ()
    citations: tuple[CitationRef, ...] = ()
    reason: str | None = None
    telemetry: Slice3Telemetry
