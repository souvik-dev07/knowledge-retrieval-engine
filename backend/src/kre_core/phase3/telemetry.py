"""Per-query execution observability, provider/token accounting, and context-funnel metrics.

Shared instrumentation interface consumed by Phase 3 Slice 3 and future Slices 4 and 5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Sequence

from src.kre_core.phase2 import BudgetLedger

from .contracts import StageStatus

__all__ = [
    "ContextFunnelMetrics",
    "ContextStageMetrics",
    "DetailedStageName",
    "ProviderUsageCategory",
    "ProviderUsageRecord",
    "QueryTelemetry",
    "QueryUsageLedger",
    "StageTiming",
    "estimate_tokens",
    "record_usage_to_budget_ledger",
]

ProviderUsageCategory = Literal[
    "planning_llm",
    "verification_llm",
    "answer_llm",
    "query_embedding",
    "other_model_vision",
]


class DetailedStageName(StrEnum):
    """Fine-grained 16-stage lifecycle instrumentation for Phase 3 benchmarking."""

    AUTH_PIN = "auth_pin"
    QUERY_NORMALIZATION = "query_normalization"
    REQUIREMENT_PLANNING = "requirement_planning"
    KM_DISCOVERY = "km_discovery"
    ROUTING = "routing"
    BM25_RETRIEVAL = "bm25_retrieval"
    QUERY_EMBEDDING = "query_embedding"
    DENSE_SEARCH = "dense_search"
    CANDIDATE_FUSION = "candidate_fusion"
    GRAPH_RESOLUTION = "graph_resolution"
    STRUCTURED_EXECUTION = "structured_execution"
    EVIDENCE_HYDRATION = "evidence_hydration"
    EVIDENCE_VERIFICATION = "evidence_verification"
    PACKET_CONSTRUCTION = "packet_construction"
    ANSWER_GENERATION = "answer_generation"
    CITATION_VALIDATION = "citation_validation"


@dataclass(frozen=True)
class StageTiming:
    """Monotonic timing record separating inclusive and exclusive stage durations."""

    stage: DetailedStageName
    status: StageStatus
    inclusive_ms: float | None = None
    exclusive_ms: float | None = None
    cache_hits: int = 0
    items_in: int = 0
    items_out: int = 0
    detail: str = ""


@dataclass(frozen=True)
class ProviderUsageRecord:
    """Single model/provider accounting record (distinguishes actual vs estimated usage)."""

    category: ProviderUsageCategory
    model_id: str | None = None
    attempts: int = 0
    failures: int = 0
    retries: int = 0
    cache_reused: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_input_tokens: int = 0
    usage_source: Literal["provider_reported", "estimated", "none"] = "none"
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    expense_phase: Literal["query_time", "ingestion_time"] = "query_time"
    detail: str = ""


@dataclass(frozen=True)
class QueryUsageLedger:
    """Per-query provider call, token, cache, and cost ledger (reusable by Slices 4 and 5)."""

    records: tuple[ProviderUsageRecord, ...] = ()
    estimated_context_tokens: int = 0
    fresh_production_embeddings_required: int = 0
    ingestion_expenses_separate: bool = True

    @property
    def planning_llm_calls(self) -> int:
        return sum(r.attempts for r in self.records if r.category == "planning_llm")

    @property
    def verification_llm_calls(self) -> int:
        return sum(r.attempts for r in self.records if r.category == "verification_llm")

    @property
    def answer_llm_calls(self) -> int:
        return sum(r.attempts for r in self.records if r.category == "answer_llm")

    @property
    def query_embedding_calls(self) -> int:
        return sum(r.attempts for r in self.records if r.category == "query_embedding")

    @property
    def other_model_calls(self) -> int:
        return sum(r.attempts for r in self.records if r.category == "other_model_vision")

    @property
    def total_new_provider_calls(self) -> int:
        return sum(r.attempts for r in self.records if r.expense_phase == "query_time")

    @property
    def total_cache_reused(self) -> int:
        return sum(r.cache_reused for r in self.records)

    @property
    def total_retries(self) -> int:
        return sum(r.retries for r in self.records)

    @property
    def total_actual_input_tokens(self) -> int:
        return sum(
            r.input_tokens + r.embedding_input_tokens
            for r in self.records
            if r.usage_source == "provider_reported"
        )

    @property
    def total_actual_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records if r.usage_source == "provider_reported")

    @property
    def total_estimated_tokens(self) -> int:
        return sum(
            r.input_tokens + r.output_tokens + r.embedding_input_tokens
            for r in self.records
            if r.usage_source == "estimated"
        )

    @property
    def total_cost_usd(self) -> float:
        return round(sum(r.cost_usd for r in self.records), 8)


@dataclass(frozen=True)
class ContextStageMetrics:
    """Size and evidence count snapshot at one pipeline boundary."""

    evidence_count: int = 0
    char_count: int = 0
    estimated_tokens: int = 0


@dataclass(frozen=True)
class ContextFunnelMetrics:
    """Context size progression across discovery, fusion, dedup, hydration, and graph stages."""

    after_source_discovery: ContextStageMetrics = field(default_factory=ContextStageMetrics)
    after_fusion: ContextStageMetrics = field(default_factory=ContextStageMetrics)
    after_dedup: ContextStageMetrics = field(default_factory=ContextStageMetrics)
    after_hydration: ContextStageMetrics = field(default_factory=ContextStageMetrics)
    after_graph_expansion: ContextStageMetrics = field(default_factory=ContextStageMetrics)
    packet_construction_ready: bool = False  # Populated once Slice 4 packet builder lands.
    retained_required_evidence: int | None = None
    total_required_evidence: int | None = None


@dataclass(frozen=True)
class QueryTelemetry:
    """Complete per-query observability payload (wall-clock never sums overlapping stages)."""

    stages: tuple[StageTiming, ...]
    wall_clock_ms: float
    cold_run: bool
    usage_ledger: QueryUsageLedger
    context_funnel: ContextFunnelMetrics
    overlapping_parallel_stages: bool = False


def estimate_tokens(text: str) -> int:
    """Deterministic char/4 estimate (always labeled usage_source='estimated')."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def measure_texts(texts: Sequence[str]) -> ContextStageMetrics:
    chars = sum(len(t) for t in texts)
    toks = sum(estimate_tokens(t) for t in texts)
    return ContextStageMetrics(evidence_count=len(texts), char_count=chars, estimated_tokens=toks)


def record_usage_to_budget_ledger(
    ledger: BudgetLedger,
    workspace_id: str,
    record: ProviderUsageRecord,
) -> None:
    """Persist every real provider attempt through the existing workspace BudgetLedger."""
    if record.attempts <= 0 or record.model_id is None:
        return
    if record.failures >= record.attempts:
        ledger.record_failure(
            workspace_id,
            provider=record.category,
            model_id=record.model_id,
            detail=record.detail or "provider_attempt_failed",
            calls=max(1, record.failures),
        )
        return
    ok_calls = max(0, record.attempts - record.failures)
    toks = record.input_tokens + record.output_tokens + record.embedding_input_tokens
    if ok_calls > 0:
        ledger.record_success(
            workspace_id,
            provider=record.category,
            model_id=record.model_id,
            calls=ok_calls,
            tokens=toks,
        )
    if record.failures > 0:
        ledger.record_failure(
            workspace_id,
            provider=record.category,
            model_id=record.model_id,
            detail=record.detail or "partial_provider_failure",
            calls=record.failures,
        )
