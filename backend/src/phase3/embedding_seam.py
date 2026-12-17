"""Single-attempt query embedding seam for Phase 3 Slice 3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from time import perf_counter
from typing import Protocol

from pydantic import BaseModel

from aws.payroll import BudgetExceeded, Scope, Usage, UsageLedger
from phase2.embedding.titan import (
    TITAN_V2_DIMENSIONS,
    TITAN_V2_MAX_INPUT_CHARS,
    TITAN_V2_MAX_INPUT_TOKENS,
    TitanEmbeddingClient,
    TitanEmbeddingError,
    TitanEmbeddingPricingUnavailable,
    TitanEmbeddingThrottled,
    validate_embedding_vector,
)
from token_count import proven_token_upper_bound

from .contracts import EmbeddingStatus


class QueryEmbeddingOutcome(BaseModel, frozen=True):
    vector: tuple[float, ...] | None = None
    status: EmbeddingStatus
    attempts: int = 0
    input_tokens: int = 0
    cost_usd: str = "0"
    cost_uncertain: bool = False
    latency_ms: float = 0.0
    reason: str | None = None
    confirmed_usage: Usage = Usage()
    uncertain_usage: Usage = Usage()


class QueryEmbedder(Protocol):
    """Per-query embedding seam enforcing at most one embedding attempt."""

    def embed_query(
        self,
        query_text: str,
        *,
        workspace_id: str,
        query_id: str,
        deadline: float | None = None,
    ) -> QueryEmbeddingOutcome: ...


def normalize_query_for_embedding(query_text: str) -> str:
    """Normalize whitespace while preserving original semantic content."""
    return " ".join(query_text.strip().split())


class TitanQueryEmbedder:
    """Single-attempt Titan query embedder with UsageLedger budget enforcement."""

    def __init__(
        self,
        client: TitanEmbeddingClient,
        *,
        ledger: UsageLedger | None = None,
        query_budget: Usage | None = None,
    ) -> None:
        if client.config.max_attempts == 1:
            self._client = client
        else:
            self._client = TitanEmbeddingClient(
                bedrock_client=client._bedrock,
                config=replace(client.config, max_attempts=1),
            )
        self._ledger = ledger
        self._query_budget = query_budget
        self._shared = False

    @property
    def ledger(self) -> UsageLedger | None:
        return self._ledger

    def with_shared_query_budget(self, ledger: UsageLedger, budget: Usage | None) -> TitanQueryEmbedder:
        if self._ledger is not None and self._ledger is not ledger:
            raise ValueError("Embedding and synthesis require the same query ledger")
        result = TitanQueryEmbedder(self._client, ledger=ledger, query_budget=(self._query_budget or budget) if budget else None)
        result._shared = True
        return result

    def embed_query(
        self,
        query_text: str,
        *,
        workspace_id: str,
        query_id: str,
        deadline: float | None = None,
    ) -> QueryEmbeddingOutcome:
        started = perf_counter()
        normalized = normalize_query_for_embedding(query_text)
        if not normalized or len(normalized) > TITAN_V2_MAX_INPUT_CHARS:
            return QueryEmbeddingOutcome(
                status="invalid",
                latency_ms=(perf_counter() - started) * 1000.0,
                reason="invalid_query_length",
            )
        if proven_token_upper_bound(normalized) > TITAN_V2_MAX_INPUT_TOKENS:
            return QueryEmbeddingOutcome(
                status="invalid",
                latency_ms=(perf_counter() - started) * 1000.0,
                reason="query_token_limit_exceeded",
            )

        if self._ledger is None:
            return QueryEmbeddingOutcome(status="unavailable", reason="embedding_ledger_required")
        if self._query_budget is None:
            return QueryEmbeddingOutcome(status="unavailable", reason="embedding_budget_required")

        query_scope = Scope(workspace_id, f"phase3_query:{query_id}")
        scope = Scope(workspace_id, f"{query_scope.job_id}:embedding") if self._shared else query_scope
        try:
            self._ledger.configure(scope, replace(self._query_budget, calls=min(1, self._query_budget.calls)),
                                   parent=query_scope if self._shared else None)
        except ValueError:
            return QueryEmbeddingOutcome(status="unavailable", reason="embedding_budget_conflict")

        confirmed, uncertain = Usage(), Usage()

        def account(actual: Usage, unknown: Usage) -> None:
            nonlocal confirmed, uncertain
            confirmed += actual
            uncertain += unknown

        def outcome(status: EmbeddingStatus, *, vector=None, reason=None) -> QueryEmbeddingOutcome:
            total = confirmed + uncertain
            return QueryEmbeddingOutcome(
                vector=vector, status=status, reason=reason, attempts=total.calls,
                input_tokens=total.input_tokens, cost_usd=str(total.cost_usd),
                cost_uncertain=uncertain.calls > 0, latency_ms=(perf_counter() - started) * 1000.0,
                confirmed_usage=confirmed, uncertain_usage=uncertain,
            )

        try:
            res = self._client.embed(
                normalized, deadline=deadline, ledger=self._ledger, scope=scope,
                bound_transport=self._shared, on_usage=account,
            )
            return outcome("ok", vector=res.vector)
        except TitanEmbeddingPricingUnavailable:
            return outcome("unavailable", reason="embedding_pricing_required")
        except BudgetExceeded:
            return outcome("budget_exceeded", reason="embedding_budget_exceeded")
        except TitanEmbeddingThrottled:
            return outcome("throttled", reason="embedding_throttled")
        except (OSError, KeyError):
            return outcome("unavailable", reason="embedding_accounting_unavailable")
        except (TitanEmbeddingError, ValueError):
            return outcome("unavailable", reason="embedding_unavailable")


class SavedVectorQueryEmbedder:
    """Offline saved-vector embedder bound to verified normalized query text (zero paid calls)."""

    def __init__(
        self,
        vectors_by_query: Mapping[str, Sequence[float]],
        *,
        expected_model_id: str | None = None,
        model_id: str | None = None,
        expected_dimensions: int = TITAN_V2_DIMENSIONS,
        normalize: bool = True,
        budget_exceeded: bool = False,
    ) -> None:
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._conflicts: set[str] = set()
        for raw_query, raw_vec in vectors_by_query.items():
            norm = normalize_query_for_embedding(raw_query)
            vec_tuple = tuple(float(x) for x in raw_vec)
            if norm in self._vectors and self._vectors[norm] != vec_tuple:
                self._conflicts.add(norm)
            else:
                self._vectors[norm] = vec_tuple
        self._expected_model_id = expected_model_id
        self._model_id = model_id
        self._config_mismatch = bool(
            expected_model_id is not None and model_id is not None and expected_model_id != model_id
        )
        self._expected_dimensions = expected_dimensions
        self._normalize = normalize
        self._budget_exceeded = budget_exceeded

    def embed_query(
        self,
        query_text: str,
        *,
        workspace_id: str,
        query_id: str,
        deadline: float | None = None,
    ) -> QueryEmbeddingOutcome:
        started = perf_counter()
        if self._budget_exceeded:
            return QueryEmbeddingOutcome(
                status="budget_exceeded",
                latency_ms=(perf_counter() - started) * 1000.0,
                reason="saved_embedder_budget_exceeded",
            )
        if self._config_mismatch:
            return QueryEmbeddingOutcome(
                status="invalid",
                latency_ms=(perf_counter() - started) * 1000.0,
                reason="saved_vector_config_mismatch",
            )
        normalized = normalize_query_for_embedding(query_text)
        if normalized in self._conflicts:
            return QueryEmbeddingOutcome(
                status="invalid",
                latency_ms=(perf_counter() - started) * 1000.0,
                reason="saved_vector_conflict",
            )
        raw = self._vectors.get(normalized)
        if raw is None:
            return QueryEmbeddingOutcome(
                status="unavailable",
                latency_ms=(perf_counter() - started) * 1000.0,
                reason="saved_vector_not_found",
            )
        try:
            vec = validate_embedding_vector(
                list(raw),
                expected_dimensions=self._expected_dimensions,
                normalize=self._normalize,
            )
        except TitanEmbeddingError as exc:
            return QueryEmbeddingOutcome(
                status="invalid",
                latency_ms=(perf_counter() - started) * 1000.0,
                reason=str(exc),
            )
        return QueryEmbeddingOutcome(
            vector=vec,
            status="cached",
            attempts=0,
            latency_ms=(perf_counter() - started) * 1000.0,
        )
