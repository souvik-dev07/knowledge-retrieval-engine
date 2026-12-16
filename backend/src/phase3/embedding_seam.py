"""Single-attempt query embedding seam for Phase 3 Slice 3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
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

        scope: Scope | None = None
        if self._ledger is not None:
            scope = Scope(workspace_id, f"phase3_query:{query_id}")
            if self._query_budget is not None:
                try:
                    self._ledger.configure(scope, self._query_budget)
                except ValueError:
                    pass

        try:
            res = self._client.embed(
                normalized,
                deadline=deadline,
                ledger=self._ledger,
                scope=scope,
            )
            cost_usd = "0"
            cost_uncertain = False
            input_tokens = res.input_tokens or 0
            if self._ledger is not None and scope is not None:
                snap = self._ledger.snapshot(scope)
                total = snap.confirmed + snap.uncertain
                cost_usd = str(total.cost_usd)
                cost_uncertain = snap.uncertain.calls > 0 or snap.uncertain.cost_usd > Decimal(0)
                input_tokens = total.input_tokens
            return QueryEmbeddingOutcome(
                vector=res.vector,
                status="ok",
                attempts=res.attempts,
                input_tokens=input_tokens,
                cost_usd=cost_usd,
                cost_uncertain=cost_uncertain,
                latency_ms=(perf_counter() - started) * 1000.0,
            )
        except BudgetExceeded as exc:
            return QueryEmbeddingOutcome(
                status="budget_exceeded",
                latency_ms=(perf_counter() - started) * 1000.0,
                reason=str(exc),
            )
        except TitanEmbeddingThrottled as exc:
            return self._failure_outcome("throttled", started, scope, str(exc))
        except (TitanEmbeddingError, ValueError) as exc:
            return self._failure_outcome("unavailable", started, scope, str(exc))

    def _failure_outcome(
        self,
        status: EmbeddingStatus,
        started: float,
        scope: Scope | None,
        reason: str,
    ) -> QueryEmbeddingOutcome:
        attempts = 1
        cost_usd = "0"
        cost_uncertain = False
        input_tokens = 0
        if self._ledger is not None and scope is not None:
            snap = self._ledger.snapshot(scope)
            total = snap.confirmed + snap.uncertain
            attempts = total.calls
            input_tokens = total.input_tokens
            cost_usd = str(total.cost_usd)
            cost_uncertain = snap.uncertain.calls > 0 or snap.uncertain.cost_usd > Decimal(0)
        return QueryEmbeddingOutcome(
            status=status,
            attempts=attempts,
            input_tokens=input_tokens,
            cost_usd=cost_usd,
            cost_uncertain=cost_uncertain,
            latency_ms=(perf_counter() - started) * 1000.0,
            reason=reason,
        )


class SavedVectorQueryEmbedder:
    """Offline saved-vector embedder for qualification and deterministic tests (zero paid calls)."""

    def __init__(
        self,
        vectors_by_key: Mapping[str, Sequence[float]],
        *,
        expected_dimensions: int = TITAN_V2_DIMENSIONS,
        normalize: bool = True,
        budget_exceeded: bool = False,
    ) -> None:
        self._vectors = dict(vectors_by_key)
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
        normalized = normalize_query_for_embedding(query_text)
        raw = self._vectors.get(query_id) or self._vectors.get(normalized) or self._vectors.get(query_text)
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
