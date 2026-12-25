"""Amazon Titan Text Embeddings V2 client with quota pacing, cooldown, circuit breaker, and validation."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event, Lock, Semaphore
from typing import Any, Literal

from aws.infra import AWSClient
from aws.payroll import BudgetExceeded, Pricing, Scope, Usage, UsageLedger
from aws.provider_deadline import ProviderDeadlineExceeded, ProviderNotDispatched, call_before, has_single_sdk_attempt
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError, PartialCredentialsError
from config import settings
from phase1.audit.pricing import lookup_rate
from token_count import proven_token_upper_bound

logger = logging.getLogger(__name__)

TITAN_V2_MODEL_ID = "amazon.titan-embed-text-v2:0"
TITAN_V2_DIMENSIONS = 1024
TITAN_V2_MAX_INPUT_TOKENS = 8192
TITAN_V2_MAX_INPUT_CHARS = 50_000

AttemptOutcome = Literal["ok", "throttled", "uncertain", "not_dispatched"]


class TitanEmbeddingError(RuntimeError):
    """Raised when Titan embedding invocation or vector validation fails."""


class TitanEmbeddingThrottled(TitanEmbeddingError):
    """Raised when Bedrock throttling persists or the circuit breaker is open."""


class TitanEmbeddingCancelled(TitanEmbeddingError):
    """Raised when cooperative cancellation is requested."""


class TitanEmbeddingPricingUnavailable(BudgetExceeded):
    """Reservation pricing is unavailable for the configured model and region."""


@dataclass(frozen=True, slots=True)
class TitanEmbeddingConfig:
    model_id: str = TITAN_V2_MODEL_ID
    dimensions: int = TITAN_V2_DIMENSIONS
    normalize: bool = True
    metric: Literal["cosine"] = "cosine"
    region: str = settings.AWS_REGION
    max_attempts: int = 4
    max_concurrent: int = 2
    requests_per_minute: float | None = 120.0
    min_interval_s: float = 0.05
    base_backoff_s: float = 0.5
    max_backoff_s: float = 8.0
    throttle_cooldown_s: float = 2.0
    circuit_breaker_threshold: int = 6
    circuit_breaker_cooldown_s: float = 15.0

    @property
    def effective_min_interval_s(self) -> float:
        if self.requests_per_minute is not None and self.requests_per_minute > 0:
            return max(self.min_interval_s, 60.0 / self.requests_per_minute)
        return max(0.0, self.min_interval_s)


@dataclass(frozen=True, slots=True)
class TitanEmbeddingVector:
    vector: tuple[float, ...]
    input_tokens: int | None
    latency_ms: float
    attempts: int
    usage_status: Literal["reported", "missing"]
    throttled_attempts: int = 0
    request_id: str | None = None


def validate_embedding_vector(
    raw: object,
    *,
    expected_dimensions: int = TITAN_V2_DIMENSIONS,
    normalize: bool = True,
) -> tuple[float, ...]:
    """Validate vector length, finite numeric values, and L2 normalization."""
    if not isinstance(raw, list) or len(raw) != expected_dimensions:
        got = len(raw) if isinstance(raw, list) else type(raw).__name__
        raise TitanEmbeddingError(f"Expected {expected_dimensions} embedding dimensions, got {got}")

    values: list[float] = []
    sq_sum = 0.0
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TitanEmbeddingError("Embedding vector contains non-numeric element")
        val = float(item)
        if not math.isfinite(val):
            raise TitanEmbeddingError("Embedding vector contains non-finite value")
        values.append(val)
        sq_sum += val * val

    norm = math.sqrt(sq_sum)
    if norm <= 0.0 or not math.isfinite(norm):
        raise TitanEmbeddingError("Embedding vector has zero norm")
    if normalize and abs(norm - 1.0) > 1e-3:
        raise TitanEmbeddingError(f"Expected normalized vector (norm~1.0), got {norm:.6f}")
    return tuple(values)


def cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Compute exact cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        raise ValueError("Vectors must be non-empty and of equal length")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        raise ValueError("Cannot compute cosine similarity on zero-norm vector")
    return dot / (na * nb)


class TitanEmbeddingClient:
    """Bounded Bedrock Runtime client for Amazon Titan Text Embeddings V2."""

    def __init__(
        self,
        bedrock_client: Any | None = None,
        *,
        config: TitanEmbeddingConfig | None = None,
    ) -> None:
        self.config = config or TitanEmbeddingConfig()
        self._bedrock = bedrock_client if bedrock_client is not None else AWSClient(region_name=self.config.region).bedrock()
        self._sem = Semaphore(max(1, self.config.max_concurrent))
        self._pace_lock = Lock()
        self._next_allowed = 0.0
        self._cooldown_until = 0.0
        self._consecutive_throttles = 0
        self._circuit_open_until = 0.0

    @property
    def circuit_open(self) -> bool:
        with self._pace_lock:
            return time.monotonic() < self._circuit_open_until

    def _sleep_checked(self, duration_s: float, *, deadline: float | None, cancel_event: Event | None, reason: str) -> None:
        if duration_s <= 0:
            return
        if deadline is not None and time.perf_counter() + duration_s >= deadline:
            raise TitanEmbeddingError(f"Embedding deadline exceeded {reason}")
        if cancel_event is not None:
            if cancel_event.wait(timeout=duration_s):
                raise TitanEmbeddingCancelled("Embedding cancelled")
        else:
            time.sleep(duration_s)

    def _acquire_slot(self, *, deadline: float | None, cancel_event: Event | None) -> None:
        interval = self.config.effective_min_interval_s
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise TitanEmbeddingCancelled("Embedding cancelled")
            if deadline is not None and time.perf_counter() >= deadline:
                raise TitanEmbeddingError("Embedding deadline exceeded")
            with self._pace_lock:
                now = time.monotonic()
                if now < self._circuit_open_until:
                    raise TitanEmbeddingThrottled("Titan circuit breaker open after sustained throttling")
                target = max(self._next_allowed, self._cooldown_until)
                wait_s = target - now
                if wait_s <= 0:
                    self._next_allowed = now + interval
                    break
            self._sleep_checked(wait_s, deadline=deadline, cancel_event=cancel_event, reason="waiting for rate-limit capacity")

        while not self._sem.acquire(timeout=0.05):
            if cancel_event is not None and cancel_event.is_set():
                raise TitanEmbeddingCancelled("Embedding cancelled")
            if deadline is not None and time.perf_counter() >= deadline:
                raise TitanEmbeddingError("Embedding deadline exceeded waiting for concurrency slot")

    def _record_throttle(self) -> None:
        with self._pace_lock:
            now = time.monotonic()
            self._consecutive_throttles += 1
            self._cooldown_until = max(self._cooldown_until, now + self.config.throttle_cooldown_s)
            if self._consecutive_throttles >= max(1, self.config.circuit_breaker_threshold):
                self._circuit_open_until = max(self._circuit_open_until, now + self.config.circuit_breaker_cooldown_s)

    def _record_success(self) -> None:
        with self._pace_lock:
            self._consecutive_throttles = 0
            self._circuit_open_until = 0.0

    def _invoke(self, body: str) -> tuple[str | None, object]:
        response = self._bedrock.invoke_model(
            modelId=self.config.model_id, contentType="application/json", accept="application/json", body=body,
        )
        request_id = response.get("ResponseMetadata", {}).get("RequestId") if isinstance(response, dict) else None
        raw_body = response.get("body") if isinstance(response, dict) else None
        if raw_body is None:
            raise TitanEmbeddingError("Bedrock returned empty invoke_model body")
        payload = raw_body.read() if hasattr(raw_body, "read") else raw_body
        return request_id, json.loads(payload.decode("utf-8") if isinstance(payload, bytes) else str(payload))

    def embed(
        self,
        text: str,
        *,
        deadline: float | None = None,
        cancel_event: Event | None = None,
        before_attempt: Callable[[int], Callable[[int | None, AttemptOutcome | bool], None]] | None = None,
        ledger: UsageLedger | None = None,
        scope: Scope | None = None,
        bound_transport: bool = False,
        on_usage: Callable[[Usage, Usage], None] | None = None,
    ) -> TitanEmbeddingVector:
        if bound_transport and (deadline is None or not has_single_sdk_attempt(self._bedrock)):
            raise TitanEmbeddingError("Bounded transport requires a deadline and zero SDK retries")
        if not text or not text.strip():
            raise ValueError("Input text must not be empty")
        if len(text) > TITAN_V2_MAX_INPUT_CHARS:
            raise ValueError(f"Input text exceeds Titan V2 max characters ({TITAN_V2_MAX_INPUT_CHARS})")
        if (ledger is None) != (scope is None):
            raise ValueError("Provide both ledger and scope together")
        if ledger is not None and before_attempt is not None:
            raise ValueError("Provide either ledger/scope or before_attempt, not both")
        if ledger is not None and scope is not None:
            rate = lookup_rate(self.config.model_id, self.config.region)
            if rate is None:
                raise TitanEmbeddingPricingUnavailable(
                    f"Unknown rate for model={self.config.model_id} region={self.config.region}"
                )
            pricing = Pricing(rate.input_per_million, rate.output_per_million)
            est_tokens = max(1, proven_token_upper_bound(text))

            def _ledger_before_attempt(_attempt: int):
                ticket = ledger._reserve(scope, pricing.usage(est_tokens, 0))

                def _finish(actual_tokens: int | None, outcome: AttemptOutcome | bool) -> None:
                    actual = None
                    if outcome == "not_dispatched":
                        actual = Usage()
                    elif outcome == "throttled":
                        actual = pricing.usage(0, 0)
                    elif actual_tokens is not None and (outcome in ("ok", False) or on_usage is not None):
                        actual = pricing.usage(actual_tokens, 0)
                    if on_usage is not None:
                        on_usage(actual or Usage(), pricing.usage(est_tokens, 0) if actual is None else Usage())
                    ledger._settle(scope, ticket, actual)
                    if on_usage is not None:
                        if actual is not None and not actual.fits(pricing.usage(est_tokens, 0)):
                            raise BudgetExceeded("Embedding usage exceeded the query reservation")

                return _finish

            before_attempt = _ledger_before_attempt

        body = json.dumps({
            "inputText": text,
            "dimensions": self.config.dimensions,
            "normalize": self.config.normalize,
        })
        started = time.perf_counter()
        throttled_attempts = 0

        for attempt in range(self.config.max_attempts):
            self._acquire_slot(deadline=deadline, cancel_event=cancel_event)
            delay = 0.0
            try:
                finish_attempt = before_attempt(attempt) if before_attempt is not None else None
                input_tokens: int | None = None
                request_id: str | None = None
                outcome: AttemptOutcome = "uncertain"
                try:
                    if bound_transport:
                        transport_deadline = time.monotonic() + max(0.0, deadline - time.perf_counter())
                        request_id, payload = call_before(transport_deadline, lambda: self._invoke(body))
                    else:
                        request_id, payload = self._invoke(body)
                    if not isinstance(payload, dict):
                        raise TitanEmbeddingError("Malformed Titan JSON response")
                    raw_tokens = payload.get("inputTextTokenCount")
                    if type(raw_tokens) is int and raw_tokens >= 0:
                        input_tokens = raw_tokens
                    vector = validate_embedding_vector(
                        payload.get("embedding"),
                        expected_dimensions=self.config.dimensions,
                        normalize=self.config.normalize,
                    )
                    outcome = "ok"
                    self._record_success()
                except (NoCredentialsError, PartialCredentialsError) as exc:
                    # Botocore cannot sign a request without credentials; it
                    # fails before transport. Never classify this as billed.
                    outcome = "not_dispatched"
                    raise TitanEmbeddingError("Embedding credentials unavailable before dispatch") from exc
                except ProviderNotDispatched as exc:
                    outcome = "not_dispatched"
                    raise TitanEmbeddingError("Embedding transport unavailable") from exc
                except ProviderDeadlineExceeded as exc:
                    raise TitanEmbeddingError("Embedding transport deadline exceeded") from exc
                except ClientError as exc:
                    code = exc.response.get("Error", {}).get("Code", "")
                    if code in {"ThrottlingException", "TooManyRequestsException"}:
                        outcome = "throttled"
                    raise
                finally:
                    if finish_attempt is not None:
                        finish_attempt(input_tokens, outcome)

                return TitanEmbeddingVector(
                    vector=vector,
                    input_tokens=input_tokens,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    attempts=attempt + 1,
                    usage_status="reported" if input_tokens is not None else "missing",
                    throttled_attempts=throttled_attempts,
                    request_id=request_id,
                )
            except (BotoCoreError, ClientError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                code = exc.response.get("Error", {}).get("Code", "") if isinstance(exc, ClientError) else ""
                is_throttle = code in {"ThrottlingException", "TooManyRequestsException"}
                if is_throttle:
                    throttled_attempts += 1
                    self._record_throttle()
                retryable = is_throttle or code == "ServiceUnavailableException" or isinstance(exc, BotoCoreError)
                if retryable and attempt + 1 < self.config.max_attempts:
                    raw_delay = min(self.config.max_backoff_s, self.config.base_backoff_s * (2 ** attempt))
                    delay = raw_delay + random.uniform(0.0, min(0.5, raw_delay * 0.25))
                    logger.warning("titan.embed.retry attempt=%d code=%s delay=%.2fs", attempt + 1, code or type(exc).__name__, delay)
                else:
                    err_cls = TitanEmbeddingThrottled if is_throttle else TitanEmbeddingError
                    raise err_cls(f"Titan embedding failed: {exc}") from exc
            finally:
                self._sem.release()

            self._sleep_checked(delay, deadline=deadline, cancel_event=cancel_event, reason="during retry backoff")

        raise TitanEmbeddingError("Titan embedding retries exhausted")
