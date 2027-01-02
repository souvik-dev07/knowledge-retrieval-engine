"""Pluggable embedding providers (Titan v2 1024-dim, BGE-small 384-dim) with local JSON cache & budget."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from botocore.config import Config

from src.kre_core.aws.client import get_aws_client
from src.kre_core.aws.config import get_aws_config

from .contracts import CHUNKER_VERSION, EvidenceChunk, TrustLevel
from .local_store import atomic_write_json, read_json, workspace_lock

__all__ = [
    "BgeSmallLambdaProvider",
    "BudgetExhaustedError",
    "BudgetLedger",
    "EmbeddingBatchResult",
    "EmbeddingCache",
    "EmbeddingProvider",
    "EmbeddingSpec",
    "TitanV2EmbeddingProvider",
    "default_bge_small_spec",
    "default_titan_v2_spec",
    "embed_eligible_chunks",
    "l2_normalize",
]


class BudgetExhaustedError(RuntimeError):
    """Raised when a persistent workspace or job embedding budget would be exceeded."""


@dataclass(frozen=True)
class EmbeddingSpec:
    """Qualified model identity, dimensionality, normalization, and input limits."""

    slot: str              # "narrative_dense" | "discovery_dense"
    model_id: str
    model_version: str
    dimension: int
    metric: str = "cosine"
    normalized: bool = True
    max_input_tokens: int = 8192


def default_titan_v2_spec(model_id: str | None = None) -> EmbeddingSpec:
    cfg = get_aws_config()
    return EmbeddingSpec(
        slot="narrative_dense",
        model_id=(model_id or cfg.embedding_model or "amazon.titan-embed-text-v2:0").strip(),
        model_version="v2",
        dimension=1024,
        metric="cosine",
        normalized=True,
        max_input_tokens=8192,
    )


def default_bge_small_spec(lambda_name: str | None = None) -> EmbeddingSpec:
    cfg = get_aws_config()
    return EmbeddingSpec(
        slot="discovery_dense",
        model_id=(lambda_name or cfg.bge_embedding_lambda_name or "bge-small-en-v1.5").strip(),
        model_version="v1.5",
        dimension=384,
        metric="cosine",
        normalized=True,
        max_input_tokens=512,
    )


def l2_normalize(vec: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        raise ValueError("Cannot L2-normalize a zero-magnitude embedding vector.")
    return tuple(v / norm for v in vec)


class EmbeddingProvider(Protocol):
    spec: EmbeddingSpec

    def embed_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        ...


class TitanV2EmbeddingProvider:
    """AWS Bedrock Titan Text Embeddings v2 (1024-dim) for narrative evidence & descriptions."""

    def __init__(self, *, model_id: str | None = None, region_name: str | None = None, client: Any | None = None) -> None:
        cfg = get_aws_config()
        self.spec = default_titan_v2_spec(model_id)
        self.region_name = (region_name or cfg.bedrock_region or cfg.aws_region or "ap-south-1").strip()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = get_aws_client(
                "bedrock-runtime",
                region_name=self.region_name,
                config=Config(retries={"total_max_attempts": 1, "mode": "standard"}),
            )
        return self._client

    def _invoke_with_backoff(self, body: str, *, max_attempts: int = 5) -> list[float]:
        client = self._get_client()
        for attempt in range(max_attempts):
            try:
                resp = client.invoke_model(
                    modelId=self.spec.model_id,
                    body=body,
                    contentType="application/json",
                    accept="application/json",
                )
                payload = json.loads(resp["body"].read().decode("utf-8"))
                raw_vec = payload.get("embedding")
                if not isinstance(raw_vec, list) or len(raw_vec) != self.spec.dimension:
                    raise RuntimeError(
                        f"Titan v2 returned invalid vector shape (expected {self.spec.dimension})."
                    )
                return [float(x) for x in raw_vec]
            except Exception as exc:
                is_throttle = "ThrottlingException" in str(exc) or "Too many requests" in str(exc)
                if not is_throttle or attempt + 1 >= max_attempts:
                    raise
                time.sleep(min(12.0, 1.0 * (2 ** attempt)))
        raise RuntimeError("Titan v2 backoff exhausted.")

    def embed_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        vectors: list[tuple[float, ...]] = []
        for text in texts:
            body = json.dumps({
                "inputText": text,
                "dimensions": self.spec.dimension,
                "normalize": True,
            })
            vectors.append(l2_normalize(self._invoke_with_backoff(body)))
        return vectors


class BgeSmallLambdaProvider:
    """AWS Lambda BGE-small (384-dim) for compact discovery headers & schema metadata."""

    def __init__(self, *, lambda_name: str | None = None, region_name: str | None = None, client: Any | None = None) -> None:
        cfg = get_aws_config()
        self.spec = default_bge_small_spec(lambda_name)
        self.region_name = (region_name or cfg.aws_region or "ap-south-1").strip()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = get_aws_client("lambda", region_name=self.region_name)
        return self._client

    def embed_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        resp = self._get_client().invoke(
            FunctionName=self.spec.model_id,
            InvocationType="RequestResponse",
            Payload=json.dumps({"texts": list(texts)}).encode("utf-8"),
        )
        raw = resp["Payload"].read().decode("utf-8")
        payload = json.loads(raw)
        if isinstance(payload, dict) and "body" in payload and isinstance(payload["body"], str):
            payload = json.loads(payload["body"])
        raw_vecs = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(raw_vecs, list) or len(raw_vecs) != len(texts):
            raise RuntimeError("BGE-small Lambda response missing matching 'embeddings' list.")
        out: list[tuple[float, ...]] = []
        for rv in raw_vecs:
            if not isinstance(rv, list) or len(rv) != self.spec.dimension:
                raise RuntimeError(f"BGE-small returned invalid vector shape (expected {self.spec.dimension}).")
            out.append(l2_normalize([float(x) for x in rv]))
        return out


class BudgetLedger:
    """Atomic local JSON provider budget ledger (never resets across retries or restarts)."""

    def __init__(
        self,
        store_dir: Path,
        *,
        max_tokens_per_workspace: int = 200_000,
        max_calls_per_workspace: int = 500,
    ) -> None:
        self.store_dir = store_dir
        self.max_tokens_per_workspace = max_tokens_per_workspace
        self.max_calls_per_workspace = max_calls_per_workspace
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _ledger_path(self, workspace_id: str) -> Path:
        return self.store_dir / "workspaces" / workspace_id / "budget_ledger.json"

    def _lock_path(self, workspace_id: str) -> Path:
        return self.store_dir / "workspaces" / workspace_id / ".budget.lock"

    def _load(self, workspace_id: str) -> list[dict[str, Any]]:
        data = read_json(self._ledger_path(workspace_id), {"events": []})
        return list(data.get("events", [])) if isinstance(data, dict) else []

    def _save(self, workspace_id: str, events: list[dict[str, Any]]) -> None:
        atomic_write_json(self._ledger_path(workspace_id), {"events": events}, indent=2)

    def usage(self, workspace_id: str) -> dict[str, int]:
        events = self._load(workspace_id)
        return {
            "calls": sum(int(e.get("calls", 0)) for e in events),
            "tokens": sum(int(e.get("tokens", 0)) for e in events),
        }

    def detailed_usage(self, workspace_id: str) -> dict[str, int]:
        events = self._load(workspace_id)
        return {
            "calls": sum(int(e.get("calls", 0)) for e in events),
            "tokens": sum(int(e.get("tokens", 0)) for e in events),
            "ok_calls": sum(int(e.get("calls", 0)) for e in events if e.get("status") == "ok"),
            "failed_calls": sum(int(e.get("calls", 0)) for e in events if e.get("status") == "failed"),
            "budget_denied": sum(1 for e in events if e.get("status") == "budget_denied"),
            "throttled_calls": sum(
                int(e.get("calls", 0))
                for e in events
                if e.get("status") == "failed" and "throttl" in str(e.get("detail", "")).lower()
            ),
        }

    def reserve(
        self,
        workspace_id: str,
        *,
        provider: str,
        model_id: str,
        estimated_calls: int,
        estimated_tokens: int,
    ) -> None:
        cur = self.usage(workspace_id)
        if cur["calls"] + estimated_calls > self.max_calls_per_workspace:
            self.record_budget_denied(workspace_id, provider=provider, model_id=model_id, detail="call_budget_exceeded")
            raise BudgetExhaustedError(
                f"Workspace {workspace_id!r} exceeded call budget ({cur['calls']} + {estimated_calls} > {self.max_calls_per_workspace})."
            )
        if cur["tokens"] + estimated_tokens > self.max_tokens_per_workspace:
            self.record_budget_denied(workspace_id, provider=provider, model_id=model_id, detail="token_budget_exceeded")
            raise BudgetExhaustedError(
                f"Workspace {workspace_id!r} exceeded token budget ({cur['tokens']} + {estimated_tokens} > {self.max_tokens_per_workspace})."
            )

    def record_budget_denied(self, workspace_id: str, *, provider: str, model_id: str, detail: str) -> None:
        """Record a non-dispatched budget rejection without consuming actual network call quota."""
        with workspace_lock(self._lock_path(workspace_id)):
            events = self._load(workspace_id)
            events.append({
                "id": len(events) + 1,
                "workspace_id": workspace_id,
                "provider": provider,
                "model_id": model_id,
                "calls": 0,
                "tokens": 0,
                "status": "budget_denied",
                "detail": detail[:240],
            })
            self._save(workspace_id, events)

    def record_success(self, workspace_id: str, *, provider: str, model_id: str, calls: int, tokens: int) -> None:
        with workspace_lock(self._lock_path(workspace_id)):
            events = self._load(workspace_id)
            events.append({
                "id": len(events) + 1,
                "workspace_id": workspace_id,
                "provider": provider,
                "model_id": model_id,
                "calls": int(calls),
                "tokens": int(tokens),
                "status": "ok",
                "detail": "",
            })
            self._save(workspace_id, events)

    def record_failure(self, workspace_id: str, *, provider: str, model_id: str, detail: str, calls: int = 1) -> None:
        with workspace_lock(self._lock_path(workspace_id)):
            events = self._load(workspace_id)
            events.append({
                "id": len(events) + 1,
                "workspace_id": workspace_id,
                "provider": provider,
                "model_id": model_id,
                "calls": max(1, int(calls)),
                "tokens": 0,
                "status": "failed",
                "detail": detail[:240],
            })
            self._save(workspace_id, events)

    def import_events(self, workspace_id: str, events: Sequence[dict[str, Any]]) -> int:
        """One-time non-destructive migration helper preserving prior spending history."""
        with workspace_lock(self._lock_path(workspace_id)):
            existing = self._load(workspace_id)
            if existing:
                return len(existing)
            normalized = [dict(e, id=idx) for idx, e in enumerate(events, start=1)]
            self._save(workspace_id, normalized)
            return len(normalized)


def _safe_cache_stem(model_id: str, model_version: str, dimension: int, chunker_version: str) -> str:
    safe_model = "".join(ch if ch.isalnum() else "_" for ch in model_id.lower()).strip("_")
    safe_ver = "".join(ch if ch.isalnum() else "_" for ch in model_version.lower()).strip("_")
    safe_ck = "".join(ch if ch.isalnum() else "_" for ch in chunker_version.lower()).strip("_")
    return f"{safe_model}__{safe_ver}__{dimension}__{safe_ck}"


class EmbeddingCache:
    """Content-addressed local JSON vector cache preventing duplicate embedding calls."""

    def __init__(self, store_dir: Path) -> None:
        self.cache_dir = store_dir / "embedding_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, dict[str, list[float]]] = {}

    def _bucket_path(self, model_id: str, model_version: str, dimension: int, chunker_version: str) -> Path:
        return self.cache_dir / f"{_safe_cache_stem(model_id, model_version, dimension, chunker_version)}.json"

    def _manifest_path(self) -> Path:
        return self.cache_dir / "cache_manifest.json"

    def _load_bucket(self, model_id: str, model_version: str, dimension: int, chunker_version: str) -> dict[str, list[float]]:
        key = _safe_cache_stem(model_id, model_version, dimension, chunker_version)
        if key not in self._mem:
            raw = read_json(self._bucket_path(model_id, model_version, dimension, chunker_version), {})
            self._mem[key] = raw.get("vectors", {}) if isinstance(raw, dict) else {}
        return self._mem[key]

    def _save_bucket(self, model_id: str, model_version: str, dimension: int, chunker_version: str, bucket: dict[str, list[float]]) -> None:
        key = _safe_cache_stem(model_id, model_version, dimension, chunker_version)
        self._mem[key] = bucket
        atomic_write_json(
            self._bucket_path(model_id, model_version, dimension, chunker_version),
            {
                "model_id": model_id,
                "model_version": model_version,
                "dimension": dimension,
                "chunker_version": chunker_version,
                "entry_count": len(bucket),
                "vectors": bucket,
            },
        )
        manifest = read_json(self._manifest_path(), {"buckets": {}})
        manifest.setdefault("buckets", {})[key] = {
            "model_id": model_id,
            "model_version": model_version,
            "dimension": dimension,
            "chunker_version": chunker_version,
            "entry_count": len(bucket),
        }
        atomic_write_json(self._manifest_path(), manifest, indent=2)

    def get(self, spec: EmbeddingSpec, text_hash: str, chunker_version: str = CHUNKER_VERSION) -> tuple[float, ...] | None:
        bucket = self._load_bucket(spec.model_id, spec.model_version, spec.dimension, chunker_version)
        raw = bucket.get(text_hash)
        if raw is None or len(raw) != spec.dimension:
            return None
        return tuple(float(x) for x in raw)

    def put(self, spec: EmbeddingSpec, text_hash: str, vector: Sequence[float], chunker_version: str = CHUNKER_VERSION) -> None:
        if len(vector) != spec.dimension:
            raise ValueError(f"Vector dim mismatch: got {len(vector)}, expected {spec.dimension}")
        bucket = dict(self._load_bucket(spec.model_id, spec.model_version, spec.dimension, chunker_version))
        bucket[text_hash] = [float(x) for x in vector]
        self._save_bucket(spec.model_id, spec.model_version, spec.dimension, chunker_version, bucket)

    def put_many(
        self,
        *,
        model_id: str,
        model_version: str,
        dimension: int,
        chunker_version: str,
        entries: dict[str, Sequence[float]],
    ) -> int:
        bucket = dict(self._load_bucket(model_id, model_version, dimension, chunker_version))
        for th, vec in entries.items():
            if len(vec) != dimension:
                raise ValueError(f"Vector dim mismatch for {th}: got {len(vec)}, expected {dimension}")
            bucket[th] = [float(x) for x in vec]
        self._save_bucket(model_id, model_version, dimension, chunker_version, bucket)
        return len(bucket)

    def count(self, spec: EmbeddingSpec, chunker_version: str = CHUNKER_VERSION) -> int:
        return len(self._load_bucket(spec.model_id, spec.model_version, spec.dimension, chunker_version))


@dataclass(frozen=True)
class EmbeddingBatchResult:
    slot: str
    model_id: str | None
    dimension: int | None
    status: str  # "complete" | "unavailable" | "partial" | "budget_exhausted"
    vectors: dict[str, tuple[float, ...]]
    cache_hits: int
    provider_calls: int
    tokens_estimated: int
    error: str | None = None


def embed_eligible_chunks(
    *,
    workspace_id: str,
    chunks: Sequence[EvidenceChunk],
    slot: str,
    provider: EmbeddingProvider | None,
    cache: EmbeddingCache,
    ledger: BudgetLedger,
) -> EmbeddingBatchResult:
    """Embed non-rejected chunks assigned to `slot`, reusing cache and enforcing budget.

    Never fabricates pseudo-embeddings when provider is None or fails.
    """
    eligible = [
        c for c in chunks
        if c.embed_slot == slot and c.trust_level is not TrustLevel.REJECTED
    ]
    if provider is None:
        return EmbeddingBatchResult(
            slot=slot,
            model_id=None,
            dimension=None,
            status="unavailable",
            vectors={},
            cache_hits=0,
            provider_calls=0,
            tokens_estimated=0,
            error="provider_not_configured_or_offline",
        )
    if not eligible:
        return EmbeddingBatchResult(
            slot=slot,
            model_id=provider.spec.model_id,
            dimension=provider.spec.dimension,
            status="complete",
            vectors={},
            cache_hits=0,
            provider_calls=0,
            tokens_estimated=0,
        )

    vectors: dict[str, tuple[float, ...]] = {}
    misses: list[EvidenceChunk] = []
    cache_hits = 0
    for c in eligible:
        cached = cache.get(provider.spec, c.text_hash, c.chunker_version)
        if cached is not None:
            vectors[c.chunk_id] = cached
            cache_hits += 1
        else:
            misses.append(c)

    if not misses:
        return EmbeddingBatchResult(
            slot=slot,
            model_id=provider.spec.model_id,
            dimension=provider.spec.dimension,
            status="complete",
            vectors=vectors,
            cache_hits=cache_hits,
            provider_calls=0,
            tokens_estimated=0,
        )

    est_tokens = sum(c.token_estimate for c in misses)
    try:
        ledger.reserve(
            workspace_id,
            provider="embedding",
            model_id=provider.spec.model_id,
            estimated_calls=len(misses),
            estimated_tokens=est_tokens,
        )
    except BudgetExhaustedError as exc:
        return EmbeddingBatchResult(
            slot=slot,
            model_id=provider.spec.model_id,
            dimension=provider.spec.dimension,
            status="budget_exhausted",
            vectors=vectors,
            cache_hits=cache_hits,
            provider_calls=0,
            tokens_estimated=0,
            error=str(exc),
        )

    completed_calls = 0
    completed_tokens = 0
    batch_size = 8
    try:
        for start in range(0, len(misses), batch_size):
            batch = misses[start : start + batch_size]
            new_vecs = provider.embed_texts([c.contextual_text for c in batch])
            if len(new_vecs) != len(batch):
                raise RuntimeError("Provider returned mismatched vector count.")
            batch_tokens = 0
            to_cache: dict[str, tuple[float, ...]] = {}
            for c, vec in zip(batch, new_vecs):
                norm_vec = l2_normalize(vec) if provider.spec.normalized else tuple(vec)
                to_cache[c.text_hash] = norm_vec
                vectors[c.chunk_id] = norm_vec
                batch_tokens += c.token_estimate
            cache.put_many(
                model_id=provider.spec.model_id,
                model_version=provider.spec.model_version,
                dimension=provider.spec.dimension,
                chunker_version=batch[0].chunker_version,
                entries=to_cache,
            )
            completed_calls += len(batch)
            completed_tokens += batch_tokens
            ledger.record_success(
                workspace_id,
                provider="embedding",
                model_id=provider.spec.model_id,
                calls=len(batch),
                tokens=batch_tokens,
            )
        return EmbeddingBatchResult(
            slot=slot,
            model_id=provider.spec.model_id,
            dimension=provider.spec.dimension,
            status="complete",
            vectors=vectors,
            cache_hits=cache_hits,
            provider_calls=completed_calls,
            tokens_estimated=completed_tokens,
        )
    except Exception as exc:
        ledger.record_failure(workspace_id, provider="embedding", model_id=provider.spec.model_id, detail=str(exc))
        return EmbeddingBatchResult(
            slot=slot,
            model_id=provider.spec.model_id,
            dimension=provider.spec.dimension,
            status="partial" if vectors else "unavailable",
            vectors=vectors,
            cache_hits=cache_hits,
            provider_calls=completed_calls,
            tokens_estimated=completed_tokens,
            error=str(exc),
        )
