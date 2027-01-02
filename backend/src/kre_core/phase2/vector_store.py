"""Workspace- and generation-isolated vector storage (local JSON + Qdrant with strict validation)."""

from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from .contracts import EvidenceChunk, TrustLevel
from .embeddings import EmbeddingSpec
from .local_store import atomic_write_json, read_json
from .snapshot_cache import CacheStats, SnapshotArtifactCache

__all__ = [
    "DenseValidationReport",
    "JsonVectorStore",
    "QdrantVectorStore",
    "VectorHit",
    "VectorStore",
]


@dataclass(frozen=True)
class VectorHit:
    chunk_id: str
    workspace_id: str
    source_id: str
    source_version: str
    generation: str
    slot: str
    score: float
    trust_level: TrustLevel


@dataclass(frozen=True)
class DenseValidationReport:
    """Explicit readiness check verifying backend, model identity, dims, hashes, and generation."""

    ready: bool
    backend: str
    collection_or_path: str
    model_id: str
    dimension: int
    expected_chunks: int
    matched_chunks: int
    mismatched_chunks: int
    missing_chunks: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "backend": self.backend,
            "collection_or_path": self.collection_or_path,
            "model_id": self.model_id,
            "dimension": self.dimension,
            "expected_chunks": self.expected_chunks,
            "matched_chunks": self.matched_chunks,
            "mismatched_chunks": self.mismatched_chunks,
            "missing_chunks": self.missing_chunks,
            "error": self.error,
        }


class VectorStore(Protocol):
    def upsert_vectors(
        self,
        *,
        workspace_id: str,
        generation: str,
        spec: EmbeddingSpec,
        chunks: Sequence[EvidenceChunk],
        vectors: dict[str, tuple[float, ...]],
    ) -> int:
        ...

    def search(
        self,
        *,
        workspace_id: str,
        generation: str,
        spec: EmbeddingSpec,
        query_vector: Sequence[float],
        top_k: int = 10,
        source_ids: Sequence[str] | None = None,
        include_uncertain: bool = True,
    ) -> list[VectorHit]:
        ...

    def delete_generation(self, *, workspace_id: str, generation: str, spec: EmbeddingSpec) -> None:
        ...

    def count(self, *, workspace_id: str, generation: str, spec: EmbeddingSpec) -> int:
        ...

    def validate_compatibility(
        self,
        *,
        workspace_id: str,
        generation: str,
        spec: EmbeddingSpec,
        expected_chunks: Sequence[EvidenceChunk],
    ) -> DenseValidationReport:
        ...


class JsonVectorStore:
    """Zero-dependency local JSON cosine vector store (development fallback alongside Qdrant)."""

    def __init__(self, store_dir: Path, *, artifact_cache: SnapshotArtifactCache | None = None) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._cache = artifact_cache if artifact_cache is not None else SnapshotArtifactCache(max_entries=16, max_bytes=64 * 1024 * 1024)

    def cache_stats(self) -> CacheStats:
        return self._cache.stats()

    def _vec_path(self, workspace_id: str, generation: str, spec: EmbeddingSpec) -> Path:
        safe_model = "".join(ch if ch.isalnum() else "_" for ch in spec.model_id.lower()).strip("_")
        return (
            self.store_dir
            / "workspaces"
            / workspace_id
            / "generations"
            / generation
            / f"vectors_{spec.slot}_{safe_model}_{spec.dimension}.json"
        )

    def _load(self, workspace_id: str, generation: str, spec: EmbeddingSpec) -> dict[str, Any]:
        p = self._vec_path(workspace_id, generation, spec)
        default = {
            "workspace_id": workspace_id,
            "generation": generation,
            "slot": spec.slot,
            "model_id": spec.model_id,
            "model_version": spec.model_version,
            "dimension": spec.dimension,
            "items": {},
        }
        return self._cache.get_or_load(
            workspace_id=workspace_id,
            generation=generation,
            artifact_name=p.name,
            path=p,
            loader=lambda: read_json(p, default),
        )

    def upsert_vectors(
        self,
        *,
        workspace_id: str,
        generation: str,
        spec: EmbeddingSpec,
        chunks: Sequence[EvidenceChunk],
        vectors: dict[str, tuple[float, ...]],
    ) -> int:
        chunk_map = {c.chunk_id: c for c in chunks}
        data = self._load(workspace_id, generation, spec)
        items: dict[str, Any] = data.setdefault("items", {})
        written = 0
        for cid, vec in vectors.items():
            chunk = chunk_map.get(cid)
            if chunk is None or chunk.trust_level is TrustLevel.REJECTED:
                continue
            if chunk.workspace_id != workspace_id:
                raise ValueError(f"Cross-workspace vector rejected: {chunk.workspace_id!r} != {workspace_id!r}")
            if len(vec) != spec.dimension:
                raise ValueError(f"Vector dim mismatch for {spec.slot}: got {len(vec)}, expected {spec.dimension}")
            items[cid] = {
                "source_id": chunk.source_id,
                "source_version": chunk.source_version,
                "text_hash": chunk.text_hash,
                "chunker_version": chunk.chunker_version,
                "trust_level": str(chunk.trust_level),
                "vector": [float(x) for x in vec],
            }
            written += 1
        atomic_write_json(self._vec_path(workspace_id, generation, spec), data)
        return written

    def search(
        self,
        *,
        workspace_id: str,
        generation: str,
        spec: EmbeddingSpec,
        query_vector: Sequence[float],
        top_k: int = 10,
        source_ids: Sequence[str] | None = None,
        include_uncertain: bool = True,
    ) -> list[VectorHit]:
        if len(query_vector) != spec.dimension:
            raise ValueError(f"Query vector dim mismatch: got {len(query_vector)}, expected {spec.dimension}")
        allowed_sources = set(source_ids) if source_ids is not None else None
        if allowed_sources is not None and not allowed_sources:
            return []
        qnorm = math.sqrt(sum(v * v for v in query_vector))
        if qnorm == 0.0:
            return []
        data = self._load(workspace_id, generation, spec)
        if data.get("model_id") != spec.model_id or int(data.get("dimension", -1)) != spec.dimension:
            return []

        hits: list[VectorHit] = []
        for cid, rec in data.get("items", {}).items():
            if allowed_sources is not None and str(rec.get("source_id", "")) not in allowed_sources:
                continue
            trust = TrustLevel(rec["trust_level"])
            if trust is TrustLevel.REJECTED:
                continue
            if not include_uncertain and trust is TrustLevel.UNCERTAIN:
                continue
            vec = rec["vector"]
            if len(vec) != spec.dimension:
                continue
            vnorm = math.sqrt(sum(float(x) * float(x) for x in vec))
            if vnorm == 0.0:
                continue
            score = sum(float(a) * float(b) for a, b in zip(query_vector, vec)) / (qnorm * vnorm)
            hits.append(
                VectorHit(
                    chunk_id=cid,
                    workspace_id=workspace_id,
                    source_id=str(rec["source_id"]),
                    source_version=str(rec["source_version"]),
                    generation=generation,
                    slot=spec.slot,
                    score=round(score, 6),
                    trust_level=trust,
                )
            )
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]

    def delete_generation(self, *, workspace_id: str, generation: str, spec: EmbeddingSpec) -> None:
        self._vec_path(workspace_id, generation, spec).unlink(missing_ok=True)

    def count(self, *, workspace_id: str, generation: str, spec: EmbeddingSpec) -> int:
        return len(self._load(workspace_id, generation, spec).get("items", {}))

    def validate_compatibility(
        self,
        *,
        workspace_id: str,
        generation: str,
        spec: EmbeddingSpec,
        expected_chunks: Sequence[EvidenceChunk],
    ) -> DenseValidationReport:
        path = self._vec_path(workspace_id, generation, spec)
        eligible = [c for c in expected_chunks if c.embed_slot == spec.slot and c.trust_level is not TrustLevel.REJECTED]
        if not path.is_file():
            return DenseValidationReport(
                ready=False,
                backend="JsonVectorStore",
                collection_or_path=str(path),
                model_id=spec.model_id,
                dimension=spec.dimension,
                expected_chunks=len(eligible),
                matched_chunks=0,
                mismatched_chunks=0,
                missing_chunks=len(eligible),
                error="vector_file_missing",
            )
        data = self._load(workspace_id, generation, spec)
        if data.get("model_id") != spec.model_id or int(data.get("dimension", -1)) != spec.dimension:
            return DenseValidationReport(
                ready=False,
                backend="JsonVectorStore",
                collection_or_path=str(path),
                model_id=spec.model_id,
                dimension=spec.dimension,
                expected_chunks=len(eligible),
                matched_chunks=0,
                mismatched_chunks=len(eligible),
                missing_chunks=0,
                error="model_or_dimension_mismatch",
            )
        items = data.get("items", {})
        matched = mismatched = missing = 0
        for ch in eligible:
            rec = items.get(ch.chunk_id)
            if rec is None:
                missing += 1
            elif (
                rec.get("text_hash") != ch.text_hash
                or rec.get("source_version") != ch.source_version
                or len(rec.get("vector", [])) != spec.dimension
            ):
                mismatched += 1
            else:
                matched += 1
        ready = len(eligible) > 0 and missing == 0 and mismatched == 0
        return DenseValidationReport(
            ready=ready,
            backend="JsonVectorStore",
            collection_or_path=str(path),
            model_id=spec.model_id,
            dimension=spec.dimension,
            expected_chunks=len(eligible),
            matched_chunks=matched,
            mismatched_chunks=mismatched,
            missing_chunks=missing,
            error=None if ready else "incomplete_or_mismatched_vectors",
        )


class QdrantVectorStore:
    """Thin Qdrant adapter isolating collections strictly by (slot, model_id, dimension)."""

    def __init__(self, *, client: Any, collection_prefix: str = "kre") -> None:
        self._client = client
        self._prefix = collection_prefix

    def collection_name(self, spec: EmbeddingSpec) -> str:
        safe_model = "".join(ch if ch.isalnum() else "_" for ch in spec.model_id.lower()).strip("_")
        return f"{self._prefix}_{spec.slot}_{safe_model}_{spec.dimension}"

    def _ensure_collection(self, spec: EmbeddingSpec) -> str:
        from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

        name = self.collection_name(spec)
        if not self._client.collection_exists(name):
            self._client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=spec.dimension, distance=Distance.COSINE),
            )
            for field_name in ("workspace_id", "generation", "source_id", "trust_level"):
                self._client.create_payload_index(
                    collection_name=name,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
        return name

    def upsert_vectors(
        self,
        *,
        workspace_id: str,
        generation: str,
        spec: EmbeddingSpec,
        chunks: Sequence[EvidenceChunk],
        vectors: dict[str, tuple[float, ...]],
    ) -> int:
        from qdrant_client.models import PointStruct

        name = self._ensure_collection(spec)
        chunk_map = {c.chunk_id: c for c in chunks}
        points: list[Any] = []
        for cid, vec in vectors.items():
            chunk = chunk_map.get(cid)
            if chunk is None or chunk.trust_level is TrustLevel.REJECTED:
                continue
            if chunk.workspace_id != workspace_id:
                raise ValueError(f"Cross-workspace vector rejected: {chunk.workspace_id!r} != {workspace_id!r}")
            pid = str(uuid.UUID(hex=hashlib.sha256(f"{workspace_id}|{generation}|{cid}".encode("utf-8")).hexdigest()[:32]))
            points.append(
                PointStruct(
                    id=pid,
                    vector=list(vec),
                    payload={
                        "workspace_id": workspace_id,
                        "generation": generation,
                        "chunk_id": cid,
                        "source_id": chunk.source_id,
                        "source_version": chunk.source_version,
                        "text_hash": chunk.text_hash,
                        "model_id": spec.model_id,
                        "dimension": spec.dimension,
                        "kind": str(chunk.kind),
                        "trust_level": str(chunk.trust_level),
                    },
                )
            )
        for start in range(0, len(points), 64):
            self._client.upsert(collection_name=name, points=points[start : start + 64])
        return len(points)

    def search(
        self,
        *,
        workspace_id: str,
        generation: str,
        spec: EmbeddingSpec,
        query_vector: Sequence[float],
        top_k: int = 10,
        source_ids: Sequence[str] | None = None,
        include_uncertain: bool = True,
    ) -> list[VectorHit]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        allowed_sources = list(source_ids) if source_ids is not None else None
        if allowed_sources is not None and not allowed_sources:
            return []
        name = self.collection_name(spec)
        allowed_trust = ["verified", "uncertain"] if include_uncertain else ["verified"]
        must_conditions = [
            FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id)),
            FieldCondition(key="generation", match=MatchValue(value=generation)),
            FieldCondition(key="trust_level", match=MatchAny(any=allowed_trust)),
        ]
        if allowed_sources is not None:
            must_conditions.append(FieldCondition(key="source_id", match=MatchAny(any=allowed_sources)))
        flt = Filter(must=must_conditions)
        res = self._client.query_points(
            collection_name=name,
            query=list(query_vector),
            query_filter=flt,
            limit=top_k,
        )
        return [
            VectorHit(
                chunk_id=str(pt.payload["chunk_id"]),
                workspace_id=workspace_id,
                source_id=str(pt.payload["source_id"]),
                source_version=str(pt.payload["source_version"]),
                generation=generation,
                slot=spec.slot,
                score=round(float(pt.score), 6),
                trust_level=TrustLevel(pt.payload["trust_level"]),
            )
            for pt in res.points
        ]

    def delete_generation(self, *, workspace_id: str, generation: str, spec: EmbeddingSpec) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        name = self.collection_name(spec)
        if not self._client.collection_exists(name):
            return
        self._client.delete(
            collection_name=name,
            points_selector=Filter(
                must=[
                    FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id)),
                    FieldCondition(key="generation", match=MatchValue(value=generation)),
                ]
            ),
        )

    def count(self, *, workspace_id: str, generation: str, spec: EmbeddingSpec) -> int:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        name = self.collection_name(spec)
        if not self._client.collection_exists(name):
            return 0
        res = self._client.count(
            collection_name=name,
            count_filter=Filter(
                must=[
                    FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id)),
                    FieldCondition(key="generation", match=MatchValue(value=generation)),
                ]
            ),
            exact=True,
        )
        return int(res.count)

    def validate_compatibility(
        self,
        *,
        workspace_id: str,
        generation: str,
        spec: EmbeddingSpec,
        expected_chunks: Sequence[EvidenceChunk],
    ) -> DenseValidationReport:
        """Inspect actual Qdrant collection schema, metric, model/dim/hash/version payloads before marking ready."""
        from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue

        name = self.collection_name(spec)
        eligible = [c for c in expected_chunks if c.embed_slot == spec.slot and c.trust_level is not TrustLevel.REJECTED]
        try:
            if not self._client.collection_exists(name):
                return DenseValidationReport(
                    ready=False, backend="QdrantVectorStore", collection_or_path=name,
                    model_id=spec.model_id, dimension=spec.dimension,
                    expected_chunks=len(eligible), matched_chunks=0, mismatched_chunks=0,
                    missing_chunks=len(eligible), error="collection_missing",
                )
            info = self._client.get_collection(name)
            vec_cfg = info.config.params.vectors
            actual_dim = getattr(vec_cfg, "size", None)
            actual_dist = getattr(vec_cfg, "distance", None)
            if actual_dim != spec.dimension:
                return DenseValidationReport(
                    ready=False, backend="QdrantVectorStore", collection_or_path=name,
                    model_id=spec.model_id, dimension=spec.dimension,
                    expected_chunks=len(eligible), matched_chunks=0, mismatched_chunks=len(eligible),
                    missing_chunks=0, error=f"dimension_mismatch:{actual_dim}!={spec.dimension}",
                )
            expected_dist = Distance.COSINE if spec.metric.lower() == "cosine" else None
            if actual_dist is not None and expected_dist is not None and actual_dist != expected_dist:
                return DenseValidationReport(
                    ready=False, backend="QdrantVectorStore", collection_or_path=name,
                    model_id=spec.model_id, dimension=spec.dimension,
                    expected_chunks=len(eligible), matched_chunks=0, mismatched_chunks=len(eligible),
                    missing_chunks=0, error=f"metric_mismatch:{actual_dist}!={expected_dist}",
                )
            flt = Filter(
                must=[
                    FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id)),
                    FieldCondition(key="generation", match=MatchValue(value=generation)),
                ]
            )
            payload_by_cid: dict[str, dict[str, Any]] = {}
            offset = None
            while True:
                pts, offset = self._client.scroll(
                    collection_name=name,
                    scroll_filter=flt,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in pts:
                    pl = pt.payload or {}
                    cid = pl.get("chunk_id")
                    if cid:
                        payload_by_cid[str(cid)] = pl
                if offset is None or not pts:
                    break
            matched = mismatched = missing = 0
            for ch in eligible:
                pl = payload_by_cid.get(ch.chunk_id)
                if pl is None:
                    missing += 1
                elif (
                    pl.get("text_hash") != ch.text_hash
                    or pl.get("source_version") != ch.source_version
                    or (pl.get("model_id") not in (None, spec.model_id))
                    or (pl.get("dimension") not in (None, spec.dimension))
                ):
                    mismatched += 1
                else:
                    matched += 1
            ready = len(eligible) > 0 and missing == 0 and mismatched == 0
            return DenseValidationReport(
                ready=ready, backend="QdrantVectorStore", collection_or_path=name,
                model_id=spec.model_id, dimension=spec.dimension,
                expected_chunks=len(eligible), matched_chunks=matched, mismatched_chunks=mismatched,
                missing_chunks=missing, error=None if ready else "incomplete_or_mismatched_qdrant_points",
            )
        except Exception as exc:
            return DenseValidationReport(
                ready=False, backend="QdrantVectorStore", collection_or_path=name,
                model_id=spec.model_id, dimension=spec.dimension,
                expected_chunks=len(eligible), matched_chunks=0, mismatched_chunks=0,
                missing_chunks=len(eligible), error=f"{type(exc).__name__}: {str(exc)[:180]}",
            )
