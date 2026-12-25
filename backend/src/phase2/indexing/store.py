"""Qdrant-backed dense vector storage adapter with generation-isolated atomic publication."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock, RLock
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from phase2.embedding.persistence import atomic_write_json
from phase2.indexing.contracts import DenseIndexConfig, DenseIndexRecord, DenseIndexSearchHit


def deterministic_point_id(
    workspace_id: str,
    document: str,
    input_id: str,
    index_generation: str = "",
) -> str:
    """Generate a deterministic UUID5 per (workspace_id, document, input_id, index_generation)."""
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"{workspace_id}:{document}:{input_id}:{index_generation}"))


def _build_filter(
    workspace_id: str,
    *,
    document: str | None = None,
    evidence_type: str | None = None,
    index_generation: str | None = None,
    active_generations: list[str] | None = None,
    allowed_input_ids: frozenset[str] | None = None,
) -> qmodels.Filter:
    if not workspace_id:
        raise ValueError("workspace_id is required for dense index operations")
    must: list[qmodels.Condition] = [
        qmodels.FieldCondition(key="workspace_id", match=qmodels.MatchValue(value=workspace_id)),
    ]
    if document is not None:
        must.append(qmodels.FieldCondition(key="document", match=qmodels.MatchValue(value=document)))
    if evidence_type is not None:
        must.append(qmodels.FieldCondition(key="evidence_type", match=qmodels.MatchValue(value=evidence_type)))
    if index_generation is not None:
        must.append(qmodels.FieldCondition(key="index_generation", match=qmodels.MatchValue(value=index_generation)))
    elif active_generations is not None:
        must.append(qmodels.FieldCondition(key="index_generation", match=qmodels.MatchAny(any=active_generations)))
    if allowed_input_ids is not None:
        must.append(qmodels.FieldCondition(key="input_id", match=qmodels.MatchAny(any=sorted(allowed_input_ids))))
    return qmodels.Filter(must=must)


@dataclass
class _SharedLocalQdrantState:
    client: QdrantClient
    client_lock: RLock = field(default_factory=RLock)
    registry_lock: Lock = field(default_factory=Lock)
    doc_locks: dict[tuple[str, str], RLock] = field(default_factory=dict)
    active_generations: dict[tuple[str, str], str] = field(default_factory=dict)
    refcount: int = 0


_LOCAL_QDRANT_STATES: dict[Path, _SharedLocalQdrantState] = {}
_LOCAL_QDRANT_GUARD = Lock()


def _shared_local_qdrant(base: Path, registry_path: Path) -> _SharedLocalQdrantState:
    key = base.resolve()
    with _LOCAL_QDRANT_GUARD:
        state = _LOCAL_QDRANT_STATES.get(key)
        if state is not None:
            inner = getattr(state.client, "_client", None)
            flock = getattr(inner, "_flock_file", None)
            if flock is not None and not getattr(flock, "closed", False):
                state.refcount += 1
                return state
        client = QdrantClient(path=str(base))
        active: dict[tuple[str, str], str] = {}
        if registry_path.is_file():
            raw = json.loads(registry_path.read_text(encoding="utf-8"))
            for row in raw.get("active_generations", []):
                active[(str(row["workspace_id"]), str(row["document"]))] = str(row["generation"])
        state = _SharedLocalQdrantState(client=client, active_generations=active, refcount=1)
        _LOCAL_QDRANT_STATES[key] = state
        return state


class QdrantDenseIndexStore:
    """Dense vector store backed by QdrantClient with atomic generation switching."""

    def __init__(self, client: QdrantClient | None = None, *, path: Path | str | None = None) -> None:
        self._registry_path: Path | None = None
        self._shared_key: Path | None = None
        if client is not None:
            self.client = client
            self._registry_lock = Lock()
            self._client_lock = RLock()
            self._doc_locks: dict[tuple[str, str], RLock] = {}
            self._active_generations: dict[tuple[str, str], str] = {}
        elif path is not None:
            base = Path(path)
            base.mkdir(parents=True, exist_ok=True)
            self._registry_path = base / "active_generations.json"
            self._shared_key = base.resolve()
            state = _shared_local_qdrant(base, self._registry_path)
            self.client = state.client
            self._registry_lock = state.registry_lock
            self._client_lock = state.client_lock
            self._doc_locks = state.doc_locks
            self._active_generations = state.active_generations
        else:
            self.client = QdrantClient(":memory:")
            self._registry_lock = Lock()
            self._client_lock = RLock()
            self._doc_locks = {}
            self._active_generations = {}

        self._closed = False

    def close(self) -> None:
        """Release this store's reference; close the underlying local Qdrant client when unreferenced."""
        if self._closed:
            return
        self._closed = True
        if self._shared_key is None:
            close_fn = getattr(self.client, "close", None)
            if callable(close_fn):
                close_fn()
            return
        with _LOCAL_QDRANT_GUARD:
            state = _LOCAL_QDRANT_STATES.get(self._shared_key)
            if state is None:
                return
            state.refcount = max(0, state.refcount - 1)
            if state.refcount == 0:
                _LOCAL_QDRANT_STATES.pop(self._shared_key, None)
                close_fn = getattr(state.client, "close", None)
                if callable(close_fn):
                    close_fn()

    def document_lock(self, workspace_id: str, document: str) -> RLock:
        with self._registry_lock:
            key = (workspace_id, document)
            if key not in self._doc_locks:
                self._doc_locks[key] = RLock()
            return self._doc_locks[key]

    def _save_registry(self) -> None:
        if self._registry_path is None:
            return
        rows = [
            {"workspace_id": ws, "document": doc, "generation": gen}
            for (ws, doc), gen in sorted(self._active_generations.items())
        ]
        atomic_write_json(self._registry_path, {"schema_version": "1.0", "active_generations": rows})

    def get_active_generation(self, workspace_id: str, document: str) -> str | None:
        with self._registry_lock:
            return self._active_generations.get((workspace_id, document))

    def get_workspace_active_generations(self, workspace_id: str, *, document: str | None = None) -> list[str]:
        with self._registry_lock:
            if document is not None:
                gen = self._active_generations.get((workspace_id, document))
                return [gen] if gen is not None else []
            return sorted({gen for (ws, _doc), gen in self._active_generations.items() if ws == workspace_id})

    def activate_generation(self, workspace_id: str, document: str, generation_id: str) -> None:
        with self._registry_lock:
            self._active_generations[(workspace_id, document)] = generation_id
            self._save_registry()

    def deactivate_document(self, workspace_id: str, document: str) -> str | None:
        with self._registry_lock:
            prev = self._active_generations.pop((workspace_id, document), None)
            if prev is not None:
                self._save_registry()
            return prev

    def ensure_collection(self, config: DenseIndexConfig) -> None:
        """Create the Qdrant collection if missing, or verify vector dimensions and cosine metric."""
        with self._client_lock:
            if self.client.collection_exists(config.collection_name):
                info = self.client.get_collection(config.collection_name)
                params = info.config.params.vectors
                if isinstance(params, qmodels.VectorParams):
                    if params.size != config.dimensions:
                        raise ValueError(f"Collection {config.collection_name} has size={params.size}, expected {config.dimensions}")
                    if params.distance != qmodels.Distance.COSINE:
                        raise ValueError(f"Collection {config.collection_name} has distance={params.distance}, expected COSINE")
                return
            self.client.create_collection(
                collection_name=config.collection_name,
                vectors_config=qmodels.VectorParams(size=config.dimensions, distance=qmodels.Distance.COSINE),
            )

    def upsert_records(
        self,
        config: DenseIndexConfig,
        records: list[DenseIndexRecord],
        vectors_by_key: dict[str, list[float]],
    ) -> None:
        """Upsert dense vector points in bounded batches."""
        if not records:
            return
        self.ensure_collection(config)
        batch_size = max(1, config.batch_size)
        for i in range(0, len(records), batch_size):
            chunk = records[i : i + batch_size]
            points = []
            for rec in chunk:
                payload = asdict(rec)
                payload["heading_path"] = list(rec.heading_path)
                payload["page_refs"] = list(rec.page_refs)
                points.append(qmodels.PointStruct(
                    id=rec.point_id,
                    vector=vectors_by_key[rec.cache_key],
                    payload=payload,
                ))
            with self._client_lock:
                self.client.upsert(collection_name=config.collection_name, points=points, wait=True)

    def list_document_points(
        self,
        config: DenseIndexConfig,
        workspace_id: str,
        document: str,
        *,
        index_generation: str | None = None,
    ) -> list[Any]:
        """Scroll existing points belonging to (workspace_id, document), optionally filtered by generation."""
        with self._client_lock:
            if not self.client.collection_exists(config.collection_name):
                return []
            flt = _build_filter(workspace_id, document=document, index_generation=index_generation)
            points: list[Any] = []
            offset = None
            while True:
                batch, next_offset = self.client.scroll(
                    collection_name=config.collection_name,
                    scroll_filter=flt,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                points.extend(batch)
                if next_offset is None:
                    break
                offset = next_offset
            return points

    def delete_stale_generations(
        self,
        config: DenseIndexConfig,
        workspace_id: str,
        document: str,
        keep_generation_id: str,
        *,
        protected_generations: set[str] | frozenset[str] = frozenset(),
        claim_generation: Callable[[str], bool] | None = None,
        release_generation: Callable[[str], None] | None = None,
    ) -> int:
        """Delete points for (workspace_id, document) belonging to unreachable older generations."""
        keep = {keep_generation_id, *protected_generations}
        existing = self.list_document_points(config, workspace_id, document)
        by_gen: dict[str, list[str]] = {}
        for pt in existing:
            gen = str((pt.payload or {}).get("index_generation", ""))
            if gen not in keep:
                by_gen.setdefault(gen, []).append(str(pt.id))
        deleted = 0
        for gen, pt_ids in by_gen.items():
            if claim_generation is not None and not claim_generation(gen):
                continue
            try:
                with self._client_lock:
                    self.client.delete(
                        collection_name=config.collection_name,
                        points_selector=qmodels.PointIdsList(points=pt_ids),
                        wait=True,
                    )
                deleted += len(pt_ids)
            finally:
                if release_generation is not None:
                    release_generation(gen)
        return deleted

    def delete_generation(
        self,
        config: DenseIndexConfig,
        workspace_id: str,
        document: str,
        generation_id: str,
    ) -> int:
        """Delete points belonging only to a single staged/abandoned generation."""
        existing = self.list_document_points(config, workspace_id, document, index_generation=generation_id)
        if existing:
            with self._client_lock:
                self.client.delete(
                    collection_name=config.collection_name,
                    points_selector=qmodels.PointIdsList(points=[str(pt.id) for pt in existing]),
                    wait=True,
                )
        return len(existing)

    def delete_document(self, config: DenseIndexConfig, workspace_id: str, document: str) -> int:
        """Delete every point scoped to (workspace_id, document)."""
        existing = self.list_document_points(config, workspace_id, document)
        if not existing:
            return 0
        with self._client_lock:
            self.client.delete(
                collection_name=config.collection_name,
                points_selector=qmodels.FilterSelector(filter=_build_filter(workspace_id, document=document)),
                wait=True,
            )
        return len(existing)

    def search(
        self,
        config: DenseIndexConfig,
        workspace_id: str,
        query_vector: list[float],
        *,
        limit: int = 10,
        document: str | None = None,
        evidence_type: str | None = None,
        allowed_generations: list[str] | None = None,
        allowed_input_ids: frozenset[str] | None = None,
    ) -> list[DenseIndexSearchHit]:
        """Run cosine search strictly restricted to authorized active or committed generations."""
        with self._client_lock:
            if not self.client.collection_exists(config.collection_name):
                return []
            active_gens = (
                list(allowed_generations)
                if allowed_generations is not None
                else self.get_workspace_active_generations(workspace_id, document=document)
            )
            if not active_gens or allowed_input_ids == frozenset():
                return []
            flt = _build_filter(
                workspace_id,
                document=document,
                evidence_type=evidence_type,
                active_generations=active_gens,
                allowed_input_ids=allowed_input_ids,
            )
            res = self.client.query_points(
                collection_name=config.collection_name,
                query=query_vector,
                query_filter=flt,
                limit=limit,
                with_payload=True,
            )
        hits: list[DenseIndexSearchHit] = []
        for pt in res.points:
            p = pt.payload or {}
            hits.append(DenseIndexSearchHit(
                point_id=str(pt.id),
                score=float(pt.score),
                workspace_id=str(p["workspace_id"]),
                document=str(p["document"]),
                input_id=str(p["input_id"]),
                evidence_type=str(p["evidence_type"]),
                source_version=str(p["source_version"]),
                published_version=str(p["published_version"]),
                original_content_sha256=str(p["original_content_sha256"]),
                payload_sha256=str(p["payload_sha256"]),
                heading_path=tuple(p.get("heading_path") or ()),
                page_refs=tuple(int(x) for x in (p.get("page_refs") or ())),
                text=str(p.get("text", "")),
                index_generation=str(p.get("index_generation", "")),
            ))
        return hits


