"""Combined atomic baseline pipeline orchestrating Phase 1, Phase 2 indexing, datasets, and Knowledge Map."""

from __future__ import annotations

import json
import random
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

from phase1.datasets import HeaderPolicy, extract_dataset, load_dataset
from phase2.chunking.service import chunk_document_dir
from phase2.datasets.contracts import DatasetRegistration
from phase2.datasets.discovery import build_dataset_lexical_records
from phase2.datasets.provider import JsonlDatasetProvider
from phase2.datasets.registry import DatasetRegistry
from phase2.embedding.admission import load_document_admission_inputs, load_document_rejections
from phase2.embedding.batch import embed_document
from phase2.embedding.cache import EmbeddingCache
from phase2.embedding.contracts import ApprovedInputGate
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.indexing.contracts import DenseIndexConfig, DocumentIndexResult
from phase2.indexing.lexical_contracts import DocumentLexicalResult, LexicalIndexConfig
from phase2.indexing.lexical_service import index_document_lexical
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.service import index_document
from phase2.indexing.store import QdrantDenseIndexStore
from phase2.knowledge_map.builder import build_dataset_map_for_registration, build_document_map
from phase2.knowledge_map.contracts import DocumentMap, SourceSummary
from phase2.knowledge_map.store import KnowledgeMapStore, StaleKnowledgeMap
from phase2.pipeline.canonical import CanonicalPublication
from phase2.pipeline.commit_store import PublicationCommitStore
from phase2.pipeline.contracts import (
    AttemptRecord,
    CommitPointer,
    CorruptedArtifactError,
    ExecutionState,
    FailureKind,
    PipelineResult,
    PipelineStage,
    PublicationConflictError,
    ThrottledError,
    TransientStorageError,
    WorkspaceSnapshot,
    UnauthorizedPublicationError,
    UncertainProviderOutcomeError,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _files_digest(*paths: Path) -> str | None:
    h = sha256()
    for p in paths:
        if not p.is_file():
            return None
        h.update(p.read_bytes())
    return h.hexdigest()


class _OfflineCacheOnlyClient:
    """Rejects live provider calls while allowing embed_document to reuse verified cache entries."""

    def embed(self, *args: Any, **kwargs: Any) -> Any:
        raise UnauthorizedPublicationError("Live embedding provider calls are disabled in offline pipeline mode")


def classify_failure(exc: BaseException) -> FailureKind:
    if isinstance(exc, (UnauthorizedPublicationError, UncertainProviderOutcomeError)):
        return "permanent"
    if isinstance(exc, (PublicationConflictError, StaleKnowledgeMap)):
        return "conflict"
    if isinstance(exc, CorruptedArtifactError):
        return "corrupted"
    if isinstance(exc, ThrottledError):
        return "throttled"
    if isinstance(exc, (TransientStorageError, sqlite3.OperationalError, TimeoutError, ConnectionError)):
        return "transient"
    return "permanent"


def _validate_commit_bundle(
    *,
    workspace_id: str,
    document_id: str,
    source_version: str,
    published_version: str,
    doc_map: DocumentMap,
    pointer: CommitPointer,
    dense_result: DocumentIndexResult | None,
    bm25_result: DocumentLexicalResult | None,
    registration: DatasetRegistration | None = None,
) -> None:
    if (
        (doc_map.workspace_id, doc_map.document_id, doc_map.source_version, doc_map.published_version)
        != (workspace_id, document_id, source_version, published_version)
        or (pointer.workspace_id, pointer.document_id, pointer.source_version, pointer.published_version)
        != (workspace_id, document_id, source_version, published_version)
    ):
        raise ValueError("Commit bundle identity mismatch")
    if dense_result is not None and (
        dense_result.index_generation != pointer.dense_generation
        or doc_map.dense.generation != pointer.dense_generation
    ):
        raise ValueError("Commit bundle dense generation mismatch")
    if bm25_result is not None and bm25_result.status != "UNAVAILABLE" and (
        bm25_result.index_generation != pointer.bm25_generation
        or doc_map.bm25.generation != pointer.bm25_generation
    ):
        raise ValueError("Commit bundle BM25 generation mismatch")
    if registration is not None:
        if doc_map.dataset is None or doc_map.dataset.artifact_id != registration.artifact_id:
            raise ValueError("Commit bundle dataset artifact mismatch")
        if doc_map.dataset.capabilities.dense_discovery != (pointer.dense_generation is not None):
            raise ValueError("Commit bundle dense capability declaration mismatch")
        if doc_map.dataset.capabilities.lexical_discovery != (pointer.bm25_generation is not None):
            raise ValueError("Commit bundle lexical capability declaration mismatch")


class CombinedBaselinePipeline:
    """Orchestrates staged validation, bounded retries, and atomic baseline commits."""

    def __init__(
        self,
        *,
        commit_store: PublicationCommitStore,
        knowledge_map: KnowledgeMapStore,
        dense_store: QdrantDenseIndexStore | None = None,
        lexical_store: BM25LexicalIndexStore | None = None,
        dataset_registry: DatasetRegistry | None = None,
        dataset_provider: JsonlDatasetProvider | None = None,
        embedding_cache_path: Path | None = None,
        dense_config: DenseIndexConfig | None = None,
        lexical_config: LexicalIndexConfig | None = None,
        max_retries: int = 2,
        base_backoff_s: float = 0.05,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._commits = commit_store
        self._map = knowledge_map
        self._dense = dense_store
        self._lexical = lexical_store
        self._registry = dataset_registry
        self._provider = dataset_provider
        self._cache_path = embedding_cache_path
        self._dense_config = dense_config or DenseIndexConfig()
        self._lexical_config = lexical_config or LexicalIndexConfig()
        self._max_retries = max(0, min(2, max_retries))
        self._base_backoff_s = base_backoff_s
        self._sleep = sleep_fn
        self._rng = rng or random.Random(0)

    def _backoff(self, attempt_idx: int) -> float:
        if self._base_backoff_s <= 0:
            return 0.0
        delay = self._base_backoff_s * (2**attempt_idx)
        jitter = self._rng.uniform(0.0, delay * 0.25)
        self._sleep(delay + jitter)
        return round((delay + jitter) * 1000.0, 2)

    def _cleanup_abandoned_generations(
        self,
        workspace_id: str,
        search_key: str,
        *,
        new_dense_gen: str | None,
        new_bm25_gen: str | None,
    ) -> None:
        """Delete only this execution's staged/abandoned generations; never touch committed ones."""
        if self._dense is not None and new_dense_gen is not None:
            with self._dense.document_lock(workspace_id, search_key):
                if self._dense.get_active_generation(workspace_id, search_key) != new_dense_gen:
                    self._dense.delete_generation(self._dense_config, workspace_id, search_key, new_dense_gen)
        if self._lexical is not None and new_bm25_gen is not None:
            with self._lexical.document_lock(workspace_id, search_key):
                if self._lexical.get_active_generation(workspace_id, search_key) != new_bm25_gen:
                    self._lexical.delete_generation(workspace_id, search_key, new_bm25_gen)

    def _post_commit_cleanup(
        self,
        workspace_id: str,
        document_id: str,
        search_key: str,
        *,
        keep_dense_gen: str | None,
        keep_bm25_gen: str | None,
    ) -> tuple[str, ...]:
        """Best-effort cleanup after authoritative commit; deletes only proven unreachable generations."""
        warnings: list[str] = []
        try:
            protected = self._commits.protected_generations(workspace_id, document_id)
            claim = lambda gen: self._commits.try_claim_cleanup(workspace_id, document_id, gen)
            release = lambda gen: self._commits.release_cleanup(workspace_id, document_id, gen)
            if self._dense is not None and keep_dense_gen is not None:
                with self._dense.document_lock(workspace_id, search_key):
                    self._dense.delete_stale_generations(
                        self._dense_config,
                        workspace_id,
                        search_key,
                        keep_dense_gen,
                        protected_generations=protected,
                        claim_generation=claim,
                        release_generation=release,
                    )
            if self._lexical is not None and keep_bm25_gen is not None:
                with self._lexical.document_lock(workspace_id, search_key):
                    self._lexical.delete_stale_generations(
                        workspace_id,
                        search_key,
                        keep_bm25_gen,
                        protected_generations=protected,
                        claim_generation=claim,
                        release_generation=release,
                    )
            self._commits.cleanup_unreferenced_workspace_snapshots(workspace_id)
        except Exception:
            warnings.append("post_commit_cleanup_failed")
        return tuple(warnings)

    def _run_with_retries(
        self,
        *,
        workspace_id: str,
        document_id: str,
        search_key: str,
        source_version: str,
        published_version: str,
        kind: str,
        artifact_dir: str | None,
        run_once: Callable[[ExecutionState, dict[str, float]], tuple[PipelineResult, str | None, str | None]],
        regenerator: Callable[[PipelineStage], None] | None = None,
    ) -> PipelineResult:
        state = self._commits.load_execution_state(workspace_id, document_id, source_version, published_version)
        if state is None:
            state = ExecutionState(
                workspace_id=workspace_id,
                document_id=document_id,
                source_version=source_version,
                published_version=published_version,
                publication_id=uuid.uuid4().hex[:16],
                kind=kind,  # type: ignore[arg-type]
                artifact_dir=artifact_dir,
                updated_at=_utc_now(),
            )
            self._commits.save_execution_state(state)

        previous_pointer = self._commits.get_pointer(workspace_id, document_id)
        start_pub_id = previous_pointer.publication_id if previous_pointer else None
        start_fence = previous_pointer.fence_revision if previous_pointer else 0
        if previous_pointer is not None and previous_pointer.status == "DELETED":
            return PipelineResult(
                status="FAILED",
                commit_pointer=previous_pointer,
                previous_pointer=previous_pointer,
                knowledge_map_summary=None,
                dense_result=None,
                bm25_result=None,
                dataset_registration=None,
                stage_timings_ms={},
                attempts=tuple(state.attempts),
                failed_stage="commit",
                failure_kind="permanent",
                failure_reason="Document publication is blocked by deletion or revocation fence",
            )
        if (
            previous_pointer is not None
            and previous_pointer.status != "DELETED"
            and (previous_pointer.source_version, previous_pointer.published_version) == (source_version, published_version)
            and (state.status == "COMMITTED" or previous_pointer.publication_id == state.publication_id)
        ):
            if state.status != "COMMITTED":
                state.status = "COMMITTED"
                state.updated_at = _utc_now()
                self._commits.save_execution_state(state)
            summary = self._map.get_snapshot(workspace_id, document_id, source_version, published_version)
            return PipelineResult(
                status="DEGRADED" if previous_pointer.status == "DEGRADED" else "PUBLISHED",
                commit_pointer=previous_pointer,
                previous_pointer=previous_pointer,
                knowledge_map_summary=summary,
                dense_result=None,
                bm25_result=None,
                dataset_registration=None,
                stage_timings_ms={},
                attempts=tuple(state.attempts),
                limitations=previous_pointer.limitations,
            )

        max_attempts = self._max_retries + 1
        attempts: list[AttemptRecord] = list(state.attempts)
        if state.status == "FAILED" or len(attempts) >= max_attempts:
            return PipelineResult(
                status="FAILED",
                commit_pointer=previous_pointer,
                previous_pointer=previous_pointer,
                knowledge_map_summary=None,
                dense_result=None,
                bm25_result=None,
                dataset_registration=None,
                stage_timings_ms={},
                attempts=tuple(attempts),
                failed_stage=state.failed_stage,
                failure_kind=state.failure_kind or "permanent",
                failure_reason=state.failure_reason or "Retry budget already exhausted across restarts",
            )

        timings: dict[str, float] = {}
        while len(attempts) < max_attempts:
            attempt_num = len(attempts) + 1
            staged_gens: list[str | None] = [None, None]
            try:
                result, new_dense_gen, new_bm25_gen = run_once(state, timings, start_pub_id, start_fence)
                staged_gens[0], staged_gens[1] = new_dense_gen, new_bm25_gen
            except Exception as exc:
                latest_pointer = self._commits.get_pointer(workspace_id, document_id)
                already_committed = (
                    latest_pointer is not None
                    and latest_pointer.status != "DELETED"
                    and latest_pointer.publication_id == state.publication_id
                )
                if already_committed:
                    try:
                        state.status = "COMMITTED"
                        state.updated_at = _utc_now()
                        self._commits.save_execution_state(state)
                    except Exception:
                        pass
                    summary = self._map.get_snapshot(
                        workspace_id, document_id, source_version, published_version,
                        digest=latest_pointer.knowledge_map_digest,
                    )
                    return PipelineResult(
                        status="DEGRADED" if latest_pointer.status == "DEGRADED" else "PUBLISHED",
                        commit_pointer=latest_pointer,
                        previous_pointer=previous_pointer,
                        knowledge_map_summary=summary,
                        dense_result=None,
                        bm25_result=None,
                        dataset_registration=None,
                        stage_timings_ms=timings,
                        attempts=tuple(attempts),
                        limitations=tuple(dict.fromkeys([*latest_pointer.limitations, "post_commit_exception"])),
                    )
                self._cleanup_abandoned_generations(
                    workspace_id,
                    search_key,
                    new_dense_gen=getattr(exc, "_staged_dense_gen", staged_gens[0]),
                    new_bm25_gen=getattr(exc, "_staged_bm25_gen", staged_gens[1]),
                )
                kind_err = classify_failure(exc)
                failed_stage: PipelineStage = getattr(exc, "_pipeline_stage", state.failed_stage or "commit")
                if kind_err == "corrupted" and failed_stage in state.completed_stages:
                    state.completed_stages.remove(failed_stage)
                    state.stage_digests.pop(failed_stage, None)

                latest_pointer = self._commits.get_pointer(workspace_id, document_id)
                revoked = latest_pointer is not None and latest_pointer.status == "DELETED"
                can_retry = (
                    not revoked
                    and len(attempts) + 1 < max_attempts
                    and kind_err in {"transient", "throttled", "conflict", "corrupted"}
                )
                backoff_ms = self._backoff(len(attempts)) if can_retry else 0.0
                record = AttemptRecord(
                    attempt=attempt_num,
                    stage=failed_stage,
                    failure_kind="permanent" if revoked else kind_err,
                    reason=str(exc),
                    backoff_ms=backoff_ms,
                    timestamp=_utc_now(),
                )
                attempts.append(record)
                state.attempts = attempts
                state.failed_stage = failed_stage
                state.failure_kind = record.failure_kind
                state.failure_reason = str(exc)
                state.status = "IN_PROGRESS" if can_retry else "FAILED"
                state.updated_at = _utc_now()
                self._commits.save_execution_state(state)
                if not can_retry:
                    return PipelineResult(
                        status="FAILED",
                        commit_pointer=latest_pointer,
                        previous_pointer=previous_pointer,
                        knowledge_map_summary=None,
                        dense_result=None,
                        bm25_result=None,
                        dataset_registration=None,
                        stage_timings_ms=timings,
                        attempts=tuple(attempts),
                        failed_stage=failed_stage,
                        failure_kind=record.failure_kind,
                        failure_reason=str(exc),
                    )
                if kind_err == "corrupted" and regenerator is not None:
                    regenerator(failed_stage)
                continue
            try:
                state.status = "COMMITTED"
                state.updated_at = _utc_now()
                self._commits.save_execution_state(state)
            except Exception:
                return replace(
                    result,
                    limitations=(*result.limitations, "execution_state_settlement_failed"),
                )
            return result
        raise AssertionError("Unreachable retry termination")

    def publish_document(
        self,
        doc_dir: Path,
        *,
        workspace_id: str,
        gate: ApprovedInputGate | None = None,
        allow_degraded_lexical: bool = True,
        authorized: bool = True,
        stage_runner: Callable[[ExecutionState], None] | None = None,
        regenerator: Callable[[PipelineStage], None] | None = None,
    ) -> PipelineResult:
        """Run or resume combined document publication with genuine staging and atomic commit."""
        if not workspace_id.strip():
            raise UnauthorizedPublicationError("workspace_id is required")
        if not authorized:
            raise UnauthorizedPublicationError("Workspace publication authorization denied")

        blocks_path = doc_dir / "blocks.json"
        if not blocks_path.is_file():
            raise CorruptedArtifactError(f"Missing blocks.json in {doc_dir}")
        blocks = json.loads(blocks_path.read_text(encoding="utf-8"))
        document_id = str(blocks.get("document_id") or doc_dir.name)
        source_version = str(blocks.get("source_version") or "")
        published_version = str(blocks.get("published_version") or "")
        if not source_version or not published_version:
            raise ValueError(f"Missing source/published version in {blocks_path}")

        def _run_once(
            state: ExecutionState,
            timings: dict[str, float],
            expected_pub_id: str | None,
            expected_fence: int,
        ) -> tuple[PipelineResult, str | None, str | None]:
            new_dense_gen: str | None = None
            new_bm25_gen: str | None = None
            stage: PipelineStage = "chunking"
            try:
                if stage_runner is not None:
                    stage_runner(state)

                stage = "chunking"
                chunked_digest = _files_digest(doc_dir / "chunked.json", doc_dir / "embedding_inputs.json")
                if "chunking" not in state.completed_stages or chunked_digest != state.stage_digests.get("chunking"):
                    t0 = time.perf_counter()
                    if not (doc_dir / "chunked.json").is_file():
                        chunk_document_dir(doc_dir)
                    if not (doc_dir / "embedding_inputs.json").is_file():
                        chunked_bytes = (doc_dir / "chunked.json").read_bytes()
                        manifest = build_embedding_inputs(
                            json.loads(chunked_bytes),
                            artifact_sha256=sha256(chunked_bytes).hexdigest(),
                            integrity="chunked.json",
                        )
                        (doc_dir / "embedding_inputs.json").write_bytes(encode_manifest(manifest))
                    timings["chunking"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    if "chunking" not in state.completed_stages:
                        state.completed_stages.append("chunking")
                    state.stage_digests["chunking"] = _files_digest(
                        doc_dir / "chunked.json", doc_dir / "embedding_inputs.json",
                    ) or ""
                    self._commits.save_execution_state(state)

                stage = "embedding_preparation"
                if "embedding_preparation" not in state.completed_stages:
                    t0 = time.perf_counter()
                    load_document_admission_inputs(doc_dir)
                    load_document_rejections(doc_dir)
                    timings["embedding_preparation"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    state.completed_stages.append("embedding_preparation")
                    self._commits.save_execution_state(state)

                stage = "embedding_generation"
                limitations: list[str] = []
                emb_digest = _files_digest(doc_dir / "embedding_readiness.json", doc_dir / "embedding_payloads.json")
                if "embedding_generation" not in state.completed_stages or emb_digest != state.stage_digests.get(
                    "embedding_generation"
                ):
                    t0 = time.perf_counter()
                    readiness_ok = emb_digest is not None
                    if not readiness_ok and self._cache_path is not None:
                        emb_res = embed_document(
                            doc_dir,
                            workspace_id=workspace_id,
                            cache=EmbeddingCache.load(self._cache_path),
                            cache_path=self._cache_path,
                            gate=gate,
                            execute=False,
                            client=_OfflineCacheOnlyClient(),  # type: ignore[arg-type]
                            readiness_dir=doc_dir.parent,
                        )
                        if any(r.status == "planned" for r in emb_res.records):
                            (doc_dir / "embedding_readiness.json").unlink(missing_ok=True)
                            (doc_dir / "embedding_payloads.json").unlink(missing_ok=True)
                    timings["embedding_generation"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    if "embedding_generation" not in state.completed_stages:
                        state.completed_stages.append("embedding_generation")
                    state.stage_digests["embedding_generation"] = (
                        _files_digest(doc_dir / "embedding_readiness.json", doc_dir / "embedding_payloads.json") or ""
                    )
                    self._commits.save_execution_state(state)

                stage = "dense_indexing"
                dense_result: DocumentIndexResult | None = None
                if self._dense is not None and self._cache_path is not None and (
                    doc_dir / "embedding_readiness.json"
                ).is_file():
                    t0 = time.perf_counter()
                    cache = EmbeddingCache.load(self._cache_path)
                    pre_dense_gen = uuid.uuid4().hex[:16]
                    new_dense_gen = pre_dense_gen
                    state.staged_dense_gen = pre_dense_gen
                    self._commits.save_execution_state(state)
                    dense_result = index_document(
                        doc_dir,
                        workspace_id=workspace_id,
                        cache=cache,
                        store=self._dense,
                        config=self._dense_config,
                        activate=False,
                        cleanup_stale=False,
                        generation_id=pre_dense_gen,
                    )
                    new_dense_gen = dense_result.index_generation or None
                    state.staged_dense_gen = new_dense_gen
                    self._commits.save_execution_state(state)
                    timings["dense_indexing"] = round((time.perf_counter() - t0) * 1000.0, 2)
                elif not allow_degraded_lexical:
                    raise ValueError("Dense indexing is required and unavailable")
                else:
                    limitations.append("dense_publication_unavailable")

                stage = "bm25_indexing"
                bm25_result: DocumentLexicalResult | None = None
                if self._lexical is not None:
                    t0 = time.perf_counter()
                    pre_bm25_gen = uuid.uuid4().hex[:16]
                    new_bm25_gen = pre_bm25_gen
                    state.staged_bm25_gen = pre_bm25_gen
                    self._commits.save_execution_state(state)
                    bm25_result = index_document_lexical(
                        doc_dir,
                        workspace_id=workspace_id,
                        store=self._lexical,
                        config=self._lexical_config,
                        gate=gate,
                        activate=False,
                        cleanup_stale=False,
                        generation_id=pre_bm25_gen,
                    )
                    new_bm25_gen = (bm25_result.index_generation or None) if bm25_result.status != "UNAVAILABLE" else None
                    state.staged_bm25_gen = new_bm25_gen
                    self._commits.save_execution_state(state)
                    timings["bm25_indexing"] = round((time.perf_counter() - t0) * 1000.0, 2)

                stage = "knowledge_map"
                t0 = time.perf_counter()
                doc_map = build_document_map(
                    doc_dir,
                    workspace_id=workspace_id,
                    dense_result=dense_result,
                    dense_store=self._dense,
                    dense_config=self._dense_config,
                    lexical_result=bm25_result,
                    lexical_store=self._lexical,
                    allow_staged=True,
                )
                staged_map = self._map.stage(doc_map)
                timings["knowledge_map"] = round((time.perf_counter() - t0) * 1000.0, 2)

                stage = "commit"
                t0 = time.perf_counter()
                prev = previous_pointer = self._commits.get_pointer(workspace_id, document_id)
                degraded = dense_result is None or dense_result.status == "UNAVAILABLE"
                filename = blocks.get("filename")
                canonical = (CanonicalPublication.capture(doc_dir, (document_id, source_version, published_version))
                             if isinstance(filename, str) and Path(filename).suffix.lower() in {".pdf", ".txt", ".log", ".md"} else None)
                pointer = CommitPointer(
                    workspace_id=workspace_id,
                    document_id=document_id,
                    search_key=doc_dir.name,
                    source_version=source_version,
                    published_version=published_version,
                    publication_id=state.publication_id,
                    kind="document",
                    status="DEGRADED" if degraded else "ACTIVE",
                    artifact_dir=str(doc_dir.resolve()),
                    canonical_digest=canonical.digest if canonical else None,
                    dense_generation=new_dense_gen,
                    dense_status=dense_result.status if dense_result else "UNAVAILABLE",
                    dense_digest=dense_result.index_sha256 if dense_result else None,
                    bm25_generation=new_bm25_gen,
                    bm25_status=bm25_result.status if bm25_result else "UNAVAILABLE",
                    bm25_digest=bm25_result.index_sha256 if bm25_result else None,
                    knowledge_map_revision=staged_map.prior_revision + 1,
                    knowledge_map_digest=sha256(doc_map.model_dump_json().encode()).hexdigest(),
                    fence_revision=expected_fence + 1,
                    limitations=tuple(dict.fromkeys([*limitations, *doc_map.limitations])),
                    committed_at=_utc_now(),
                )
                _validate_commit_bundle(
                    workspace_id=workspace_id,
                    document_id=document_id,
                    source_version=source_version,
                    published_version=published_version,
                    doc_map=doc_map,
                    pointer=pointer,
                    dense_result=dense_result,
                    bm25_result=bm25_result,
                )
                committed = self._commits.commit(
                    pointer,
                    expected_previous_publication_id=expected_pub_id,
                    expected_fence_revision=expected_fence,
                    canonical=canonical,
                )
            except Exception as exc:
                setattr(exc, "_pipeline_stage", stage)
                setattr(exc, "_staged_dense_gen", new_dense_gen)
                setattr(exc, "_staged_bm25_gen", new_bm25_gen)
                raise

            # Commit succeeded: post-commit activation/maintenance never rolls back or retries commit.
            maintenance_warnings: list[str] = []
            summary: SourceSummary | None = self._map.get_snapshot(
                workspace_id, document_id, source_version, published_version,
            )
            try:
                if self._dense is not None and new_dense_gen is not None:
                    with self._dense.document_lock(workspace_id, doc_dir.name):
                        self._dense.activate_generation(workspace_id, doc_dir.name, new_dense_gen)
                if self._lexical is not None and new_bm25_gen is not None:
                    with self._lexical.document_lock(workspace_id, doc_dir.name):
                        self._lexical.activate_generation(workspace_id, doc_dir.name, new_bm25_gen)
                summary = self._map.publish(staged_map)
            except Exception:
                maintenance_warnings.append("post_commit_maintenance_incomplete")
            cleanup_warnings = self._post_commit_cleanup(
                workspace_id, document_id, doc_dir.name, keep_dense_gen=new_dense_gen, keep_bm25_gen=new_bm25_gen,
            )
            timings["commit"] = round((time.perf_counter() - t0) * 1000.0, 2)
            all_lims = tuple(dict.fromkeys([*committed.limitations, *maintenance_warnings, *cleanup_warnings]))
            return (
                PipelineResult(
                    status="DEGRADED" if degraded else "PUBLISHED",
                    commit_pointer=committed,
                    previous_pointer=prev,
                    knowledge_map_summary=summary,
                    dense_result=dense_result,
                    bm25_result=bm25_result,
                    dataset_registration=None,
                    stage_timings_ms=timings,
                    attempts=tuple(state.attempts),
                    limitations=all_lims,
                ),
                new_dense_gen,
                new_bm25_gen,
            )

        return self._run_with_retries(
            workspace_id=workspace_id,
            document_id=document_id,
            search_key=doc_dir.name,
            source_version=source_version,
            published_version=published_version,
            kind="document",
            artifact_dir=str(doc_dir.resolve()),
            run_once=_run_once,
            regenerator=regenerator,
        )

    def publish_dataset(
        self,
        *,
        workspace_id: str,
        document_id: str,
        source_path: Path | None = None,
        artifact_dir: Path | None = None,
        artifact_output_root: Path | None = None,
        source_version: str | None = None,
        header_policy: HeaderPolicy = "auto",
        sheet_header_policies: dict[str | int, HeaderPolicy] | None = None,
        schema_authorized: bool = True,
        authorized: bool = True,
        stage_runner: Callable[[ExecutionState], None] | None = None,
    ) -> PipelineResult:
        """Extract/verify, stage registration/BM25/map, and atomically commit a dataset."""
        if not workspace_id.strip():
            raise UnauthorizedPublicationError("workspace_id is required")
        if not authorized:
            raise UnauthorizedPublicationError("Workspace dataset publication authorization denied")
        if self._registry is None or self._provider is None:
            raise ValueError("Dataset publication requires DatasetRegistry and JsonlDatasetProvider")

        if artifact_dir is None:
            if source_path is None or artifact_output_root is None:
                raise ValueError("Dataset publication requires artifact_dir or (source_path, artifact_output_root)")
            artifact = extract_dataset(
                source_path,
                artifact_output_root,
                workspace_id=workspace_id,
                document_id=document_id,
                source_version=source_version,
                header_policy=header_policy,
                sheet_header_policies=sheet_header_policies,
                schema_authorized=schema_authorized,
                include_samples=False,
            )
            resolved_dir = artifact.directory
            resolved_version = artifact.manifest.source_version
        else:
            if source_version is None:
                raise ValueError("source_version is required when registering an existing artifact_dir")
            artifact = load_dataset(
                artifact_dir, workspace_id=workspace_id, document_id=document_id, source_version=source_version,
            )
            resolved_dir = artifact.directory
            resolved_version = source_version

        published_generation = f"ds:{artifact.manifest.artifact_id[:16]}"

        def _run_once(
            state: ExecutionState,
            timings: dict[str, float],
            expected_pub_id: str | None,
            expected_fence: int,
        ) -> tuple[PipelineResult, str | None, str | None]:
            new_bm25_gen: str | None = None
            stage: PipelineStage = "dataset_registration"
            try:
                if stage_runner is not None:
                    stage_runner(state)

                t0 = time.perf_counter()
                reg = self._registry.preview_registration(
                    resolved_dir,
                    workspace_id=workspace_id,
                    document_id=document_id,
                    source_version=resolved_version,
                    published_generation=published_generation,
                )
                timings["dataset_registration"] = round((time.perf_counter() - t0) * 1000.0, 2)

                stage = "bm25_indexing"
                bm25_result: DocumentLexicalResult | None = None
                if self._lexical is not None:
                    t0 = time.perf_counter()
                    gen_id = uuid.uuid4().hex[:16]
                    new_bm25_gen = gen_id
                    state.staged_bm25_gen = gen_id
                    self._commits.save_execution_state(state)
                    records = build_dataset_lexical_records(reg, index_generation=gen_id)
                    with self._lexical.document_lock(workspace_id, document_id):
                        self._lexical.stage_generation(workspace_id, document_id, gen_id, records)
                    reg = self._registry.stage_generation(
                        resolved_dir,
                        workspace_id=workspace_id,
                        document_id=document_id,
                        source_version=resolved_version,
                        published_generation=published_generation,
                        lexical_ready=bool(records),
                    )
                    digest_material = "|".join(f"{r.input_id}:{r.payload_sha256}" for r in records)
                    bm25_result = DocumentLexicalResult(
                        document=document_id,
                        workspace_id=workspace_id,
                        status="UNAVAILABLE" if not records else ("PARTIAL" if reg.readiness == "PARTIAL" else "INDEXED"),
                        indexed_count=len(records),
                        excluded_rejected_count=0,
                        excluded_unresolved_count=0,
                        excluded_structural_count=sum(1 for s in reg.manifest.sheets if s.coverage == "unavailable"),
                        deleted_stale_count=0,
                        source_version=reg.source_version,
                        published_version=reg.published_generation,
                        index_sha256=sha256(digest_material.encode("utf-8")).hexdigest() if records else None,
                        build_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        index_generation=gen_id,
                    )
                    timings["bm25_indexing"] = bm25_result.build_ms
                else:
                    reg = self._registry.stage_generation(
                        resolved_dir,
                        workspace_id=workspace_id,
                        document_id=document_id,
                        source_version=resolved_version,
                        published_generation=published_generation,
                        lexical_ready=False,
                    )

                stage = "knowledge_map"
                t0 = time.perf_counter()
                doc_map = build_dataset_map_for_registration(
                    reg,
                    self._provider,
                    lexical_result=bm25_result,
                    lexical_store=self._lexical,
                    allow_staged=True,
                )
                staged_map = self._map.stage(doc_map, staged_registration=reg)
                timings["knowledge_map"] = round((time.perf_counter() - t0) * 1000.0, 2)

                stage = "commit"
                t0 = time.perf_counter()
                prev = self._commits.get_pointer(workspace_id, document_id)
                pointer = CommitPointer(
                    workspace_id=workspace_id,
                    document_id=document_id,
                    search_key=document_id,
                    source_version=reg.source_version,
                    published_version=reg.published_generation,
                    publication_id=state.publication_id,
                    kind="dataset",
                    status="DEGRADED",
                    artifact_dir=str(resolved_dir),
                    dataset_id=reg.dataset_id,
                    dataset_artifact_id=reg.artifact_id,
                    bm25_generation=new_bm25_gen,
                    bm25_status=bm25_result.status if bm25_result else "UNAVAILABLE",
                    bm25_digest=bm25_result.index_sha256 if bm25_result else None,
                    knowledge_map_revision=staged_map.prior_revision + 1,
                    knowledge_map_digest=sha256(doc_map.model_dump_json().encode()).hexdigest(),
                    fence_revision=expected_fence + 1,
                    limitations=tuple(dict.fromkeys([*doc_map.limitations, "dense_publication_unavailable"])),
                    committed_at=_utc_now(),
                )
                _validate_commit_bundle(
                    workspace_id=workspace_id,
                    document_id=document_id,
                    source_version=reg.source_version,
                    published_version=reg.published_generation,
                    doc_map=doc_map,
                    pointer=pointer,
                    dense_result=None,
                    bm25_result=bm25_result,
                    registration=reg,
                )
                committed = self._commits.commit(
                    pointer,
                    expected_previous_publication_id=expected_pub_id,
                    expected_fence_revision=expected_fence,
                )
            except Exception as exc:
                setattr(exc, "_pipeline_stage", stage)
                setattr(exc, "_staged_bm25_gen", new_bm25_gen)
                raise

            # Commit succeeded: post-commit activation/maintenance never rolls back or retries commit.
            maintenance_warnings: list[str] = []
            summary: SourceSummary | None = self._map.get_snapshot(
                workspace_id, document_id, reg.source_version, reg.published_generation,
            )
            try:
                reg = self._registry.register(
                    resolved_dir,
                    workspace_id=workspace_id,
                    document_id=document_id,
                    source_version=resolved_version,
                    published_generation=reg.published_generation,
                )
                if self._lexical is not None and new_bm25_gen is not None:
                    with self._registry.lock_active_dataset(
                        workspace_id,
                        reg.dataset_id,
                        artifact_id=reg.artifact_id,
                        source_version=reg.source_version,
                        published_generation=reg.published_generation,
                    ):
                        with self._lexical.document_lock(workspace_id, document_id):
                            self._lexical.activate_generation(workspace_id, document_id, new_bm25_gen)
                            reg = self._registry.set_discovery_readiness(
                                workspace_id,
                                reg.dataset_id,
                                artifact_id=reg.artifact_id,
                                lexical_ready=bool(bm25_result and bm25_result.indexed_count > 0),
                                lexical_store=self._lexical,
                                lexical_generation=new_bm25_gen,
                            )
                summary = self._map.publish(staged_map)
            except Exception:
                maintenance_warnings.append("post_commit_maintenance_incomplete")
            cleanup_warnings = self._post_commit_cleanup(
                workspace_id, document_id, document_id, keep_dense_gen=None, keep_bm25_gen=new_bm25_gen,
            )
            timings["commit"] = round((time.perf_counter() - t0) * 1000.0, 2)
            all_lims = tuple(dict.fromkeys([*committed.limitations, *maintenance_warnings, *cleanup_warnings]))
            return (
                PipelineResult(
                    status="DEGRADED",
                    commit_pointer=committed,
                    previous_pointer=prev,
                    knowledge_map_summary=summary,
                    dense_result=None,
                    bm25_result=bm25_result,
                    dataset_registration=reg,
                    stage_timings_ms=timings,
                    attempts=tuple(state.attempts),
                    limitations=all_lims,
                ),
                None,
                new_bm25_gen,
            )

        return self._run_with_retries(
            workspace_id=workspace_id,
            document_id=document_id,
            search_key=document_id,
            source_version=resolved_version,
            published_version=published_generation,
            kind="dataset",
            artifact_dir=str(resolved_dir),
            run_once=_run_once,
        )

    def revoke_or_delete(self, workspace_id: str, document_id: str, *, reason: str = "deleted") -> CommitPointer:
        """Fence and override any prior or in-flight publication across all stores."""
        with self._commits.workspace_writer_lock(workspace_id):
            pointer = self._commits.mark_deleted(workspace_id, document_id, reason=reason)
            search_key = pointer.search_key if pointer else document_id
            self._map.delete(workspace_id, document_id)
            if pointer.dataset_id and self._registry is not None:
                self._registry.delete_dataset(workspace_id, pointer.dataset_id)
            if self._dense is not None:
                self._dense.deactivate_document(workspace_id, search_key)
                self._dense.delete_document(self._dense_config, workspace_id, search_key)
            if self._lexical is not None:
                self._lexical.deactivate_and_delete(workspace_id, search_key)
            return pointer

    def revoke_workspace(self, workspace_id: str) -> WorkspaceSnapshot:
        """Immediately revoke all publications in a workspace under the single-writer lock."""
        with self._commits.workspace_writer_lock(workspace_id):
            return self._commits.revoke_workspace(workspace_id)


__all__ = ["CombinedBaselinePipeline", "classify_failure"]
