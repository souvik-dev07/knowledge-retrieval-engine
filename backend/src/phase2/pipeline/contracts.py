"""Typed contracts, failure classifications, and commit pointers for the combined baseline pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from phase2.datasets.contracts import DatasetRegistration
from phase2.indexing.contracts import DocumentIndexResult
from phase2.indexing.lexical_contracts import DocumentLexicalResult
from phase2.knowledge_map.contracts import SourceSummary

PipelineMode = Literal["document", "dataset"]
PipelineStage = Literal[
    "phase1_extraction",
    "chunking",
    "embedding_preparation",
    "embedding_generation",
    "dense_indexing",
    "bm25_indexing",
    "dataset_registration",
    "knowledge_map",
    "commit",
]
FailureKind = Literal["transient", "throttled", "conflict", "corrupted", "permanent"]
PipelineStatus = Literal["PUBLISHED", "DEGRADED", "FAILED", "DELETED"]


class TransientStorageError(RuntimeError):
    """Retryable storage or I/O error."""


class ThrottledError(RuntimeError):
    """Provider rate-limit / throttling error."""


class PublicationConflictError(RuntimeError):
    """Concurrent publication or deletion superseded the staged state."""


class CorruptedArtifactError(ValueError):
    """Artifact checksum or structure corruption that may be regenerated if safe."""


class UncertainProviderOutcomeError(RuntimeError):
    """Paid provider call outcome is uncertain and must not be blindly repeated."""


class UnauthorizedPublicationError(PermissionError):
    """Workspace or schema authorization failure."""


class AttemptRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    attempt: int = Field(ge=1)
    stage: PipelineStage
    failure_kind: FailureKind
    reason: str
    backoff_ms: float = Field(ge=0.0)
    timestamp: str


class CommitPointer(BaseModel):
    """Single durable authoritative pointer controlling visibility across all stores."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1] = 1
    workspace_id: str
    document_id: str
    search_key: str
    source_version: str
    published_version: str
    publication_id: str
    kind: PipelineMode
    status: Literal["ACTIVE", "DEGRADED", "DELETED"]
    artifact_dir: str | None = None
    canonical_digest: str | None = None
    dataset_id: str | None = None
    dataset_artifact_id: str | None = None
    dense_generation: str | None = None
    dense_status: str = "UNAVAILABLE"
    dense_digest: str | None = None
    bm25_generation: str | None = None
    bm25_status: str = "UNAVAILABLE"
    bm25_digest: str | None = None
    knowledge_map_revision: int | None = None
    knowledge_map_digest: str | None = None
    fence_revision: int = Field(default=1, ge=1)
    limitations: tuple[str, ...] = ()
    committed_at: str


class ExecutionState(BaseModel):
    """Persisted pipeline execution state for bounded retry and restart recovery."""

    workspace_id: str
    document_id: str
    source_version: str
    published_version: str
    publication_id: str
    kind: PipelineMode
    completed_stages: list[PipelineStage] = Field(default_factory=list)
    stage_digests: dict[str, str] = Field(default_factory=dict)
    staged_dense_gen: str | None = None
    staged_bm25_gen: str | None = None
    artifact_dir: str | None = None
    dataset_id: str | None = None
    dataset_artifact_id: str | None = None
    dense_result_json: dict[str, Any] | None = None
    bm25_result_json: dict[str, Any] | None = None
    attempts: list[AttemptRecord] = Field(default_factory=list)
    status: Literal["IN_PROGRESS", "COMMITTED", "FAILED"] = "IN_PROGRESS"
    failed_stage: PipelineStage | None = None
    failure_kind: FailureKind | None = None
    failure_reason: str | None = None
    updated_at: str


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Structured outcome of a combined atomic baseline publication run."""

    status: PipelineStatus
    commit_pointer: CommitPointer | None
    previous_pointer: CommitPointer | None
    knowledge_map_summary: SourceSummary | None
    dense_result: DocumentIndexResult | None
    bm25_result: DocumentLexicalResult | None
    dataset_registration: DatasetRegistration | None
    stage_timings_ms: dict[str, float]
    attempts: tuple[AttemptRecord, ...]
    failed_stage: PipelineStage | None = None
    failure_kind: FailureKind | None = None
    failure_reason: str | None = None
    limitations: tuple[str, ...] = ()


class WorkspaceDocumentRef(BaseModel):
    """Immutable reference to a committed document/dataset generation inside a WorkspaceSnapshot."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    search_key: str
    kind: PipelineMode
    status: Literal["ACTIVE", "DEGRADED"]
    publication_id: str
    source_version: str
    published_version: str
    dense_generation: str | None = None
    bm25_generation: str | None = None
    knowledge_map_digest: str | None = None
    dataset_id: str | None = None
    dataset_artifact_id: str | None = None

    @classmethod
    def from_pointer(cls, pointer: CommitPointer) -> "WorkspaceDocumentRef":
        if pointer.status == "DELETED":
            raise ValueError("Deleted CommitPointer cannot be included in a WorkspaceSnapshot")
        return cls(
            document_id=pointer.document_id,
            search_key=pointer.search_key,
            kind=pointer.kind,
            status=pointer.status,
            publication_id=pointer.publication_id,
            source_version=pointer.source_version,
            published_version=pointer.published_version,
            dense_generation=pointer.dense_generation,
            bm25_generation=pointer.bm25_generation,
            knowledge_map_digest=pointer.knowledge_map_digest,
            dataset_id=pointer.dataset_id,
            dataset_artifact_id=pointer.dataset_artifact_id,
        )


class WorkspaceSnapshot(BaseModel):
    """Lightweight immutable Copy-on-Write workspace manifest referencing committed document generations."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1] = 1
    workspace_id: str
    snapshot_id: str
    revision: int = Field(ge=1)
    entries: tuple[WorkspaceDocumentRef, ...] = ()
    snapshot_digest: str
    revoked: bool = False
    created_at: str

    @staticmethod
    def compute_digest(entries: tuple[WorkspaceDocumentRef, ...] | list[WorkspaceDocumentRef], *, revoked: bool = False) -> str:
        ordered = sorted(entries, key=lambda e: e.document_id)
        payload = json.dumps(
            {
                "revoked": revoked,
                "entries": [e.model_dump(mode="json") for e in ordered],
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return sha256(payload).hexdigest()

    def entry_map(self) -> dict[str, WorkspaceDocumentRef]:
        return {entry.document_id: entry for entry in self.entries}


__all__ = [
    "AttemptRecord",
    "CommitPointer",
    "CorruptedArtifactError",
    "ExecutionState",
    "FailureKind",
    "PipelineMode",
    "PipelineResult",
    "PipelineStage",
    "PipelineStatus",
    "PublicationConflictError",
    "ThrottledError",
    "TransientStorageError",
    "UnauthorizedPublicationError",
    "UncertainProviderOutcomeError",
    "WorkspaceDocumentRef",
    "WorkspaceSnapshot",
]
