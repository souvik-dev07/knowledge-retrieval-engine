"""One authenticated, deterministic PDF lookup under a committed workspace pin."""

import logging
import re
import sqlite3
from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from phase2.contracts import EvidenceType
from phase2.indexing.lexical_contracts import LexicalIndexConfig
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer, WorkspaceDocumentRef, WorkspaceSnapshot
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase
from src.schemas.contracts.boundary import StorageUnavailableError
from src.schemas.contracts.envelope import TrustedAuthContext

from .exact_evidence import CanonicalPdf, CitationRef

logger = logging.getLogger(__name__)


class ExactLookupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=512)
    document_id: str | None = Field(default=None, min_length=1, max_length=256)
    section: str | None = Field(default=None, min_length=1, max_length=256)


class LookupTelemetry(BaseModel, frozen=True):
    elapsed_ms: float
    provider_calls: Literal[0] = 0
    input_tokens: Literal[0] = 0
    output_tokens: Literal[0] = 0
    cost_usd: Literal["0"] = "0"


class ExactLookupResult(BaseModel, frozen=True):
    execution_id: str
    status: Literal["answered", "insufficient_evidence", "unavailable"]
    answer: str | None = None
    citations: tuple[CitationRef, ...] = ()
    reason: Literal["no_verified_passage", "canonical_artifact_unavailable",
                    "publication_changed", "authority_unavailable", "deadline_exceeded"] | None = None
    telemetry: LookupTelemetry


class ExactLookup:
    def __init__(
        self, commits: PublicationCommitStore, knowledge: KnowledgeMapStore, lexical: BM25LexicalIndexStore,
        boundary: WorkspaceBoundaryRepositoryBase,
    ) -> None:
        self.commits = commits
        self.knowledge = knowledge
        self.lexical = lexical
        self.boundary = boundary

    def _access_revision(self, auth: TrustedAuthContext) -> int:
        workspace = self.boundary.get_workspace(auth.authorized_workspace_id)
        if not workspace or workspace.status != "active" or workspace.owner_principal_id != auth.principal_id:
            raise FileNotFoundError("Workspace unavailable")
        return workspace.manifest_generation

    def _deliverable(self, auth: TrustedAuthContext, pointer: CommitPointer) -> bool:
        before = self._access_revision(auth)
        if self.boundary.has_tombstone(pointer.workspace_id, "source", pointer.document_id):
            return False
        current = self.commits.publication_is_current(pointer)
        return current and self._access_revision(auth) == before

    def execute(self, auth: TrustedAuthContext, request: ExactLookupRequest) -> ExactLookupResult:
        start = monotonic()
        execution_id = uuid4().hex

        def result(status, reason=None, answer=None, citations=()):
            return ExactLookupResult(
                execution_id=execution_id, status=status, reason=reason, answer=answer, citations=citations,
                telemetry=LookupTelemetry(elapsed_ms=round((monotonic() - start) * 1000, 3)),
            )

        workspace = auth.authorized_workspace_id
        pattern = r"\s+".join(re.escape(token) for token in request.query.split())
        phrase = re.compile(rf"(?<!\w){pattern}(?!\w)", re.IGNORECASE)
        try:
            initial_revision = self._access_revision(auth)
            with self.commits.pinned_workspace_view(workspace) as (snapshot, pointers):
                if snapshot is None or snapshot.revoked:
                    return result("insufficient_evidence", "no_verified_passage")
                refs = tuple(WorkspaceDocumentRef.from_pointer(p) for p in pointers)
                if (
                    snapshot.workspace_id != workspace
                    or snapshot.entry_map() != {entry.document_id: entry for entry in refs}
                    or snapshot.snapshot_digest != WorkspaceSnapshot.compute_digest(refs)
                ):
                    return result("unavailable", "authority_unavailable")

                candidates = {}
                for pointer in pointers:
                    if pointer.kind != "document" or not pointer.bm25_generation or not pointer.knowledge_map_digest:
                        continue
                    if request.document_id and request.document_id != pointer.document_id:
                        continue
                    if self.boundary.has_tombstone(workspace, "source", pointer.document_id):
                        continue
                    doc = self.knowledge.get_snapshot_document(
                        workspace, pointer.document_id, pointer.source_version, pointer.published_version,
                        digest=pointer.knowledge_map_digest,
                    )
                    if doc is None:
                        return result("unavailable", "authority_unavailable")
                    if not doc.filename or not doc.filename.lower().endswith(".pdf"):
                        continue
                    sections = {sec.id for sec in doc.sections
                                if request.section and sec.title.casefold() == request.section.casefold()}
                    evidence = {input_id: ev for ev in doc.evidence if ev.type == EvidenceType.NARRATIVE
                                and (not request.section or sections.intersection(ev.heading_ids))
                                for input_id in ev.embedding_input_ids}
                    if evidence:
                        if not self.lexical.list_generation_records(
                            workspace, pointer.search_key, pointer.bm25_generation,
                        ):
                            return result("unavailable", "authority_unavailable")
                        candidates[pointer.search_key] = (pointer, evidence)

                if self._access_revision(auth) != initial_revision:
                    return result("unavailable", "publication_changed")
                if not candidates:
                    return result("insufficient_evidence", "no_verified_passage")
                if monotonic() - start >= 8:
                    return result("unavailable", "deadline_exceeded")
                hits = self.lexical.search(
                    LexicalIndexConfig(), workspace, request.query, limit=12, evidence_type=EvidenceType.NARRATIVE,
                    generation_by_document={key: item[0].bm25_generation for key, item in candidates.items()},
                )

                unavailable = False
                artifacts: dict[str, CanonicalPdf | None] = {}
                for hit in hits:
                    if monotonic() - start >= 8:
                        return result("unavailable", "deadline_exceeded")
                    if hit.document not in candidates:
                        continue
                    pointer, evidence = candidates[hit.document]
                    if (hit.workspace_id, hit.index_generation, hit.source_version, hit.published_version) != (
                        workspace, pointer.bm25_generation, pointer.source_version, pointer.published_version,
                    ):
                        continue
                    if hit.input_id not in evidence:
                        continue
                    if hit.document not in artifacts:
                        retained = self.commits.canonical_publication(pointer)
                        artifacts[hit.document] = CanonicalPdf(pointer, retained) if retained is not None else None
                    pdf = artifacts[hit.document]
                    if pdf is None:
                        unavailable = True
                        continue
                    resolved = pdf.resolve(hit, evidence[hit.input_id], phrase)
                    if resolved is None:
                        continue
                    passage, citation = resolved
                    if not self._deliverable(auth, pointer):
                        return result("unavailable", "publication_changed")
                    if monotonic() - start >= 8:
                        return result("unavailable", "deadline_exceeded")
                    return result("answered", answer=passage, citations=(citation,))
                if unavailable:
                    return result("unavailable", "canonical_artifact_unavailable")
                return result("insufficient_evidence", "no_verified_passage")
        except FileNotFoundError:
            raise
        except (ValueError, TypeError, KeyError):
            logger.warning("Exact lookup could not bind canonical evidence for %s", execution_id)
            return result("unavailable", "canonical_artifact_unavailable")
        except (StorageUnavailableError, sqlite3.Error, OSError):
            logger.warning("Exact lookup authoritative read failed for %s", execution_id)
            return result("unavailable", "authority_unavailable")
