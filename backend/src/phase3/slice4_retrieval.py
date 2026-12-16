"""Phase 3 Slice 4 coordinator: typed structured execution + Slice 3 narrative/lookup retrieval."""

from __future__ import annotations

import logging
import sqlite3
from time import monotonic
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from phase2.datasets.contracts import DatasetProvider
from phase2.indexing.contracts import DenseIndexConfig
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.store import QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer, WorkspaceDocumentRef, WorkspaceSnapshot
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase
from src.schemas.contracts.boundary import StorageUnavailableError
from src.schemas.contracts.envelope import TrustedAuthContext

from .contracts import (
    CandidateHit,
    HydratedEvidence,
    QueryPlan,
    QueryStatus,
    RequirementCoverage,
    RetrievalRoute,
    RouteDecision,
    Slice3QueryRequest,
    Slice3Telemetry,
)
from .discovery import discover_candidates
from .embedding_seam import QueryEmbedder
from .exact_evidence import CitationRef
from .planner import decompose_query
from .retrieval import _PLAN_STATUS, _coverage
from .slice3_retrieval import Slice3Retriever
from .structured_contracts import (
    ArithmeticPlan,
    StructuredExecutionResult,
    StructuredPlan,
)
from .structured_executor import (
    execute_arithmetic_plan,
    execute_dataset_plan,
    execute_pdf_grid_plan,
)

logger = logging.getLogger(__name__)


class Slice4QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1024)
    document_ids: tuple[str, ...] = ()
    max_requirements: int = Field(default=6, ge=1, le=6)
    hydrate_context: bool = True
    route: RetrievalRoute = "adaptive"
    structured_plans: dict[str, StructuredPlan | ArithmeticPlan] = Field(default_factory=dict)


class Slice4Telemetry(BaseModel, frozen=True):
    elapsed_ms: float
    structured_ms: float
    retrieval_telemetry: Slice3Telemetry


class Slice4QueryResult(BaseModel, frozen=True):
    execution_id: str
    status: QueryStatus
    plan: QueryPlan
    route_decisions: tuple[RouteDecision, ...] = ()
    candidate_hits: tuple[CandidateHit, ...] = ()
    evidence: tuple[HydratedEvidence, ...] = ()
    claim_evidence: tuple[HydratedEvidence, ...] = ()
    structured_results: tuple[StructuredExecutionResult, ...] = ()
    coverage: tuple[RequirementCoverage, ...] = ()
    citations: tuple[CitationRef, ...] = ()
    reason: str | None = None
    telemetry: Slice4Telemetry


class Slice4Retriever:
    """Unified Slice 4 coordinator: deterministic structured execution + Slice 3 retrieval."""

    def __init__(
        self,
        commits: PublicationCommitStore,
        knowledge: KnowledgeMapStore,
        lexical: BM25LexicalIndexStore,
        boundary: WorkspaceBoundaryRepositoryBase,
        *,
        dense: QdrantDenseIndexStore | None = None,
        dense_config: DenseIndexConfig | None = None,
        embedder: QueryEmbedder | None = None,
        dataset_provider: DatasetProvider | None = None,
    ) -> None:
        self.commits = commits
        self.knowledge = knowledge
        self.lexical = lexical
        self.boundary = boundary
        self.dataset_provider = dataset_provider
        self._slice3 = Slice3Retriever(
            commits,
            knowledge,
            lexical,
            boundary,
            dense=dense,
            dense_config=dense_config,
            embedder=embedder,
        )

    def _access_revision(self, auth: TrustedAuthContext) -> int:
        return self._slice3._access_revision(auth)

    def _deliverable(self, auth: TrustedAuthContext, pointers: tuple[CommitPointer, ...]) -> bool:
        return self._slice3._deliverable(auth, pointers)

    def _execute_single_structured(
        self,
        workspace: str,
        req_id: str,
        plan: StructuredPlan,
        by_doc_id: dict[str, CommitPointer],
        hard_set: set[str],
    ) -> StructuredExecutionResult:
        if hard_set and plan.document_id not in hard_set:
            return StructuredExecutionResult(
                requirement_id=req_id,
                status="unavailable",
                reason="source_outside_hard_scope",
                plan_digest="",
                result_digest="",
                source_kind=plan.source_kind,
                document_id=plan.document_id,
                artifact_id="",
                source_version="",
                published_version="",
                operation=plan.operation,
                complete=False,
                scanned_rows=0,
                expected_total_rows=0,
                matched_rows=0,
            )
        pointer = by_doc_id.get(plan.document_id)
        if pointer is None:
            return StructuredExecutionResult(
                requirement_id=req_id,
                status="unavailable",
                reason="source_unavailable",
                plan_digest="",
                result_digest="",
                source_kind=plan.source_kind,
                document_id=plan.document_id,
                artifact_id="",
                source_version="",
                published_version="",
                operation=plan.operation,
                complete=False,
                scanned_rows=0,
                expected_total_rows=0,
                matched_rows=0,
            )
        if plan.source_kind == "dataset":
            if self.dataset_provider is None:
                return StructuredExecutionResult(
                    requirement_id=req_id,
                    status="unavailable",
                    reason="dataset_provider_unavailable",
                    plan_digest="",
                    result_digest="",
                    source_kind="dataset",
                    document_id=plan.document_id,
                    artifact_id=pointer.dataset_artifact_id or "",
                    source_version=pointer.source_version,
                    published_version=pointer.published_version,
                    operation=plan.operation,
                    complete=False,
                    scanned_rows=0,
                    expected_total_rows=0,
                    matched_rows=0,
                )
            return execute_dataset_plan(
                self.dataset_provider, workspace, pointer, plan, requirement_id=req_id
            )
        return execute_pdf_grid_plan(self.commits, pointer, plan, requirement_id=req_id)

    def execute(
        self,
        auth: TrustedAuthContext,
        request: Slice4QueryRequest,
        *,
        query_id: str | None = None,
    ) -> Slice4QueryResult:
        t0 = monotonic()
        execution_id = query_id or uuid4().hex
        workspace = auth.authorized_workspace_id
        plan = decompose_query(
            request.query,
            hard_document_ids=request.document_ids,
            max_requirements=request.max_requirements,
            query_id=execution_id,
        )

        empty_s3_tel = Slice3Telemetry(
            elapsed_ms=0.0,
            discovery_ms=0.0,
            embedding_ms=0.0,
            bm25_ms=0.0,
            dense_ms=0.0,
            retrieval_ms=0.0,
            hydration_ms=0.0,
            fallback_used=False,
            lexical_fallback_used=False,
            hydrated_anchors=0,
            context_bytes=0,
        )

        def make_unavailable(reason: str) -> Slice4QueryResult:
            cov = tuple(
                _coverage(req, "unavailable", reason)
                for req in plan.requirements
            )
            return Slice4QueryResult(
                execution_id=execution_id,
                status="unavailable",
                plan=plan,
                coverage=cov,
                reason=reason,
                telemetry=Slice4Telemetry(
                    elapsed_ms=round((monotonic() - t0) * 1000.0, 3),
                    structured_ms=0.0,
                    retrieval_telemetry=empty_s3_tel,
                ),
            )

        try:
            initial_revision = self._access_revision(auth)
            with self.commits.pinned_workspace_view(workspace) as (snapshot, pointers):
                if snapshot is None or snapshot.revoked:
                    return make_unavailable("no_verified_passage")
                refs = tuple(WorkspaceDocumentRef.from_pointer(p) for p in pointers)
                if (
                    snapshot.workspace_id != workspace
                    or snapshot.entry_map() != {entry.document_id: entry for entry in refs}
                    or snapshot.snapshot_digest != WorkspaceSnapshot.compute_digest(refs)
                ):
                    return make_unavailable("authority_unavailable")

                eligible, _soft, missing_auth = discover_candidates(
                    workspace, pointers, self.knowledge, self.boundary, plan
                )
                if missing_auth:
                    return make_unavailable("authority_unavailable")
                if self._access_revision(auth) != initial_revision:
                    return make_unavailable("publication_changed")

                by_doc_id = {ptr.document_id: ptr for ptr, _doc in eligible.values()}
                hard_set = set(plan.hard_document_ids)

                # 1. Execute structured plans directly (never routed through rank fusion)
                ts0 = monotonic()
                structured_by_req: dict[str, StructuredExecutionResult] = {}
                contributing_docs: set[str] = set()
                for req_id, s_plan in request.structured_plans.items():
                    if isinstance(s_plan, ArithmeticPlan):
                        contributing_docs.add(s_plan.left.document_id)
                        contributing_docs.add(s_plan.right.document_id)
                        left_res = self._execute_single_structured(
                            workspace, f"{req_id}:left", s_plan.left, by_doc_id, hard_set
                        )
                        right_res = self._execute_single_structured(
                            workspace, f"{req_id}:right", s_plan.right, by_doc_id, hard_set
                        )
                        structured_by_req[req_id] = execute_arithmetic_plan(
                            requirement_id=req_id,
                            plan=s_plan,
                            left_result=left_res,
                            right_result=right_res,
                        )
                    else:
                        contributing_docs.add(s_plan.document_id)
                        structured_by_req[req_id] = self._execute_single_structured(
                            workspace, req_id, s_plan, by_doc_id, hard_set
                        )
                structured_ms = (monotonic() - ts0) * 1000.0

                # 2. Execute Slice 3 retrieval for non-structured requirements (if any)
                non_structured = [r for r in plan.requirements if r.id not in structured_by_req]
                if non_structured:
                    s3_res = self._slice3.execute(
                        auth,
                        Slice3QueryRequest(
                            query=request.query,
                            document_ids=request.document_ids,
                            max_requirements=request.max_requirements,
                            hydrate_context=request.hydrate_context,
                            route=request.route,
                        ),
                        query_id=execution_id,
                    )
                    s3_cov_by_id = {c.requirement_id: c for c in s3_res.coverage}
                    s3_tel = s3_res.telemetry
                    route_decisions = s3_res.route_decisions
                    candidate_hits = s3_res.candidate_hits
                    evidence = s3_res.evidence
                    claim_evidence = s3_res.claim_evidence
                    citations = s3_res.citations
                else:
                    s3_cov_by_id = {}
                    s3_tel = empty_s3_tel
                    route_decisions = ()
                    candidate_hits = ()
                    evidence = ()
                    claim_evidence = ()
                    citations = ()

                # 3. Combine coverage cleanly without mixing structured results into rank fusion
                combined_cov: list[RequirementCoverage] = []
                for req in plan.requirements:
                    if req.id in structured_by_req:
                        sr = structured_by_req[req.id]
                        combined_cov.append(
                            RequirementCoverage(
                                requirement_id=req.id,
                                status=sr.status,
                                evidence_ids=(f"{sr.document_id}:{sr.result_digest[:16]}",) if sr.status == "supported" else (),
                                reason=sr.reason,
                            )
                        )
                    elif req.id in s3_cov_by_id:
                        combined_cov.append(s3_cov_by_id[req.id])
                    else:
                        combined_cov.append(
                            _coverage(
                                req,
                                _PLAN_STATUS.get(req.planning_reason, "unsupported") if req.planning_reason else "missing",
                                req.planning_reason,
                            )
                        )

                # 4. Query-wide delivery fence including zero-row structured dependencies
                contributing_docs.update(hit.document_id for hit in candidate_hits)
                contributing_docs.update(ev.document_id for ev in evidence)
                dependencies = tuple(p for p in pointers if p.document_id in contributing_docs)
                if dependencies and not self._deliverable(auth, dependencies):
                    return make_unavailable("publication_changed")

                if any(c.status == "supported" for c in combined_cov):
                    status: QueryStatus = (
                        "answered" if all(c.status == "supported" for c in combined_cov) else "partial"
                    )
                elif any(c.status == "unavailable" for c in combined_cov):
                    status = "unavailable"
                else:
                    status = "insufficient_evidence"

                return Slice4QueryResult(
                    execution_id=execution_id,
                    status=status,
                    plan=plan,
                    route_decisions=route_decisions,
                    candidate_hits=candidate_hits,
                    evidence=evidence,
                    claim_evidence=claim_evidence,
                    structured_results=tuple(
                        structured_by_req[r.id] for r in plan.requirements if r.id in structured_by_req
                    ),
                    coverage=tuple(combined_cov),
                    citations=citations,
                    telemetry=Slice4Telemetry(
                        elapsed_ms=round((monotonic() - t0) * 1000.0, 3),
                        structured_ms=round(structured_ms, 3),
                        retrieval_telemetry=s3_tel,
                    ),
                )
        except FileNotFoundError:
            raise
        except (StorageUnavailableError, sqlite3.Error, OSError):
            logger.warning("Slice 4 retrieval authoritative read failed for %s", execution_id)
            return make_unavailable("authority_unavailable")
