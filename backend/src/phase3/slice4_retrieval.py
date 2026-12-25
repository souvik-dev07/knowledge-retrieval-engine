"""Phase 3 Slice 4 coordinator: typed structured execution + Slice 3 narrative/lookup retrieval."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import nullcontext
from time import monotonic
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from phase2.datasets.contracts import DatasetProvider
from phase2.indexing.contracts import DenseIndexConfig
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.store import QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer, CorruptedArtifactError, WorkspaceDocumentRef, WorkspaceSnapshot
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
from .named_source import bind_named_source
from .embedding_seam import QueryEmbedder
from .exact_evidence import CitationRef
from .planner import can_discover, decompose_query
from .retrieval import _PLAN_STATUS, _coverage
from .slice3_retrieval import Slice3Retriever
from .structured_binding import bind_dataset_requirement, bind_structured_requirement, match_supplied_plan
from .structured_contracts import (
    ArithmeticPlan,
    StructuredExecutionResult,
    StructuredPlan,
)
from .structured_executor import (
    StructuredBudget,
    _error_result,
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
    _delivery_pointers: tuple[CommitPointer, ...] = PrivateAttr(default=())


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
        budget: StructuredBudget,
    ) -> StructuredExecutionResult:
        pointer = by_doc_id[plan.document_id]
        if plan.source_kind == "dataset":
            if self.dataset_provider is None:
                return _error_result(
                    req_id, plan, status="unavailable", reason="dataset_provider_unavailable",
                    document_id=plan.document_id,
                )
            return execute_dataset_plan(
                self.dataset_provider, workspace, pointer, plan, requirement_id=req_id, budget=budget,
            )
        return execute_pdf_grid_plan(self.commits, pointer, plan, requirement_id=req_id, budget=budget)

    def execute(
        self,
        auth: TrustedAuthContext,
        request: Slice4QueryRequest,
        *,
        query_id: str | None = None,
    ) -> Slice4QueryResult:
        return self._execute(auth, request, query_id=query_id)

    def _execute(
        self,
        auth: TrustedAuthContext,
        request: Slice4QueryRequest,
        *,
        query_id: str | None = None,
        pinned_view: tuple[WorkspaceSnapshot | None, tuple[CommitPointer, ...]] | None = None,
        access_revision: int | None = None,
        deadline: float | None = None,
        allow_paid_embedding: bool = True,
    ) -> Slice4QueryResult:
        t0 = monotonic()
        execution_id = query_id or uuid4().hex
        workspace = auth.authorized_workspace_id
        plan = decompose_query(
            request.query,
            hard_document_ids=request.document_ids,
            max_requirements=request.max_requirements,
            query_id=execution_id,
            preserve_structured_operands=True,
        )

        budget = StructuredBudget(deadline=t0 + 8 if deadline is None else deadline)
        structured_ms = 0.0
        s3_tel = Slice3Telemetry(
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
                    structured_ms=round(structured_ms, 3),
                    retrieval_telemetry=s3_tel,
                ),
            )

        authorized = False
        try:
            initial_revision = self._access_revision(auth)
            authorized = True
            if access_revision is not None and initial_revision != access_revision:
                return make_unavailable("publication_changed")
            if set(request.structured_plans) - {r.id for r in plan.requirements}:
                return make_unavailable("unknown_structured_requirement")
            view = nullcontext(pinned_view) if pinned_view is not None else self.commits.pinned_workspace_view(workspace)
            with view as (snapshot, pointers):
                if snapshot is None or snapshot.revoked:
                    return make_unavailable("no_verified_passage")
                refs = tuple(WorkspaceDocumentRef.from_pointer(p) for p in pointers)
                if (
                    snapshot.workspace_id != workspace
                    or snapshot.entry_map() != {entry.document_id: entry for entry in refs}
                    or snapshot.snapshot_digest != WorkspaceSnapshot.compute_digest(refs)
                ):
                    return make_unavailable("authority_unavailable")

                discovery = discover_candidates(workspace, pointers, self.knowledge, self.boundary, plan)
                eligible_before, _, missing_auth = discovery
                if missing_auth:
                    return make_unavailable("authority_unavailable")
                # A natural dataset calculation must be bound against exact
                # authorized schemas BEFORE loose narrative "in/from" suffix
                # rewriting. A date, categorical filter or group is not a
                # filename. The binder consumes any truly named source itself.
                # Preserve its explicit rejection; no PDF fallback may invent
                # a scalar answer when the dataset operation is ambiguous.
                prebound = {}
                original_sources = tuple(eligible_before.values())
                for req in plan.requirements:
                    bound, reason = bind_dataset_requirement(req, original_sources,
                        hard_scoped=bool(plan.hard_document_ids or req.document_hints))
                    if bound is not None or reason:
                        prebound[req.id] = (req.text, bound, reason)
                if len(plan.requirements)!=1 or plan.requirements[0].id not in prebound:
                    plan, discovery = bind_named_source(plan, discovery)
                eligible, _, missing_auth = discovery
                if missing_auth:
                    return make_unavailable("authority_unavailable")
                if self._access_revision(auth) != initial_revision:
                    return make_unavailable("publication_changed")

                sources = tuple(eligible.values())
                by_doc_id = {ptr.document_id: ptr for ptr, _doc in sources}
                ts0 = monotonic()
                structured_by_req: dict[str, StructuredExecutionResult] = {}
                rejected: dict[str, RequirementCoverage] = {}
                contributing_docs: set[str] = set()
                for req in plan.requirements:
                    binding_dependencies: set[str] = set()
                    prepared = prebound.get(req.id)
                    if prepared is not None and prepared[0] == req.text:
                        _, bound, reason = prepared
                        # Uniqueness of implicit schema resolution depended on
                        # the entire authorized dataset candidate universe.
                        # Include it in the query-wide delivery/version fence.
                        if bound is not None:
                            binding_dependencies.update(p.document_id for p, _ in original_sources if p.kind == "dataset")
                    else:
                        bound, reason = bind_structured_requirement(
                            req, sources, self.commits, hard_scoped=bool(plan.hard_document_ids or req.document_hints),
                            budget=budget, dependencies=binding_dependencies,
                        )
                    if bound is not None:
                        contributing_docs.update(binding_dependencies)
                    if req.section_hint and bound is not None:
                        bound, reason = None, "section_scoped_structured_binding_unavailable"
                    supplied = request.structured_plans.get(req.id)
                    if supplied is not None:
                        bound = match_supplied_plan(bound, supplied) if bound is not None else None
                        if bound is None:
                            reason = reason or "structured_plan_mismatch"
                    if bound is None:
                        if reason:
                            tombstoned_match = reason == "structured_source_unavailable" and any(
                                self.boundary.has_tombstone(workspace, "source", p.document_id)
                                and (p.document_id.casefold() in req.text.casefold()
                                     or p.document_id in plan.hard_document_ids)
                                for p in pointers
                            )
                            if tombstoned_match or reason == "canonical_artifact_unavailable":
                                status = "unavailable"
                            elif reason.startswith("ambiguous") or reason == "mixed_predicate_column_types":
                                status = "ambiguous"
                            else:
                                status = "unsupported"
                            rejected[req.id] = _coverage(req, status, reason)
                        continue
                    if isinstance(bound, ArithmeticPlan):
                        contributing_docs.update((bound.left.document_id, bound.right.document_id))
                        left = self._execute_single_structured(workspace, f"{req.id}:left", bound.left, by_doc_id, budget)
                        if left.status == "supported" and left.exact_ratio is not None:
                            right = self._execute_single_structured(
                                workspace, f"{req.id}:right", bound.right, by_doc_id, budget,
                            )
                        else:
                            right = _error_result(
                                f"{req.id}:right", bound.right, status="unsupported",
                                reason="operand_not_executed", document_id=bound.right.document_id,
                            )
                        result = execute_arithmetic_plan(
                            requirement_id=req.id, plan=bound, left_result=left, right_result=right,
                        )
                    else:
                        contributing_docs.add(bound.document_id)
                        result = self._execute_single_structured(workspace, req.id, bound, by_doc_id, budget)
                    structured_by_req[req.id] = result
                structured_ms = (monotonic() - ts0) * 1000.0
                if monotonic() >= budget.deadline:
                    return make_unavailable("deadline_exceeded")

                # Refusing to assert a cell is not a retrieval failure: a valid
                # physical row may be discoverable without a proved column role.
                # Expose its authorized rank only, never narrative claim authority.
                rank_only = {rid for rid, cov in rejected.items()
                             if cov.reason == "native_table_header_role_unverified"}
                skipped = frozenset(structured_by_req.keys() | (rejected.keys() - rank_only))
                non_structured = [r for r in plan.requirements if r.id not in skipped and can_discover(r)]
                if non_structured:
                    s3_res = self._slice3._execute(
                        auth,
                        Slice3QueryRequest(
                            query=request.query,
                            document_ids=request.document_ids,
                            max_requirements=request.max_requirements,
                            hydrate_context=request.hydrate_context,
                            route=request.route,
                        ),
                        query_id=execution_id,
                        pinned_view=(snapshot, pointers),
                        query_plan=plan,
                        skip_requirements=skipped,
                        rank_only_requirements=frozenset(rank_only),
                        deadline=budget.deadline,
                        discovery=discovery,
                        allow_paid_embedding=allow_paid_embedding,
                    )
                    s3_tel = s3_res.telemetry
                    if s3_res.reason in {"publication_changed", "deadline_exceeded", "authority_unavailable"}:
                        return make_unavailable(s3_res.reason)
                    s3_cov_by_id = {c.requirement_id: c for c in s3_res.coverage}
                    route_decisions = s3_res.route_decisions
                    candidate_hits = s3_res.candidate_hits
                    evidence = s3_res.evidence
                    claim_evidence = s3_res.claim_evidence
                    citations = s3_res.citations
                    if rank_only:
                        evidence = tuple(ev for ev in evidence if ev.requirement_id not in rank_only)
                        claim_evidence = tuple(ev for ev in claim_evidence if ev.requirement_id not in rank_only)
                        safe_ids = {c.citation_id for ev in (*evidence, *claim_evidence) for c in ev.citations}
                        citations = tuple(c for c in citations if c.citation_id in safe_ids)
                else:
                    s3_cov_by_id = {}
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
                    elif req.id in rejected:
                        combined_cov.append(rejected[req.id])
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
                if monotonic() >= budget.deadline:
                    return make_unavailable("deadline_exceeded")
                if (len(dependencies) != len(contributing_docs)
                        or self._access_revision(auth) != initial_revision
                        or (dependencies and not self._deliverable(auth, dependencies))):
                    return make_unavailable("publication_changed")

                if any(c.status == "supported" for c in combined_cov):
                    status: QueryStatus = (
                        "answered" if all(c.status == "supported" for c in combined_cov) else "partial"
                    )
                elif any(c.status == "unavailable" for c in combined_cov):
                    status = "unavailable"
                else:
                    status = "insufficient_evidence"

                result = Slice4QueryResult(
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
                result._delivery_pointers = dependencies
                return result
        except FileNotFoundError:
            if not authorized:
                raise
            return make_unavailable("publication_changed")
        except (CorruptedArtifactError, StorageUnavailableError, sqlite3.Error, OSError):
            logger.warning("Slice 4 retrieval authoritative read failed for %s", execution_id)
            return make_unavailable("authority_unavailable")
