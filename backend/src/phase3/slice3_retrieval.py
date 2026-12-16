"""Phase 3 Slice 3 retriever: Dense (Titan/Qdrant), unweighted RRF, and adaptive routing."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import zip_longest
import logging
import sqlite3
from time import monotonic, perf_counter
from uuid import uuid4

from phase2.contracts import EvidenceType
from phase2.indexing.contracts import DenseIndexConfig, DenseIndexSearchHit
from phase2.indexing.lexical_contracts import LexicalIndexConfig, LexicalSearchHit
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.store import QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.knowledge_map.contracts import DocumentMap, EvidenceRef
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer, WorkspaceDocumentRef, WorkspaceSnapshot
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase
from src.schemas.contracts.boundary import StorageUnavailableError
from src.schemas.contracts.envelope import TrustedAuthContext

from .contracts import (
    CandidateHit,
    EffectiveRoute,
    HydratedEvidence,
    QueryPlan,
    Requirement,
    RequirementCoverage,
    RouteDecision,
    Slice3QueryRequest,
    Slice3QueryResult,
    Slice3Telemetry,
)
from .discovery import discover_candidates
from .embedding_seam import QueryEmbedder, QueryEmbeddingOutcome
from .exact_evidence import CitationRef
from .hydration import CanonicalDocumentReader, HydrationBudget
from .planner import can_discover, decompose_query
from .retrieval import _PLAN_STATUS, _comparison_coverage, _coverage, _operand_coverage
from .routing import SearchHit, rrf_fuse, select_requirement_route
from .support import verify_claim

logger = logging.getLogger(__name__)


class Slice3Retriever:
    """Capability-aware adaptive retriever adding Titan/Qdrant Dense and unweighted RRF to Slice 2."""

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
    ) -> None:
        self.commits = commits
        self.knowledge = knowledge
        self.lexical = lexical
        self.boundary = boundary
        self.dense = dense
        self.dense_config = dense_config or DenseIndexConfig()
        self.embedder = embedder

    def _access_revision(self, auth: TrustedAuthContext) -> int:
        workspace = self.boundary.get_workspace(auth.authorized_workspace_id)
        if not workspace or workspace.status != "active" or workspace.owner_principal_id != auth.principal_id:
            raise FileNotFoundError("Workspace unavailable")
        return workspace.manifest_generation

    def _deliverable(self, auth: TrustedAuthContext, pointers: tuple[CommitPointer, ...]) -> bool:
        before = self._access_revision(auth)
        workspace = auth.authorized_workspace_id
        if any(self.boundary.has_tombstone(workspace, "source", p.document_id) for p in pointers):
            return False
        current = self.commits.publications_are_current(workspace, pointers)
        return current and self._access_revision(auth) == before

    def _evidence_index(self, doc: DocumentMap) -> dict[str, EvidenceRef]:
        return {iid: ev for ev in doc.evidence if ev.type != EvidenceType.DATASET_SCHEMA
                for iid in ev.embedding_input_ids}

    def execute(
        self,
        auth: TrustedAuthContext,
        request: Slice3QueryRequest,
        *,
        query_id: str | None = None,
    ) -> Slice3QueryResult:
        t0 = monotonic()
        execution_id = query_id or uuid4().hex
        workspace = auth.authorized_workspace_id
        plan: QueryPlan = decompose_query(
            request.query,
            hard_document_ids=request.document_ids,
            max_requirements=request.max_requirements,
            query_id=execution_id,
        )

        discovery_ms = 0.0
        embedding_ms = 0.0
        bm25_ms = 0.0
        dense_ms = 0.0
        hydration_ms = 0.0
        fallback_used = False
        lexical_fallback_used = False
        embed_outcome = QueryEmbeddingOutcome(status="not_needed")
        route_decisions: list[RouteDecision] = []
        budget = HydrationBudget(deadline=t0 + 8)

        def make_result(
            status,
            *,
            evidence: tuple[HydratedEvidence, ...] = (),
            candidate_hits: tuple[CandidateHit, ...] = (),
            claim_evidence: tuple[HydratedEvidence, ...] = (),
            coverage: tuple[RequirementCoverage, ...] = (),
            citations: tuple[CitationRef, ...] = (),
            reason: str | None = None,
        ) -> Slice3QueryResult:
            if not coverage:
                default = "unavailable" if status == "unavailable" else "missing"
                coverage = tuple(_coverage(
                    req, _PLAN_STATUS.get(req.planning_reason, "unsupported") if req.planning_reason else default,
                    req.planning_reason or reason,
                ) for req in plan.requirements)
            ctx_bytes = sum(len(ev.text.encode("utf-8")) for ev in evidence)
            effective_routes: dict[str, EffectiveRoute] = {
                dec.requirement_id: dec.effective_route for dec in route_decisions
            }
            return Slice3QueryResult(
                execution_id=execution_id,
                status=status,
                plan=plan,
                route_decisions=tuple(route_decisions),
                evidence=evidence,
                candidate_hits=candidate_hits,
                claim_evidence=claim_evidence,
                coverage=coverage,
                citations=citations,
                reason=reason,
                telemetry=Slice3Telemetry(
                    elapsed_ms=round((monotonic() - t0) * 1000.0, 3),
                    discovery_ms=round(discovery_ms, 3),
                    embedding_ms=round(embedding_ms, 3),
                    bm25_ms=round(bm25_ms, 3),
                    dense_ms=round(dense_ms, 3),
                    retrieval_ms=round(bm25_ms + dense_ms, 3),
                    hydration_ms=round(hydration_ms, 3),
                    fallback_used=fallback_used,
                    lexical_fallback_used=lexical_fallback_used,
                    hydrated_anchors=len(budget.anchors),
                    context_bytes=ctx_bytes,
                    embedding_attempts=embed_outcome.attempts,
                    embedding_status=embed_outcome.status,
                    provider_calls=embed_outcome.attempts,
                    input_tokens=embed_outcome.input_tokens,
                    cost_usd=embed_outcome.cost_usd,
                    cost_uncertain=embed_outcome.cost_uncertain,
                    effective_routes=effective_routes,
                ),
            )

        try:
            initial_revision = self._access_revision(auth)
            with self.commits.pinned_workspace_view(workspace) as (snapshot, pointers):
                if snapshot is None or snapshot.revoked:
                    return make_result("insufficient_evidence", reason="no_verified_passage")
                refs = tuple(WorkspaceDocumentRef.from_pointer(p) for p in pointers)
                if (
                    snapshot.workspace_id != workspace
                    or snapshot.entry_map() != {entry.document_id: entry for entry in refs}
                    or snapshot.snapshot_digest != WorkspaceSnapshot.compute_digest(refs)
                ):
                    return make_result("unavailable", reason="authority_unavailable")

                td0 = monotonic()
                eligible, soft_by_req, missing_auth = discover_candidates(
                    workspace, pointers, self.knowledge, self.boundary, plan
                )
                discovery_ms = (monotonic() - td0) * 1000.0
                if missing_auth:
                    return make_result("unavailable", reason="authority_unavailable")
                if self._access_revision(auth) != initial_revision:
                    return make_result("unavailable", reason="publication_changed")

                pdfs = {key: pair for key, pair in eligible.items() if pair[0].kind == "document"}
                has_datasets = any(pair[0].kind == "dataset" for pair in eligible.values())
                gen_map = {key: p.bm25_generation for key, (p, _) in pdfs.items()}
                if any(not self.lexical.list_generation_records(workspace, key, generation)
                       for key, generation in gen_map.items()):
                    return make_result("unavailable", reason="missing_committed_lexical_generation")

                dense_gen_map = {
                    key: p.dense_generation
                    for key, (p, _) in pdfs.items()
                    if p.dense_generation and p.dense_status in ("INDEXED", "PARTIAL")
                }
                dense_infra_available = (
                    self.dense is not None
                    and self.embedder is not None
                    and bool(dense_gen_map)
                )

                active = [req for req in plan.requirements if can_discover(req)]
                decision_by_req: dict[str, RouteDecision] = {}
                for req in active:
                    dec = select_requirement_route(
                        req,
                        mode=request.route,
                        dense_available=dense_infra_available,
                        has_pdfs=bool(pdfs),
                        has_datasets=has_datasets,
                    )
                    if dec.fallback_reason is not None:
                        lexical_fallback_used = True
                    decision_by_req[req.id] = dec

                # Single query embedding attempt shared across all requirements and wider fallback.
                needs_dense = any(
                    dec.effective_route in ("dense", "hybrid_rrf") for dec in decision_by_req.values()
                )
                if needs_dense and self.embedder is not None:
                    remaining_s = max(0.0, budget.deadline - monotonic())
                    embed_outcome = self.embedder.embed_query(
                        plan.original_query,
                        workspace_id=workspace,
                        query_id=execution_id,
                        deadline=perf_counter() + remaining_s,
                    )
                    embedding_ms = embed_outcome.latency_ms
                    if embed_outcome.vector is None:
                        lexical_fallback_used = True
                        for req_id, dec in list(decision_by_req.items()):
                            if dec.effective_route in ("dense", "hybrid_rrf"):
                                decision_by_req[req_id] = RouteDecision(
                                    requirement_id=req_id,
                                    requested_mode=dec.requested_mode,
                                    effective_route="bm25",
                                    reason="lexical_fallback",
                                    fallback_reason=embed_outcome.status,
                                )

                route_decisions = [decision_by_req[req.id] for req in active]
                ev_maps = {key: self._evidence_index(doc) for key, (_, doc) in pdfs.items()}
                readers: dict[str, CanonicalDocumentReader | None] = {}
                missing_artifact: set[str] = set()
                budget_blocked: set[str] = set()
                ranked: dict[tuple[str, str, str], CandidateHit] = {}
                verified: dict[str, list[HydratedEvidence]] = {req.id: [] for req in active}
                seen: dict[str, set[tuple[str, str]]] = {req.id: set() for req in active}

                def valid_bm25_hit(hit: LexicalSearchHit) -> bool:
                    pair = pdfs.get(hit.document)
                    if pair is None:
                        return False
                    pointer = pair[0]
                    return (hit.workspace_id, hit.index_generation, hit.source_version, hit.published_version) == (
                        workspace, pointer.bm25_generation, pointer.source_version, pointer.published_version,
                    )

                def valid_dense_hit(hit: DenseIndexSearchHit) -> bool:
                    pair = pdfs.get(hit.document)
                    if pair is None:
                        return False
                    pointer = pair[0]
                    return (
                        pointer.dense_generation is not None
                        and (hit.workspace_id, hit.index_generation, hit.source_version, hit.published_version)
                        == (workspace, pointer.dense_generation, pointer.source_version, pointer.published_version)
                    )

                def process_hits(req: Requirement, hits: Sequence[SearchHit], req_seen: set[tuple[str, str]]) -> None:
                    nonlocal hydration_ms
                    started = monotonic()
                    for hit in hits:
                        if monotonic() >= budget.deadline:
                            break
                        if (hit.document, hit.input_id) in req_seen:
                            continue
                        pointer, doc_map = pdfs[hit.document]
                        ev_ref = ev_maps[hit.document].get(hit.input_id)
                        if ev_ref is None:
                            continue
                        if not budget.claim(pointer, ev_ref.id):
                            budget_blocked.add(req.id)
                            continue
                        req_seen.add((hit.document, hit.input_id))
                        if hit.document not in readers:
                            retained = self.commits.canonical_publication(pointer)
                            readers[hit.document] = CanonicalDocumentReader(pointer, doc_map, retained) if retained else None
                        reader = readers[hit.document]
                        if reader is None:
                            missing_artifact.add(req.id)
                            continue
                        denied_before = budget.denials
                        hyd = reader.hydrate_hit(hit, ev_ref, req, budget, hydrate_context=request.hydrate_context)
                        if hyd is not None:
                            verified[req.id].append(hyd)
                        if budget.denials != denied_before:
                            budget_blocked.add(req.id)
                    hydration_ms += (monotonic() - started) * 1000.0

                def search_bm25(req: Requirement, scope_keys: Sequence[str]) -> list[LexicalSearchHit]:
                    nonlocal bm25_ms
                    generations = {k: gen_map[k] for k in scope_keys if k in gen_map}
                    if not generations or monotonic() >= budget.deadline:
                        return []
                    started = monotonic()
                    hits = self.lexical.search(
                        LexicalIndexConfig(), workspace, req.text, limit=12, generation_by_document=generations,
                    )
                    bm25_ms += (monotonic() - started) * 1000.0
                    return [hit for hit in hits if valid_bm25_hit(hit)]

                def search_dense(req: Requirement, scope_keys: Sequence[str]) -> list[DenseIndexSearchHit]:
                    nonlocal dense_ms
                    if self.dense is None or embed_outcome.vector is None or monotonic() >= budget.deadline:
                        return []
                    allowed_gens = [dense_gen_map[k] for k in scope_keys if k in dense_gen_map]
                    if not allowed_gens:
                        return []
                    started = monotonic()
                    hits = self.dense.search(
                        self.dense_config,
                        workspace,
                        list(embed_outcome.vector),
                        limit=12,
                        allowed_generations=allowed_gens,
                    )
                    dense_ms += (monotonic() - started) * 1000.0
                    return [hit for hit in hits if valid_dense_hit(hit)]

                def search(req: Requirement, scope_keys: Sequence[str]) -> list[SearchHit]:
                    dec = decision_by_req[req.id]
                    route = dec.effective_route
                    if route == "dataset_discovery_only":
                        return []
                    if route == "dense":
                        hits: list[SearchHit] = list(search_dense(req, scope_keys))
                        if not hits and not any(k in dense_gen_map for k in scope_keys):
                            hits = list(search_bm25(req, scope_keys))
                    elif route == "hybrid_rrf":
                        bm_hits = search_bm25(req, scope_keys)
                        dn_hits = search_dense(req, scope_keys)
                        hits = rrf_fuse(
                            bm_hits,
                            dn_hits,
                            k=60,
                            limit=12,
                            weights=request.experimental_rrf_weights,
                        )
                    else:
                        hits = list(search_bm25(req, scope_keys))

                    for hit in hits:
                        doc_id = pdfs[hit.document][0].document_id
                        key = (req.id, doc_id, hit.input_id)
                        ranked.setdefault(
                            key,
                            CandidateHit(requirement_id=req.id, document_id=doc_id, input_id=hit.input_id),
                        )
                    return hits

                def hydrate_round(reqs: Sequence[Requirement], lists: Sequence[Sequence[SearchHit]]) -> None:
                    for row in zip_longest(*lists):
                        for req, hit in zip(reqs, row, strict=True):
                            if hit is not None:
                                process_hits(req, (hit,), seen[req.id])

                all_keys = sorted(pdfs.keys(), key=lambda k: pdfs[k][0].document_id)
                scoped = {
                    req.id: [k for k in soft_by_req.get(req.id, ()) if k in pdfs] or all_keys
                    for req in active
                }
                hydrate_round(active, [search(req, scoped[req.id]) for req in active])

                wider = [req for req in active if set(scoped[req.id]) != set(all_keys)]
                if wider and not budget.exhausted:
                    fallback_used = True
                    hydrate_round(wider, [search(req, all_keys) for req in wider])
                elif wider:
                    budget_blocked.update(req.id for req in wider)

                claims = {
                    req.id: [claim for ev in verified[req.id] if (claim := verify_claim(req, ev)) is not None]
                    for req in active
                }
                coverage_by_id = {}
                evidence_by_id = {}
                requirements = {req.id: req for req in plan.requirements}
                for rid in plan.topological_order:
                    req = requirements[rid]
                    if req.planning_reason:
                        rc = _coverage(req, _PLAN_STATUS.get(req.planning_reason, "unsupported"), req.planning_reason)
                    elif req.kind == "compare":
                        rc = _comparison_coverage(req, coverage_by_id, evidence_by_id)
                    else:
                        missing = ("missing", "no_verified_passage")
                        if rid in missing_artifact:
                            missing = ("unavailable", "canonical_artifact_unavailable")
                        elif rid in budget_blocked:
                            missing = ("over_budget", "hydration_budget_exceeded")
                        elif not pdfs and eligible:
                            missing = ("unsupported", "dataset_schema_discovery_only")
                        rc, evidence_by_id[rid] = _operand_coverage(req, claims.get(rid, []), missing)
                    ids = tuple(dict.fromkeys(
                        f"{ev.document_id}:{ev.evidence_id}" for ev in verified.get(rid, ())
                    ))
                    coverage_by_id[rid] = rc.model_copy(update={"candidate_evidence_ids": ids})

                coverage = tuple(coverage_by_id[r.id] for r in plan.requirements)
                evidence = tuple(ev for r in plan.requirements for ev in verified.get(r.id, ()))
                claim_evidence = tuple(
                    ev for r in plan.requirements if coverage_by_id[r.id].status == "supported"
                    for ev in evidence_by_id.get(r.id, ())
                )
                contributing = {hit.document_id for hit in ranked.values()} | {ev.document_id for ev in evidence}
                dependencies = tuple(p for p in pointers if p.document_id in contributing)
                if dependencies and not self._deliverable(auth, dependencies):
                    return make_result("unavailable", reason="publication_changed")
                if monotonic() >= budget.deadline:
                    return make_result("unavailable", reason="deadline_exceeded")
                citations = {citation.citation_id: citation for ev in claim_evidence for citation in ev.citations}
                if coverage and all(c.status == "supported" for c in coverage):
                    status = "answered"
                elif any(c.status == "supported" for c in coverage):
                    status = "partial"
                elif any(c.status == "unavailable" for c in coverage):
                    status = "unavailable"
                else:
                    status = "insufficient_evidence"
                return make_result(
                    status,
                    evidence=evidence,
                    coverage=coverage,
                    citations=tuple(citations.values()),
                    candidate_hits=tuple(ranked.values()),
                    claim_evidence=claim_evidence,
                )
        except FileNotFoundError:
            raise
        except (ValueError, TypeError, KeyError):
            logger.warning("Slice 3 retrieval could not bind canonical evidence for %s", execution_id)
            return make_result("unavailable", reason="canonical_artifact_unavailable")
        except (StorageUnavailableError, sqlite3.Error, OSError):
            logger.warning("Slice 3 retrieval authoritative read failed for %s", execution_id)
            return make_result("unavailable", reason="authority_unavailable")
