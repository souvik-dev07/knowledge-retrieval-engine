"""Phase 3 Slice 3 retriever: Dense (Titan/Qdrant), unweighted RRF, and adaptive routing."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from itertools import zip_longest
import json
import logging
import re
import sqlite3
from time import monotonic, perf_counter
from uuid import uuid4

from grpc import RpcError
from qdrant_client.http.exceptions import ApiException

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
from .discovery import advisory_lexical_keys, boost_tied_hits, discover_candidates
from .named_source import bind_named_source, section_input_ids
from .embedding_seam import QueryEmbedder, QueryEmbeddingOutcome, TitanQueryEmbedder
from .exact_evidence import CitationRef
from .hydration import CanonicalDocumentReader, HydrationBudget, UnboundSearchHit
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
        disable_soft_discovery: bool = False,
        enable_map_ranking: bool = False,
    ) -> None:
        self.commits = commits
        self.knowledge = knowledge
        self.lexical = lexical
        self.boundary = boundary
        self.dense = dense
        self.dense_config = dense_config or DenseIndexConfig()
        self.embedder = embedder
        self.disable_soft_discovery = disable_soft_discovery
        self.enable_map_ranking = enable_map_ranking and not disable_soft_discovery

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
        return self._execute(auth, request, query_id=query_id)

    def _execute(
        self,
        auth: TrustedAuthContext,
        request: Slice3QueryRequest,
        *,
        query_id: str | None = None,
        pinned_view: tuple[WorkspaceSnapshot | None, tuple[CommitPointer, ...]] | None = None,
        query_plan: QueryPlan | None = None,
        skip_requirements: frozenset[str] = frozenset(),
        rank_only_requirements: frozenset[str] = frozenset(),
        deadline: float | None = None,
        discovery: tuple[dict[str, tuple[CommitPointer, DocumentMap]], dict[str, list[str]], bool] | None = None,
        allow_paid_embedding: bool = True,
    ) -> Slice3QueryResult:
        t0 = monotonic()
        execution_id = query_id or uuid4().hex
        workspace = auth.authorized_workspace_id
        plan: QueryPlan = query_plan or decompose_query(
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
        embed_outcome = QueryEmbeddingOutcome(status="not_needed")
        decision_by_req: dict[str, RouteDecision] = {}
        used_bm25: set[str] = set()
        used_dense: set[str] = set()
        searched_dense: set[str] = set()
        fused: set[str] = set()
        lexical_fallback_reqs: set[str] = set()
        fallback_reasons: dict[str, list[str]] = {}
        first_pass_document_ids: dict[str, tuple[str, ...]] = {}
        wider_pass_document_ids: dict[str, tuple[str, ...]] = {}
        budget = HydrationBudget(deadline=deadline if deadline is not None else t0 + 8)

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
            route_decisions = []
            for req_id, decision in decision_by_req.items():
                reasons = tuple(dict.fromkeys(fallback_reasons.get(req_id, ())))
                bm25_ran = req_id in used_bm25
                lexical_fallback = bm25_ran and req_id in lexical_fallback_reqs
                effective: EffectiveRoute = "bm25" if bm25_ran else "none"
                if decision.effective_route == "dataset_discovery_only":
                    effective = "dataset_discovery_only"
                elif decision.effective_route == "canonical":
                    effective = "canonical"
                elif req_id in fused:
                    effective = "hybrid_rrf"
                elif req_id in used_dense:
                    effective = "dense_with_bm25_fallback" if lexical_fallback else "dense"
                route_decisions.append(decision.model_copy(update={
                    "effective_route": effective,
                    "reason": "lexical_fallback" if lexical_fallback else decision.reason,
                    "fallback_reason": reasons[0] if reasons else None,
                    "fallback_reasons": reasons,
                    "bm25_searched": bm25_ran,
                    "dense_searched": req_id in searched_dense,
                    # Never return source identities when authorization/publication delivery fails.
                    "first_pass_document_ids": first_pass_document_ids.get(req_id, ()) if status != "unavailable" else (),
                    "wider_pass_document_ids": wider_pass_document_ids.get(req_id, ()) if status != "unavailable" else (),
                }))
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
                    lexical_fallback_used=bool(used_bm25 & lexical_fallback_reqs),
                    hydrated_anchors=len(budget.anchors),
                    context_bytes=ctx_bytes,
                    embedding_attempts=embed_outcome.attempts,
                    embedding_status=embed_outcome.status,
                    provider_calls=embed_outcome.attempts,
                    input_tokens=embed_outcome.input_tokens,
                    cost_usd=embed_outcome.cost_usd,
                    cost_uncertain=embed_outcome.cost_uncertain,
                    embedding_confirmed=embed_outcome.confirmed_usage,
                    embedding_uncertain=embed_outcome.uncertain_usage,
                    effective_routes=effective_routes,
                ),
            )

        authorized = False
        try:
            initial_revision = self._access_revision(auth)
            authorized = True
            view = nullcontext(pinned_view) if pinned_view is not None else self.commits.pinned_workspace_view(workspace)
            with view as (snapshot, pointers):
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
                current_discovery = discovery if discovery is not None else discover_candidates(
                    workspace, pointers, self.knowledge, self.boundary, plan
                )
                plan, current_discovery = bind_named_source(plan, current_discovery)
                eligible, _advisory_order, missing_auth = current_discovery
                discovery_ms = (monotonic() - td0) * 1000.0
                if missing_auth:
                    return make_result("unavailable", reason="authority_unavailable")
                if self._access_revision(auth) != initial_revision:
                    return make_result("unavailable", reason="publication_changed")

                pdfs = {key: pair for key, pair in eligible.items() if pair[0].kind == "document"}
                has_datasets = any(pair[0].kind == "dataset" for pair in eligible.values())
                gen_map = {key: p.bm25_generation for key, (p, _) in eligible.items() if p.bm25_generation}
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

                has_canonical = any(p.canonical_digest for p, _ in pdfs.values())
                active = [req for req in plan.requirements if req.id not in skip_requirements and can_discover(req)]
                input_scope = {req.id: section_input_ids(req, pdfs) for req in active}
                for req in active:
                    dec = select_requirement_route(
                        req,
                        mode="bm25" if req.id in rank_only_requirements else request.route,
                        dense_available=dense_infra_available,
                        has_pdfs=bool(pdfs),
                        has_datasets=has_datasets,
                        has_bm25=bool(gen_map),
                        has_canonical=has_canonical,
                    )
                    decision_by_req[req.id] = dec

                # Single query embedding attempt shared across all requirements and wider fallback.
                needs_dense = any(
                    dec.effective_route in ("dense", "hybrid_rrf") for dec in decision_by_req.values()
                )
                if needs_dense and self.embedder is not None:
                    remaining_s = max(0.0, budget.deadline - monotonic())
                    if not allow_paid_embedding and isinstance(self.embedder, TitanQueryEmbedder):
                        embed_outcome = QueryEmbeddingOutcome(status="unavailable", reason="embedding_budget_conflict")
                    else:
                        embed_outcome = self.embedder.embed_query(
                            plan.original_query,
                            workspace_id=workspace,
                            query_id=execution_id,
                            deadline=perf_counter() + remaining_s,
                        )
                    embedding_ms = embed_outcome.latency_ms
                    if embed_outcome.vector is None:
                        for req_id, dec in list(decision_by_req.items()):
                            if dec.effective_route in ("dense", "hybrid_rrf"):
                                decision_by_req[req_id] = RouteDecision(
                                    requirement_id=req_id,
                                    requested_mode=dec.requested_mode,
                                    effective_route="bm25" if gen_map else "none",
                                    reason="lexical_fallback" if gen_map else "dense_unavailable",
                                    fallback_reason=(embed_outcome.reason if embed_outcome.reason in (
                                        "embedding_ledger_required", "embedding_budget_required",
                                        "embedding_budget_conflict", "embedding_pricing_required",
                                    ) else embed_outcome.status),
                                )

                for req_id, decision in decision_by_req.items():
                    if decision.fallback_reason:
                        fallback_reasons[req_id] = [decision.fallback_reason]
                        lexical_fallback_reqs.add(req_id)
                ev_maps = {key: self._evidence_index(doc) for key, (_, doc) in pdfs.items()}
                readers: dict[str, CanonicalDocumentReader | None] = {}
                missing_artifact: set[str] = set()
                budget_blocked: set[str] = set()
                ranked: dict[tuple[str, str, str], CandidateHit] = {}
                ranked_documents: set[str] = set()
                rejected_dense: set[tuple[str, str, str]] = set()
                final_hits: dict[str, list[SearchHit]] = {}
                verified: dict[str, list[HydratedEvidence]] = {req.id: [] for req in active}
                seen: dict[str, set[tuple[str, str]]] = {req.id: set() for req in active}

                def valid_bm25_hit(hit: LexicalSearchHit) -> bool:
                    pair = eligible.get(hit.document)
                    if pair is None:
                        return False
                    pointer = pair[0]
                    # A dataset's lexical generation contains schema only; a
                    # row-like hit is never eligible for narrative support.
                    if pointer.kind=="dataset" and hit.evidence_type!="dataset_schema":
                        return False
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

                def process_hits(req: Requirement, hits: Sequence[SearchHit],
                                 req_seen: set[tuple[str, str]], *,
                                 target: list[HydratedEvidence] | None = None,
                                 staged: bool = False) -> None:
                    nonlocal hydration_ms
                    if req.id in rank_only_requirements:
                        return  # canonical metadata absence may expose ranks only
                    started = monotonic()
                    for hit in hits:
                        if monotonic() >= budget.deadline:
                            break
                        if (hit.document, hit.input_id) in req_seen:
                            continue
                        if (isinstance(hit, DenseIndexSearchHit)
                                and (req.id, hit.document, hit.input_id) in rejected_dense):
                            continue
                        if hit.document not in pdfs:
                            continue  # actual schema discovery is not row evidence
                        pointer, doc_map = pdfs[hit.document]
                        ev_ref = ev_maps[hit.document].get(hit.input_id)
                        if ev_ref is None:
                            continue
                        if not budget.claim(pointer, ev_ref.id):
                            if not staged:
                                budget_blocked.add(req.id)
                            continue
                        if hit.document not in readers:
                            retained = self.commits.canonical_publication(pointer)
                            readers[hit.document] = CanonicalDocumentReader(pointer, doc_map, retained) if retained else None
                        reader = readers[hit.document]
                        if reader is None:
                            missing_artifact.add(req.id)
                            continue
                        denied_before = budget.denials
                        try:
                            hyd = reader.hydrate_hit(hit, ev_ref, req, budget,
                                                     hydrate_context=request.hydrate_context and target is None)
                        except UnboundSearchHit:
                            if not isinstance(hit, DenseIndexSearchHit):
                                raise
                            ranked.pop((req.id, pointer.document_id, hit.input_id), None)
                            rejected_dense.add((req.id, hit.document, hit.input_id))
                            continue
                        if hyd is not None:
                            # A staged context denial is not a final decision:
                            # later backfill may complete this anchor using the
                            # reserved capacity, without duplicating evidence.
                            if not staged or budget.denials == denied_before:
                                req_seen.add((hit.document, hit.input_id))
                            destination = verified[req.id] if target is None else target
                            previous = next((i for i, ev in enumerate(destination)
                                             if (ev.document_id, ev.input_id) == (hyd.document_id, hyd.input_id)), None)
                            if previous is None:
                                destination.append(hyd)
                            else:
                                destination[previous] = hyd
                        if budget.denials != denied_before and not staged:
                            budget_blocked.add(req.id)
                    hydration_ms += (monotonic() - started) * 1000.0

                def maybe_boost(req: Requirement, hits):
                    # A/B flag controls tie-breaking only, never eligibility.
                    return boost_tied_hits(hits, req, eligible) if self.enable_map_ranking else list(hits)

                def search_bm25(req: Requirement, scope_keys: Sequence[str]) -> list[LexicalSearchHit]:
                    nonlocal bm25_ms
                    generations = {k: gen_map[k] for k in scope_keys if k in gen_map}
                    if not generations or monotonic() >= budget.deadline:
                        return []
                    used_bm25.add(req.id)
                    started = monotonic()
                    search_text = f"{req.text} {req.shared_entity}" if req.shared_entity else req.text
                    scope_filter = ({"allowed_input_ids": input_scope[req.id]}
                                    if input_scope[req.id] is not None else {})
                    def validated(hits):
                        return [hit for hit in hits if valid_bm25_hit(hit) and hit.document in generations
                                and (input_scope[req.id] is None or hit.input_id in input_scope[req.id])]
                    hits = validated(self.lexical.search(
                        LexicalIndexConfig(), workspace, search_text, limit=12, generation_by_document=generations,
                        **scope_filter,
                    ))
                    if self.enable_map_ranking and monotonic() < budget.deadline:
                        # Search the complete scope above even if the map is
                        # confident. Metadata may add an extra view of the
                        # authorized evidence, never replace the global lane.
                        map_keys = advisory_lexical_keys(req, {k: eligible[k] for k in generations})
                        map_generations = {key: generations[key] for key in map_keys}
                        if map_generations and set(map_generations) != set(generations):
                            supplemental = validated(self.lexical.search(
                                LexicalIndexConfig(), workspace, search_text,
                                limit=12, generation_by_document=map_generations, **scope_filter,
                            ))
                            supplemental = [h for h in supplemental if h.document in map_generations]
                            # Head of the global lane survives. Equal,
                            # rank-based fusion avoids comparing BM25 scores
                            # from two corpora, which are not calibrated.
                            head = hits[:1]
                            ordered = head + rrf_fuse(hits, supplemental, limit=12)
                            by_key = {}
                            for h in ordered:
                                by_key.setdefault((h.document, h.input_id), h)
                            hits = list(by_key.values())[:12]
                        else:
                            hits = maybe_boost(req, hits)
                    bm25_ms += (monotonic() - started) * 1000.0
                    return hits

                def search_canonical(req: Requirement, scope_keys: Sequence[str]) -> list[LexicalSearchHit]:
                    if monotonic() >= budget.deadline:
                        return []
                    query_text = f"{req.text} {req.shared_entity}" if req.shared_entity else req.text
                    q_terms = {t.casefold() for t in re.findall(r"[A-Za-z0-9_-]+", query_text) if len(t) > 1}
                    if not q_terms:
                        return []
                    candidates: list[LexicalSearchHit] = []
                    for key in scope_keys:
                        pair = pdfs.get(key)
                        if pair is None:
                            continue
                        pointer, _doc_map = pair
                        if not pointer.canonical_digest:
                            continue
                        retained = self.commits.canonical_publication(pointer)
                        if retained is None:
                            continue
                        try:
                            manifest_data = json.loads(retained.manifest)
                        except (ValueError, TypeError):
                            continue
                        for entry in manifest_data.get("inputs", []):
                            iid = entry.get("id")
                            if not iid or iid not in ev_maps.get(key, {}) or (
                                input_scope[req.id] is not None and iid not in input_scope[req.id]
                            ):
                                continue
                            text = str(entry.get("text") or "")
                            t_terms = {t.casefold() for t in re.findall(r"[A-Za-z0-9_-]+", text) if len(t) > 1}
                            overlap = len(q_terms & t_terms)
                            if overlap == 0:
                                continue
                            src = entry.get("source") or {}
                            pages = tuple(int(p) for p in (src.get("pages") or ()) if isinstance(p, int))
                            if not pages and isinstance(src.get("page_start"), int):
                                pages = (int(src["page_start"]),)
                            c_sha = str(entry.get("content_sha256") or "")
                            candidates.append(
                                LexicalSearchHit(
                                    doc_key=f"{workspace}:{key}:{iid}",
                                    workspace_id=workspace,
                                    document=key,
                                    input_id=iid,
                                    evidence_type=str(entry.get("type") or "narrative"),
                                    score=float(overlap),
                                    index_generation="canonical",
                                    source_version=pointer.source_version,
                                    published_version=pointer.published_version,
                                    original_content_sha256=c_sha,
                                    payload_sha256=c_sha,
                                    heading_path=(),
                                    page_refs=pages,
                                    text=text,
                                    matched_terms=tuple(sorted(q_terms & t_terms)),
                                )
                            )
                    candidates.sort(key=lambda h: h.score, reverse=True)
                    return maybe_boost(req, candidates[:12])

                def search_dense(req: Requirement, scope_keys: Sequence[str]) -> tuple[list[DenseIndexSearchHit], str | None]:
                    nonlocal dense_ms
                    generations = {key: dense_gen_map[key] for key in scope_keys if key in dense_gen_map}
                    if self.dense is None or embed_outcome.vector is None or not generations:
                        return [], "dense_unavailable"
                    if monotonic() >= budget.deadline:
                        return [], "dense_deadline_exceeded"
                    searched_dense.add(req.id)
                    started = monotonic()
                    try:
                        hits = self.dense.search(
                            self.dense_config,
                            workspace,
                            list(embed_outcome.vector),
                            limit=12,
                            allowed_generations=list(generations.values()),
                            **({"allowed_input_ids": input_scope[req.id]} if input_scope[req.id] is not None else {}),
                        )
                    except (ApiException, RpcError, StorageUnavailableError, sqlite3.Error,
                            RuntimeError, OSError, ValueError, TypeError, KeyError):
                        logger.warning("Slice 3 Dense search failed for %s", execution_id)
                        return [], "dense_failed"
                    finally:
                        dense_ms += (monotonic() - started) * 1000.0
                    valid = [hit for hit in hits if hit.document in generations and valid_dense_hit(hit)
                             and (input_scope[req.id] is None or hit.input_id in input_scope[req.id])]
                    if not valid:
                        return [], "dense_insufficient" if hits else "dense_empty"
                    return maybe_boost(req, valid), "dense_insufficient" if len(generations) < len(scope_keys) else None

                def record_hits(req: Requirement, hits: Sequence[SearchHit]) -> None:
                    # An authoritative pass replaces the per-requirement rank,
                    # rather than hiding the lexical/wider result behind earlier
                    # Dense or soft-shortlist entries.
                    for key in tuple(ranked):
                        if key[0] == req.id:
                            ranked.pop(key)
                    for hit in hits:
                        doc_id = eligible[hit.document][0].document_id
                        ranked_documents.add(doc_id)
                        key = (req.id, doc_id, hit.input_id)
                        ranked.setdefault(key, CandidateHit(requirement_id=req.id, document_id=doc_id,
                                                            input_id=hit.input_id))

                def hydrate_round(reqs: Sequence[Requirement], lists: Sequence[Sequence[SearchHit]], *,
                                  cap: int | None = None,
                                  probes: dict[str, list[HydratedEvidence]] | None = None) -> None:
                    original_limit = budget.limit
                    staged = cap is not None and cap < original_limit
                    if staged:
                        budget.limit = cap
                    probe_seen = {req.id: set() for req in reqs}
                    try:
                        for row in zip_longest(*lists):
                            for req, hit in zip(reqs, row, strict=True):
                                if hit is not None:
                                    process_hits(req, (hit,), seen[req.id] if probes is None else probe_seen[req.id],
                                                 target=None if probes is None else probes[req.id],
                                                 staged=staged)
                    finally:
                        budget.limit = original_limit

                def compatible_dense(req: Requirement, lexical_hits: Sequence[LexicalSearchHit],
                                     dense_hits: Sequence[DenseIndexSearchHit]) -> list[DenseIndexSearchHit]:
                    lexical_by_input = {(hit.document, hit.input_id): hit for hit in lexical_hits}
                    return [
                        hit for hit in dense_hits
                        if (req.id, hit.document, hit.input_id) not in rejected_dense
                        and ((lex := lexical_by_input.get((hit.document, hit.input_id))) is None
                             or (hit.payload_sha256, hit.original_content_sha256, hit.page_refs,
                                 hit.evidence_type, hit.text)
                             == (lex.payload_sha256, lex.original_content_sha256, lex.page_refs,
                                 lex.evidence_type, lex.text))
                    ]

                def fallback_merge(bm25_hits: list[LexicalSearchHit],
                                   dense_hits: list[DenseIndexSearchHit], limit: int) -> list[SearchHit]:
                    # Ordinary RRF rewards overlap. When many topical decoys
                    # appear in both lists, they can otherwise crowd out even
                    # lexical rank one. Preserve each route's strongest real
                    # candidate, then fill the remaining budget by equal RRF.
                    lex_by_key = {(h.document, h.input_id): h for h in bm25_hits}
                    heads: list[SearchHit] = list(bm25_hits[:1])
                    if dense_hits:
                        dense_head = dense_hits[0]
                        heads.append(lex_by_key.get((dense_head.document, dense_head.input_id), dense_head))
                    merged = []
                    keys = set()
                    for hit in (*heads, *rrf_fuse(bm25_hits, dense_hits, limit=limit)):
                        key = (hit.document, hit.input_id)
                        if key not in keys:
                            merged.append(hit)
                            keys.add(key)
                        if len(merged) == limit:
                            break
                    return merged

                def run_pass(reqs: Sequence[Requirement], scopes: dict[str, Sequence[str]],
                             *, pass_limit: int | None = None) -> None:
                    top_k = 12
                    lists: dict[str, list[SearchHit]] = {}
                    dense_checks: dict[str, tuple[list[DenseIndexSearchHit], str | None]] = {}
                    fused_with_lexical: set[str] = set()
                    probe_reqs: list[Requirement] = []
                    for req in reqs:
                        route = decision_by_req[req.id].effective_route
                        scope = scopes[req.id]
                        hits: list[SearchHit] = []
                        if route in ("bm25","dataset_discovery_only"):
                            hits = list(search_bm25(req, scope))
                        elif route == "canonical":
                            hits = list(search_canonical(req, scope))
                        elif route in ("dense", "hybrid_rrf"):
                            dense_hits, failure = search_dense(req, scope)
                            if route == "hybrid_rrf":
                                if not dense_hits:
                                    lexical_fallback_reqs.add(req.id)
                                    fallback_reasons.setdefault(req.id, []).append(failure or "dense_insufficient")
                                bm25_hits = search_bm25(req, scope)
                                dense_hits = compatible_dense(req, bm25_hits, dense_hits)
                                if bm25_hits and dense_hits:
                                    fused_with_lexical.add(req.id)
                                hits = rrf_fuse(bm25_hits, dense_hits, limit=top_k,
                                                weights=request.experimental_rrf_weights)
                            else:
                                hits = list(dense_hits)
                                if any(k in gen_map for k in scope):
                                    probe_reqs.append(req)
                            dense_checks[req.id] = (dense_hits, failure)
                        lists[req.id] = hits
                        record_hits(req, hits)

                    # Source binding is checked on a bounded Dense probe before
                    # spending the remaining hydration allowance. Missing
                    # deterministic support is not an embedding/index failure.
                    probes: dict[str, list[HydratedEvidence]] = {req.id: [] for req in probe_reqs}
                    if probe_reqs:
                        ceiling = budget.limit if pass_limit is None else pass_limit
                        remaining = max(0, ceiling - len(budget.anchors))
                        probe_cap = len(budget.anchors) + remaining // 2
                        if probe_cap > len(budget.anchors):
                            hydrate_round(probe_reqs, [lists[req.id][:top_k // 2] for req in probe_reqs],
                                          cap=probe_cap, probes=probes)
                        for req in probe_reqs:
                            dense_hits, failure = dense_checks[req.id]
                            bound = probes[req.id]
                            support_failure = None
                            if dense_hits and not bound:
                                support_failure = ("dense_probe_budget_limited" if probe_cap <= len(budget.anchors)
                                                   else "dense_hydration_missing")
                            elif bound and req.planning_reason is None and not any(verify_claim(req, ev) for ev in bound):
                                support_failure = "dense_claim_support_missing"
                            if not bound or support_failure:
                                failure = failure or "dense_insufficient"
                            if failure:
                                fallback_reasons.setdefault(req.id, []).append(failure)
                                if support_failure:
                                    fallback_reasons[req.id].append(support_failure)
                                lexical_fallback_reqs.add(req.id)
                                bm25_hits = search_bm25(req, scopes[req.id])
                                dense_hits = compatible_dense(req, bm25_hits, dense_hits)
                                lists[req.id] = fallback_merge(bm25_hits, dense_hits, top_k)
                                dense_checks[req.id] = (dense_hits, failure)
                            else:
                                lists[req.id] = compatible_dense(req, (), dense_hits)
                                dense_checks[req.id] = (lists[req.id], failure)
                            record_hits(req, lists[req.id])

                    # Rank first, then hydrate round-robin. Probe observations
                    # are never delivered as a claim and use the same global
                    # anchor set; rehydrating the same anchor does not re-charge it.
                    for req in reqs:
                        final_hits[req.id] = lists[req.id]
                    hydrate_round(reqs, [lists[req.id] for req in reqs], cap=pass_limit)
                    for req in reqs:
                        if req.id not in dense_checks:
                            continue
                        dense_hits, failure = dense_checks[req.id]
                        dense_inputs = {(pdfs[hit.document][0].document_id, hit.input_id) for hit in dense_hits}
                        bound = [ev for ev in verified[req.id] if (ev.document_id, ev.input_id) in dense_inputs]
                        if bound:
                            used_dense.add(req.id)
                            if req.id in fused_with_lexical:
                                fused.add(req.id)
                        if req.id not in probes:
                            support_failure = None
                            if dense_hits and not bound:
                                support_failure = "dense_hydration_missing"
                            elif bound and req.planning_reason is None and not any(verify_claim(req, ev) for ev in bound):
                                support_failure = "dense_claim_support_missing"
                            if support_failure or not bound or failure:
                                fallback_reasons.setdefault(req.id, []).append(failure or "dense_insufficient")
                                if support_failure:
                                    fallback_reasons[req.id].append(support_failure)
                                if not bound and any(k in gen_map for k in scopes[req.id]):
                                    lexical_fallback_reqs.add(req.id)

                all_keys = sorted(eligible.keys(), key=lambda k: eligible[k][0].document_id)
                # Search the complete pinned authorized scope on the first
                # pass. An explicit named source or hard document_ids may
                # legitimately restrict eligible, but topical metadata cannot.
                scoped: dict[str, Sequence[str]] = {req.id: all_keys for req in active}
                first_pass_document_ids.update({
                    rid: tuple(eligible[key][0].document_id for key in keys)
                    for rid, keys in scoped.items()
                })
                run_pass(active, scoped)
                rank_order = {key: index for index, key in enumerate(ranked)}
                for req in active:
                    verified[req.id].sort(key=lambda ev: rank_order.get(
                        (req.id, ev.document_id, ev.input_id), len(rank_order)))

                claims = {
                    req.id: [claim for ev in verified[req.id]
                             if (claim := verify_claim(req, ev, workspace)) is not None]
                    for req in active
                }
                coverage_by_id = {}
                evidence_by_id = {}
                requirements = {req.id: req for req in plan.requirements}
                for rid in plan.topological_order:
                    req = requirements[rid]
                    if rid in skip_requirements:
                        rc = _coverage(req, "unsupported", "structured_requirement")
                    elif req.planning_reason:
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
                        rc, evidence_by_id[rid] = _operand_coverage(req, claims.get(rid, []), missing, candidate_evidence=verified.get(rid, ()))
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
                contributing = ranked_documents | {ev.document_id for ev in evidence}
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
            if not authorized:
                raise
            return make_result("unavailable", reason="publication_changed")
        except (ValueError, TypeError, KeyError):
            logger.warning("Slice 3 retrieval could not bind canonical evidence for %s", execution_id)
            return make_result("unavailable", reason="canonical_artifact_unavailable")
        except (StorageUnavailableError, sqlite3.Error, OSError):
            logger.warning("Slice 3 retrieval authoritative read failed for %s", execution_id)
            return make_result("unavailable", reason="authority_unavailable")
