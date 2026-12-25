"""Phase 3 Slice 2 retriever: decomposition, KMap discovery, BM25, fallback, hydration, coverage."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import zip_longest
import logging
import re
import sqlite3
from time import monotonic
from uuid import uuid4

from phase2.contracts import EvidenceType
from phase2.indexing.lexical_contracts import LexicalIndexConfig
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.knowledge_map.contracts import DocumentMap, EvidenceRef
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer, WorkspaceDocumentRef, WorkspaceSnapshot
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase
from src.schemas.contracts.boundary import StorageUnavailableError
from src.schemas.contracts.envelope import TrustedAuthContext

from .contracts import (
    CandidateHit,
    CoverageStatus,
    HydratedEvidence,
    QueryPlan,
    Requirement,
    RequirementCoverage,
    Slice2QueryRequest,
    Slice2QueryResult,
    Slice2Telemetry,
)
from .discovery import discover_candidates
from .exact_evidence import CitationRef
from .hydration import CanonicalDocumentReader, HydrationBudget
from .planner import can_discover, decompose_query
from .support import table_row_fact, measurement, requested_phrase, verify_claim

logger = logging.getLogger(__name__)


_PLAN_STATUS = {"requirement_budget_exceeded": "over_budget", "ambiguous_requirement": "ambiguous",
                "ambiguous_comparison": "ambiguous"}


def _coverage(
    req: Requirement, status: CoverageStatus, reason: str | None = None,
    evidence: Sequence[HydratedEvidence] = (),
) -> RequirementCoverage:
    return RequirementCoverage(requirement_id=req.id, status=status, reason=reason,
                               evidence_ids=tuple(f"{ev.document_id}:{ev.evidence_id}" for ev in evidence))


_NUM_UNIT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(ms|pCi/L|%|tokens|s)\b", re.I)


def _operand_coverage(req, found, missing, *, candidate_evidence=()):
    from .support_policy import cardinality_request,cardinality_pool
    if cardinality_request(req) is not None:
        observed,reason=cardinality_pool(req,tuple(candidate_evidence) or tuple(found))
        if reason:
            return _coverage(req,"unavailable",reason),()
        values={}
        for proof,ev in observed:
            values.setdefault(proof.value,ev)
        if len(values)>1:
            conflicting=tuple(values.values())
            return _coverage(req,"conflicting","cardinality_relation_conflicting",conflicting),conflicting
        if not found:
            return _coverage(req,*missing),()
        selected=tuple(found[:1])
        return _coverage(req,"supported",evidence=selected),selected
    asked = measurement(requested_phrase(req))
    if not found:
        return _coverage(req, *missing), ()
    if asked is None:
        table_values={}
        for ev in found:
            for part in ev.passages:
                if fact:=table_row_fact(req,part):
                    table_values.setdefault(fact,ev)
        if len(table_values)>1:
            # Distinct source table cells answering the same exact request
            # must not be silently overridden by ranking.
            return _coverage(req,"conflicting","conflicting_table_values",tuple(table_values.values())),tuple(table_values.values())
        if req.intent == "numeric" and len(found) > 1:
            by_val: dict[tuple[str, str], HydratedEvidence] = {}
            for ev in found:
                for val, unit in _NUM_UNIT_RE.findall(ev.text):
                    by_val.setdefault((val, unit.casefold()), ev)
            units = {u for _, u in by_val}
            if len(by_val) > 1 and len(units) == 1:
                selected = tuple(dict.fromkeys(by_val.values()))
                return _coverage(req, "conflicting", "conflicting_numeric_values", selected), selected
        selected = tuple(found[:1])
        return _coverage(req, "supported", evidence=selected), selected
    by_value = {}
    for ev in found:
        value = measurement(ev.text)
        if value is not None:
            by_value.setdefault((value.value, value.unit), ev)
    if len(by_value) > 1:
        selected = tuple(by_value.values())
        return _coverage(req, "conflicting", "conflicting_operand_values", selected), selected
    if selected := by_value.get((asked.value, asked.unit)):
        return _coverage(req, "supported", evidence=(selected,)), (selected,)
    return _coverage(req, "missing", "comparison_value_mismatch"), ()


def _comparison_coverage(req, coverage, evidence):
    if any(coverage[dep].status == "conflicting" for dep in req.dependencies):
        return _coverage(req, "conflicting", "conflicting_comparison_operand")
    if any(coverage[dep].status != "supported" for dep in req.dependencies):
        return _coverage(req, "missing", "missing_comparison_operand")
    if any(part.proof_scope != "claim" for dep in req.dependencies
           for ev in evidence.get(dep, ()) for part in ev.passages):
        return _coverage(req, "unsupported", "literal_fragment_comparison_operand")
    operands = [measurement(evidence[dep][0].text) for dep in req.dependencies]
    if any(value is None for value in operands):
        return _coverage(req, "ambiguous", "comparison_operand_not_typed")
    left, right = operands
    if (left.metric, left.unit, left.period) != (right.metric, right.unit, right.period):
        return _coverage(req, "unsupported", "incompatible_comparison_operands")
    if left.subject == right.subject:
        return _coverage(req, "ambiguous", "duplicate_comparison_operand")
    return _coverage(req, "supported", evidence=tuple(ev for dep in req.dependencies for ev in evidence[dep]))


class Slice2Retriever:
    """Deterministic multi-requirement BM25 + Knowledge Map + progressive hydration retriever."""

    def __init__(
        self,
        commits: PublicationCommitStore,
        knowledge: KnowledgeMapStore,
        lexical: BM25LexicalIndexStore,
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

    def execute(self, auth: TrustedAuthContext, request: Slice2QueryRequest) -> Slice2QueryResult:
        t0 = monotonic()
        execution_id = uuid4().hex
        workspace = auth.authorized_workspace_id
        plan: QueryPlan = decompose_query(
            request.query,
            hard_document_ids=request.document_ids,
            max_requirements=request.max_requirements,
            query_id=execution_id,
        )

        discovery_ms = 0.0
        retrieval_ms = 0.0
        hydration_ms = 0.0
        fallback_used = False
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
        ) -> Slice2QueryResult:
            if not coverage:
                default = "unavailable" if status == "unavailable" else "missing"
                coverage = tuple(_coverage(
                    req, _PLAN_STATUS.get(req.planning_reason, "unsupported") if req.planning_reason else default,
                    req.planning_reason or reason,
                ) for req in plan.requirements)
            ctx_bytes = sum(len(ev.text.encode("utf-8")) for ev in evidence)
            return Slice2QueryResult(
                execution_id=execution_id,
                status=status,
                plan=plan,
                evidence=evidence,
                candidate_hits=candidate_hits,
                claim_evidence=claim_evidence,
                coverage=coverage,
                citations=citations,
                reason=reason,
                telemetry=Slice2Telemetry(
                    elapsed_ms=round((monotonic() - t0) * 1000.0, 3),
                    discovery_ms=round(discovery_ms, 3),
                    retrieval_ms=round(retrieval_ms, 3),
                    hydration_ms=round(hydration_ms, 3),
                    fallback_used=fallback_used,
                    hydrated_anchors=len(budget.anchors),
                    context_bytes=ctx_bytes,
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
                eligible, _advisory_order, missing_auth = discover_candidates(
                    workspace, pointers, self.knowledge, self.boundary, plan
                )
                discovery_ms = (monotonic() - td0) * 1000.0
                if missing_auth:
                    return make_result("unavailable", reason="authority_unavailable")
                if self._access_revision(auth) != initial_revision:
                    return make_result("unavailable", reason="publication_changed")
                pdfs = {key: pair for key, pair in eligible.items() if pair[0].kind == "document"}
                gen_map = {key: p.bm25_generation for key, (p, _) in pdfs.items()}
                if any(not self.lexical.list_generation_records(workspace, key, generation)
                       for key, generation in gen_map.items()):
                    return make_result("unavailable", reason="missing_committed_lexical_generation")
                ev_maps = {key: self._evidence_index(doc) for key, (_, doc) in pdfs.items()}
                readers: dict[str, CanonicalDocumentReader | None] = {}
                missing_artifact: set[str] = set()
                budget_blocked: set[str] = set()
                ranked: dict[tuple[str, str, str], CandidateHit] = {}
                verified: dict[str, list[HydratedEvidence]] = {}

                def valid_hit(hit):
                    pair = pdfs.get(hit.document)
                    if pair is None:
                        return False
                    pointer = pair[0]
                    return (hit.workspace_id, hit.index_generation, hit.source_version, hit.published_version) == (
                        workspace, pointer.bm25_generation, pointer.source_version, pointer.published_version,
                    )

                def process_hits(req, hits, seen):
                    nonlocal hydration_ms
                    started = monotonic()
                    for hit in hits:
                        if monotonic() >= budget.deadline:
                            break
                        if (hit.document, hit.input_id) in seen:
                            continue
                        pointer, doc_map = pdfs[hit.document]
                        ev_ref = ev_maps[hit.document].get(hit.input_id)
                        if ev_ref is None:
                            continue
                        if not budget.claim(pointer, ev_ref.id):
                            budget_blocked.add(req.id)
                            continue
                        seen.add((hit.document, hit.input_id))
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

                def search(req, generations):
                    nonlocal retrieval_ms
                    started = monotonic()
                    if started >= budget.deadline:
                        return []
                    hits = self.lexical.search(
                        LexicalIndexConfig(), workspace, req.text, limit=12, generation_by_document=generations,
                    ) if generations else []
                    retrieval_ms += (monotonic() - started) * 1000.0
                    valid = [hit for hit in hits if valid_hit(hit)]
                    for hit in valid:
                        doc_id = pdfs[hit.document][0].document_id
                        key = (req.id, doc_id, hit.input_id)
                        ranked.setdefault(key, CandidateHit(requirement_id=req.id, document_id=doc_id, input_id=hit.input_id))
                    return valid

                def hydrate_round(reqs, lists):
                    for row in zip_longest(*lists):
                        for req, hit in zip(reqs, row, strict=True):
                            if hit is not None:
                                process_hits(req, (hit,), seen[req.id])

                active = [req for req in plan.requirements if can_discover(req)]
                verified = {req.id: [] for req in active}
                seen = {req.id: set() for req in active}
                # Search all committed authorized generations once; metadata
                # ranks never narrow the search space or consume a separate
                # hydration allowance in an initial shortlist.
                hydrate_round(active, [search(req, gen_map) for req in active])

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
                        rc, evidence_by_id[rid] = _operand_coverage(req, claims.get(rid, []), missing, candidate_evidence=verified.get(rid, ()))
                    ids = tuple(dict.fromkeys(
                        f"{ev.document_id}:{ev.evidence_id}" for ev in verified.get(rid, ())
                    ))
                    coverage_by_id[rid] = rc.model_copy(update={"candidate_evidence_ids": ids})

                coverage = tuple(coverage_by_id[r.id] for r in plan.requirements)
                evidence = tuple(ev for r in plan.requirements for ev in verified.get(r.id, ()))
                claim_evidence = tuple(ev for r in plan.requirements if coverage_by_id[r.id].status == "supported"
                                       for ev in evidence_by_id.get(r.id, ()))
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
                return make_result(status, evidence=evidence, coverage=coverage, citations=tuple(citations.values()),
                                   candidate_hits=tuple(ranked.values()), claim_evidence=claim_evidence)
        except FileNotFoundError:
            raise
        except (ValueError, TypeError, KeyError):
            logger.warning("Slice 2 retrieval could not bind canonical evidence for %s", execution_id)
            return make_result("unavailable", reason="canonical_artifact_unavailable")
        except (StorageUnavailableError, sqlite3.Error, OSError):
            logger.warning("Slice 2 retrieval authoritative read failed for %s", execution_id)
            return make_result("unavailable", reason="authority_unavailable")
