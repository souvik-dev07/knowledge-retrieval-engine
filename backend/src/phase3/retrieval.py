"""Phase 3 Slice 2 retriever: decomposition, KMap discovery, BM25, fallback, hydration, coverage."""

from __future__ import annotations

from hashlib import sha256
import logging
import sqlite3
from time import monotonic
from uuid import uuid4

from phase2.contracts import EvidenceType
from phase2.indexing.lexical_contracts import LexicalIndexConfig, LexicalSearchHit
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.knowledge_map.contracts import DocumentMap, EvidenceRef
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer, WorkspaceDocumentRef, WorkspaceSnapshot
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase
from src.schemas.contracts.boundary import StorageUnavailableError
from src.schemas.contracts.envelope import TrustedAuthContext

from .contracts import (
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
from .hydration import CanonicalDocumentReader, _mint_citation
from .planner import decompose_query

logger = logging.getLogger(__name__)


def _normalize_for_match(text: str) -> str:
    return " ".join((text or "").lower().replace("ﬂ", "fl").replace("ﬁ", "fi").split())


def _term_coverage_ratio(text: str, terms: tuple[str, ...]) -> float:
    if not terms:
        return 1.0
    norm = _normalize_for_match(text)
    matched = sum(1 for t in terms if _normalize_for_match(t) in norm)
    return matched / len(terms)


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

    def _deliverable(self, auth: TrustedAuthContext, pointer: CommitPointer) -> bool:
        before = self._access_revision(auth)
        if self.boundary.has_tombstone(pointer.workspace_id, "source", pointer.document_id):
            return False
        current = self.commits.publication_is_current(pointer)
        return current and self._access_revision(auth) == before

    def _evidence_index(self, doc: DocumentMap) -> dict[str, EvidenceRef]:
        idx: dict[str, EvidenceRef] = {}
        for ev in doc.evidence:
            for iid in ev.embedding_input_ids:
                idx[iid] = ev
        return idx

    def _hydrate_dataset_schema_hit(
        self,
        pointer: CommitPointer,
        doc_map: DocumentMap,
        hit: LexicalSearchHit,
        evidence: EvidenceRef,
        req_id: str,
    ) -> HydratedEvidence | None:
        if sha256(hit.text.encode()).hexdigest() != hit.payload_sha256:
            return None
        cit = _mint_citation(
            pointer,
            pointer.bm25_digest or pointer.published_version,
            1,
            evidence.id,
            0,
            len(hit.text),
            hit.text,
        )
        return HydratedEvidence(
            requirement_id=req_id,
            document_id=pointer.document_id,
            evidence_id=evidence.id,
            input_id=hit.input_id,
            evidence_type=EvidenceType.DATASET_SCHEMA,
            pages=(),
            section_path=(),
            text=hit.text,
            citations=(cit,),
            hydrated_from=("canonical_hit",),
        )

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
        hydrated_anchors = 0

        def make_result(
            status,
            *,
            evidence: tuple[HydratedEvidence, ...] = (),
            coverage: tuple[RequirementCoverage, ...] = (),
            citations: tuple[CitationRef, ...] = (),
            reason: str | None = None,
        ) -> Slice2QueryResult:
            ctx_bytes = sum(len(ev.text.encode("utf-8")) for ev in evidence)
            return Slice2QueryResult(
                execution_id=execution_id,
                status=status,
                plan=plan,
                evidence=evidence,
                coverage=coverage,
                citations=citations,
                reason=reason,
                telemetry=Slice2Telemetry(
                    elapsed_ms=round((monotonic() - t0) * 1000.0, 3),
                    discovery_ms=round(discovery_ms, 3),
                    retrieval_ms=round(retrieval_ms, 3),
                    hydration_ms=round(hydration_ms, 3),
                    fallback_used=fallback_used,
                    hydrated_anchors=hydrated_anchors,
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
                eligible, soft_by_req, missing_auth = discover_candidates(
                    workspace, pointers, self.knowledge, self.boundary, plan
                )
                discovery_ms = (monotonic() - td0) * 1000.0
                if missing_auth:
                    return make_result("unavailable", reason="authority_unavailable")
                if self._access_revision(auth) != initial_revision:
                    return make_result("unavailable", reason="publication_changed")
                if not eligible:
                    cov = tuple(
                        RequirementCoverage(requirement_id=r.id, status="missing", reason="no_eligible_sources")
                        for r in plan.requirements
                    )
                    return make_result("insufficient_evidence", coverage=cov, reason="no_verified_passage")

                ev_maps = {sk: self._evidence_index(doc) for sk, (_ptr, doc) in eligible.items()}
                readers: dict[str, CanonicalDocumentReader | None] = {}
                unavailable_artifact = False

                def process_hits(
                    req: Requirement,
                    hits: list[LexicalSearchHit],
                    seen_keys: set[tuple[str, str]],
                ) -> tuple[list[HydratedEvidence], set[str]]:
                    nonlocal hydrated_anchors, hydration_ms, unavailable_artifact
                    found: list[HydratedEvidence] = []
                    covered_terms: set[str] = set()
                    th0 = monotonic()
                    for hit in hits:
                        if hydrated_anchors >= 24 or monotonic() - t0 >= 8.0:
                            break
                        if hit.document not in eligible:
                            continue
                        dedup_key = (hit.document, hit.input_id)
                        if dedup_key in seen_keys:
                            continue
                        pointer, doc_map = eligible[hit.document]
                        if (hit.workspace_id, hit.index_generation, hit.source_version, hit.published_version) != (
                            workspace, pointer.bm25_generation, pointer.source_version, pointer.published_version,
                        ):
                            continue
                        ev_ref = ev_maps[hit.document].get(hit.input_id)
                        if ev_ref is None:
                            continue

                        if pointer.kind == "dataset":
                            hyd = self._hydrate_dataset_schema_hit(pointer, doc_map, hit, ev_ref, req.id)
                        else:
                            if hit.document not in readers:
                                retained = self.commits.canonical_publication(pointer)
                                readers[hit.document] = (
                                    CanonicalDocumentReader(pointer, doc_map, retained) if retained is not None else None
                                )
                            reader = readers[hit.document]
                            if reader is None:
                                unavailable_artifact = True
                                continue
                            missing_t = {t for t in req.terms if t not in covered_terms}
                            hyd = reader.hydrate_hit(
                                hit, ev_ref, req.id, missing_t, hydrate_context=request.hydrate_context
                            )

                        if hyd is None:
                            continue
                        seen_keys.add(dedup_key)
                        hydrated_anchors += 1
                        found.append(hyd)
                        norm_h = _normalize_for_match(hyd.text)
                        for t in req.terms:
                            if _normalize_for_match(t) in norm_h:
                                covered_terms.add(t)
                        if len(covered_terms) == len(req.terms) and len(found) >= 1:
                            break
                    hydration_ms += (monotonic() - th0) * 1000.0
                    return found, covered_terms

                by_req_evidence: dict[str, list[HydratedEvidence]] = {}
                by_req_terms: dict[str, set[str]] = {}
                seen_per_req: dict[str, set[tuple[str, str]]] = {}

                # Pass 1: Requirement-aware BM25 over soft KMap candidates
                tr0 = monotonic()
                for req in plan.requirements:
                    if req.kind == "compare":
                        continue
                    if monotonic() - t0 >= 8.0:
                        return make_result("unavailable", reason="deadline_exceeded")
                    soft_keys = soft_by_req.get(req.id, [])
                    gen_map = {sk: eligible[sk][0].bm25_generation for sk in soft_keys if eligible[sk][0].bm25_generation}
                    hits = self.lexical.search(
                        LexicalIndexConfig(), workspace, req.text, limit=12, generation_by_document=gen_map
                    ) if gen_map else []
                    seen: set[tuple[str, str]] = set()
                    hyd_list, cov_t = process_hits(req, hits, seen)
                    by_req_evidence[req.id] = hyd_list
                    by_req_terms[req.id] = cov_t
                    seen_per_req[req.id] = seen

                # Pass 2: At most one coordinated broader fallback over all hard-scoped eligible docs
                all_gen_map = {sk: ptr.bm25_generation for sk, (ptr, _doc) in eligible.items() if ptr.bm25_generation}
                for req in plan.requirements:
                    if req.kind == "compare" or hydrated_anchors >= 24:
                        continue
                    if len(by_req_evidence.get(req.id, [])) > 0 and len(by_req_terms.get(req.id, set())) == len(req.terms):
                        continue
                    soft_set = set(soft_by_req.get(req.id, []))
                    if soft_set == set(eligible.keys()):
                        continue
                    fallback_used = True
                    wider_hits = self.lexical.search(
                        LexicalIndexConfig(), workspace, req.text, limit=12, generation_by_document=all_gen_map
                    )
                    extra_hyd, extra_t = process_hits(req, wider_hits, seen_per_req[req.id])
                    by_req_evidence[req.id].extend(extra_hyd)
                    by_req_terms[req.id].update(extra_t)
                retrieval_ms = (monotonic() - tr0) * 1000.0 - hydration_ms

                # Build coverage in topological order & verify delivery fence
                coverage_list: list[RequirementCoverage] = []
                cov_by_id: dict[str, RequirementCoverage] = {}
                all_evidence: list[HydratedEvidence] = []
                all_citations: list[CitationRef] = []
                cited_pointers: dict[str, CommitPointer] = {}

                for rid in plan.topological_order:
                    req = next(r for r in plan.requirements if r.id == rid)
                    if req.kind == "compare":
                        deps_ok = all(cov_by_id[d].status == "supported" for d in req.dependencies)
                        dep_eids = tuple(eid for d in req.dependencies for eid in cov_by_id[d].evidence_ids)
                        rc = RequirementCoverage(
                            requirement_id=rid,
                            status="supported" if deps_ok else "missing",
                            evidence_ids=dep_eids,
                            reason=None if deps_ok else "missing_comparison_operand",
                        )
                    else:
                        evs = by_req_evidence.get(rid, [])
                        # Require at least one hydrated item AND >= 50% of substantive terms covered
                        best_ratio = max((_term_coverage_ratio(e.text, req.terms) for e in evs), default=0.0)
                        union_ratio = len(by_req_terms.get(rid, set())) / max(1, len(req.terms))
                        supported = bool(evs) and (union_ratio >= 0.5 or best_ratio >= 0.5)
                        if supported:
                            all_evidence.extend(evs)
                            for e in evs:
                                all_citations.extend(e.citations)
                                for ptr, _ in eligible.values():
                                    if ptr.document_id == e.document_id:
                                        cited_pointers[ptr.document_id] = ptr
                            rc = RequirementCoverage(
                                requirement_id=rid,
                                status="supported",
                                evidence_ids=tuple(e.evidence_id for e in evs),
                            )
                        else:
                            rc = RequirementCoverage(
                                requirement_id=rid,
                                status="missing",
                                reason="canonical_artifact_unavailable" if unavailable_artifact else "no_verified_passage",
                            )
                    cov_by_id[rid] = rc
                    coverage_list.append(rc)

                # Live delivery fence across all cited pointers
                for ptr in cited_pointers.values():
                    if not self._deliverable(auth, ptr):
                        return make_result("unavailable", reason="publication_changed")

                if not all_evidence and unavailable_artifact:
                    return make_result("unavailable", coverage=tuple(coverage_list), reason="canonical_artifact_unavailable")

                leaf_covs = [c for c in coverage_list if next(r for r in plan.requirements if r.id == c.requirement_id).kind != "compare"]
                supported_count = sum(1 for c in leaf_covs if c.status == "supported")
                if supported_count == 0:
                    status = "insufficient_evidence"
                elif supported_count < len(leaf_covs):
                    status = "partial"
                else:
                    status = "answered"

                return make_result(
                    status,
                    evidence=tuple(all_evidence),
                    coverage=tuple(coverage_list),
                    citations=tuple(all_citations),
                )
        except FileNotFoundError:
            raise
        except (ValueError, TypeError, KeyError):
            logger.warning("Slice 2 retrieval could not bind canonical evidence for %s", execution_id)
            return make_result("unavailable", reason="canonical_artifact_unavailable")
        except (StorageUnavailableError, sqlite3.Error, OSError):
            logger.warning("Slice 2 retrieval authoritative read failed for %s", execution_id)
            return make_result("unavailable", reason="authority_unavailable")
