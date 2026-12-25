"""Slice 5 coordinator for bounded presentation and publication-safe delivery."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from math import isfinite
import sqlite3
from time import monotonic
from uuid import uuid4

from aws.payroll import Model, Pricing, Scope, Usage, UsageLedger
from phase2.datasets.contracts import DatasetProvider
from phase2.indexing.contracts import DenseIndexConfig
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.store import QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer, WorkspaceSnapshot, CorruptedArtifactError
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase
from src.schemas.contracts.boundary import StorageUnavailableError
from src.schemas.contracts.envelope import TrustedAuthContext

from .context_packet import build_context_packet
from .structured_citations import selected_pdf_citations
from .source_local_proof import validate_source_local_proof
from .contracts import QueryPlan, RequirementCoverage, Slice3Telemetry
from .embedding_seam import QueryEmbedder, SavedVectorQueryEmbedder, TitanQueryEmbedder
from .planner import decompose_query
from .semantic_verifier import BoundedSemanticVerifier, select_semantic_candidate
from .support_policy import cardinality_request
from .semantic_candidates import reusable_evidence
from .structured_binding import is_dataset_binding_failure
from .support_question_guards import semantic_fallback_eligible
from .slice4_retrieval import Slice4QueryRequest, Slice4QueryResult, Slice4Retriever
from .synthesis import SynthesisOutcome, build_claim_atoms, full_request_bound, render_answer, synthesize_narrative_claims
from .synthesis_contracts import (
    MAX_SYNTHESIS_OUTPUT_TOKENS, QueryResultStatus, Slice5QueryRequest, Slice5QueryResult, Slice5Telemetry,
)

DEFAULT_QUERY_DEADLINE_S = 8.0
FINISHING_RESERVE_S = 2.5
DELIVERY_RESERVE_S = 0.1
DEFAULT_SHARED_QUERY_BUDGET = Usage(calls=2, input_tokens=16_000, output_tokens=MAX_SYNTHESIS_OUTPUT_TOKENS,
                                   cost_usd=Decimal("0.05"))
_AUTHORITY_ERRORS = (FileNotFoundError, StorageUnavailableError, sqlite3.Error, OSError)


def _reported_semantic_gap(reason: str | None) -> str:
    """Describe a failed decision without granting proof or changing status."""
    if reason in {"deadline_before_dispatch", "deadline_after_response", "provider_deadline_uncertain"}:
        return "semantic_timeout"
    if reason in {"budget_denied", "query_budget_required", "query_budget_conflict",
                  "separate_semantic_query_budget_required", "separate_provider_global_budget_required",
                  "semantic_query_budget_conflict", "semantic_query_budget_required"}:
        return "semantic_budget"
    if reason in {"provider_error_uncertain", "provider_not_dispatched", "provider_usage_missing",
                  "provider_usage_over_reservation", "invalid_provider_input_bound"}:
        return "semantic_provider_failure"
    if reason in {"no_primary_span", "no_complete_source_window"}:
        return "retrieved_not_admitted"
    return "proof_rejected"


def _report_narrative_gaps(result, coverage, decisions, *, budget_error, timed_out):
    """Refine only generic missing narrative coverage after semantic verification.

    Explicit planning, structured, authorization and conflict states retain their
    original reasons. This reporting does not alter evidence or coverage status.
    """
    requirements = {req.id: req for req in result.plan.requirements}
    hits = {hit.requirement_id for hit in result.candidate_hits}
    hydrated = {ev.requirement_id for ev in result.evidence}
    revised = []
    for entry in coverage:
        req = requirements.get(entry.requirement_id)
        if (req is None or req.kind != "narrative" or not semantic_fallback_eligible(req)
                or entry.status != "missing" or entry.reason != "no_verified_passage"):
            revised.append(entry)
            continue
        if req.id in decisions:
            reason = _reported_semantic_gap(decisions[req.id].get("reason"))
        elif select_semantic_candidate(req, result.evidence) is not None:
            reason = (_reported_semantic_gap(budget_error) if budget_error else
                      "semantic_timeout" if timed_out else "proof_not_evaluated")
        elif req.id in hits or req.id in hydrated:
            reason = "retrieved_not_admitted"
        else:
            reason = "not_found"
        revised.append(entry.model_copy(update={"reason": reason}))
    return tuple(revised)


class Slice5Retriever:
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
        model: Model | None = None,
        ledger: UsageLedger | None = None,
        query_budget: Usage | None = None,
        query_deadline_s: float = DEFAULT_QUERY_DEADLINE_S,
        semantic_verifier: Any | None = None,
        separate_semantic_query_budget: Usage | None = None,
    ) -> None:
        if not isfinite(query_deadline_s) or not 0 < query_deadline_s <= DEFAULT_QUERY_DEADLINE_S:
            raise ValueError("Query deadline must be positive and at most eight seconds")
        if embedder is not None and not isinstance(embedder, (TitanQueryEmbedder, SavedVectorQueryEmbedder)):
            raise ValueError("Slice 5 requires a metered Titan embedder or the saved-vector adapter")
        self.commits = commits
        self.boundary = boundary
        self.model = model
        self.semantic_verifier = semantic_verifier
        embedding_ledger = embedder.ledger if isinstance(embedder, TitanQueryEmbedder) else None
        self.ledger = ledger or embedding_ledger or UsageLedger()
        self.query_budget = query_budget
        self.separate_semantic_query_budget = separate_semantic_query_budget
        self.query_deadline_s = query_deadline_s
        if isinstance(embedder, TitanQueryEmbedder):
            embedder = embedder.with_shared_query_budget(self.ledger, query_budget)
        self._slice4 = Slice4Retriever(
            commits, knowledge, lexical, boundary, dense=dense, dense_config=dense_config, embedder=embedder,
            dataset_provider=dataset_provider,
        )

    def _semantic_parent_scope(self, scope: Scope) -> tuple[Scope | None, str | None]:
        """Bind each semantic query to an immutable account on its actual ledger.

        Production shares one ledger with Titan. Independently budgeted providers
        may use separate ledgers ONLY with explicit per-query and global caps.
        The original ledger, including confirmed, pending and uncertain charges,
        stays authoritative; never configure/reset a global budget here.
        """
        if self.semantic_verifier is None:
            return None, None
        sem_ledger = getattr(self.semantic_verifier, "_ledger", None)
        if sem_ledger is self.ledger:
            return scope, None
        if (not isinstance(self.semantic_verifier, BoundedSemanticVerifier)
                or not isinstance(sem_ledger, UsageLedger)
                or self.separate_semantic_query_budget is None):
            return None, "separate_semantic_query_budget_required"
        if self.ledger.global_snapshot() is None or sem_ledger.global_snapshot() is None:
            return None, "separate_provider_global_budget_required"
        try:
            sem_ledger.configure(scope, self.separate_semantic_query_budget)
        except ValueError:
            return None, "semantic_query_budget_conflict"
        return scope, None

    def execute(
        self, auth: TrustedAuthContext, request: Slice5QueryRequest, *, query_id: str | None = None,
    ) -> Slice5QueryResult:
        started = monotonic()
        deadline = started + self.query_deadline_s
        execution_id = query_id or uuid4().hex
        workspace = auth.authorized_workspace_id
        result = None
        try:
            revision = self._slice4._access_revision(auth)
        except FileNotFoundError:
            raise
        except _AUTHORITY_ERRORS:
            return self._authority_unavailable(request, execution_id, started)

        try:
            with self.commits.pinned_workspace_view(workspace) as view:
                result = self._execute_pinned(auth, request, execution_id, started, deadline, revision, view)
        except _AUTHORITY_ERRORS:
            if result is not None:
                return self._withhold(result.plan, "authority_unavailable", result.telemetry)
            return self._authority_unavailable(request, execution_id, started)
        return result

    @staticmethod
    def _withhold(plan: QueryPlan, reason: str, telemetry: Slice5Telemetry) -> Slice5QueryResult:
        # Financial settlement survives a failed fence. Source discovery metadata does not.
        retrieval = telemetry.retrieval_telemetry.model_copy(update={
            "hydrated_anchors": 0, "context_bytes": 0, "effective_routes": {},
        })
        safe = telemetry.model_copy(update={
            "retrieval_telemetry": retrieval, "context_packet_tokens": 0,
            "retrieval_failures": (), "structured_failures": (),
        })
        return Slice5QueryResult(
            execution_id=plan.query_id, status="unavailable", rendered_answer=f"Unavailable ({reason}).", plan=plan,
            coverage=tuple(RequirementCoverage(requirement_id=req.id, status="unavailable", reason=reason)
                           for req in plan.requirements),
            reason=reason, telemetry=safe,
        )

    def _authority_unavailable(self, request, execution_id, started):
        plan = decompose_query(request.query, hard_document_ids=request.document_ids,
                               max_requirements=request.max_requirements, query_id=execution_id,
                               preserve_structured_operands=True)
        return self._withhold(plan, "authority_unavailable", Slice5Telemetry(
            elapsed_ms=(monotonic() - started) * 1000.0, structured_ms=0.0,
            retrieval_telemetry=Slice3Telemetry(
                elapsed_ms=0, discovery_ms=0, embedding_ms=0, bm25_ms=0, dense_ms=0, retrieval_ms=0,
                hydration_ms=0, fallback_used=False, lexical_fallback_used=False, hydrated_anchors=0, context_bytes=0,
            ),
        ))

    def _delivery_ok(self, auth: TrustedAuthContext, revision: int, result: Slice4QueryResult) -> bool:
        before = self._slice4._access_revision(auth)
        if before != revision:
            return False
        pointers = result._delivery_pointers
        by_doc = {p.document_id: p for p in pointers}
        required = {hit.document_id for hit in result.candidate_hits}
        required.update(ev.document_id for ev in (*result.evidence, *result.claim_evidence))
        for structured in result.structured_results:
            if structured.status == "supported" and not structured.lineage:
                return False
            for lineage in structured.lineage:
                required.add(lineage.document_id)
                pointer = by_doc.get(lineage.document_id)
                if pointer is None or (
                    lineage.workspace_id, lineage.publication_id, lineage.source_version, lineage.published_version,
                    lineage.artifact_id,
                ) != (
                    pointer.workspace_id, pointer.publication_id, pointer.source_version, pointer.published_version,
                    pointer.dataset_artifact_id if lineage.source_kind == "dataset" else pointer.canonical_digest,
                ):
                    return False
        citations = (*result.citations, *(c for ev in (*result.evidence, *result.claim_evidence) for c in ev.citations))
        if not all(validate_source_local_proof(ev) for ev in result.claim_evidence):
            return False
        for citation in citations:
            pointer = by_doc.get(citation.document_id)
            if pointer is None or (
                citation.publication_id, citation.source_version, citation.published_version, citation.artifact_sha256,
            ) != (pointer.publication_id, pointer.source_version, pointer.published_version, pointer.canonical_digest):
                return False
        if not required <= by_doc.keys():
            return False
        workspace = auth.authorized_workspace_id
        if pointers and (
            any(self.boundary.has_tombstone(workspace, "source", pointer.document_id) for pointer in pointers)
            or not self.commits.publications_are_current(workspace, pointers)
        ):
            return False
        return self._slice4._access_revision(auth) == before

    def _execute_pinned(
        self, auth: TrustedAuthContext, request: Slice5QueryRequest, execution_id: str,
        started: float, deadline: float, revision: int,
        view: tuple[WorkspaceSnapshot | None, tuple[CommitPointer, ...]],
    ) -> Slice5QueryResult:
        workspace = auth.authorized_workspace_id
        scope = Scope(workspace, f"phase3_query:{execution_id}")
        budget_error = None
        if self.query_budget is None:
            budget_error = "query_budget_required"
        else:
            try:
                self.ledger.configure(scope, self.query_budget)
            except ValueError:
                budget_error = "query_budget_conflict"

        semantic_parent_scope, semantic_budget_error = (
            self._semantic_parent_scope(scope) if budget_error is None else (None, budget_error)
        )
        optional_synthesis = request.allow_synthesis and self.model is not None
        can_reserve_time = (optional_synthesis or semantic_parent_scope is not None) and budget_error is None and monotonic() + FINISHING_RESERVE_S < deadline
        retrieval_deadline = deadline - (FINISHING_RESERVE_S if can_reserve_time else 0)
        result = self._slice4._execute(
            auth, Slice4QueryRequest(
                query=request.query, document_ids=request.document_ids, max_requirements=request.max_requirements,
                hydrate_context=request.hydrate_context, route=request.route, structured_plans=request.structured_plans,
            ),
            query_id=execution_id, pinned_view=view, access_revision=revision, deadline=retrieval_deadline,
            allow_paid_embedding=budget_error != "query_budget_conflict",
        )
        ret_tel = result.telemetry.retrieval_telemetry
        claim_evidence = result.claim_evidence
        raw_coverage = result.coverage
        sem_confirmed = Usage()
        sem_uncertain = Usage()
        sem_ms = 0.0
        semantic_decisions: dict[str,dict[str,str]] = {}
        if (
            self.semantic_verifier is not None
            and budget_error is None
            and result.status != "unavailable"
            and monotonic() < deadline
        ):
            cov_by_id = {c.requirement_id: c for c in raw_coverage}
            req_by_id = {r.id: r for r in result.plan.requirements}
            extra_claims = list(claim_evidence)
            extra_citations = list(result.citations)
            updated_cov = dict(cov_by_id)
            structured_requirements = {value.requirement_id for value in result.structured_results}
            for req_id, cov in cov_by_id.items():
                req = req_by_id.get(req_id)
                if (req is None or cov.status == "supported" or req_id in structured_requirements
                        # Exact source possession counts have a deterministic
                        # authority. No model fallback can manufacture a missing
                        # declaration or override an already observed conflict.
                        or cardinality_request(req) is not None
                        or is_dataset_binding_failure(cov.reason)
                        or cov.reason == "native_table_header_role_unverified" or not semantic_fallback_eligible(req)):
                    continue
                local_pool = reusable_evidence(req, result.evidence, sibling_ids=frozenset(req_by_id))
                cand = select_semantic_candidate(req, local_pool)
                if cand is None:
                    continue
                if semantic_parent_scope is None:
                    semantic_decisions[req_id] = {
                        "verdict": "insufficient", "reason": semantic_budget_error or "semantic_query_budget_required",
                    }
                    continue
                diagnostic: dict[str,str] = {}
                pool_kwargs={"candidate_pool": local_pool, "diagnostics": diagnostic} if isinstance(self.semantic_verifier,BoundedSemanticVerifier) else {}
                v_ev, verdict, c_u, u_u, s_ms = self.semantic_verifier.verify_with_telemetry(
                    req, cand, workspace, deadline=deadline-DELIVERY_RESERVE_S, parent_scope=semantic_parent_scope, **pool_kwargs,
                )
                semantic_decisions[req_id]={"verdict":verdict,**diagnostic}
                sem_confirmed = sem_confirmed + c_u
                sem_uncertain = sem_uncertain + u_u
                sem_ms += s_ms
                if verdict == "supported" and v_ev is not None:
                    extra_claims.append(v_ev)
                    extra_citations.extend(v_ev.citations)
                    updated_cov[req_id] = cov.model_copy(update={
                        "status": "supported",
                        "evidence_ids": (f"{v_ev.document_id}:{v_ev.evidence_id}",),
                        "reason": None,
                    })
            claim_evidence = tuple(extra_claims)
            raw_coverage = tuple(updated_cov[c.requirement_id] for c in raw_coverage)
            result = result.model_copy(update={
                "claim_evidence": claim_evidence,
                "citations": tuple(extra_citations),
            })

        if self.semantic_verifier is not None and result.status != "unavailable":
            raw_coverage = _report_narrative_gaps(
                result, raw_coverage, semantic_decisions, budget_error=semantic_budget_error,
                timed_out=monotonic() >= deadline - DELIVERY_RESERVE_S,
            )

        structured_refs = {}
        if result.status != "unavailable":
            try:
                structured_refs=selected_pdf_citations(self.commits,result._delivery_pointers,
                                                       result.structured_results,deadline)
                added=tuple(c for refs in structured_refs.values() for c in refs)
                result=result.model_copy(update={"citations": tuple({c.citation_id:c for c in (*result.citations,*added)}.values())})
            except (CorruptedArtifactError, *_AUTHORITY_ERRORS):
                result=result.model_copy(update={"status":"unavailable","reason":"structured_citation_unavailable"})
        claims = build_claim_atoms(result.plan, claim_evidence, result.structured_results, raw_coverage,
                                  structured_citations=structured_refs)
        backed = {claim.requirement_id for claim in claims}
        coverage = tuple(
            entry if entry.status != "supported" or entry.requirement_id in backed else entry.model_copy(update={
                "status": "unavailable", "evidence_ids": (), "reason": "incomplete_claim_support",
            })
            for entry in raw_coverage
        )
        eligible = {
            req.id for req in result.plan.requirements if req.kind == "narrative" and req.planning_reason is None
            and not req.text.casefold().startswith("quote ") and not any(quote in req.text for quote in ('"', '“'))
        }
        narrative = tuple(claim for claim in claims if claim.kind == "excerpt" and claim.requirement_id in eligible)
        synth = SynthesisOutcome()
        prompt_bound = 0
        synthesis_ms = 0.0
        limitations = []
        if result.status != "unavailable" and optional_synthesis and narrative:
            if budget_error:
                synth = SynthesisOutcome("unavailable", reason=budget_error)
            elif not can_reserve_time or monotonic() + FINISHING_RESERVE_S > deadline:
                synth = SynthesisOutcome("time_budget_exceeded", reason="synthesis_finishing_reservation_unavailable")
            else:
                ts = monotonic()
                try:
                    if not isinstance(getattr(self.model, "pricing", None), Pricing):
                        raise ValueError("Synthesis pricing is missing")
                    packet = build_context_packet(result.plan, narrative, count=lambda prompt: full_request_bound(self.model, prompt))
                    prompt_bound = packet.prompt_tokens_bound
                    if packet.omitted_atom_ids:
                        limitations.append("context_packet_truncated")
                    if packet.atoms and monotonic() + FINISHING_RESERVE_S > deadline:
                        synth = SynthesisOutcome("time_budget_exceeded", reason="synthesis_finishing_reservation_unavailable")
                    elif packet.atoms:
                        stage = Scope(workspace, f"{scope.job_id}:synthesis")
                        self.ledger.configure(
                            stage, replace(self.query_budget, calls=min(1, self.query_budget.calls)), parent=scope,
                        )
                        synth = synthesize_narrative_claims(
                            model=self.model, ledger=self.ledger, scope=stage, packet=packet,
                            deadline=min(deadline, monotonic() + FINISHING_RESERVE_S) - DELIVERY_RESERVE_S,
                        )
                    elif packet.omitted_atom_ids:
                        synth = SynthesisOutcome("budget_exceeded", reason="complete_support_group_exceeds_prompt_budget")
                except (AttributeError, OSError, TypeError, ValueError):
                    synth = SynthesisOutcome("unavailable", reason="synthesis_configuration_unavailable")
                synthesis_ms = (monotonic() - ts) * 1000.0

        if synth.atoms:
            presented = {atom.claim_id for atom in synth.atoms}
            order = iter(synth.atoms)
            claims = tuple(next(order) if claim.claim_id in presented else claim for claim in claims)
        if synth.reason:
            limitations.append(f"synthesis_fallback:{synth.status}")

        # Render and buffer before taking the final delivery fence.
        rendered = render_answer(claims, coverage)
        delivery_started = monotonic()
        error = (result.reason or "authority_unavailable") if result.status == "unavailable" else None
        if error is None:
            try:
                if not self._delivery_ok(auth, revision, result):
                    error = "publication_changed"
            except FileNotFoundError:
                error = "publication_changed"
            except _AUTHORITY_ERRORS:
                error = "authority_unavailable"
        if error is None and monotonic() >= deadline:
            error = "deadline_exceeded"

        confirmed = synth.confirmed + ret_tel.embedding_confirmed + sem_confirmed
        uncertain = synth.uncertain + ret_tel.embedding_uncertain + sem_uncertain
        telemetry = Slice5Telemetry(
            elapsed_ms=round((monotonic() - started) * 1000.0, 3), structured_ms=result.telemetry.structured_ms,
            retrieval_telemetry=ret_tel, synthesis_ms=round(synthesis_ms, 3), validation_ms=round(synth.validation_ms, 3),
            delivery_ms=round((monotonic() - delivery_started) * 1000.0, 3),
            synthesis_attempts=synth.confirmed.calls + synth.uncertain.calls, synthesis_status=synth.status,
            synthesis_input_tokens=synth.confirmed.input_tokens, synthesis_output_tokens=synth.confirmed.output_tokens,
            synthesis_cost_usd=str(synth.confirmed.cost_usd), synthesis_cost_uncertain=bool(synth.uncertain.calls),
            synthesis_confirmed=synth.confirmed, synthesis_uncertain=synth.uncertain,
            semantic_decisions=semantic_decisions,
            semantic_calls=sem_confirmed.calls + sem_uncertain.calls,
            semantic_ms=round(sem_ms, 3),
            semantic_input_tokens=sem_confirmed.input_tokens,
            semantic_output_tokens=sem_confirmed.output_tokens,
            semantic_confirmed_cost_usd=str(sem_confirmed.cost_usd),
            semantic_uncertain_cost_usd=str(sem_uncertain.cost_usd),
            total_provider_calls=confirmed.calls + uncertain.calls,
            total_confirmed_cost_usd=str(confirmed.cost_usd), total_uncertain_cost_usd=str(uncertain.cost_usd),
            total_confirmed_input_tokens=confirmed.input_tokens, total_uncertain_input_tokens=uncertain.input_tokens,
            total_confirmed_output_tokens=confirmed.output_tokens, total_uncertain_output_tokens=uncertain.output_tokens,
            cache_hits=int(ret_tel.embedding_status == "cached"), context_packet_tokens=prompt_bound,
            retrieval_failures=tuple(dict.fromkeys(c.reason for c in coverage if c.reason and c.status != "supported")),
            structured_failures=tuple(dict.fromkeys(sr.reason for sr in result.structured_results if sr.reason)),
            synthesis_failures=(synth.reason,) if synth.reason else (),
        )
        if error:
            return self._withhold(result.plan, error, telemetry)

        if any(c.status == "supported" for c in coverage):
            status: QueryResultStatus = "answered" if all(c.status == "supported" for c in coverage) else "partial"
        elif any(c.status == "ambiguous" for c in coverage):
            status = "clarification_required"
        elif any(c.status == "unavailable" for c in coverage):
            return self._withhold(result.plan, "incomplete_claim_support", telemetry)
        else:
            status = "insufficient_evidence"
        cited = {citation_id for atom in claims for citation_id in atom.citation_ids}
        return Slice5QueryResult(
            execution_id=execution_id, status=status, rendered_answer=rendered, claims=claims, plan=result.plan,
            route_decisions=result.route_decisions, candidate_hits=result.candidate_hits, evidence=result.evidence,
            claim_evidence=tuple(ev for ev in result.claim_evidence if ev.citations
                                 and all(c.citation_id in cited for c in ev.citations)),
            structured_results=result.structured_results, coverage=coverage,
            citations=tuple(c for c in result.citations if c.citation_id in cited),
            limitations=tuple(limitations), telemetry=telemetry,
        )
