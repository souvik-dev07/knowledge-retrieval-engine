"""Phase 3 Slice 5 coordinator: bounded synthesis, validation, and post-synthesis delivery fence."""

from __future__ import annotations

from decimal import Decimal
import logging
import sqlite3
from time import monotonic
from uuid import uuid4

from aws.payroll import Model, Scope, Usage, UsageLedger
from phase2.datasets.contracts import DatasetProvider
from phase2.indexing.contracts import DenseIndexConfig
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.store import QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import PublicationCommitStore
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase
from src.schemas.contracts.boundary import StorageUnavailableError
from src.schemas.contracts.envelope import TrustedAuthContext

from .context_packet import build_context_packet
from .contracts import RequirementCoverage, Slice3Telemetry
from .embedding_seam import QueryEmbedder
from .slice4_retrieval import Slice4QueryRequest, Slice4Retriever
from .synthesis import render_deterministic_claims, synthesize_narrative_claims
from .synthesis_contracts import (
    MAX_SYNTHESIS_OUTPUT_TOKENS,
    MAX_SYNTHESIS_PROMPT_TOKENS,
    QueryResultStatus,
    Slice5QueryRequest,
    Slice5QueryResult,
    Slice5Telemetry,
    SynthesisAttemptStatus,
)

logger = logging.getLogger(__name__)

DEFAULT_QUERY_DEADLINE_S = 8.0
MIN_SYNTHESIS_RESERVE_S = 0.5
DEFAULT_SHARED_QUERY_BUDGET = Usage(
    calls=2,
    input_tokens=16_000,
    output_tokens=MAX_SYNTHESIS_OUTPUT_TOKENS,
    cost_usd=Decimal("0.05"),
)


class Slice5Retriever:
    """Unified Slice 5 coordinator adding bounded narrative synthesis over Slice 4."""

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
    ) -> None:
        self.commits = commits
        self.boundary = boundary
        self.model = model
        self.ledger = ledger or UsageLedger()
        self.query_budget = query_budget or DEFAULT_SHARED_QUERY_BUDGET
        self.query_deadline_s = query_deadline_s
        self._slice4 = Slice4Retriever(
            commits,
            knowledge,
            lexical,
            boundary,
            dense=dense,
            dense_config=dense_config,
            embedder=embedder,
            dataset_provider=dataset_provider,
        )

    def execute(
        self,
        auth: TrustedAuthContext,
        request: Slice5QueryRequest,
        *,
        query_id: str | None = None,
    ) -> Slice5QueryResult:
        t0 = monotonic()
        deadline = t0 + self.query_deadline_s
        execution_id = query_id or uuid4().hex
        workspace = auth.authorized_workspace_id

        s4_res = self._slice4.execute(
            auth,
            Slice4QueryRequest(
                query=request.query,
                document_ids=request.document_ids,
                max_requirements=request.max_requirements,
                hydrate_context=request.hydrate_context,
                route=request.route,
                structured_plans=request.structured_plans,
            ),
            query_id=execution_id,
        )
        ret_tel: Slice3Telemetry = s4_res.telemetry.retrieval_telemetry

        retrieval_failures = tuple(
            dict.fromkeys(
                [
                    *(
                        cov.reason
                        for cov in s4_res.coverage
                        if cov.status != "supported"
                        and cov.requirement_id not in request.structured_plans
                        and cov.reason
                    ),
                    *(
                        [ret_tel.embedding_status]
                        if ret_tel.embedding_status not in ("not_needed", "ok", "cached")
                        else []
                    ),
                ]
            )
        )
        structured_failures = tuple(
            dict.fromkeys(
                sr.reason
                for sr in s4_res.structured_results
                if sr.status != "supported" and sr.reason
            )
        )

        if s4_res.status == "unavailable":
            return Slice5QueryResult(
                execution_id=execution_id,
                status="unavailable",
                rendered_answer=f"Unavailable ({s4_res.reason or 'authority_unavailable'}).",
                plan=s4_res.plan,
                route_decisions=s4_res.route_decisions,
                coverage=s4_res.coverage,
                reason=s4_res.reason,
                telemetry=Slice5Telemetry(
                    elapsed_ms=round((monotonic() - t0) * 1000.0, 3),
                    structured_ms=s4_res.telemetry.structured_ms,
                    retrieval_telemetry=ret_tel,
                    retrieval_failures=retrieval_failures,
                    structured_failures=structured_failures,
                ),
            )

        cov_by_id = {c.requirement_id: c for c in s4_res.coverage}
        narrative_pending = [
            req
            for req in s4_res.plan.requirements
            if req.id not in request.structured_plans
            and cov_by_id[req.id].status != "supported"
            and req.planning_reason in (None, "unsupported_inference")
            and any(ev.requirement_id == req.id for ev in s4_res.evidence)
        ]

        synthesis_ms = 0.0
        validation_ms = 0.0
        synthesis_attempts = 0
        synthesis_status: SynthesisAttemptStatus = "not_needed"
        syn_in_tokens = 0
        syn_out_tokens = 0
        syn_cost_usd = "0"
        syn_uncertain = False
        synthesis_failures: tuple[str, ...] = ()
        context_packet_tokens = 0
        limitations: list[str] = []

        claims, rendered = render_deterministic_claims(
            s4_res.plan,
            s4_res.claim_evidence,
            s4_res.structured_results,
            s4_res.coverage,
        )
        final_coverage = list(s4_res.coverage)
        final_claim_evidence = list(s4_res.claim_evidence)
        final_citations = {c.citation_id: c for c in s4_res.citations}

        syn_uncertain_cost = Decimal("0")
        if request.allow_synthesis and self.model is not None and narrative_pending:
            packet = build_context_packet(
                s4_res.plan,
                [ev for ev in s4_res.evidence if ev.requirement_id in {r.id for r in narrative_pending}],
                s4_res.structured_results,
                max_prompt_tokens=MAX_SYNTHESIS_PROMPT_TOKENS,
            )
            context_packet_tokens = packet.prompt_tokens_bound
            if packet.omitted_evidence_keys:
                limitations.append("context_packet_truncated")

            if monotonic() + MIN_SYNTHESIS_RESERVE_S > deadline:
                synthesis_status = "time_budget_exceeded"
                synthesis_failures = ("time_budget_exceeded",)
                limitations.append("synthesis_time_budget_exceeded")
            elif packet.ordered_items or packet.structured_items:
                scope = Scope(workspace, f"phase3_query:{execution_id}")
                try:
                    self.ledger.configure(scope, self.query_budget)
                except ValueError:
                    pass
                ts0 = monotonic()
                (
                    syn_claims,
                    synthesis_status,
                    syn_in_tokens,
                    syn_out_tokens,
                    syn_cost_usd,
                    syn_uncertain,
                    synthesis_failures,
                ) = synthesize_narrative_claims(
                    model=self.model,
                    ledger=self.ledger,
                    scope=scope,
                    packet=packet,
                    plan=s4_res.plan,
                    max_output_tokens=MAX_SYNTHESIS_OUTPUT_TOKENS,
                )
                synthesis_ms = (monotonic() - ts0) * 1000.0
                snap = self.ledger.snapshot(scope)
                synthesis_attempts = snap.confirmed.calls + snap.uncertain.calls
                syn_uncertain_cost = snap.uncertain.cost_usd

                if synthesis_status == "ok" and syn_claims:
                    tv0 = monotonic()
                    ev_by_key = {f"{ev.document_id}:{ev.evidence_id}": ev for ev in s4_res.evidence}
                    syn_req_ids = {c.requirement_id for c in syn_claims}
                    cited_keys = {ek for c in syn_claims for ek in c.evidence_keys}
                    for ek in cited_keys:
                        ev = ev_by_key.get(ek)
                        if ev is not None:
                            final_claim_evidence.append(ev)
                            for cit in ev.citations:
                                final_citations[cit.citation_id] = cit
                    final_coverage = [
                        RequirementCoverage(
                            requirement_id=cov.requirement_id,
                            status="supported",
                            evidence_ids=tuple(
                                ek for c in syn_claims if c.requirement_id == cov.requirement_id for ek in c.evidence_keys
                            ) or cov.evidence_ids,
                            candidate_evidence_ids=cov.candidate_evidence_ids,
                        )
                        if cov.requirement_id in syn_req_ids
                        else cov
                        for cov in final_coverage
                    ]
                    claims = (*claims, *syn_claims)
                    rendered = "\n".join(c.text for c in claims)
                    validation_ms = (monotonic() - tv0) * 1000.0
                else:
                    limitations.append(f"synthesis_fallback:{synthesis_status}")

        # Final authorization and publication fence AFTER synthesis and validation
        td0 = monotonic()
        delivery_ok = True
        try:
            with self.commits.pinned_workspace_view(workspace) as (_snap, pointers):
                contributing = (
                    {h.document_id for h in s4_res.candidate_hits}
                    | {ev.document_id for ev in s4_res.evidence}
                    | {sr.document_id for sr in s4_res.structured_results if "+" not in sr.document_id}
                )
                for sr in s4_res.structured_results:
                    if "+" in sr.document_id:
                        contributing.update(sr.document_id.split("+"))
                deps = tuple(p for p in pointers if p.document_id in contributing)
                if deps and not self._slice4._deliverable(auth, deps):
                    delivery_ok = False
        except (FileNotFoundError, StorageUnavailableError, sqlite3.Error, OSError):
            delivery_ok = False
        delivery_ms = (monotonic() - td0) * 1000.0

        titan_cost = Decimal(ret_tel.cost_usd or "0")
        syn_cost = Decimal(syn_cost_usd or "0")
        total_confirmed = titan_cost + syn_cost
        total_uncertain = syn_uncertain_cost
        if ret_tel.cost_uncertain:
            total_uncertain += titan_cost
        cache_hits = 1 if ret_tel.embedding_status == "cached" else 0

        telemetry = Slice5Telemetry(
            elapsed_ms=round((monotonic() - t0) * 1000.0, 3),
            structured_ms=s4_res.telemetry.structured_ms,
            retrieval_telemetry=ret_tel,
            synthesis_ms=round(synthesis_ms, 3),
            validation_ms=round(validation_ms, 3),
            delivery_ms=round(delivery_ms, 3),
            synthesis_attempts=synthesis_attempts,
            synthesis_status=synthesis_status,
            synthesis_input_tokens=syn_in_tokens,
            synthesis_output_tokens=syn_out_tokens,
            synthesis_cost_usd=syn_cost_usd,
            synthesis_cost_uncertain=syn_uncertain,
            total_provider_calls=ret_tel.provider_calls + synthesis_attempts,
            total_confirmed_cost_usd=str(total_confirmed),
            total_uncertain_cost_usd=str(total_uncertain),
            cache_hits=cache_hits,
            context_packet_tokens=context_packet_tokens,
            retrieval_failures=retrieval_failures,
            structured_failures=structured_failures,
            synthesis_failures=synthesis_failures,
        )

        if not delivery_ok:
            return Slice5QueryResult(
                execution_id=execution_id,
                status="unavailable",
                rendered_answer="Unavailable (publication_changed).",
                plan=s4_res.plan,
                route_decisions=s4_res.route_decisions,
                coverage=tuple(
                    RequirementCoverage(requirement_id=r.id, status="unavailable", reason="publication_changed")
                    for r in s4_res.plan.requirements
                ),
                reason="publication_changed",
                telemetry=telemetry,
            )

        if any(c.status == "supported" for c in final_coverage):
            status: QueryResultStatus = (
                "answered" if all(c.status == "supported" for c in final_coverage) else "partial"
            )
        elif any(c.status == "ambiguous" for c in final_coverage):
            status = "clarification_required"
        elif any(c.status == "unavailable" for c in final_coverage):
            status = "unavailable"
        else:
            status = "insufficient_evidence"

        return Slice5QueryResult(
            execution_id=execution_id,
            status=status,
            rendered_answer=rendered,
            claims=claims,
            plan=s4_res.plan,
            route_decisions=s4_res.route_decisions,
            candidate_hits=s4_res.candidate_hits,
            evidence=s4_res.evidence,
            claim_evidence=tuple(final_claim_evidence),
            structured_results=s4_res.structured_results,
            coverage=tuple(final_coverage),
            citations=tuple(final_citations.values()),
            limitations=tuple(dict.fromkeys(limitations)),
            telemetry=telemetry,
        )
