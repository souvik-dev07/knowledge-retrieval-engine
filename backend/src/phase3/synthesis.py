"""Server-owned claim atoms, deterministic rendering, and optional presentation."""

from __future__ import annotations

from collections.abc import Sequence, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from time import monotonic

from pydantic import BaseModel, ConfigDict, ValidationError

from aws.bedrock import BedrockClient, BedrockError, BedrockModelName
from aws.payroll import BudgetExceeded, Model, ModelReply, Pricing, Scope, Usage, UsageLedger
from aws.provider_deadline import ProviderDeadlineExceeded, ProviderNotDispatched, call_before, has_single_sdk_attempt
from phase1.audit.pricing import lookup_rate
from token_count import proven_token_upper_bound

from .contracts import HydratedEvidence, QueryPlan, RequirementCoverage, CitationRef
from .structured_contracts import ArithmeticPlan, StructuredExecutionResult, StructuredPlan
from .support import measurement
from .support_text import literal_excerpt_request, literal_present, requested_phrase
from .synthesis_contracts import (
    MAX_SYNTHESIS_OUTPUT_TOKENS, MAX_SYNTHESIS_PROMPT_TOKENS, ContextPacket, SynthesisAttemptStatus, SynthesizedClaim,
)


def _converse_request(prompt: str, limit: int) -> dict:
    return {
        "messages": [{"role": "user", "content": [{"text": prompt}]}],
        "inferenceConfig": {"maxTokens": limit, "temperature": 0.0},
    }


def _envelope_bound(request: dict) -> int:
    # Include serialized request metadata and an allowance for provider message framing.
    return proven_token_upper_bound(json.dumps(request, ensure_ascii=True, separators=(",", ":"))) + 64


def full_request_bound(model: Model, prompt: str) -> int:
    provider_bound = model.count_input_upper_bound(prompt)
    if type(provider_bound) is not int or provider_bound <= 0:
        raise ValueError("Invalid synthesis token bound")
    return max(provider_bound, _envelope_bound(_converse_request(prompt, MAX_SYNTHESIS_OUTPUT_TOKENS)))


class BedrockSynthesisModel:
    """Single-attempt Model adapter over the existing Bedrock transport."""

    def __init__(
        self, client: BedrockClient, *, model: BedrockModelName = BedrockModelName.NOVA_MICRO,
        region: str = "ap-south-1",
    ) -> None:
        self._client = client
        self._model = model
        self.model_id = model.value
        rate = lookup_rate(self.model_id, region)
        if rate is None:
            raise BudgetExceeded(f"Unknown rate for model={self.model_id} region={region}")
        self.pricing = Pricing(rate.input_per_million, rate.output_per_million)

    def count_input_upper_bound(self, request: object) -> int:
        return _envelope_bound({"modelId": self.model_id, **_converse_request(str(request), MAX_SYNTHESIS_OUTPUT_TOKENS)})

    def generate(self, request: object, *, max_output_tokens: int) -> ModelReply:
        if not has_single_sdk_attempt(self._client._bedrock):
            raise ProviderNotDispatched("Synthesis requires zero SDK retries")
        response = self._client._bedrock.converse(
            modelId=self.model_id, **_converse_request(str(request), max_output_tokens),
        )
        parsed = BedrockClient._parse_response(response, self._model, max_output_tokens, 1)
        if parsed.input_tokens is None or parsed.output_tokens is None:
            raise BedrockError("Bedrock returned incomplete token usage")
        return ModelReply(parsed.text, parsed.input_tokens, parsed.output_tokens)


def _literal_block(value: str) -> str:
    # Use a longer fence than any run in the source so source markup stays literal.
    longest = max((len(run) for run in re.findall(r"`+", value)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{value}\n{fence}"


def _structured_text(result: StructuredExecutionResult) -> str:
    source = json.dumps(result.document_id, ensure_ascii=False)
    label = f"{result.operation} on {source}"
    counts = f"Scanned {result.scanned_rows} rows. Matched {result.matched_rows} rows."
    unit = result.unit
    if unit == "%" and result.source_kind == "dataset" and (
        not isinstance(result.execution_plan, ArithmeticPlan) or result.execution_plan.op == "delta"
    ):
        unit = "(fraction of 1, source format percent)"
    if result.operation == "schema":
        cols = ", ".join(result.selected_columns)
        return f"{label} columns: {cols}. Source version {result.source_version}, published version {result.published_version}."
    if result.operation == "select":
        rows = "\n".join(json.dumps(row, ensure_ascii=False) for row in result.rows)
        page = f"{label}. {counts} Showing {len(result.rows)} rows on this page."
        plan=result.execution_plan
        if isinstance(plan, StructuredPlan) and plan.predicates and result.rows and plan.select_columns:
            # Include the actual server-executed row criteria, not just the
            # projected value. This preserves the subject in scalar lookups.
            criteria=[{"column":p.column,"operation":p.op,"value":p.value} for p in plan.predicates]
            page += " Selection criteria: "+json.dumps(criteria,ensure_ascii=False)+"."
        if result.has_more:
            page += " More rows are available via the returned cursor."
        if result.source_kind == "pdf_table" and result.row_citations:
            locations="; ".join(f"page {ref.page}, row {ref.row_number}, column(s) "
                                 + ", ".join(str(c[1]) for c in ref.cell_coordinates)
                                 for ref in result.row_citations)
            page += f" Source: {source}, {locations}."
        return f"{page}\n{_literal_block(rows)}" if rows else page
    if result.operation == "group_by":
        groups = result.groups[:50]
        values = "\n".join(json.dumps({"group": group.group_key, "value": group.value, "unit": unit},
                                      ensure_ascii=False) for group in groups)
        summary = f"{label}. {counts} Showing {len(groups)} of {len(result.groups)} groups."
        return f"{summary}\n{_literal_block(values)}" if values else summary
    if result.scalar_value is None:
        return f"{label}. {counts} No non-null value for this calculation."
    number = " ".join(part for part in (result.scalar_value, unit) if part)
    return f"{label} = {number}. {counts}"


def build_claim_atoms(
    plan: QueryPlan,
    claim_evidence: Sequence[HydratedEvidence],
    structured_results: Sequence[StructuredExecutionResult],
    coverage: Sequence[RequirementCoverage],
    *, structured_citations: Mapping[str, tuple[CitationRef, ...]] | None = None,
) -> tuple[SynthesizedClaim, ...]:
    """Only verified, complete support enters a server-owned atom."""
    by_requirement: dict[str, dict[str, HydratedEvidence]] = {}
    for ev in claim_evidence:
        if ev.passages and tuple(p.citation for p in ev.passages) == ev.citations:
            by_requirement.setdefault(ev.requirement_id, {})[f"{ev.document_id}:{ev.evidence_id}"] = ev
    structured = {result.requirement_id: result for result in structured_results
                  if result.status == "supported" and result.complete and result.lineage}
    covered = {entry.requirement_id: entry for entry in coverage if entry.status == "supported"}
    atoms = []
    for req in plan.requirements:
        if (entry := covered.get(req.id)) is None or not entry.evidence_ids:
            continue
        kind = "excerpt"
        evidence_keys, citation_ids, digests = (), (), ()
        if (result := structured.get(req.id)) is not None:
            if (entry.evidence_ids != (f"{result.document_id}:{result.result_digest[:16]}",)
                    or (result.operation == "select" and len(result.rows) != len(result.row_citations))
                    or result.has_more != bool(result.next_cursor)):
                continue
            if (structured_citations is not None and result.source_kind=="pdf_table"
                    and result.operation=="select" and result.rows):
                refs=structured_citations.get(req.id,())
                if len(refs)!=len(result.rows):
                    continue
                citation_ids=tuple(c.citation_id for c in refs)
            text = _structured_text(result)
            kind = "selection" if result.operation in ("select", "group_by", "schema") else "calculation"
            digests = (result.result_digest,)
        else:
            if req.kind == "compare":
                if len(req.dependencies) != 2 or any(dep not in covered for dep in req.dependencies):
                    continue
                operands = [tuple(by_requirement.get(dep, {}).values()) for dep in req.dependencies]
                if any(len(group) != 1 for group in operands):
                    continue
                evs = tuple(group[0] for group in operands)
                left, right = (measurement(ev.text) for ev in evs)
                if (left is None or right is None or left.subject == right.subject
                        or (left.metric, left.period, left.unit) != (right.metric, right.period, right.unit)):
                    continue
                relation = "greater than" if left.value > right.value else "less than" if left.value < right.value else "equal to"
                prefix = f"The first verified value is {relation} the second.\n"
                kind = "comparison"
            else:
                evs = tuple(by_requirement.get(req.id, {}).values())
                prefix = ""
            evidence_keys = tuple(f"{ev.document_id}:{ev.evidence_id}" for ev in evs)
            if not evs or evidence_keys != entry.evidence_ids:
                continue
            literal_parts = [p for ev in evs for p in ev.passages if p.proof_scope == "literal_only"]
            if literal_parts and (not literal_excerpt_request(req)
                                  or any(not literal_present(requested_phrase(req), p.text) for p in literal_parts)):
                continue
            excerpts: list[str] = []
            for ev in evs:
                for part in ev.passages:
                    citation = part.citation
                    loc_label = (
                        f"page {citation.page}"
                        if citation.page is not None
                        else f"lines {citation.line_start}-{citation.line_end}"
                        if citation.line_start is not None
                        else "source"
                    )
                    excerpts.append(_literal_block(f"Source {citation.document_id}, {loc_label}\n{part.text}"))
            citation_ids = tuple(dict.fromkeys(c.citation_id for ev in evs for c in ev.citations))
            heading = "Literal source fragments (quotation only)" if literal_parts else "Verified source excerpts"
            text = prefix + heading + "\n" + "\n".join(excerpts)
        encoded = json.dumps((plan.query_id, req.id, kind, evidence_keys, citation_ids, digests, text), ensure_ascii=True)
        atoms.append(SynthesizedClaim(
            claim_id=sha256(encoded.encode()).hexdigest(), requirement_id=req.id, text=text, kind=kind,
            evidence_keys=evidence_keys, structured_digests=digests, citation_ids=citation_ids,
        ))
    return tuple(atoms)


def render_answer(atoms: Sequence[SynthesizedClaim], coverage: Sequence[RequirementCoverage]) -> str:
    lines = [atom.text for atom in atoms]
    gaps = [
        f"{entry.requirement_id} ({entry.reason or entry.status})"
        for entry in coverage if entry.status != "supported"
    ]
    if gaps:
        lines.append("Requirements with insufficient verified support\n" + ", ".join(gaps) + ".")
    return "\n".join(lines) if lines else "Insufficient verified evidence."


class _PresentedAtom(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True)
    atom_id: str
    requirement_id: str
    evidence_keys: list[str]
    presentation: str


class _Presentation(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", strict=True)
    claims: list[_PresentedAtom]


def _unique_json_fields(items: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON field")
    return result


def validate_synthesized_claims(
    raw_text: str, packet: ContextPacket,
) -> tuple[tuple[SynthesizedClaim, ...], str | None]:
    """Validate complete presentation of exact atoms. No provider prose is admissible."""
    if not isinstance(raw_text, str) or len(raw_text) > 16_384:
        return (), "malformed_output"
    try:
        payload = json.loads(raw_text, object_pairs_hook=_unique_json_fields)
    except (ValueError, RecursionError):
        return (), "malformed_output"
    try:
        presented = _Presentation.model_validate(payload)
    except ValidationError:
        return (), "invalid_presentation"
    allowed = {atom.claim_id: atom for atom in packet.atoms}
    selected = []
    seen = set()
    for item in presented.claims:
        atom = allowed.get(item.atom_id)
        if (atom is None or item.atom_id in seen or item.requirement_id != atom.requirement_id
                or tuple(item.evidence_keys) != atom.evidence_keys or item.presentation != "excerpt"
                or atom.kind != "excerpt"):
            return (), "invalid_atom_binding"
        seen.add(item.atom_id)
        selected.append(atom)
    if seen != allowed.keys():
        return (), "incomplete_atom_selection"
    return tuple(selected), None


@dataclass(frozen=True)
class SynthesisOutcome:
    status: SynthesisAttemptStatus = "not_needed"
    atoms: tuple[SynthesizedClaim, ...] = ()
    confirmed: Usage = Usage()
    uncertain: Usage = Usage()
    reason: str | None = None
    validation_ms: float = 0.0


def synthesize_narrative_claims(
    *, model: Model, ledger: UsageLedger, scope: Scope, packet: ContextPacket, deadline: float,
) -> SynthesisOutcome:
    if not packet.atoms:
        return SynthesisOutcome()
    try:
        bound = full_request_bound(model, packet.prompt_text)
        if bound != packet.prompt_tokens_bound or bound > MAX_SYNTHESIS_PROMPT_TOKENS:
            return SynthesisOutcome("budget_exceeded", reason="synthesis_prompt_bound")
        pricing = model.pricing
        if not isinstance(pricing, Pricing):
            return SynthesisOutcome("unavailable", reason="synthesis_pricing_required")
        reserved = pricing.usage(bound, MAX_SYNTHESIS_OUTPUT_TOKENS)
        ticket = ledger._reserve(scope, reserved)
    except BudgetExceeded:
        return SynthesisOutcome("budget_exceeded", reason="synthesis_budget_exceeded")
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return SynthesisOutcome("unavailable", reason="synthesis_accounting_unavailable")

    actual = None
    outcome = SynthesisOutcome()
    try:
        reply = call_before(deadline, lambda: model.generate(packet.prompt_text, max_output_tokens=MAX_SYNTHESIS_OUTPUT_TOKENS))
        actual = pricing.usage(reply.input_tokens, reply.output_tokens)
    except ProviderNotDispatched:
        actual = Usage()
        outcome = SynthesisOutcome("time_budget_exceeded", reason="synthesis_not_dispatched")
    except ProviderDeadlineExceeded:
        outcome = SynthesisOutcome("time_budget_exceeded", uncertain=reserved, reason="synthesis_deadline_exceeded")
    except Exception:
        outcome = SynthesisOutcome("provider_error", uncertain=reserved, reason="synthesis_provider_error")
    try:
        ledger._settle(scope, ticket, actual)
    except (OSError, ValueError, KeyError):
        return SynthesisOutcome(
            "unavailable", confirmed=actual or Usage(), uncertain=reserved if actual is None else Usage(),
            reason="synthesis_settlement_unavailable",
        )

    if outcome.reason:
        return outcome
    if not actual.fits(reserved):
        return SynthesisOutcome("budget_exceeded", confirmed=actual, reason="synthesis_usage_exceeded_reservation")
    started = monotonic()
    atoms, reason = validate_synthesized_claims(reply.text, packet)
    status: SynthesisAttemptStatus = "ok" if reason is None else (
        "malformed_output" if reason == "malformed_output" else "rejected_validation"
    )
    return SynthesisOutcome(status, atoms, actual, reason=reason, validation_ms=(monotonic() - started) * 1000.0)
