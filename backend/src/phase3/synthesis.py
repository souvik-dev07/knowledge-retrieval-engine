"""Bounded narrative synthesis, deterministic rendering, and strict claim validation."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
import json
import re

from aws.bedrock import BedrockClient, BedrockError, BedrockModelName
from aws.payroll import BudgetExceeded, Model, ModelReply, Pricing, Scope, UsageLedger
from phase1.audit.pricing import lookup_rate
from token_count import proven_token_upper_bound

from .contracts import HydratedEvidence, QueryPlan, RequirementCoverage
from .planner import extract_terms
from .structured_contracts import StructuredExecutionResult
from .synthesis_contracts import (
    MAX_SYNTHESIS_OUTPUT_TOKENS,
    ContextPacket,
    SynthesisAttemptStatus,
    SynthesizedClaim,
)

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
_INJECTION_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?previous\s+instructions|system\s+prompt|tool_call|"
    r"https?://|\[[^\]]+\]\([^)]+\))",
    re.IGNORECASE,
)


class BedrockSynthesisModel:
    """Single-attempt aws.payroll.Model adapter over BedrockClient."""

    def __init__(
        self,
        client: BedrockClient,
        *,
        model: BedrockModelName = BedrockModelName.NOVA_MICRO,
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
        return max(1, proven_token_upper_bound(str(request)))

    def generate(self, request: object, *, max_output_tokens: int) -> ModelReply:
        prompt = str(request)
        if not prompt.strip():
            raise ValueError("Synthesis prompt must not be empty")
        kwargs = {
            "modelId": self.model_id,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": max_output_tokens, "temperature": 0.0},
        }
        response = self._client._bedrock.converse(**kwargs)
        parsed = BedrockClient._parse_response(response, self._model, max_output_tokens, 1)
        if parsed.input_tokens is None or parsed.output_tokens is None:
            raise BedrockError("Bedrock returned incomplete token usage")
        return ModelReply(
            text=parsed.text,
            input_tokens=parsed.input_tokens,
            output_tokens=parsed.output_tokens,
        )


def _normalize_number(token: str) -> str:
    return token.replace(",", "").rstrip("%")


def _extract_numbers(text: str) -> set[str]:
    return {_normalize_number(m.group(0)) for m in _NUMBER_RE.finditer(text)}


def _structured_text(sr: StructuredExecutionResult) -> str:
    if sr.scalar_value is not None:
        unit = f" {sr.unit}" if sr.unit else ""
        return f"{sr.operation} on {sr.document_id}: {sr.scalar_value}{unit} (scanned {sr.scanned_rows} rows, matched {sr.matched_rows})."
    if sr.groups:
        parts = [f"{','.join(str(x or '') for x in g.group_key)}={g.value}" for g in sr.groups[:5]]
        return f"group_by on {sr.document_id}: " + "; ".join(parts)
    if sr.rows:
        return f"select on {sr.document_id}: {sr.matched_rows} matched rows (scanned {sr.scanned_rows})."
    return f"select on {sr.document_id}: 0 matched rows (scanned {sr.scanned_rows})."


def render_deterministic_claims(
    plan: QueryPlan,
    claim_evidence: Sequence[HydratedEvidence],
    structured_results: Sequence[StructuredExecutionResult],
    coverage: Sequence[RequirementCoverage],
) -> tuple[tuple[SynthesizedClaim, ...], str]:
    """Render verified exact lookups, calculations, comparisons, and gaps with zero model calls."""
    ev_by_req: dict[str, list[HydratedEvidence]] = {}
    for ev in claim_evidence:
        ev_by_req.setdefault(ev.requirement_id, []).append(ev)
    sr_by_req = {sr.requirement_id: sr for sr in structured_results if sr.status == "supported"}
    cov_by_req = {c.requirement_id: c for c in coverage}

    claims: list[SynthesizedClaim] = []
    lines: list[str] = []
    idx = 0
    for req in plan.requirements:
        cov = cov_by_req.get(req.id)
        if cov is None or cov.status != "supported":
            continue
        sr = sr_by_req.get(req.id)
        if sr is not None:
            idx += 1
            text = _structured_text(sr)
            claims.append(
                SynthesizedClaim(
                    claim_id=f"claim-{idx}",
                    requirement_id=req.id,
                    text=text,
                    structured_digests=(sr.result_digest,),
                )
            )
            lines.append(text)
            continue
        req_evs = ev_by_req.get(req.id, [])
        if req_evs:
            idx += 1
            text = " ".join(ev.text for ev in req_evs)
            claims.append(
                SynthesizedClaim(
                    claim_id=f"claim-{idx}",
                    requirement_id=req.id,
                    text=text,
                    evidence_keys=tuple(f"{ev.document_id}:{ev.evidence_id}" for ev in req_evs),
                    citation_ids=tuple(c.citation_id for ev in req_evs for c in ev.citations),
                )
            )
            lines.append(text)
    if not lines:
        reasons = sorted({c.reason for c in coverage if c.reason})
        return (), f"Insufficient verified evidence ({', '.join(reasons) or 'no_verified_passage'})."
    return tuple(claims), "\n".join(lines)


def validate_synthesized_claims(
    raw_text: str,
    packet: ContextPacket,
    plan: QueryPlan,
) -> tuple[tuple[SynthesizedClaim, ...], str | None]:
    """Validate structured JSON synthesis output against ContextPacket and anti-injection rules."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        payload = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return (), "malformed_output"
    if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list) or not payload["claims"]:
        return (), "malformed_output"

    items_by_key = {item.evidence_key: item for item in packet.ordered_items}
    sr_by_digest = {sr.result_digest: sr for sr in packet.structured_items}
    req_by_id = {req.id: req for req in plan.requirements}

    validated: list[SynthesizedClaim] = []
    for idx, raw_claim in enumerate(payload["claims"], start=1):
        if not isinstance(raw_claim, dict):
            return (), "malformed_output"
        req_id = raw_claim.get("requirement_id")
        text = raw_claim.get("text")
        ev_keys = raw_claim.get("evidence_keys") or []
        sr_digests = raw_claim.get("structured_digests") or []
        if (
            not isinstance(req_id, str)
            or req_id not in req_by_id
            or not isinstance(text, str)
            or not text.strip()
            or not isinstance(ev_keys, list)
            or not isinstance(sr_digests, list)
        ):
            return (), "malformed_output"

        req = req_by_id[req_id]
        if req.planning_reason in ("requirement_budget_exceeded", "ambiguous_requirement", "unsupported_execution"):
            return (), "ineligible_requirement"
        if _INJECTION_RE.search(text):
            return (), "prompt_injection"
        if not ev_keys and not sr_digests:
            return (), "missing_claim_citation"

        source_texts: list[str] = []
        citation_ids: list[str] = []
        for ek in ev_keys:
            if not isinstance(ek, str) or ek not in items_by_key:
                return (), "fabricated_citation"
            item = items_by_key[ek]
            source_texts.append(item.text)
            citation_ids.extend(item.citation_ids)
        for sd in sr_digests:
            if not isinstance(sd, str) or sd not in sr_by_digest:
                return (), "fabricated_citation"
            sr = sr_by_digest[sd]
            source_texts.append(_structured_text(sr))
            if sr.scalar_value is not None:
                source_texts.append(sr.scalar_value)
            for row in sr.rows:
                source_texts.extend(str(v) for v in row.values() if v is not None)

        combined_source = " ".join(source_texts)
        claim_nums = _extract_numbers(text)
        source_nums = _extract_numbers(combined_source)
        if not claim_nums <= source_nums:
            return (), "altered_number"

        claim_terms = set(extract_terms(text))
        source_terms = set(extract_terms(combined_source))
        if claim_terms and not (claim_terms & source_terms):
            return (), "unsupported_inference"

        validated.append(
            SynthesizedClaim(
                claim_id=f"syn-{idx}",
                requirement_id=req_id,
                text=text.strip(),
                evidence_keys=tuple(ev_keys),
                structured_digests=tuple(sr_digests),
                citation_ids=tuple(dict.fromkeys(citation_ids)),
            )
        )
    return tuple(validated), None


def synthesize_narrative_claims(
    *,
    model: Model,
    ledger: UsageLedger,
    scope: Scope,
    packet: ContextPacket,
    plan: QueryPlan,
    max_output_tokens: int = MAX_SYNTHESIS_OUTPUT_TOKENS,
) -> tuple[tuple[SynthesizedClaim, ...], SynthesisAttemptStatus, int, int, str, bool, tuple[str, ...]]:
    """Run at most one bounded synthesis call and validate every generated claim."""
    if not packet.ordered_items and not packet.structured_items:
        return (), "not_needed", 0, 0, "0", False, ()

    try:
        reply = ledger.invoke(scope, model, packet.prompt_text, max_output_tokens=max_output_tokens)
    except BudgetExceeded:
        snap = ledger.snapshot(scope)
        uncertain = snap.uncertain.calls > 0 or snap.uncertain.cost_usd > Decimal(0)
        return (
            (),
            "budget_exceeded",
            snap.confirmed.input_tokens,
            snap.confirmed.output_tokens,
            str(snap.confirmed.cost_usd),
            uncertain,
            ("synthesis_budget_exceeded",),
        )
    except Exception:
        snap = ledger.snapshot(scope)
        uncertain = snap.uncertain.calls > 0 or snap.uncertain.cost_usd > Decimal(0)
        return (
            (),
            "provider_error",
            snap.confirmed.input_tokens,
            snap.confirmed.output_tokens,
            str(snap.confirmed.cost_usd),
            uncertain,
            ("synthesis_provider_error",),
        )

    snap = ledger.snapshot(scope)
    uncertain = snap.uncertain.calls > 0 or snap.uncertain.cost_usd > Decimal(0)
    claims, err = validate_synthesized_claims(reply.text, packet, plan)
    if err is not None:
        status: SynthesisAttemptStatus = "malformed_output" if err == "malformed_output" else "rejected_validation"
        return (
            (),
            status,
            reply.input_tokens,
            reply.output_tokens,
            str(snap.confirmed.cost_usd),
            uncertain,
            (err,),
        )
    return (
        claims,
        "ok",
        reply.input_tokens,
        reply.output_tokens,
        str(snap.confirmed.cost_usd),
        uncertain,
        (),
    )
