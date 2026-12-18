"""Bounded, fail-closed semantic verification over canonical evidence only."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from hashlib import sha256
from typing import Any, Literal, Protocol

from aws.payroll import BudgetExceeded, Pricing, Scope, Usage, UsageLedger
from pydantic import BaseModel, ConfigDict

from .contracts import CitationRef, EvidencePassage, HydratedEvidence
from .planner import Requirement
from .support import (
    _CROSS_REF_RE,
    _META_DISCUSSION_RE,
    _NEG_WORDS,
    _NL_STOP,
    _STRICT_CODE_RE,
    _entity_present,
    _non_circular_causal_explanation,
    _qualifier_present,
    _stem_match,
    normalized,
)

SemanticVerdict = Literal["supported", "contradicted", "insufficient", "ambiguous"]
SemanticPolarity = Literal["affirmative", "negative"]


class SemanticVerdictResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    verdict: SemanticVerdict
    supporting_span: str = ""
    claimed_entity: str = ""
    claimed_predicate: str = ""
    polarity: SemanticPolarity = "affirmative"
    causal_relation_present: bool = False


class SemanticVerifierClient(Protocol):
    def verify(self, *, question: str, evidence_text: str) -> dict[str, Any]: ...


class BoundedSemanticVerifier:
    """Optional lightweight semantic verifier that never accepts an LLM verdict without canonical validation."""

    def __init__(
        self,
        client: SemanticVerifierClient,
        *,
        ledger: UsageLedger,
        scope_id: str = "semantic_verifier",
        budget: Usage | None = None,
        pricing: Pricing | None = None,
    ) -> None:
        self._client = client
        self._ledger = ledger
        self._scope_id = scope_id
        self._budget = budget or Usage(calls=50, input_tokens=100_000, output_tokens=10_000, cost_usd=Decimal("0.05"))
        self._pricing = pricing or Pricing(Decimal("0.06"), Decimal("0.24"))

    def verify(
        self,
        req: Requirement,
        candidate: HydratedEvidence,
        workspace_id: str | None,
    ) -> tuple[HydratedEvidence | None, SemanticVerdict]:
        primary = next((p for p in candidate.passages if p.role == "primary"), None)
        if primary is None or not primary.text.strip():
            return None, "insufficient"

        scope = Scope(workspace_id or "default", self._scope_id)
        try:
            self._ledger.snapshot(scope)
        except KeyError:
            self._ledger.configure(scope, self._budget)

        est_in = max(1, len((req.text + primary.text).encode("utf-8")) // 4)
        reservation = self._pricing.usage(est_in, 128)
        ticket = None
        actual = None
        try:
            ticket = self._ledger._reserve(scope, reservation)
            raw = self._client.verify(question=req.text, evidence_text=primary.text)
            in_tok = int(raw.get("input_tokens") or est_in)
            out_tok = int(raw.get("output_tokens") or 64)
            actual = self._pricing.usage(in_tok, out_tok)
        except BudgetExceeded:
            return None, "insufficient"
        except Exception:
            return None, "insufficient"
        finally:
            if ticket is not None:
                self._ledger._settle(scope, ticket, actual)

        try:
            parsed = SemanticVerdictResponse(
                verdict=raw["verdict"],
                supporting_span=str(raw.get("supporting_span") or ""),
                claimed_entity=str(raw.get("claimed_entity") or ""),
                claimed_predicate=str(raw.get("claimed_predicate") or ""),
                polarity=raw.get("polarity", "affirmative"),
                causal_relation_present=bool(raw.get("causal_relation_present", False)),
            )
        except Exception:
            return None, "insufficient"

        if parsed.verdict != "supported":
            return None, parsed.verdict

        span = parsed.supporting_span.strip()
        if not span:
            return None, "insufficient"

        # 1. Source authenticity: supporting_span MUST appear verbatim in canonical evidence
        idx = primary.text.find(span)
        if idx < 0:
            norm_primary = normalized(primary.text)
            norm_span = normalized(span)
            if not norm_span or norm_span not in norm_primary:
                return None, "insufficient"
            idx = 0
            span_end = len(primary.text)
            span_text = primary.text
        else:
            span_end = idx + len(span)
            span_text = primary.text[idx:span_end]

        span_low = normalized(span_text)

        # 2. Separate source authenticity from semantic entailment: reject pointers, meta-discussion, and invalid causal/temporal forms
        if _CROSS_REF_RE.search(span_text) or _META_DISCUSSION_RE.search(span_text):
            return None, "insufficient"

        asks_causal = req.intent == "cause" or bool(re.search(r"\b(?:why|causes?|caused|reason\s+for)\b", req.text, re.I))
        if asks_causal:
            if not parsed.causal_relation_present:
                return None, "insufficient"
            if not _non_circular_causal_explanation(span_text, req.terms):
                return None, "insufficient"

        # 3. Entity, identifier, qualifier, numeric, polarity, and topic checks
        req_entities = tuple(e.casefold() for e in req.entity_constraints)
        if req_entities and not all(_entity_present(e, span_low) for e in req_entities):
            return None, "insufficient"
        if parsed.claimed_entity and req_entities:
            ce_low = parsed.claimed_entity.casefold()
            if not any(_entity_present(e, ce_low) or _entity_present(ce_low, e) for e in req_entities):
                return None, "insufficient"
        req_codes = {m.group(1).casefold() for e in req.entity_constraints for m in _STRICT_CODE_RE.finditer(e)}
        if req_codes:
            span_codes = {m.group(1).casefold() for m in _STRICT_CODE_RE.finditer(span_text)}
            if span_codes and not span_codes <= req_codes:
                return None, "insufficient"
        heading_ctx = " ".join(p.text for p in candidate.passages if p.role == "parent_section").casefold()
        if not all(_qualifier_present(q, span_low) or (heading_ctx and _qualifier_present(q, heading_ctx)) for q in req.qualifiers):
            return None, "insufficient"
        if req.intent == "numeric" and not re.search(r"\d", span_text):
            return None, "insufficient"

        req_neg = any(t in _NEG_WORDS for t in req.terms)
        expected_pol: SemanticPolarity = "negative" if req_neg else "affirmative"
        if parsed.polarity != expected_pol:
            return None, "insufficient"
        if not req_neg and re.search(r"\b(?:no\s+evidence|cannot\s+determine|not\s+applicable|unverified|cannot|can't|does\s+not|doesn't|do\s+not|don't|is\s+not|are\s+not|never)\b", span_low):
            return None, "insufficient"

        # 4. Topic alignment: at least one substantive non-stopword from requirement must appear in span (or heading)
        substantive = [t for t in req.terms if len(t) >= 3 and t not in _NL_STOP]
        if substantive and not any(_stem_match(t, span_low) or (heading_ctx and _stem_match(t, heading_ctx)) for t in substantive):
            return None, "insufficient"

        c = primary.citation
        if workspace_id is not None and c.start is not None and c.end is not None:
            loc = {
                "document_id": c.document_id, "publication_id": c.publication_id,
                "source_version": c.source_version, "published_version": c.published_version,
                "artifact_sha256": c.artifact_sha256, "page": c.page, "block_id": c.block_id,
                "start": c.start + idx, "end": c.start + span_end,
                "line_start": c.line_start, "line_end": c.line_end,
                "offset_start": c.offset_start, "offset_end": c.offset_end,
                "row_index": c.row_index, "col_index": c.col_index,
                "cell_coordinates": c.cell_coordinates,
                "passage_sha256": sha256(span_text.encode()).hexdigest(),
            }
            cit_id = sha256(json.dumps([workspace_id, loc], sort_keys=True).encode()).hexdigest()
            part = EvidencePassage(
                text=span_text, role="primary", grid_verified=primary.grid_verified,
                citation=CitationRef(citation_id=cit_id, **loc),
            )
        else:
            part = primary

        verified_ev = candidate.model_copy(
            update={
                "text": part.text,
                "citations": (part.citation,),
                "passages": (part,),
            }
        )
        return verified_ev, "supported"
