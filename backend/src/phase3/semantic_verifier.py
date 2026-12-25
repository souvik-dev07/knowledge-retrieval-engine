"""Bounded, fail-closed semantic verification over canonical evidence only."""

from __future__ import annotations

import json
import re
import time
from decimal import Decimal
from hashlib import sha256
from typing import Any, Literal, Protocol

from aws.payroll import BudgetExceeded, Pricing, Scope, Usage, UsageLedger
from aws.provider_deadline import ProviderDeadlineExceeded, ProviderNotDispatched, call_before
from pydantic import BaseModel, ConfigDict

from .contracts import CitationRef, EvidencePassage, HydratedEvidence
from .planner import Requirement
from .support_question_guards import (explicit_question_constraints_match, question_requests_negative_relation,
                                       negative_evidence_conflicts, terminology_relation_matches)
from .semantic_transport import BedrockSemanticVerifierClient
from .semantic_relation_proof import explicit_source_relation_matches
from .support_policy import bind_cardinality, cardinality_request
from .source_local_proof import VERSION, family_for_question, bind_source_local_proof
from .semantic_candidates import (_best_primary, _passage_score, select_semantic_candidate,
                                  semantic_candidate_packet, exact_source_span, enclosing_source_sentences,
                                  numbered_source_sentences, resolve_numbered_span, grouped_source_packet,
                                  grouped_sentence_locators, resolve_grouped_spans, resolve_grouped_quote)
import logging

log = logging.getLogger(__name__)
from .support import (
    _CROSS_REF_RE,
    _labelled_definition,
    _instrumental_explanation,
    definition_focus,
    _PROCESS_QUESTION,
    _explicit_process_passage,
    _META_DISCUSSION_RE,
    _NEG_WORDS,
    _NL_STOP,
    _STRICT_CODE_RE,
    _entity_present,
    _non_circular_causal_explanation,
    _qualifier_present,
    _requested_metric,
    _stem_match,
    _sentence_spans,
    _subspan_passage,
    literal_present,
    normalized,
)

SemanticVerdict = Literal["supported", "contradicted", "insufficient", "ambiguous"]
SemanticPolarity = Literal["affirmative", "negative"]
_NUMERIC_WORDS_RE = re.compile(r"\b(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.I)
_QUANTITY_FILLER = frozenset({"how", "many", "much", "what", "the", "are", "is", "default", "permitted", "allowed", "maximum", "minimum"})


class SemanticVerdictResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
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

    def verify_with_telemetry(
        self,
        req: Requirement,
        candidate: HydratedEvidence,
        workspace_id: str | None,
        *,
        deadline: float | None = None,
        parent_scope: Scope | None = None,
        candidate_pool: tuple[HydratedEvidence, ...] = (),
        diagnostics: dict[str,str] | None = None,
    ) -> tuple[HydratedEvidence | None, SemanticVerdict, Usage, Usage, float]:
        def finish(reason: str, outcome):
            if diagnostics is not None:
                diagnostics["reason"]=reason
            return outcome
        t0 = time.monotonic()
        if deadline is not None and t0 >= deadline:
            return finish("deadline_before_dispatch", (None, "insufficient", Usage(), Usage(), 0.0))
        primary = _best_primary(req, candidate)
        if primary is None or not primary.text.strip():
            return finish("no_primary_span", (None, "insufficient", Usage(), Usage(), 0.0))

        if parent_scope is not None:
            scope = Scope(parent_scope.workspace_id, f"{parent_scope.job_id}:{self._scope_id}")
        else:
            scope = Scope(workspace_id or "default", self._scope_id)
        try:
            self._ledger.snapshot(scope)
        except KeyError:
            self._ledger.configure(scope, self._budget, parent=parent_scope)

        # Grouped packet construction is independent of the older four-item
        # plain candidate picker: an oversized primary can still contribute
        # exact local source windows.
        pool_capable = bool(candidate_pool and callable(getattr(self._client,"verify_candidates",None)))
        grouped_mode = pool_capable and getattr(self._client,"grouped_source_spans",False) is True
        grouped = grouped_source_packet(req,candidate_pool) if grouped_mode else ()
        baseline_count = len(grouped_source_packet(req,candidate_pool,baseline_only=True)) if grouped_mode else 0
        pooled = semantic_candidate_packet(req,candidate_pool) if pool_capable and not grouped_mode else ()
        if grouped_mode and not grouped:
            return finish("no_complete_source_window",(None,"insufficient",Usage(),Usage(),(time.monotonic()-t0)*1000))
        using_pool=bool(grouped or pooled)
        numbered=bool(using_pool and getattr(self._client,"numbered_source_spans",False) is True)

        use_entailment = bool(grouped_mode and getattr(self._client, "entailment_contract", False) is True)
        def make_packet():
            if use_entailment:
                from .entailment_contract import context_labels
                return [{"candidate_id":f"C{i+1}",
                         "sentences":[{"id":sid,"text":text} for sid,_,_,_,text in grouped_sentence_locators(parts)],
                         "source_group": True, "context":context_labels(ev, parts)}
                        for i,(ev,parts) in enumerate(grouped)]
            return ([{"candidate_id":f"C{i+1}","sentences":[{"id":sid,"text":text} for sid,_,_,_,text in grouped_sentence_locators(parts)],"source_group":True}
                     for i,(_,parts) in enumerate(grouped)] if grouped else
                    [{"candidate_id":f"C{i+1}","sentences":[{"id":sid,"text":text} for sid,_,_,text in numbered_source_sentences(part.text,part.source_sentence_ranges)]}
                     for i,(_,part) in enumerate(pooled)] if numbered else
                    [{"candidate_id":f"C{i+1}","text":part.text} for i,(_,part) in enumerate(pooled)])

        def input_bound(packet):
            bound_fn=getattr(self._client,"candidate_input_upper_bound" if using_pool else "literal_input_upper_bound",None)
            if callable(bound_fn):
                value=bound_fn(question=req.text, **({"candidates":packet} if using_pool else {"evidence_text":primary.text}))
                if type(value) is not int or value<=0:
                    raise ValueError("Invalid provider input envelope bound")
                return value
            request_text=json.dumps(packet,ensure_ascii=False) if using_pool else primary.text
            return len((req.text+request_text).encode("utf-8"))+(3000 if using_pool else 1600)

        def permits(reservation):
            snapshots=[self._ledger.snapshot(scope)]
            if parent_scope is not None:snapshots.append(self._ledger.snapshot(parent_scope))
            global_cap=self._ledger.global_snapshot()
            if global_cap is not None:snapshots.append(global_cap)
            return all(not state.blocked and (state.confirmed+state.uncertain+state.reserved+reservation).fits(state.limit)
                       for state in snapshots)

        trimmed=0
        try:
            while True:
                packet=make_packet()
                est_in=input_bound(packet)
                reservation=self._pricing.usage(est_in,256)
                if not using_pool or permits(reservation):
                    break
                # Do not spend past either the per-query or global cap. A
                # shorter packet has a different fingerprint; never replay
                # a response recorded for the longer request.
                if len(packet)<=1:
                    return finish("budget_denied",(None,"insufficient",Usage(),Usage(),(time.monotonic()-t0)*1000))
                if grouped:grouped=grouped[:-1]
                else:pooled=pooled[:-1]
                trimmed+=1
        except (TypeError,ValueError,KeyError):
            return finish("invalid_provider_input_bound",(None,"insufficient",Usage(),Usage(),(time.monotonic()-t0)*1000))
        if diagnostics is not None:
            diagnostics["packet_candidates"]=str(len(packet))
            diagnostics["packet_input_upper_bound"]=str(est_in)
            diagnostics["packet_trimmed"]=str(trimmed)
            if grouped_mode:
                diagnostics["packet_baseline_candidates"]=str(baseline_count)
                diagnostics["packet_baseline_trimmed"]=str(max(0,baseline_count-len(grouped)))
        ticket = None
        actual = None
        confirmed_usage = Usage()
        uncertain_usage = Usage()
        try:
            ticket = self._ledger._reserve(scope, reservation)
            if using_pool:
                invoke=lambda: self._client.verify_candidates(question=req.text,candidates=packet)
            else:
                invoke=lambda: self._client.verify(question=req.text,evidence_text=primary.text)
            raw=call_before(deadline,invoke) if deadline is not None else invoke()
            in_tok, out_tok = raw.get("input_tokens"), raw.get("output_tokens")
            if type(in_tok) is not int or type(out_tok) is not int or in_tok < 0 or out_tok < 0:
                # The dispatched call may have been billed. Never invent measured usage.
                uncertain_usage = reservation
                return finish("provider_usage_missing", (None, "insufficient", Usage(), uncertain_usage, (time.monotonic() - t0) * 1000.0))
            actual = self._pricing.usage(in_tok, out_tok)
            confirmed_usage = actual
            if not actual.fits(reservation):
                return finish("provider_usage_over_reservation", (None, "insufficient", confirmed_usage, Usage(), (time.monotonic() - t0) * 1000.0))
        except ProviderNotDispatched:
            actual=Usage()
            return finish("provider_not_dispatched", (None,"insufficient",Usage(),Usage(),(time.monotonic()-t0)*1000.0))
        except ProviderDeadlineExceeded:
            uncertain_usage=reservation
            return finish("provider_deadline_uncertain", (None,"insufficient",Usage(),uncertain_usage,(time.monotonic()-t0)*1000.0))
        except BudgetExceeded:
            uncertain_usage = reservation if ticket is not None else Usage()
            return finish("budget_denied", (None, "insufficient", Usage(), uncertain_usage, (time.monotonic() - t0) * 1000.0))
        except Exception as exc:
            # Record provider error category only; do not infer zero billable usage.
            response=getattr(exc,"response",None);code=response.get("Error",{}).get("Code") if isinstance(response,dict) else None
            log.warning("semantic_provider_error type=%s code=%s",type(exc).__name__,code or "unknown")
            uncertain_usage = reservation
            return finish("provider_error_uncertain", (None, "insufficient", Usage(), uncertain_usage, (time.monotonic() - t0) * 1000.0))
        finally:
            if ticket is not None:
                self._ledger._settle(scope, ticket, actual)

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if deadline is not None and time.monotonic() >= deadline:
            return finish("deadline_after_response", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))
        try:
            parsed = SemanticVerdictResponse(
                verdict=raw["verdict"],
                supporting_span=raw.get("supporting_span", ""),
                claimed_entity=raw.get("claimed_entity", ""),
                claimed_predicate=raw.get("claimed_predicate", ""),
                polarity=raw.get("polarity", "affirmative"),
                causal_relation_present=raw.get("causal_relation_present", False),
            )
        except Exception:
            return finish("malformed_verdict", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))

        if parsed.verdict != "supported":
            if diagnostics is not None: diagnostics["provider_verdict"]=parsed.verdict
            return finish("provider_verdict", (None, parsed.verdict, confirmed_usage, uncertain_usage, elapsed_ms))

        if diagnostics is not None: diagnostics["provider_verdict"]=parsed.verdict
        selected_group=None
        if grouped:
            cid=raw.get("candidate_id")
            chosen=next((pair for i,pair in enumerate(grouped) if cid==f"C{i+1}"),None)
            if chosen is None:
                return finish("invalid_candidate_id",(None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
            candidate,parts=chosen
            if diagnostics is not None:diagnostics["candidate_id"]=cid
            if getattr(self._client,"grouped_interval_ids",False) is True:
                from .semantic_candidates import resolve_grouped_interval
                selected_group=resolve_grouped_interval(parts,raw.get("first_sentence_id"),raw.get("last_sentence_id"))
            else:
                selected_group=resolve_grouped_spans(parts,raw.get("sentence_ids"))
            if selected_group is None and getattr(self._client, "grouped_quote_fallback", False) is True:
                selected_group = resolve_grouped_quote(parts, parsed.supporting_span)
                if selected_group is not None and diagnostics is not None:
                    diagnostics["locator_recovery"] = "exact_source_sentence"
            if selected_group is None:
                if diagnostics is not None:
                    diagnostics["locator_shape"]=type(raw.get("first_sentence_id",raw.get("sentence_ids"))).__name__
                return finish("invalid_source_sentence_ids",(None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
            primary,idx,span_end=selected_group[0]
            span_text="\n".join(p.text[a:b] for p,a,b in selected_group)
        elif pooled:
            cid=raw.get("candidate_id")
            if diagnostics is not None and isinstance(cid,str) and cid in {f"C{i+1}" for i in range(len(pooled))}:diagnostics["candidate_id"]=cid
            selected=next((pair for i,pair in enumerate(pooled) if cid==f"C{i+1}"),None)
            if selected is None:
                return finish("invalid_candidate_id", (None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
            candidate,primary=selected
        if selected_group is None:
            match=(resolve_numbered_span(primary.text,raw.get("sentence_ids"),primary.source_sentence_ranges) if numbered
                   else exact_source_span(primary.text,parsed.supporting_span))
            if match is None:
                return finish("invalid_source_sentence_ids" if numbered else "nonliteral_or_ambiguous_quote",
                              (None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
            idx,span_end=match
            if pooled and not numbered:
                enclosing=enclosing_source_sentences(primary.text,idx,span_end)
                if enclosing is None:
                    return finish("incomplete_sentence_span", (None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
                idx,span_end=enclosing
            span_text=primary.text[idx:span_end]

        # The provider can select a source interval, never decide who owns
        # the quantity. The exact deterministic possession/count authority
        # is shared with the normal claim path, including conflict checks
        # over already hydrated candidates (no extra retrieval or calls).
        if not use_entailment and cardinality_request(req) is not None:
            if diagnostics is not None:
                diagnostics["proof_contract"]="source_bound_cardinality"
            if parsed.polarity!="affirmative":
                return finish("polarity_mismatch",(None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
            selected=selected_group if selected_group is not None else ((primary,idx,span_end),)
            proof,reason=bind_cardinality(req,candidate,workspace_id,selected=selected,visible=candidate_pool)
            if proof is None:
                return finish(reason or "cardinality_relation_unproven",(None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
            return finish("supported",(proof,"supported",confirmed_usage,uncertain_usage,elapsed_ms))

        if use_entailment:
            from .entailment_contract import VERSION as contract, bind_answer_slots
            if diagnostics is not None:
                diagnostics["proof_contract"] = contract
            anchors = bind_answer_slots(raw, selected_group)
            if req.value_slots and anchors and len(anchors) != len(req.value_slots):
                return finish("incomplete_answer_slots", (None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
            if not anchors:
                return finish("answer_slot_unbound", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))
            verified = tuple(_subspan_passage(p,a,b,"primary",workspace_id) for p,a,b in selected_group)
            if diagnostics is not None:
                diagnostics["answer_slot_count"] = str(len(anchors))
            verified_ev=candidate.model_copy(update={
                "requirement_id":req.id, "text":"\n".join(p.text for p in verified),
                "citations":tuple(p.citation for p in verified), "passages":verified, "source_local_proof":None})
            return finish("supported", (verified_ev,"supported",confirmed_usage,uncertain_usage,elapsed_ms))

        if req.value_slots:
            return finish("multi_slot_entailment_required",(None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))

        local_proof=None
        if family_for_question(req.text) is not None:
            if diagnostics is not None:diagnostics["proof_contract"]=VERSION
            proposed=selected_group if selected_group is not None else ((primary,idx,span_end),)
            visible=(tuple(tuple((p,0,len(p.text)) for p in parts) for _,parts in grouped)
                     if grouped else tuple(((p,0,len(p.text)),) for _,p in pooled) if pooled
                     else (((primary,0,len(primary.text)),),))
            result,reason=bind_source_local_proof(req,proposed,raw,workspace_id,
                require_provider_anchors=getattr(self._client,"source_local_proof_version",None) is not None,
                visible_groups=visible)
            if result is None:
                return finish(reason or "source_local_relation_unproven",(None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
            local_proof,selected_group=result
            primary,idx,span_end=selected_group[0]
            span_text="\n".join(p.text[a:b] for p,a,b in selected_group)
        elif diagnostics is not None:
            diagnostics["proof_contract"]="existing_semantic_guards"
        focus=definition_focus(req)
        label_bound=bool(focus and normalized(parsed.claimed_entity.strip())==focus
                         and _labelled_definition(req,primary.text,candidate))
        if label_bound and selected_group is None:
            # Retain the same-primary explicit label with the supported
            # mechanism; the supporting span was already found in it.
            idx,span_end,span_text=0,len(primary.text),primary.text
        span_low = normalized(span_text)
        if not terminology_relation_matches(req.text,span_text):
            return finish("terminology_relation_absent",(None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
        if not explicit_question_constraints_match(req.text,span_text):
            return finish("explicit_qualifier_or_role_mismatch", (None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))
        if _PROCESS_QUESTION.fullmatch(req.text.strip()) and _explicit_process_passage(
                req,primary.model_copy(update={"text":span_text}),candidate,None) is None:
            return finish("explicit_process_mismatch", (None,"insufficient",confirmed_usage,uncertain_usage,elapsed_ms))

        if _CROSS_REF_RE.search(span_text) or _META_DISCUSSION_RE.search(span_text):
            return finish("cross_reference_or_meta_discussion", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))

        asks_causal = req.intent == "cause" or bool(re.search(r"\b(?:why|causes?|caused|reason\s+for)\b", req.text, re.I))
        if asks_causal:
            if not parsed.causal_relation_present:
                return finish("causal_relation_absent", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))
            if not (
                _non_circular_causal_explanation(span_text, req.terms)
                or _instrumental_explanation(req, span_text, parsed.claimed_entity.strip())
                or label_bound
            ):
                return finish("causal_relation_unproven", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))
            # Reject mismatched effect predicates (e.g. "starts" when query asks why something fails)
            pred_low = parsed.claimed_predicate.casefold().strip()
            query_effect=normalized(req.text)
            requested_failure=any(_stem_match(t,query_effect) for t in ("fail","crash","error","stop"))
            if requested_failure and pred_low and any(w in pred_low.split() for w in ("start", "starts", "started", "boot", "boots", "schedule")):
                if not any(_stem_match(t, span_low) for t in ("fail", "crash", "error", "stop")):
                    return finish("causal_effect_mismatch", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))

        req_entities = tuple(e.casefold() for e in req.entity_constraints)
        if req_entities and not all(_entity_present(e, span_low) for e in req_entities):
            return finish("entity_missing_in_span", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))
        if parsed.claimed_entity and req_entities:
            ce_low = parsed.claimed_entity.casefold()
            if not any(_entity_present(e, ce_low) or _entity_present(ce_low, e) for e in req_entities):
                return finish("claimed_entity_mismatch", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))
        req_codes = {m.group(1).casefold() for e in req.entity_constraints for m in _STRICT_CODE_RE.finditer(e)}
        if req_codes:
            span_codes = {m.group(1).casefold() for m in _STRICT_CODE_RE.finditer(span_text)}
            if span_codes and not span_codes <= req_codes:
                return finish("wrong_code", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))

        heading_ctx = " ".join(p.text for p in candidate.passages if p.role == "parent_section").casefold()
        if not all(_qualifier_present(q, span_low) or (heading_ctx and _qualifier_present(q, heading_ctx)) for q in req.qualifiers):
            return finish("qualifier_missing", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))

        # Numeric/quantity queries MUST bind a number/count word AND the requested metric/target noun (e.g. timeout != interval, retries != tasks)
        is_quantity = req.intent == "numeric" or bool(re.match(r"^(?:how many|how much)\b", req.text.strip(), re.I))
        if is_quantity:
            if not _NUMERIC_WORDS_RE.search(span_text):
                return finish("numeric_value_missing", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))
            metric = _requested_metric(req)
            if metric and not _stem_match(metric, span_low):
                return finish("numeric_metric_mismatch", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))
            req_nouns = [t for t in req.terms if len(t) >= 3 and t not in _NL_STOP and t not in _QUANTITY_FILLER]
            if req_nouns and not all(_stem_match(n, span_low) for n in req_nouns):
                return finish("numeric_target_missing", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))

        req_neg = question_requests_negative_relation(req.text)
        expected_pol: SemanticPolarity = "negative" if req_neg else "affirmative"
        if parsed.polarity != expected_pol:
            return finish("polarity_mismatch", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))
        if not req_neg and negative_evidence_conflicts(req.text,parsed.claimed_predicate,span_text):
            return finish("negative_evidence_mismatch", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))

        if local_proof is None and not explicit_source_relation_matches(req, span_text, parsed.claimed_entity):
            return finish("source_relation_unproven", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))

        substantive = [t for t in req.terms if len(t) >= 3 and t not in _NL_STOP]
        if substantive and not any(_stem_match(t, span_low) or (heading_ctx and _stem_match(t, heading_ctx)) for t in substantive):
            return finish("substantive_term_missing", (None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms))

        if selected_group is not None:
            verified_parts=tuple(_subspan_passage(p,a,b,"primary",workspace_id) for p,a,b in selected_group)
        else:
            verified_parts=(_subspan_passage(primary,idx,span_end,"primary",workspace_id),)
        verified_ev=candidate.model_copy(update={
            "text":"\n".join(p.text for p in verified_parts),
            "citations":tuple(p.citation for p in verified_parts),"passages":verified_parts,
            "source_local_proof":local_proof,
        })
        return finish("supported", (verified_ev, "supported", confirmed_usage, uncertain_usage, elapsed_ms))

    def verify(
        self,
        req: Requirement,
        candidate: HydratedEvidence,
        workspace_id: str | None,
    ) -> tuple[HydratedEvidence | None, SemanticVerdict]:
        ev, verdict, _, _, _ = self.verify_with_telemetry(req, candidate, workspace_id)
        return ev, verdict
