"""Canonical evidence verification and compatibility exports."""

from __future__ import annotations

from .contracts import EvidencePassage, HydratedEvidence, Requirement

from phase2.contracts import EvidenceType
from .support_question_guards import explicit_question_constraints_match

import re

from .support_text import (
    _BACKWARD_CAUSAL_RE,
    _CAUSAL_FILLER,
    _CLAUSE_SPLIT,
    _CROSS_REF_RE,
    _FORWARD_CAUSAL_RE,
    _META_DISCUSSION_RE,
    _MODAL_OCCUR_RE,
    _NEG_EXISTENTIAL_RE,
    _NEG_WORDS,
    _NL_PREFIX,
    _NL_STOP,
    _QUALIFIER_SYNONYMS,
    _QUOTE,
    _REFERENCE,
    _SENTENCE_SPLIT,
    _STRICT_CODE_RE,
    _entity_present,
    _noun_phrase,
    _qualifier_present,
    _sentence_spans,
    _stem_match,
    _subspan_passage,
    literal_present,
    literal_excerpt_request,
    normalized,
    reference_description,
    requested_phrase,
    requested_reference,
)

from .support_facts import (
    BoundFact,
    Measurement,
    _ACTION_VERB_RE,
    _CODE_ENTRY_RE,
    _ENTITY_NUMERIC_RE,
    _ENTITY_POLICY_RE,
    _MEASUREMENT,
    _NUMERIC_VAL_RE,
    _RELEASE_LICENSE_RE,
    _clause_spans,
    _extract_facts,
    _match_fact,
    _requested_metric,
    _split_subclauses,
    measurement,
)

from .support_policy import (
    _ANAPHORIC_ROLE_RE,
    _CARDINAL,
    _COUNT_DECL,
    _COUNT_QUESTION,
    _ENCODING_QUESTION,
    _POLAR_QUESTION_RE,
    _POLICY_MODAL_RE,
    _PRIORITY_QUESTION,
    _bound_anaphoric_policy,
    _cardinality_passage,
    _conditional_priority,
    _location_present,
    _mandatory_encoding,
)

from .support_concepts import (
    _CONCEPT_HOW,
    _DIRECT_DEFINITION,
    _PROCESS_QUESTION,
    _PROCESS_VERBS,
    _PURPOSE_QUESTION,
    _direct_label_definition,
    _explicit_process_passage,
    _explicit_gerund_mechanism,
    _instrumental_explanation,
    _instrumental_subject,
    _labelled_definition,
    _non_circular_causal_explanation,
    definition_focus,
)

from .support_tables import (
    _SYMBOL_MAPPING_QUESTION,
    _TABLE_INTERVAL_QUESTION,
    _TABLE_ROW_QUESTION,
    _symbol_mapping_caption,
    table_row_fact,
)

def _sentence_level_support(
    req: Requirement,
    part: EvidencePassage,
    candidate: HydratedEvidence,
    workspace_id: str | None,
) -> EvidencePassage | None:
    """Bounded single-sentence semantic alignment for explanatory/definition/lookup NL questions."""
    if req.intent not in {"definition", "lookup", "cause", "narrative", "list"}:
        return None
    if _PROCESS_QUESTION.fullmatch(req.text.strip()):
        return _explicit_process_passage(req,part,candidate,workspace_id)
    if _PURPOSE_QUESTION.fullmatch(req.text.strip()) and _labelled_definition(req,part.text,candidate):
        return part
    if req.intent=="cause" and _instrumental_explanation(req,part.text,_instrumental_subject(req)):
        return part
    if _direct_label_definition(req,part,candidate):
        return part
    if candidate.evidence_type not in {EvidenceType.NARRATIVE, EvidenceType.CAPTION}:
        return None
    content_terms = [t for t in req.terms if len(t) >= 3 and t not in _NL_STOP]
    if len(content_terms) < 2:
        return None

    req_entities = tuple(e.casefold() for e in req.entity_constraints)
    req_strict_codes = {m.group(1).casefold() for e in req.entity_constraints for m in _STRICT_CODE_RE.finditer(e)}
    req_neg = any(t in _NEG_WORDS for t in req.terms)
    heading_ctx = " ".join(p.text for p in candidate.passages if p.role == "parent_section").casefold()
    needed = len(content_terms) if len(content_terms) <= 4 else max(4, (len(content_terms) * 4 + 4) // 5)
    compound_terms = [m.group(0).casefold() for m in re.finditer(r"\b[a-z]+-[a-z]+\b", req.text, re.I)]

    for s_start, s_end, sent in _sentence_spans(part.text):
        if _ANAPHORIC_ROLE_RE.match(sent) and _POLICY_MODAL_RE.search(sent):
            # Do not deliver an unbound policy as a complete answer.
            continue
        words = sent.split()
        if len(words) < 6:
            continue
        if _CROSS_REF_RE.search(sent) or _META_DISCUSSION_RE.search(sent):
            continue
        if req.intent == "cause":
            asks_causal = bool(re.search(r"\b(?:why|causes?|caused|reason\s+for)\b", req.text, re.I))
            if asks_causal:
                has_log_event = bool(
                    req_strict_codes
                    and part.citation.block_id.startswith("log-")
                    and part.citation.line_start is not None
                    and part.citation.line_end is not None
                    and part.citation.line_end >= part.citation.line_start
                    and any(re.search(r"(?<!\w)"+re.escape(code)+r"\s*:\s*\S+", part.text.splitlines()[0],re.I) for code in req_strict_codes)
                    and re.search(r"\b[A-Z]{2,}-\d+(?:-\d+)?\s*:\s*\S+", sent)
                    and not re.search(r"\b(?:TBD|unknown|not determined|pending investigation|unavailable)\b", sent,re.I)
                )
                effect_terms = tuple(
                    t for t in content_terms
                    if t not in {"cause", "causes", "caused", "reason"}
                )
                if not has_log_event and not _non_circular_causal_explanation(sent, req.terms, effect_terms=effect_terms):
                    continue
                if _MODAL_OCCUR_RE.search(sent) and not _BACKWARD_CAUSAL_RE.search(sent):
                    continue
            elif _MODAL_OCCUR_RE.search(sent) and not _BACKWARD_CAUSAL_RE.search(sent):
                continue
        sent_low = normalized(sent)
        if compound_terms and not all(ct in sent_low for ct in compound_terms):
            continue
        if req_entities and not all(_entity_present(e, sent_low) for e in req_entities):
            continue
        if req_strict_codes:
            sent_codes = {m.group(1).casefold() for m in _STRICT_CODE_RE.finditer(sent)}
            if sent_codes and not sent_codes <= req_strict_codes:
                continue
        if not all(_qualifier_present(q, sent_low) or (heading_ctx and _qualifier_present(q, heading_ctx)) for q in req.qualifiers):
            continue
        if not req_neg and (_NEG_EXISTENTIAL_RE.search(sent_low) or re.search(r"\b(?:cannot|can't|does not|doesn't|do not|don't|is not|are not|never)\b", sent_low)):
            continue
        matched = sum(1 for t in content_terms if _stem_match(t, sent_low))
        if req.intent == "cause" and matched < needed:
            non_causal_terms = [t for t in content_terms if t not in {"cause", "causes", "caused", "reason"}]
            if non_causal_terms and all(_stem_match(t, sent_low) for t in non_causal_terms):
                matched = needed
        if matched >= needed and req.intent=="cause":
            # A causal request needs an explicit, directional source
            # relation or a single exact event code record, not token overlap.
            # This preserves genuinely bound log and causal facts.
            if asks_causal and (has_log_event or _non_circular_causal_explanation(sent,req.terms,effect_terms=effect_terms)):
                return _subspan_passage(part,s_start,s_end,"primary",workspace_id)
            if _explicit_gerund_mechanism(req,sent):
                return _subspan_passage(part,s_start,s_end,"primary",workspace_id)
        # All remaining lexical coverage is retrieval relevance only.
    return None

def verify_claim(req: Requirement, candidate: HydratedEvidence, workspace_id: str | None = None) -> HydratedEvidence | None:
    """Accept only an exact or bounded typed fact form. Related context is never a free standing claim."""
    if req.planning_reason or req.value_slots:
        return None
    # A literal-only source fragment is independently bound but is not a
    # proposition. Do not pass it into table, numeric, sentence or context
    # inference. Return a single exact source quotation on explicit request.
    if any(p.proof_scope == "literal_only" for p in candidate.passages):
        if not literal_excerpt_request(req) or candidate.evidence_type != EvidenceType.NARRATIVE:
            return None
        for p in candidate.passages:
            if (p.proof_scope == "literal_only" and p.role == "primary"
                    and literal_present(requested_phrase(req), p.text)):
                return candidate.model_copy(update={
                    "pages": (p.citation.page,) if p.citation.page is not None else (),
                    "text": p.text, "citations": (p.citation,), "passages": (p,),
                    "hydrated_from": ("canonical_hit",),
                })
        return None
    if candidate.evidence_type == EvidenceType.TABLE and (
            _TABLE_ROW_QUESTION.fullmatch(req.text.strip()) or _TABLE_INTERVAL_QUESTION.fullmatch(req.text.strip())):
        matched=tuple(p for p in candidate.passages if p.role=="primary" and table_row_fact(req,p) is not None)
        if not matched:
            return None
        return candidate.model_copy(update={"text":"\n".join(p.text for p in matched),
            "pages":tuple(sorted({p.citation.page for p in matched if p.citation.page is not None})),
            "citations":tuple(p.citation for p in matched),"passages":matched})
    phrase = requested_phrase(req)
    target = requested_reference(phrase)
    figure_description = re.fullmatch(
        r"what does (figure|chart)\s+([A-Z]?\d+(?:\.\d+)*[a-z]?)"
        r"(?:\s+(?:in|from)\s+.+?)?\s+(?:illustrate|show|depict)",phrase,re.I)
    operand = measurement(phrase)
    for part in candidate.passages:
        if part.role != "primary":
            continue
        related: tuple[EvidencePassage, ...] = ()
        selected_part = part
        if _SYMBOL_MAPPING_QUESTION.fullmatch(req.text.strip()):
            supports=candidate.evidence_type==EvidenceType.CAPTION and _symbol_mapping_caption(req,part)
        elif figure_description:
            described=("figure",figure_description[2].casefold())
            # Only the already verified caption is used. This does not
            # authorize unverified visual descriptions or inferred trends.
            supports=(candidate.evidence_type == EvidenceType.CAPTION
                      and requested_reference(normalized(part.text))==described
                      and len(re.findall(r"[A-Za-z]{3,}",reference_description(part.text)))>=3
                      and (not re.search(r"\b(?:in|from)\b", figure_description[0],re.I)
                           or bool(req.document_hints)))
        elif operand:
            value = measurement(part.text)
            supports = (candidate.evidence_type == EvidenceType.NARRATIVE
                        and value is not None and value.identity == operand.identity)
        elif target:
            description = reference_description(phrase)
            supports = (
                (
                    candidate.evidence_type == target[0]
                    or (target[0] == "figure" and candidate.evidence_type == EvidenceType.CAPTION)
                )
                and requested_reference(normalized(part.text)) == target
                and (target[0] != "table" or part.grid_verified)
                and (not description or literal_present(description, reference_description(part.text)))
            )
        else:
            # A single canonical log record can explicitly bind an event code
            # and its labelled action across sentence boundaries on the same line.
            action_query = re.fullmatch(
                r"what action is required for ([a-z]{2,}-\d+(?:-\d+)?)\??",
                req.text.strip(), re.I,
            )
            if action_query and part.citation.block_id.startswith("log-"):
                codes = {m.group(1).casefold() for m in _STRICT_CODE_RE.finditer(part.text)}
                action_labels = tuple(re.finditer(r"\bAction:\s*\S", part.text, re.I))
                supports = (
                    part.citation.line_start is not None
                    and part.citation.line_start == part.citation.line_end
                    and codes == {action_query[1].casefold()}
                    and len(action_labels) == 1
                    and re.search(re.escape(action_query[1]) + r"\s*:", part.text[:action_labels[0].start()], re.I) is not None
                )
                if not supports:
                    continue
            else:
                # A literal quotation/lookup can return a literal source span.
                # Finding the question in a FAQ is not proof of its answer.
                direct_literal_request = not (_NL_PREFIX.match(req.text.strip()) or req.shared_entity is not None)
                supports = direct_literal_request and literal_present(phrase, part.text)
            if not supports and not (_NL_PREFIX.match(req.text.strip()) or req.shared_entity is not None):
                for context in candidate.passages:
                    heading = normalized(context.text)
                    sought = normalized(phrase)
                    if (context.role == "parent_section" and context.citation.page == part.citation.page
                            and sought.startswith(heading + " ")
                            and literal_present(sought[len(heading):], part.text)):
                        related = (context,)
                        supports = True
                        break
            if not supports:
                policy_part=_mandatory_encoding(req,part,workspace_id) or _conditional_priority(req,part,workspace_id)
                if policy_part is not None:
                    supports=True
                    selected_part=policy_part
            if not supports and req.intent=="numeric":
                if (count_part := _cardinality_passage(req,part,workspace_id)) is not None:
                    supports=True
                    selected_part=count_part
            if not supports and (_NL_PREFIX.match(req.text.strip()) or req.shared_entity is not None):
                for fact in _extract_facts(part.text):
                    if _match_fact(req, fact):
                        supports = True
                        selected_part = _subspan_passage(part, fact.start, fact.end, "primary", workspace_id)
                        if fact.context_span is not None and workspace_id is not None:
                            ctx = _subspan_passage(part, fact.context_span[0], fact.context_span[1], "parent_section", workspace_id)
                            related = (ctx,)
                        break
            if not supports and (_NL_PREFIX.match(req.text.strip()) or req.shared_entity is not None):
                if (bound_policy := _bound_anaphoric_policy(req, candidate, part, workspace_id)) is not None:
                    related, selected_part = bound_policy
                    supports = True
            if not supports and (_NL_PREFIX.match(req.text.strip()) or req.shared_entity is not None):
                if (sent_part := _sentence_level_support(req, part, candidate, workspace_id)) is not None:
                    supports = True
                    selected_part = sent_part
        if supports:
            if not explicit_question_constraints_match(req.text, "\n".join(p.text for p in (*related, selected_part))):
                continue
            passages = (*related, selected_part)
            return candidate.model_copy(update={
                "pages": (selected_part.citation.page,) if selected_part.citation.page is not None else (),
                "text": "\n".join(p.text for p in passages),
                "citations": tuple(p.citation for p in passages),
                "hydrated_from": ("canonical_hit", "parent_section" if any(p.role == "parent_section" for p in related)
                                  else "adjacent_primary") if related else ("canonical_hit",),
                "passages": passages,
            })
    return None
