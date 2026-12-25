"""Deterministic query decomposition and acyclic dependency planning."""

from __future__ import annotations

import re
from collections.abc import Sequence
from uuid import uuid4

from .contracts import QueryPlan, Requirement, RequirementIntent, RequirementKind

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "both", "by", "can", "compare", "contrast",
    "could", "describe", "did", "do", "does", "explain", "for", "from", "give",
    "how", "in", "is", "it", "many", "mention", "much", "next", "of", "on", "or",
    "relate", "say", "should", "tell", "that", "the", "this", "to",
    "under", "versus", "vs", "was", "were", "what", "when", "where", "which", "who",
    "why", "with", "would",
})

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.,/%±+-]*")
_STRICT_ID_RE = re.compile(
    r"\b(?:[A-Z]{2,}[_-][A-Z0-9_-]+|[A-Z]{2,}[0-9]+[A-Za-z0-9-]*|[A-Za-z]+\d+[A-Za-z0-9._-]*|\d+\.\d+|\d+(?:[.,]\d+)?%)\b"
)
_PROPER_PHRASE_RE = re.compile(
    r"\b([A-Z][a-z0-9]+(?:-[A-Z][a-z0-9]+)*(?:\s+[A-Z][a-z0-9]+(?:-[A-Z][a-z0-9]+)*)+)\b"
)
_NEGATION_RE = re.compile(r"\b(?:not|never|no|without|neither|nor|cannot|can't|don't|doesn't|isn't)\b", re.I)
_QUALIFIER_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:default|production|staging|local|indoor|inside|outdoor|outside|united states|"
    r"pretrained|instruct|chat|single|married|jointly|separately|longer run|(?:19|20)\d{2})(?![A-Za-z0-9_-])",
    re.I,
)
_ANAPHORA_RE = re.compile(r"\b(?:it|its|they|their|them|the\s+(?:operator|service|system|model|document|report))\b", re.I)
_COMPARE_SPLIT_RE = re.compile(r"\s+(?:vs\.?|versus)\s+|(?:\s+with\s+|\s+and\s+)", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"\s*;\s*|\s+and\s+(?=how\b|what\b|which\b|compare\b|find\b|show\b|quote\b|does\b|why\b|describe\b|explain\b|count\b|sum\b|average\b|calculate\b|list\b)", re.IGNORECASE)


def extract_terms(text: str) -> tuple[str, ...]:
    """Extract normalized substantive terms while preserving numbers and identifiers."""
    seen: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        tok = raw.strip(".,;:")
        if not tok:
            continue
        low = tok.casefold()
        if low in _STOPWORDS and not any(ch.isdigit() for ch in tok):
            continue
        if low not in seen:
            seen.append(low)
    return tuple(seen)



def can_discover(requirement: Requirement) -> bool:
    """A limit on answer verification does not disable lexical discovery."""
    return (requirement.kind != "compare" and bool(requirement.terms)
            and requirement.planning_reason != "requirement_budget_exceeded")


def validate_dag(requirements: Sequence[Requirement]) -> tuple[str, ...]:
    """Validate topological order over requirement dependencies and reject cycles."""
    by_id = {req.id: req for req in requirements}
    state: dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=done
    order: list[str] = []

    def visit(rid: str) -> None:
        st = state.get(rid, 0)
        if st == 1:
            raise ValueError(f"Cyclic requirement dependency detected at {rid}")
        if st == 2:
            return
        state[rid] = 1
        req = by_id[rid]
        for dep in req.dependencies:
            if dep not in by_id:
                raise ValueError(f"Unknown requirement dependency {dep!r} on {rid}")
            visit(dep)
        state[rid] = 2
        order.append(rid)

    for req in requirements:
        visit(req.id)
    return tuple(order)


def _classify_kind(text: str) -> RequirementKind:
    low = text.casefold()
    # Digits in model names or descriptive quantities do not make causal
    # questions exact lookups. Preserve explicit identifiers and references.
    if (
        _classify_intent(text) == "cause"
        and not _STRICT_ID_RE.search(text)
        and not re.search(r'["“”]', text)
        and "table" not in low and "figure" not in low
    ):
        return "narrative"
    if any(ch.isdigit() for ch in text) or "table" in low or "figure" in low:
        return "lookup"
    return "narrative"


def _classify_intent(text: str) -> RequirementIntent:
    low = text.casefold().strip()
    if re.search(r"\b(?:what should|do next|recovery action|recommended action|how to)\b", low):
        return "action"
    if re.match(r"^(?:why\b|what happened\b|what causes?\b|what caused\b|how does\b)", low):
        return "cause"
    # A metric word in the named subject does not make a location, person,
    # or purpose question a request for a number.
    if re.match(r"^(?:(?:at|in|on|under|from|by|for|with)\s+)?(?:who|where|when)\b", low):
        return "lookup"
    if re.match(r"^what (?:is|are) (?:the )?(?:purpose|role|function|meaning|definition|(?:operating )?principle)\s+of\b", low):
        return "definition"
    if re.match(r"^(?:how many|how much)\b", low) or re.search(
        r"\b(?:timeout|rate|percent|percentage|level|concentration|median|average|count|total|score)\b", low
    ):
        return "numeric"
    if re.match(r"^(?:what is|what are|define|describe|explain)\b", low):
        return "definition"
    if re.match(r"^(?:list|which)\b", low):
        return "list"
    return "lookup"


def _single_named_subject(text: str) -> str | None:
    """A one-word proper subject in an explicit question is not automatically ambiguous."""
    m=re.fullmatch(r"(?i:who|what|where)\s+(?i:is|was|are|were)\s+([A-Z][\w'’-]{2,})[?.]?",text.strip())
    return m[1] if m else None


def _extract_entities(text: str) -> tuple[str, ...]:
    found: list[str] = []
    if subject := _single_named_subject(text):
        found.append(subject)
    for m in _STRICT_ID_RE.finditer(text):
        val = m.group(0).strip(".,;:")
        if val and val not in found:
            found.append(val)
    for m in _PROPER_PHRASE_RE.finditer(text):
        val = m.group(1).strip()
        # Skip sentence-initial question words like "What", "How", "Under"
        first = val.split()[0].casefold()
        if first in _STOPWORDS:
            val = " ".join(val.split()[1:])
        if val and len(val.split()) >= 2 and val not in found:
            found.append(val)
    return tuple(found)


def _extract_qualifiers(text: str) -> tuple[str, ...]:
    quals: list[str] = []
    for m in _QUALIFIER_RE.finditer(text):
        val = m.group(0).casefold()
        if val not in quals:
            quals.append(val)
    for m in _NEGATION_RE.finditer(text):
        val = m.group(0).casefold()
        if val not in quals:
            quals.append(val)
    return tuple(quals)


def decompose_query(
    query: str,
    *,
    hard_document_ids: Sequence[str] = (),
    max_requirements: int = 6,
    query_id: str | None = None,
    preserve_structured_operands: bool = False,
) -> QueryPlan:
    """Deterministically decompose a query into bounded, dependency-ordered requirements."""
    cleaned = query.strip()
    qid = query_id or uuid4().hex
    hard_docs = tuple(dict.fromkeys(d.strip() for d in hard_document_ids if d.strip()))

    low = cleaned.casefold()
    is_compare = low.startswith("compare ") or bool(re.search(r"\s+(?:vs\.?|versus)\s+", low))
    body = cleaned[8:].strip() if low.startswith("compare ") else cleaned
    # The grounded/structured entry point distinguishes a request for two
    # observations from arithmetic. Keep the subject and qualifiers in one
    # requirement instead of making the right operand a context-free query.
    value_slots = ()
    if preserve_structured_operands:
        calculation = bool(re.search(r"\b(?:calculate|subtract|difference|delta|ratio|percent(?:age)? change)\b", low))
        if not calculation:
            if low.startswith("compare "):
                sides = re.split(r"\s+(?:with|and|against|versus|vs\.?)\s+", body, maxsplit=1, flags=re.I)
            else:
                sides = re.split(r"\s+(?:versus|vs\.?)\s+", cleaned, maxsplit=1, flags=re.I)
                if len(sides) == 1 and "range" in extract_terms(cleaned):
                    range_parts = re.split(r"\bbetween\s+", cleaned, maxsplit=1, flags=re.I)
                    if len(range_parts) == 2:
                        sides = re.split(r"\s+and\s+", range_parts[1], maxsplit=1, flags=re.I)
            if len(sides) == 2 and all(side.strip(" ?.,") for side in sides):
                left = re.split(r"\b(?:among|between|for|amongst)\s+", sides[0], flags=re.I)[-1]
                value_slots = (left.strip(" ?.,") or sides[0].strip(" ?.,"), sides[1].strip(" ?.,"))
                is_compare, body = False, cleaned
    split = _COMPARE_SPLIT_RE if is_compare else _CLAUSE_SPLIT_RE
    if value_slots:
        parts = [cleaned]
    elif preserve_structured_operands and not is_compare:
        parts = []
        for clause in body.split(";"):
            clause = re.sub(r"^\s*and\s+", "", clause, flags=re.I)
            arithmetic = re.match(
                r"\s*(?:(?:what is|calculate)\s+)?(?:the\s+)?(?:difference|delta|ratio|percent(?:age)? change)\b",
                clause, re.I,
            )
            parts.extend([clause] if arithmetic else split.split(clause))
    else:
        parts = split.split(body)
    parts = [part.strip(" ,;.") for part in parts if part.strip(" ,;.")] or [body]
    cursor = len(cleaned) - len(body)
    reqs: list[Requirement] = []
    slots = max_requirements - (1 if is_compare else 0)
    for idx, text in enumerate(parts, 1):
        start = cleaned.index(text, cursor)
        cursor = start + len(text)
        terms = extract_terms(text)
        reason = None
        if idx > slots:
            reason = "requirement_budget_exceeded"
        elif (not terms or re.search(r"\bor\s+(?:find|quote|show|what|which|how|compare)\b", text, re.I)):
            reason = "ambiguous_requirement"
        elif re.match(r"^(?:sum|average|count|calculate|total|aggregate|group by|list all)\b", text, re.I):
            reason = "unsupported_execution"
        elif len(terms) == 1 and not text.startswith(('"', "“")) and _single_named_subject(text) is None:
            reason = "ambiguous_requirement"
        entities = _extract_entities(text)
        qualifiers = _extract_qualifiers(text)
        intent: RequirementIntent = "comparison" if (is_compare or value_slots) else _classify_intent(text)
        reqs.append(Requirement(
            id=f"req-{idx}", text=text, offset_start=start, offset_end=cursor,
            kind="unbound" if reason else _classify_kind(text),
            terms=terms, expected_roles=("evidence",), planning_reason=reason,
            intent=intent, entity_constraints=entities,
            requested_predicate=" ".join(terms), qualifiers=qualifiers, value_slots=value_slots,
        ))

    # Propagate an unambiguous shared entity across compound clauses only when the follow-up
    # has no entity constraints of its own and contains an anaphoric or implicit subject.
    if not is_compare and len(reqs) > 1:
        anchor_entities = [e for r in reqs for e in r.entity_constraints]
        unique_anchors = tuple(dict.fromkeys(anchor_entities))
        if len(unique_anchors) == 1:
            shared = unique_anchors[0]
            updated: list[Requirement] = []
            for r in reqs:
                if not r.entity_constraints and (_ANAPHORA_RE.search(r.text) or r.intent == "action"):
                    new_reason = None if r.planning_reason == "ambiguous_requirement" else r.planning_reason
                    updated.append(r.model_copy(update={
                        "kind": "unbound" if new_reason else _classify_kind(f"{r.text} {shared}"),
                        "planning_reason": new_reason,
                        "entity_constraints": (shared,),
                        "shared_entity": shared,
                        "terms": tuple(dict.fromkeys((*r.terms, shared.casefold()))),
                    }))
                else:
                    updated.append(r)
            reqs = updated

    if is_compare:
        reason = "ambiguous_comparison" if len(reqs) != 2 else None
        if any(req.planning_reason == "requirement_budget_exceeded" for req in reqs):
            reason = "requirement_budget_exceeded"
        reqs.append(Requirement(
            id=f"req-{len(reqs) + 1}", text=cleaned, offset_start=0, offset_end=len(cleaned),
            kind="compare", terms=extract_terms(cleaned), expected_roles=("comparison_operand",),
            dependencies=tuple(r.id for r in reqs), planning_reason=reason,
            intent="comparison", entity_constraints=_extract_entities(cleaned),
            requested_predicate=" ".join(extract_terms(cleaned)), qualifiers=_extract_qualifiers(cleaned),
        ))

    topo = validate_dag(reqs)
    return QueryPlan(
        query_id=qid,
        original_query=cleaned,
        hard_document_ids=hard_docs,
        requirements=tuple(reqs),
        topological_order=topo,
    )
