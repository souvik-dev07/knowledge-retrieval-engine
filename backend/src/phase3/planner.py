"""Deterministic query decomposition and acyclic dependency planning."""

from __future__ import annotations

import re
from collections.abc import Sequence
from uuid import uuid4

from .contracts import QueryPlan, Requirement, RequirementKind

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "both", "by", "compare", "contrast",
    "did", "do", "does", "for", "from", "how", "in", "is", "it", "of", "on", "or",
    "relate", "the", "to", "under", "versus", "vs", "was", "were", "what", "when",
    "where", "which", "who", "why", "with",
})

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.,/%±+-]*")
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
    if any(ch.isdigit() for ch in text) or "table" in low or "figure" in low:
        return "lookup"
    return "narrative"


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
    split = _COMPARE_SPLIT_RE if is_compare else _CLAUSE_SPLIT_RE
    if preserve_structured_operands and not is_compare:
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
        elif re.match(r"^(?:why|how|what|when|where|who|does|did|do|is|are|which|describe|explain)\b", text, re.I):
            reason = "unsupported_inference"
        elif re.match(r"^(?:sum|average|count|calculate|total|aggregate|group by|list all)\b", text, re.I):
            reason = "unsupported_execution"
        elif len(terms) == 1 and not text.startswith(('"', "“")):
            reason = "ambiguous_requirement"
        reqs.append(Requirement(
            id=f"req-{idx}", text=text, offset_start=start, offset_end=cursor,
            kind="unbound" if reason else _classify_kind(text),
            terms=terms, expected_roles=("evidence",), planning_reason=reason,
        ))

    if is_compare:
        reason = "ambiguous_comparison" if len(reqs) != 2 else None
        if any(req.planning_reason == "requirement_budget_exceeded" for req in reqs):
            reason = "requirement_budget_exceeded"
        reqs.append(Requirement(
            id=f"req-{len(reqs) + 1}", text=cleaned, offset_start=0, offset_end=len(cleaned),
            kind="compare", terms=extract_terms(cleaned), expected_roles=("comparison_operand",),
            dependencies=tuple(r.id for r in reqs), planning_reason=reason,
        ))

    topo = validate_dag(reqs)
    return QueryPlan(
        query_id=qid,
        original_query=cleaned,
        hard_document_ids=hard_docs,
        requirements=tuple(reqs),
        topological_order=topo,
    )
