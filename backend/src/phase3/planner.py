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
_CLAUSE_SPLIT_RE = re.compile(r"\s*;\s*|\s+and\s+(?=[A-Z]|how\b|what\b|which\b|compare\b)", re.IGNORECASE)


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
) -> QueryPlan:
    """Deterministically decompose a query into bounded, dependency-ordered requirements."""
    cleaned = query.strip()
    qid = query_id or uuid4().hex
    hard_docs = tuple(dict.fromkeys(d.strip() for d in hard_document_ids if d.strip()))

    spans: list[tuple[str, int, int]] = []
    low = cleaned.casefold()
    is_compare = low.startswith("compare ") or " vs " in low or " versus " in low or " compare " in low

    if is_compare:
        body = cleaned[8:].strip() if low.startswith("compare ") else cleaned
        base_offset = len(cleaned) - len(body)
        parts = [p.strip(" ,;.") for p in _COMPARE_SPLIT_RE.split(body) if p.strip(" ,;.")]
        if len(parts) >= 2:
            cursor = base_offset
            for part in parts[: max(1, max_requirements - 1)]:
                idx = cleaned.find(part, cursor)
                if idx < 0:
                    idx = cursor
                spans.append((part, idx, idx + len(part)))
                cursor = idx + len(part)
    else:
        parts = [p.strip(" ,;.") for p in _CLAUSE_SPLIT_RE.split(cleaned) if p.strip(" ,;.")]
        if len(parts) >= 2 and all(len(extract_terms(p)) >= 2 for p in parts):
            cursor = 0
            for part in parts[:max_requirements]:
                idx = cleaned.find(part, cursor)
                if idx < 0:
                    idx = cursor
                spans.append((part, idx, idx + len(part)))
                cursor = idx + len(part)

    if not spans:
        spans = [(cleaned, 0, len(cleaned))]

    reqs: list[Requirement] = []
    for idx, (text, start, end) in enumerate(spans[:max_requirements], start=1):
        terms = extract_terms(text)
        reqs.append(
            Requirement(
                id=f"req-{idx}",
                text=text,
                offset_start=start,
                offset_end=end,
                kind=_classify_kind(text),
                terms=terms if terms else (text.casefold(),),
                expected_roles=("evidence",),
            )
        )

    if is_compare and len(reqs) >= 2 and len(reqs) < max_requirements:
        dep_ids = tuple(r.id for r in reqs)
        reqs.append(
            Requirement(
                id=f"req-{len(reqs) + 1}",
                text=cleaned,
                offset_start=0,
                offset_end=len(cleaned),
                kind="compare",
                terms=extract_terms(cleaned),
                expected_roles=("comparison_operand",),
                dependencies=dep_ids,
            )
        )

    topo = validate_dag(reqs)
    return QueryPlan(
        query_id=qid,
        original_query=cleaned,
        hard_document_ids=hard_docs,
        requirements=tuple(reqs),
        topological_order=topo,
    )
