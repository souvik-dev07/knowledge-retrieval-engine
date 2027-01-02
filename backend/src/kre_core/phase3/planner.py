"""Deterministic Phase 3 Slice 2 query decomposition over QueryRequirement and TypedQueryPlan."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from src.kre_core.phase2 import QueryRequirement, TypedQueryPlan

from .query_parser import normalize_query_text, parse_exact_references

__all__ = [
    "PlannedRequirement",
    "QueryPlanResult",
    "RouteCapability",
    "StructuredOperationSpec",
    "decompose_query",
]

RouteCapability = Literal[
    "exact_reference",
    "narrative",
    "pdf_table",
    "structured_csv_xlsx",
    "formula",
    "figure",
    "txt_log",
    "unsupported",
    "unresolved",
]

_CMP_RE = re.compile(
    r"^\s*(?:compare|contrast)\s+(?P<left>.+?)\s+(?:with|and|versus|vs\.?)\s*(?P<right>.*?)"
    r"(?:,\s*including\s+(?:their\s+)?(?P<shared>.+))?$",
    re.IGNORECASE,
)
_HOW_CMP_RE = re.compile(
    r"^\s*how\s+(?:do|does)\s+(?P<left>[^,]+?)\s+and\s+(?P<right>[^,]+?)\s+"
    r"(?P<pred>(?:attempt|try|differ|compare|work|reduce|handle|use|achieve|solve|manage|process|compute)\b.+?)(?:\s+differently)?[?.!]*$",
    re.IGNORECASE,
)
_VS_RE = re.compile(r"^\s*(?P<left>.+?)\s+(?:versus|vs\.?)\s*(?P<right>.*?)$", re.IGNORECASE)
_DIFF_RE = re.compile(r"^\s*(?:what is the\s+)?difference between\s+(?P<left>.+?)\s+and\s*(?P<right>.*?)$", re.IGNORECASE)
_STRONG_SPLIT_RE = re.compile(r"\s+(?:plus|as well as)\s+|,\s*including\s+", re.IGNORECASE)
_AND_RE = re.compile(r"\s+and\s+", re.IGNORECASE)
_QUOTE_SPAN_RE = re.compile(r'"[^"]+"|\'[^\']+\'')
_CLAUSE_VERB_RE = re.compile(
    r"^(?:explain|list|compare|show|find|summarize|calculate|compute|count|sum|total|average|avg|min|max|"
    r"give|provide|describe|identify|extract|tell|report|check|verify|what|how|why|when|where|which|who|"
    r"can|does|did|is|are|was|were)\b|\b(?:separately|respectively|versus|vs\.?)\b",
    re.IGNORECASE,
)
_EXPLICIT_REF_RE = re.compile(
    r"\b(?:eq(?:uation)?\.?\s*\(?[0-9]+[a-z]?\)?|table\s+[0-9]+|fig(?:ure)?\.?\s*[0-9]+|"
    r"sec(?:tion)?\.?\s*[0-9]+(?:\.[0-9]+)*|[A-Za-z0-9_\-]+\.(?:pdf|csv|xlsx|xls|txt|log))\b",
    re.IGNORECASE,
)
_NEG_RE = re.compile(r"\b(?:not|no|never|without|except|does not|do not|cannot)\b", re.IGNORECASE)
_UNIT_RE = re.compile(r"\b(USD|INR|EUR|GBP|FLOPs|BLEU|F1|ms|KB|MB|GB|TB|Hz|dB)\b|%", re.IGNORECASE)
_FORMULA_RE = re.compile(r"\b(?:eq(?:uation)?\.?\s*:?\s*\(?(\d+[a-z]?)\)?|formula|exponent|subscript|superscript|softmax|d_model|sqrt)\b", re.IGNORECASE)
_FIGURE_RE = re.compile(r"\b(?:figure|fig\.?|plot|chart|diagram|heatmap|mosaic|panel|image)\b", re.IGNORECASE)
_UNSUP_FORMAT_RE = re.compile(r"\b\S+\.(xlsb|xls|parquet|docx)\b|\b(?:read[- ]only\s+sql|sql\s+query|execute\s+sql|cross[- ]dataset\s+join)\b", re.IGNORECASE)
_JOIN_RE = re.compile(r"\bjoin\s+\S+\s+(?:and|with)\s+\S+(?:\s+on\s+\S+)?", re.IGNORECASE)
_AGG_RE = re.compile(
    r"\b(?P<fn>sum|total|average|avg|mean|percentage|percent|ratio|difference\s+in|count(?:\s+rows)?|how\s+many|min(?:imum)?|lowest|max(?:imum)?|highest)\b"
    r"(?:\s+(?:of|for))?\s*(?P<rest>[^?;]*)",
    re.IGNORECASE,
)
# Precision-guarded tabular triggers that avoid hijacking narrative prose with "number", "increase", or "share".
_STRUCT_COUNT_RE = re.compile(
    r"\bnumber\s+of\s+[A-Za-z][A-Za-z0-9_\s]{1,30}?\s+(?:with|where|having|equal\s+to|in\s+(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_STRUCT_FIELD_LOOKUP_RE = re.compile(
    r"\b(?:what\s+is\s+(?:the\s+)?(?:[A-Za-z]+_[A-Za-z0-9_]+|value)\s+(?:for|in)\s+(?:period|year|month|row|series|code|district)|for\s+(?:period|year)\s+(?:(?:19|20)\d{2}(?:\.\d{2})?))\b",
    re.IGNORECASE,
)
_STRUCT_METRIC_LOOKUP_RE = re.compile(
    r"\b(?:number|amount|value|rate|figure)\s+of\s+[A-Za-z][A-Za-z0-9_\s]{1,40}?\s+(?:in|for|at|from)\s+[A-Z][A-Za-z0-9_\-]*\b",
    re.IGNORECASE,
)
_STRUCT_CALC_RE = re.compile(
    r"\b(?:share\s+of\b.+\b(?:came\s+from|from|of|in)\b|(?:change|increase|decrease|growth)\s+(?:in\s+.+\s+)?(?:from|between)\s+(?:[A-Za-z]+\s+)?(?:19|20)\d{2}\s+(?:to|and)\s+(?:[A-Za-z]+\s+)?(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_FILTER_RE = re.compile(
    r"\b(?:where|with|have|has|having)\s+(?P<col>[A-Za-z0-9_]+)\s*(?P<op>=|==|!=|>=|<=|>|<|is|equals|equal\s+to)\s*(?P<val>'[^']*'|\"[^\"]*\"|[A-Za-z0-9_.\-%]+)",
    re.IGNORECASE,
)
# Explicit numeric equality shorthand after a row-count noun. No bare dates,
# compound clauses or unconstrained counts are inferred from this grammar.
_COUNT_EQ_SHORTHAND_RE = re.compile(
    r"\b(?:with|where|having)\s+(?P<col>[A-Za-z][A-Za-z0-9_]*)\s+(?P<val>-?\d+(?:\.\d+)?)\s*[?.]?\s*$",
    re.IGNORECASE,
)
_GROUP_RE = re.compile(r"\b(?:grouped\s+by|group\s+by|per)\s+(?P<col>[A-Za-z0-9_]+)", re.IGNORECASE)
_EXTREMA_ENTITY_RE = re.compile(
    r"\bwhich\s+(?P<label>[A-Za-z][A-Za-z0-9_ ]{0,28}?)\s+(?:has|had|have|recorded|achieved|shows?|showed|reports?|reported|attains?|attained)\s+(?:the\s+)?(?:highest|lowest|maximum|max|minimum|min|largest|smallest)\b",
    re.IGNORECASE,
)
_SHEET_HINT_RE = re.compile(
    r"\b(?:in|from|on)\s+(?:sheet|tab|table)\s+([A-Za-z0-9_.\-]+)\b"
    r"|\b(?:in|from|on)\s+(sheet\s*\d+|tab\s*\d+)\b"
    r"|\b(?:in|from|on)\s+([A-Za-z0-9_\-]+\.(?:csv|xlsx|xls|pdf))\b",
    re.IGNORECASE,
)
_LEADING_WORD_STOP = frozenset({"original", "the", "a", "an", "their", "its", "of", "in", "on", "for"})


@dataclass(frozen=True)
class StructuredOperationSpec:
    agg_fn: Literal["count_rows", "count_non_null", "sum", "avg", "min", "max"]
    metric_hint: str | None = None
    group_by_hint: str | None = None
    sheet_hint: str | None = None
    filter_hints: tuple[tuple[str, str, str], ...] = ()
    raw_clause: str = ""
    is_metric_lookup: bool = False
    label_hint: str | None = None


@dataclass(frozen=True)
class PlannedRequirement:
    requirement: QueryRequirement
    route_capability: RouteCapability
    entities: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()
    qualifiers: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    structured_spec: StructuredOperationSpec | None = None
    parse_confidence: Literal["complete", "partial", "unresolved"] = "complete"
    unresolved_reason: str = ""


@dataclass(frozen=True)
class QueryPlanResult:
    plan: TypedQueryPlan
    planned_requirements: tuple[PlannedRequirement, ...]
    is_comparison: bool = False
    conjunction_count: int = 0
    missing_operands: tuple[str, ...] = ()
    incomplete_parse: bool = False
    unresolved_reason: str = ""
    source_candidates: tuple[str, ...] = ()
    requires_optional_planner: bool = False


def _normalize_agg_fn(raw: str) -> Literal["count_rows", "sum", "avg", "min", "max"]:
    low = raw.lower().strip()
    if low in {"sum", "total", "percentage", "percent", "ratio"} or low.startswith(("difference", "change")):
        return "sum"
    if low in {"average", "avg", "mean"}:
        return "avg"
    if low.startswith("count") or low == "how many":
        return "count_rows"
    if low in {"min", "minimum", "lowest"}:
        return "min"
    return "max"


def _normalize_filter_op(raw: str) -> str:
    low = re.sub(r"\s+", " ", raw.lower().strip())
    m = {"=": "eq", "==": "eq", "is": "eq", "equals": "eq", "equal to": "eq", "!=": "ne", ">": "gt", ">=": "gte", "<": "lt", "<=": "lte"}
    return m.get(low, "eq")


def _extract_subject_prefix(phrase: str) -> str:
    words = [w for w in phrase.strip().split() if w.lower() not in _LEADING_WORD_STOP]
    return " ".join(words[:-1]) if len(words) >= 2 else (words[0] if words else phrase.strip())


def _extract_source_candidates(query: str, available_sources: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    low = query.lower()
    matched: list[str] = []
    for src in available_sources:
        sid = str(src.get("source_id", ""))
        title = str(src.get("title", ""))
        stem = sid.rsplit("-", 1)[0] if "-" in sid else sid
        if (sid and sid.lower() in low) or (len(stem) >= 4 and stem.lower() in low):
            matched.append(sid)
        elif title and len(title) >= 8 and title.lower() in low:
            matched.append(sid)
    return tuple(dict.fromkeys(matched))


def _extract_structured_spec(clause: str) -> StructuredOperationSpec | None:
    m_agg = _AGG_RE.search(clause)
    m_flt = list(_FILTER_RE.finditer(clause))
    m_grp = _GROUP_RE.search(clause)
    m_cnt = _STRUCT_COUNT_RE.search(clause)
    m_fld = _STRUCT_FIELD_LOOKUP_RE.search(clause)
    m_mlk = _STRUCT_METRIC_LOOKUP_RE.search(clause)
    m_calc = _STRUCT_CALC_RE.search(clause)
    if not m_agg and not m_flt and not m_grp and not m_cnt and not m_fld and not m_mlk and not m_calc:
        return None
    if m_agg:
        agg_fn = _normalize_agg_fn(m_agg.group("fn"))
    elif m_cnt:
        agg_fn = "count_rows"
    elif m_mlk and not m_calc:
        agg_fn = "sum"
    else:
        agg_fn = "sum" if m_calc else "count_rows"
    metric_hint: str | None = None
    if m_agg:
        rest = m_agg.group("rest").strip()
        rest = re.split(r"\b(?:where|with|have|has|having|across|grouped\s+by|group\s+by|per|in|from|on)\b", rest, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,?.")
        if agg_fn == "count_rows":
            rest_clean = re.sub(
                r"\b(?:excluding|without|skipping)\s+(?:the\s+)?(?:header(?:\s+rows?)?|headers|title\s+row|column\s+headers?)\b",
                " ",
                rest,
                flags=re.IGNORECASE,
            )
            rest_clean = re.sub(r"\s+\b(?:are|is|were|was|exist|exists|listed|present)\b\s*$", "", rest_clean, flags=re.IGNORECASE).strip(" ,?.")
            rest_clean = re.sub(r"\s+", " ", rest_clean)
            rest_low = rest_clean.lower()
            if not rest_clean or rest_low in {"rows", "records", "entries"} or re.fullmatch(r"(?:[a-z]+\s+){0,2}(?:rows|records|entries)", rest_low):
                metric_hint = None
            else:
                metric_hint = rest_clean
        elif rest:
            metric_hint = rest
    filters = tuple(
        (m.group("col"), _normalize_filter_op(m.group("op")), m.group("val").strip("'\""))
        for m in m_flt
    )
    if not filters and agg_fn == "count_rows" and (m_cnt or m_agg):
        shorthand = _COUNT_EQ_SHORTHAND_RE.search(clause)
        if shorthand and not re.search(r"\b(?:not|except|excluding|or|and)\b", clause[:shorthand.start()], re.IGNORECASE):
            filters = ((shorthand.group("col"), "eq", shorthand.group("val")),)
    sheet_hint: str | None = None
    m_sh = _SHEET_HINT_RE.search(clause)
    if m_sh:
        cand = (m_sh.group(1) or m_sh.group(2) or m_sh.group(3) or "").strip()
        if cand and cand.lower() not in {"the", "a", "an", "this", "that", "our", "all", "each"} and not cand.isdigit():
            sheet_hint = cand
    m_ext = _EXTREMA_ENTITY_RE.search(clause) if agg_fn in {"min", "max"} else None
    label_hint = m_ext.group("label").strip() if m_ext else None
    return StructuredOperationSpec(
        agg_fn=agg_fn,
        metric_hint=metric_hint,
        group_by_hint=m_grp.group("col") if m_grp else None,
        sheet_hint=sheet_hint,
        filter_hints=filters,
        raw_clause=clause,
        is_metric_lookup=bool(m_mlk and not m_agg and not m_cnt and not m_calc),
        label_hint=label_hint,
    )


def _classify_clause(
    clause: str,
    *,
    req_id: str,
    operation: Literal["lookup", "explain", "compare", "aggregate", "filter", "visual_inspect"],
    available_sources: Sequence[dict[str, Any]],
    explicit_source_ids: tuple[str, ...] | None,
    shared_field: bool = False,
) -> PlannedRequirement:
    quals = tuple(m.group(0).lower() for m in _NEG_RE.finditer(clause))
    units = tuple(dict.fromkeys(m.group(0) for m in _UNIT_RE.finditer(clause)))
    src_cands = explicit_source_ids if explicit_source_ids is not None else _extract_source_candidates(clause, available_sources)
    refs = parse_exact_references(clause, available_sources)

    if _JOIN_RE.search(clause):
        return PlannedRequirement(
            requirement=QueryRequirement(req_id, clause, "cross_dataset_join", "aggregate", tuple(src_cands), ("tabular",)),
            route_capability="unsupported",
            qualifiers=quals,
            units=units,
            parse_confidence="complete",
            unresolved_reason="cross_dataset_join_not_qualified",
        )
    if _UNSUP_FORMAT_RE.search(clause):
        return PlannedRequirement(
            requirement=QueryRequirement(req_id, clause, "unsupported_format_or_op", operation, tuple(src_cands), ()),
            route_capability="unsupported",
            qualifiers=quals,
            units=units,
            parse_confidence="complete",
            unresolved_reason="unsupported_format_or_connector",
        )

    sspec = None if shared_field else _extract_structured_spec(clause)
    if sspec is not None:
        if sspec.is_metric_lookup:
            op_out: Literal["lookup", "aggregate", "filter"] = "lookup"
            req_intent = "structured_metric_lookup"
        else:
            op_out = "aggregate" if _AGG_RE.search(clause) or sspec.group_by_hint else "filter"
            req_intent = f"structured_{sspec.agg_fn}"
        return PlannedRequirement(
            requirement=QueryRequirement(
                req_id,
                clause,
                req_intent,
                op_out,
                tuple(src_cands),
                ("table", "tabular"),
                predicates={"filters": sspec.filter_hints, "group_by": sspec.group_by_hint},
            ),
            route_capability="structured_csv_xlsx",
            metrics=(sspec.metric_hint,) if sspec.metric_hint else (),
            qualifiers=quals,
            units=units,
            structured_spec=sspec,
        )

    if _FORMULA_RE.search(clause) or any(r.ref_kind == "equation_tag" for r in refs):
        return PlannedRequirement(
            requirement=QueryRequirement(req_id, clause, "formula_lookup", "lookup", tuple(src_cands), ("equation",)),
            route_capability="formula",
            qualifiers=quals,
            units=units,
        )
    if _FIGURE_RE.search(clause) or any(r.ref_kind == "figure_number" for r in refs):
        return PlannedRequirement(
            requirement=QueryRequirement(req_id, clause, "figure_lookup", "visual_inspect", tuple(src_cands), ("figure", "caption")),
            route_capability="figure",
            qualifiers=quals,
            units=units,
        )
    if refs:
        return PlannedRequirement(
            requirement=QueryRequirement(req_id, clause, "exact_reference_lookup", "lookup", tuple(src_cands), (refs[0].ref_kind,)),
            route_capability="exact_reference",
            qualifiers=quals,
            units=units,
        )
    return PlannedRequirement(
        requirement=QueryRequirement(req_id, clause, "explain_or_find", operation, tuple(src_cands), ("narrative",)),
        route_capability="narrative",
        qualifiers=quals,
        units=units,
    )


def _norm_phrase(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _known_heading_phrases(km: dict[str, Any], available_sources: Sequence[dict[str, Any]]) -> set[str]:
    phrases: set[str] = set()
    for src in available_sources:
        title = _norm_phrase(str(src.get("title", "")))
        if " " in title and len(title) >= 8:
            phrases.add(title)
    if isinstance(km, dict):
        for raw_p in (km.get("routing_phrases") or {}).keys():
            np = _norm_phrase(str(raw_p))
            if " " in np and len(np) >= 6:
                phrases.add(np)
        for sec in (km.get("sections") or ()):
            if isinstance(sec, dict):
                for h in (sec.get("heading_path") or ()):
                    nh = _norm_phrase(str(h))
                    if " " in nh and len(nh) >= 6:
                        phrases.add(nh)
    return phrases


_LEADING_IMP_RE = re.compile(
    r"^(?:explain|describe|find|list|summarize|show|compare|give|provide|identify|extract|tell|report|check|verify)\b",
    re.IGNORECASE,
)


_COORD_REF_RE = re.compile(
    r"\b(?P<kind>slides?|pages?|tables?|figures?|fig\.?|sections?|sec\.?|eq(?:uation)?s?\.?)\s+"
    r"(?P<n1>\d+(?:\.\d+)*)\s+(?:and|&|vs\.?|versus)\s+(?P<n2>\d+(?:\.\d+)*)"
    r"(?P<tail>(?:\s+(?:of|in|from)\s+[^?,.;!]+)?)",
    re.IGNORECASE,
)


def _singular_ref_noun(noun: str) -> str:
    low = noun.lower().rstrip(".")
    if low == "slides":
        return "slide"
    if low == "pages":
        return "page"
    if low == "tables":
        return "table"
    if low in {"figures", "fig"}:
        return "figure"
    if low in {"sections", "sec"}:
        return "section"
    if low.startswith("eq"):
        return "equation"
    return noun.rstrip("s")


def _expand_coordinated_ref_clauses(norm_q: str) -> list[str] | None:
    """Expand 'slides 7 and 8 of Doc' into two complete self-contained reference clauses."""
    m = _COORD_REF_RE.search(norm_q)
    if not m:
        return None
    noun = _singular_ref_noun(m.group("kind"))
    n1, n2 = m.group("n1"), m.group("n2")
    tail = m.group("tail") or ""
    prefix = norm_q[: m.start()]
    suffix = norm_q[m.end() :]
    return [
        f"{prefix}{noun} {n1}{tail}{suffix}".strip(" ,?."),
        f"{prefix}{noun} {n2}{tail}{suffix}".strip(" ,?."),
    ]


_ANAPHORA_RE = re.compile(
    r"\b(?:the\s+latter|the\s+former|latter\s+(?:article|paper|document|report|source|study)|former\s+(?:article|paper|document|report|source|study))\b",
    re.IGNORECASE,
)


def _should_split_on_and(left: str, right: str, norm_full: str, heading_phrases: set[str]) -> bool:
    """Distinguish genuine multi-part requirements from headings, names, or combined concepts."""
    ls, rs = left.strip(" ,?."), right.strip(" ,?.")
    if not ls or not rs:
        return False
    # Never sever an anaphoric second clause ("the latter article's ...") from its antecedent!
    if _ANAPHORA_RE.search(rs):
        return False
    # Never split inside a coordinated reference list like "slides 7 and 8" or "pages 2 and 4".
    if re.search(r"\b(?:slides?|pages?|tables?|figures?|fig\.?|sections?|sec\.?|eq(?:uation)?s?\.?)\s+\d+(?:\.\d+)*\s*$", ls, re.IGNORECASE) and re.match(r"^\d+(?:\.\d+)*\b", rs):
        return False
    # Never split if a known authorized heading/title/routing phrase spans this conjunction.
    q_norm = _norm_phrase(norm_full)
    boundary_phrase = _norm_phrase(f"{ls.split()[-1]} and {rs.split()[0]}")
    for hp in heading_phrases:
        if " and " not in hp:
            continue
        if (hp in q_norm or q_norm in hp) and boundary_phrase in hp:
            return False
    # Split when both sides hold explicit references or independent clause/structured indicators.
    if _EXPLICIT_REF_RE.search(ls) and _EXPLICIT_REF_RE.search(rs):
        return True
    if _CLAUSE_VERB_RE.search(rs) or _AGG_RE.search(rs):
        return True
    if "," in ls and len(rs.split()) >= 2:
        return True
    # Imperative multi-topic prompt (e.g., "Describe topic A and topic B") when no heading matches.
    if _LEADING_IMP_RE.search(ls) and len(rs.split()) >= 3:
        return True
    # Two multi-word metric/date-qualified halves (e.g., "2025 total income" and "March 2026 X jobs").
    l_has_num = any(any(ch.isdigit() for ch in t) for t in ls.split())
    r_has_num = any(any(ch.isdigit() for ch in t) for t in rs.split())
    if l_has_num and r_has_num and len(ls.split()) >= 3 and len(rs.split()) >= 3:
        return True
    return False


def _split_clauses_smart(norm_q: str, km: dict[str, Any], available_sources: Sequence[dict[str, Any]]) -> tuple[list[str], int]:
    """Split genuine multi-part queries while preserving headings, quotes, entities, and fixed phrases."""
    if _JOIN_RE.search(norm_q):
        return [norm_q], 0
    quote_spans = [(m.start(), m.end()) for m in _QUOTE_SPAN_RE.finditer(norm_q)]
    heading_phrases = _known_heading_phrases(km, available_sources)

    def _in_quote(pos: int) -> bool:
        return any(s <= pos < e for s, e in quote_spans)

    split_ranges: list[tuple[int, int]] = []
    for m in _STRONG_SPLIT_RE.finditer(norm_q):
        if not _in_quote(m.start()):
            split_ranges.append((m.start(), m.end()))
    for m in _AND_RE.finditer(norm_q):
        if _in_quote(m.start()):
            continue
        left = norm_q[: m.start()]
        right = norm_q[m.end() :]
        # Limit lookback/lookahead to surrounding clause boundaries when earlier splits exist.
        prev_end = max((e for _, e in split_ranges if e <= m.start()), default=0)
        if _should_split_on_and(left[prev_end:], right, norm_q, heading_phrases):
            split_ranges.append((m.start(), m.end()))

    if not split_ranges:
        return [norm_q.strip(" ,?.")], 0
    split_ranges.sort()
    clauses: list[str] = []
    cursor = 0
    for s, e in split_ranges:
        seg = norm_q[cursor:s].strip(" ,?.")
        if seg:
            clauses.append(seg)
        cursor = e
    tail = norm_q[cursor:].strip(" ,?.")
    if tail:
        clauses.append(tail)
    return clauses or [norm_q.strip(" ,?.")], max(0, len(clauses) - 1)


def decompose_query(
    query: str,
    *,
    workspace_id: str,
    pinned_generation: str,
    available_sources: Sequence[dict[str, Any]],
    km: dict[str, Any],
    explicit_source_ids: tuple[str, ...] | None = None,
) -> QueryPlanResult:
    """Decompose query into typed requirements without silently dropping clauses or guessing operands."""
    norm_q = normalize_query_text(query)
    if not norm_q:
        empty_plan = TypedQueryPlan(workspace_id, pinned_generation, query, "", (), explicit_source_ids or ())
        return QueryPlanResult(empty_plan, (), incomplete_parse=True, unresolved_reason="empty_query", requires_optional_planner=True)

    src_cands = explicit_source_ids if explicit_source_ids is not None else _extract_source_candidates(norm_q, available_sources)
    missing_ops: list[str] = []
    planned: list[PlannedRequirement] = []
    is_cmp = False
    conj_count = 0

    coord_clauses = _expand_coordinated_ref_clauses(norm_q)
    m_cmp = _CMP_RE.match(norm_q) or _DIFF_RE.match(norm_q) or _VS_RE.match(norm_q)
    m_how = _HOW_CMP_RE.match(norm_q)
    if coord_clauses is not None:
        is_cmp = bool(re.search(r"\b(?:compare|contrast|different|difference|versus|vs\.?)\b", norm_q, re.IGNORECASE))
        conj_count = 1
        for cl in coord_clauses:
            planned.append(_classify_clause(cl, req_id=f"R{len(planned) + 1}", operation="compare" if is_cmp else "lookup", available_sources=available_sources, explicit_source_ids=explicit_source_ids))
    elif m_how is not None:
        is_cmp = True
        conj_count = 1
        pred = m_how.group("pred").strip(" ,?.")
        for side_txt in (m_how.group("left").strip(" ,."), m_how.group("right").strip(" ,.")):
            if side_txt:
                planned.append(_classify_clause(f"{side_txt} {pred}", req_id=f"R{len(planned) + 1}", operation="compare", available_sources=available_sources, explicit_source_ids=explicit_source_ids))
    elif m_cmp:
        is_cmp = True
        left = m_cmp.group("left").strip(" ,.")
        right = m_cmp.group("right").strip(" ,.")
        shared = m_cmp.groupdict().get("shared")
        if left and right and not re.search(r"\bof\b", right, re.IGNORECASE):
            m_attr = re.match(r"^(?P<attr>.+?\bof\s+)(?P<ent>.+)$", left, re.IGNORECASE)
            if m_attr and len(right.split()) <= 4:
                # Distribute shared "<attribute> of" across symmetric comparison operands
                # (e.g. "propulsion method of A and B" -> both carry "propulsion method of").
                right = f"{m_attr.group('attr').strip()} {right}"
        if not left:
            missing_ops.append("missing_left_comparison_operand")
        if not right:
            missing_ops.append("missing_right_comparison_operand")
        if left:
            planned.append(_classify_clause(left, req_id=f"R{len(planned) + 1}", operation="compare", available_sources=available_sources, explicit_source_ids=explicit_source_ids))
        if right:
            planned.append(_classify_clause(right, req_id=f"R{len(planned) + 1}", operation="compare", available_sources=available_sources, explicit_source_ids=explicit_source_ids))
        if shared and shared.strip():
            shared_clean = shared.strip(" ,.?")
            if left:
                l_subj = _extract_subject_prefix(left)
                planned.append(_classify_clause(f"{l_subj} {shared_clean}", req_id=f"R{len(planned) + 1}", operation="explain", available_sources=available_sources, explicit_source_ids=explicit_source_ids, shared_field=True))
            if right:
                r_subj = _extract_subject_prefix(right)
                planned.append(_classify_clause(f"{r_subj} {shared_clean}", req_id=f"R{len(planned) + 1}", operation="explain", available_sources=available_sources, explicit_source_ids=explicit_source_ids, shared_field=True))
    else:
        # Preserve headings, quoted references, fixed phrases, and combined concepts.
        clauses, conj_count = _split_clauses_smart(norm_q, km, available_sources)
        for cl in clauses:
            planned.append(_classify_clause(cl, req_id=f"R{len(planned) + 1}", operation="explain", available_sources=available_sources, explicit_source_ids=explicit_source_ids))

    incomplete = bool(missing_ops) or any(pr.parse_confidence != "complete" for pr in planned)
    req_tuple = tuple(pr.requirement for pr in planned)
    plan = TypedQueryPlan(
        workspace_id=workspace_id,
        pinned_generation=pinned_generation,
        original_query=query,
        normalized_query=norm_q,
        requirements=req_tuple,
        explicit_source_ids=tuple(src_cands),
        requires_query_embedding=False,
        max_llm_calls=0,
        max_tokens=0,
    )
    return QueryPlanResult(
        plan=plan,
        planned_requirements=tuple(planned),
        is_comparison=is_cmp,
        conjunction_count=conj_count,
        missing_operands=tuple(missing_ops),
        incomplete_parse=incomplete,
        unresolved_reason=";".join(missing_ops),
        source_candidates=tuple(src_cands),
        requires_optional_planner=incomplete,
    )
