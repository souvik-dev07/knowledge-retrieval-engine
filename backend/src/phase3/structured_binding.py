"""Bind a bounded natural language grammar to exact committed source metadata."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import PurePath
import re

from phase2.knowledge_map.contracts import DocumentMap
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer

from .contracts import Requirement
from .structured_contracts import ArithmeticPlan, ColumnPredicate, SortKey, StructuredPlan

Plan = StructuredPlan | ArithmeticPlan
Source = tuple[CommitPointer, DocumentMap]

_AGGREGATES = {"count": "count", "sum": "sum", "total": "sum", "average": "avg", "avg": "avg",
               "minimum": "min", "min": "min", "maximum": "max", "max": "max"}
_START = re.compile(r"^(?:what is the |what's the |calculate (?:the )?|give me the )?", re.I)
_OPERATION = re.compile(r"^(count|sum|total|average|avg|minimum|min|maximum|max|select|list|show)\b\s*(?:of\s+)?", re.I)
_SOURCE = re.compile(r"\s+(?:from|in)\s+", re.I)
_TAIL = re.compile(r"\s+(where|group by|order by|sorted by|sort by)\s+", re.I)
_PREDICATE = re.compile(
    r"^(.+?)\s+(is not null|is null|is not|is|equals|contains|"
    r"at least|at most|greater than|less than|>=|<=|!=|=|>|<)(?:\s+(.*))?$", re.I,
)
_FILTERS = {"is": "eq", "equals": "eq", "=": "eq", "is not": "ne", "!=": "ne",
            "at least": "gte", ">=": "gte", "at most": "lte", "<=": "lte",
            "greater than": "gt", ">": "gt", "less than": "lt", "<": "lt",
            "contains": "contains", "is null": "is_null", "is not null": "is_not_null"}


class _BindingError(ValueError):
    pass


def _name(value: str) -> str:
    return " ".join(re.sub(r"[_-]", " ", value.strip().strip("\042'")).casefold().split())


def _unique(items: Iterable, absent: str, ambiguous: str):
    matches = tuple(items)
    if len(matches) != 1:
        raise _BindingError(ambiguous if matches else absent)
    return matches[0]


def _source_name(value: str) -> str:
    stripped = re.sub(r"^the\s+", "", value.strip(), flags=re.I)
    return _name(re.sub(r"\s+(?:csv\s+dataset|csv|dataset|pdf|workbook)$", "", stripped, flags=re.I))


def _columns(source: str, sources: tuple[Source, ...], commits: PublicationCommitStore, hard_scoped: bool,
             *, explicit_structured: bool = False):
    table = re.search(r"\s+table(?:\s+(.+))?$", source, re.I)
    sheet = re.search(r"\s+sheet\s+(.+)$", source, re.I)
    part = table or sheet
    doc_name = _source_name(source[:part.start()] if part else source)
    matches = tuple(
        (p, d) for p, d in sources if doc_name in {
            _name(p.document_id), _name(PurePath(d.filename).stem), _name(d.filename),
        } or (not doc_name and hard_scoped and len(sources) == 1)
    )
    if not matches and not explicit_structured and not part:
        return None, ()
    pointer, doc = _unique(matches, "structured_source_unavailable", "ambiguous_structured_source")
    if pointer.kind == "dataset" and not table:
        if not doc.dataset or doc.dataset.artifact_id != pointer.dataset_artifact_id:
            raise _BindingError("structured_source_unavailable")
        choice = _unique(
            (s for s in doc.sheets if not sheet or _name(sheet[1]) in {_name(s.name), _name(s.id)}),
            "structured_sheet_unavailable", "ambiguous_structured_sheet",
        )
        return (
            {"source_kind": "dataset", "document_id": pointer.document_id, "sheet_id": choice.id},
            tuple((c.name, c.id, c.types) for c in choice.columns),
        )
    if pointer.kind != "document" or sheet or not table:
        raise _BindingError("explicit_table_required")
    # Block IDs and physical pages are committed locators. A visible table label
    # can only identify a table through its committed caption or label.
    from phase2.contracts import CanonicalArtifact

    retained = commits.canonical_publication(pointer)
    if retained is None or retained.digest != pointer.canonical_digest:
        raise _BindingError("canonical_artifact_unavailable")
    artifact = CanonicalArtifact.model_validate_json(retained.chunked)
    locator = _name(table[1] or "")
    page = re.fullmatch(r"(?:on )?page (\d+)", locator)

    def matches(ref):
        block = artifact.blocks.get(ref.id)
        if ref.type != "table" or ref.status != "evidence" or block is None or block.status != "evidence":
            return False
        if page:
            return ref.page == int(page[1])
        extra = block.model_extra or {}
        if locator == _name(ref.id) or locator == _name(str(extra.get("table_number", ""))):
            return True
        caption = artifact.blocks.get(str(extra.get("caption_id", "")))
        label = re.match(r"^table\s+([\w.-]+)", caption.content or "", re.I) if caption and caption.status == "evidence" else None
        return bool(label and locator == _name(label[1].rstrip(".")))

    ref = _unique(filter(matches, doc.blocks), "structured_table_unavailable", "ambiguous_structured_table")
    block = artifact.blocks[ref.id]
    headers = (block.model_extra or {}).get("headers") or ()
    chain: list[str] = []
    previous = ref.id
    while True:
        next_ids = [
            edge.source.id for edge in doc.edges
            if edge.kind == "continues_block_id" and edge.strength == "explicit" and edge.target.id == previous
            and edge.source.kind in {"block", "evidence"} and edge.target.kind in {"block", "evidence"}
        ]
        if not next_ids:
            break
        if len(next_ids) != 1 or next_ids[0] in {ref.id, *chain}:
            raise _BindingError("ambiguous_table_continuation")
        previous = next_ids[0]
        chain.append(previous)
    return (
        {"source_kind": "pdf_table", "document_id": pointer.document_id, "block_id": ref.id,
         "continuation_block_ids": tuple(chain)},
        tuple((str(name), idx, ()) for idx, name in enumerate(headers, 1)),
    )


def _bind_single(text: str, plan_id: str, sources: tuple[Source, ...], commits: PublicationCommitStore,
                 hard_scoped: bool) -> StructuredPlan | None:
    text = _START.sub("", text.strip().rstrip("?")).strip()
    if leading_src := re.match(r"^(?:in|from)\s+([^,]+?),\s*(.+)$", text, re.I):
        src_part, rest_part = leading_src[1].strip(), _START.sub("", leading_src[2].strip()).strip()
        if re.match(r"^(?:group\s+by\b|" + _OPERATION.pattern[1:] + ")", rest_part, re.I):
            text = f"{rest_part} from {src_part}"
    if schema_q := re.fullmatch(
        r"(?:which|what)\s+(?:columns|fields|headers)(?:\s+(?:are|exist))?\s+(?:in|of|on)\s+(.+)"
        r"|list\s+(?:the\s+)?(?:columns|fields|headers)\s+(?:in|of|on)\s+(.+)",
        text,
        re.I,
    ):
        src_text = (schema_q[1] or schema_q[2]).strip()
        identity, columns = _columns(src_text, sources, commits, hard_scoped, explicit_structured=True)
        if identity is None:
            return None
        return StructuredPlan(
            plan_id=plan_id,
            operation="schema",
            select_columns=tuple(c[1] for c in columns),
            **identity,
        )
    # Schema-aware keyword lookup: "<dataset_id> <col1> <col2> ..." dynamically matched
    # strictly against committed dataset metadata (zero dataset-name hardcoding).
    # Requires a UNIQUE (document, sheet) match; never silently picks the first matching sheet.
    norm_text = _name(text)
    schema_matches: list[tuple[CommitPointer, Any]] = []
    for pointer, doc in sources:
        if pointer.kind != "dataset" or not doc.dataset or doc.dataset.artifact_id != pointer.dataset_artifact_id:
            continue
        aliases = {_name(pointer.document_id), _name(PurePath(doc.filename).stem), _name(doc.filename)}
        matched_alias = next(
            (a for a in sorted(aliases, key=len, reverse=True) if a and (norm_text == a or norm_text.startswith(a + " "))),
            None,
        )
        if matched_alias is None:
            continue
        rem = norm_text[len(matched_alias):].strip()
        if not rem:
            continue
        for sheet in doc.sheets:
            col_names = sorted(((_name(c.name), c.id) for c in sheet.columns if _name(c.name)), key=lambda x: len(x[0]), reverse=True)
            left = rem
            matched_ids: list[int] = []
            for cname, cid in col_names:
                pat = rf"(?<!\w){re.escape(cname)}(?!\w)"
                if re.search(pat, left):
                    matched_ids.append(cid)
                    left = re.sub(pat, " ", left)
            if len(matched_ids) >= 2 and not re.sub(r"[,;\s]+", "", left):
                schema_matches.append((pointer, sheet))
    if len(schema_matches) > 1:
        distinct_docs = {p.document_id for p, _ in schema_matches}
        raise _BindingError("ambiguous_structured_source" if len(distinct_docs) > 1 else "ambiguous_structured_sheet")
    if len(schema_matches) == 1:
        pointer, sheet = schema_matches[0]
        return StructuredPlan(
            plan_id=plan_id,
            operation="schema",
            source_kind="dataset",
            document_id=pointer.document_id,
            sheet_id=sheet.id,
            select_columns=tuple(c.id for c in sheet.columns),
        )
    if gb := re.match(r"^group\s+by\s+(.+?)\s+(count|sum|total)\b(?:\s+(?:of\s+)?(.*))?$", text, re.I):
        agg_kw = gb[2]
        gb_cols = gb[1].strip()
        rest_gb = (gb[3] or "").strip()
        if not rest_gb or re.match(r"^(?:from|in)\s+", rest_gb, re.I):
            rest_gb = f"rows {rest_gb}".strip()
        text = f"{agg_kw} {rest_gb} group by {gb_cols}"
    count_question = re.fullmatch(r"how many (?:data )?(rows|records) (?:are there |are )?(in|from) (.+)", text, re.I)
    if count_question:
        text = f"count {count_question[1]} {count_question[2]} {count_question[3]}"
    elif nl_count := re.fullmatch(
        r"(?:the )?(?:(?:total )?(?:number|count) of (?:data )?(?:rows|records)|(?:total )?(?:row|record) count)\s+(in|from|of)\s+(.+)",
        text,
        re.I,
    ):
        conn = "from" if nl_count[1].casefold() == "of" else nl_count[1]
        text = f"count rows {conn} {nl_count[2]}"
    operation = _OPERATION.match(text)
    if not operation:
        return None
    keyword = operation[1].casefold()
    body = text[operation.end():]
    if not _SOURCE.search(body) and keyword in {"show", "list"}:
        return None
    # Keep the source connector for COUNT(*) when there is no explicit target.
    if re.match(r"^(?:from|in)\s", body, re.I):
        body = "* " + body
    target, *rest = _SOURCE.split(body, maxsplit=1)
    if not rest and keyword == "count" and _source_name(target) not in {"rows", "records", "*"}:
        target, rest = "rows", [target]
    segments = _TAIL.split(rest[0] if rest else "")
    explicit_structured = (
        keyword in {"select", "count"}
        or bool(re.search(r"\s+from\s+", body, re.I))
        or bool(_TAIL.search(rest[0] if rest else ""))
    )
    identity, columns = _columns(segments[0], sources, commits, hard_scoped, explicit_structured=explicit_structured)
    if identity is None:
        return None

    def column(name: str):
        return _unique(
            (c for c in columns if _name(name) == _name(c[0]) or str(c[1]) == name.strip()),
            "unknown_column", "ambiguous_column",
        )

    options: dict = {}
    tails: dict = {}
    for key, value in zip(segments[1::2], segments[2::2], strict=True):
        key = key.casefold()
        if key in tails:
            raise _BindingError("ambiguous_structured_clause")
        tails[key] = value.strip()

    op = _AGGREGATES.get(keyword, "select")
    if op == "select" and target.strip().casefold() not in {"*", "all", "rows"}:
        options["select_columns"] = tuple(column(name)[1] for name in target.split(","))
    if op != "select" and not (op == "count" and target.strip().casefold() in {"*", "rows", "records", ""}):
        options["target_column"] = column(target)[1]
    if "group by" in tails:
        if op not in {"count", "sum"} or (op == "count" and "target_column" in options):
            raise _BindingError("unsupported_group_operation")
        op = "group_by"
        options["group_by_columns"] = tuple(column(name)[1] for name in tails["group by"].split(","))
    order_clause = tails.get("order by") or tails.get("sorted by") or tails.get("sort by")
    if order_clause:
        if op != "select":
            raise _BindingError("unsupported_structured_sort")
        keys = []
        for key in order_clause.split(","):
            match = re.fullmatch(r"(.*?)(?:\s+(asc|desc|ascending|descending))?", key.strip(), re.I)
            keys.append(SortKey(column=column(match[1])[1], order="desc" if (match[2] or "").lower().startswith("desc") else "asc"))
        options["sort_keys"] = tuple(keys)
    if "where" in tails:
        predicates = []
        for clause in re.split(r"\s+and\s+(?=(?:[^\042']|\042[^\042]*\042|'[^']*')*$)", tails["where"], flags=re.I):
            match = _PREDICATE.fullmatch(clause)
            if not match:
                raise _BindingError("unsupported_structured_predicate")
            _, cid, types = column(match[1])
            token = match[3]
            pred_op = _FILTERS[match[2].casefold()]
            if token:
                if token[0] in {"\042", "'"}:
                    if len(token) < 2 or token[-1] != token[0] or token[0] in token[1:-1]:
                        raise _BindingError("ambiguous_predicate_value")
                    token = token[1:-1]
                elif re.search(r"\b(?:or|and)\b|[<>=]", token, re.I):
                    raise _BindingError("ambiguous_predicate_value")
                if "boolean" in types and token.casefold() in {"true", "false"}:
                    token = token.casefold() == "true"
            predicates.append(ColumnPredicate(column=cid, op=pred_op, value=token))
        options["predicates"] = tuple(predicates)
    return StructuredPlan(plan_id=plan_id, operation=op, **identity, **options)


def bind_structured_requirement(
    requirement: Requirement, sources: tuple[Source, ...], commits: PublicationCommitStore, *, hard_scoped: bool,
) -> tuple[Plan | None, str | None]:
    if requirement.kind == "compare" or requirement.planning_reason == "requirement_budget_exceeded":
        return None, None
    text = _START.sub("", requirement.text.strip().rstrip("?")).strip()
    try:
        for pattern, op, strict_arith in (
            (r"(?:the )?(?:difference between|delta between) (.+?) (?:minus|and) (.+)", "delta", True),
            (r"(.+?)\s+minus\s+(.+)", "delta", False),
            (r"(?:the )?ratio of (.+?) (?:divided by|to) (.+)", "ratio", True),
            (r"(.+?)\s+divided by\s+(.+)", "ratio", False),
            (r"(?:the )?(?:percentage|percent) change from (.+?) to (.+)", "pct_change", True),
        ):
            if match := re.fullmatch(pattern, text, re.I):
                if not strict_arith and re.search(r"\bplus\s+or\s+minus\b", text, re.I):
                    continue
                left_text, right_text = match.groups()
                if op == "pct_change":
                    left_text, right_text = right_text, left_text
                left = _bind_single(left_text, f"{requirement.id}:left", sources, commits, hard_scoped)
                right = _bind_single(right_text, f"{requirement.id}:right", sources, commits, hard_scoped)
                if left is None or right is None or any(
                    plan.operation not in {"count", "sum", "avg", "min", "max"} for plan in (left, right)
                ):
                    if not strict_arith:
                        continue
                    return None, "ambiguous_arithmetic_operands"
                return ArithmeticPlan(plan_id=requirement.id, op=op, left=left, right=right), None
        return _bind_single(text, requirement.id, sources, commits, hard_scoped), None
    except _BindingError as exc:
        return None, str(exc)


def match_supplied_plan(bound: Plan, supplied: Plan) -> Plan | None:
    """Treat a caller plan as an assertion. Only paging and tighter limits are overrides."""
    if type(bound) is not type(supplied):
        return None
    if isinstance(bound, ArithmeticPlan) and isinstance(supplied, ArithmeticPlan):
        left, right = match_supplied_plan(bound.left, supplied.left), match_supplied_plan(bound.right, supplied.right)
        if bound.op != supplied.op or not isinstance(left, StructuredPlan) or not isinstance(right, StructuredPlan):
            return None
        return bound.model_copy(update={"left": left, "right": right, "display_scale": supplied.display_scale})
    assert isinstance(bound, StructuredPlan) and isinstance(supplied, StructuredPlan)
    controls = {"limit", "cursor", "max_scanned_rows", "max_groups", "max_working_bytes", "display_scale"}
    if bound.model_dump(exclude=controls | {"plan_id"}) != supplied.model_dump(exclude=controls | {"plan_id"}):
        return None
    return bound.model_copy(update={key: getattr(supplied, key) for key in controls})
