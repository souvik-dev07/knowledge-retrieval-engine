"""Bind a bounded natural language grammar to exact committed source metadata."""

from __future__ import annotations

from .contracts import Requirement

from .structured_contracts import ArithmeticPlan, ColumnPredicate, SortKey, StructuredPlan

from phase2.pipeline import PublicationCommitStore

import re
from time import monotonic

from .structured_executor import StructuredBudget, _to_decimal
from .structured_selector_anchors import SelectorRequest

from .structured_binding_sources import (
    Source,
    _BindingError,
    _column_key,
    _columns,
    _header_aliases,
    _hierarchical_row_lookup,
    _matches_column,
    _name,
    _source_name,
    _unique,
)

Plan = StructuredPlan | ArithmeticPlan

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

def _bind_single(text: str, plan_id: str, sources: tuple[Source, ...], commits: PublicationCommitStore,
                 hard_scoped: bool) -> StructuredPlan | None:
    # Explicit natural-language projection is equivalent to SELECT only when
    # both a named source and a structured WHERE clause are supplied.
    raw = text.strip().rstrip("?")
    # Natural exact lookup: the source table, projected column, and record
    # label must be explicit. A complete scan later proves unique row identity.
    row_lookup = re.fullmatch(
        r"(?:according to|in|from)\s+table\s+([\w.-]+)\s+of\s+([^,]+),\s*"
        r"what is (?:the )?(.+?)\s+for (?:row |record )?(.+)", raw, re.I)
    quantity_lookup = re.fullmatch(
        r"(?:according to|in|from)\s+table\s+([\w.-]+)\s+of\s+([^,]+),\s*"
        r"how many (.+?) does (.+?) have", raw, re.I)
    if row_lookup or quantity_lookup:
        label, source, target, value = (row_lookup or quantity_lookup).groups()
        identity, columns = _columns(f"{source} table {label}", sources, commits, hard_scoped,
                                     explicit_structured=True)
        direct=tuple(c for c in columns if _matches_column(c,target,quantity=quantity_lookup is not None))
        if not direct and quantity_lookup is None:
            hierarchical=_hierarchical_row_lookup(target,value,columns,identity,sources,commits)
            if hierarchical:
                selected,value=hierarchical
            else:
                raise _BindingError("unknown_column")
        else:
            selected=_unique(direct,"unknown_column","ambiguous_column")
        if not columns or not value.strip() or re.search(r"\b(?:and|or)\b",value,re.I):
            raise _BindingError("ambiguous_row_label")
        return StructuredPlan(plan_id=plan_id,operation="select",select_columns=(selected[1],),
            predicates=(ColumnPredicate(column=columns[0][1],op="eq",value=value.strip().strip('"')), ),
            unique_selection=True,**identity)
    lookup = re.fullmatch(r"what (?:is|are) (?:the )?(.+?)\s+(?:in|from)\s+(.+?)\s+where\s+(.+)", raw, re.I)
    if lookup and not _OPERATION.match(lookup[1]):
        raw = f"select {lookup[1]} from {lookup[2]} where {lookup[3]}"
    text = _START.sub("", raw).strip()
    if leading_src := re.match(r"^(?:in|from)\s+([^,]+?),\s*(.+)$", text, re.I):
        src_part, rest_part = leading_src[1].strip(), _START.sub("", leading_src[2].strip()).strip()
        if _OPERATION.match(rest_part) or re.match(r"^group\s+by\b", rest_part, re.I):
            text = f"{rest_part} from {src_part}"
    if schema_q := re.fullmatch(
        r"(?:which|what)\s+(?:columns|fields|headers)(?:\s+(?:are|exist))?\s+(?:in|of|on)\s+(.+)"
        r"|list\s+(?:the\s+)?(?:columns|fields|headers)\s+(?:in|of|on)\s+(.+)",
        text,
        re.I,
    ):
        src_text = (schema_q[1] or schema_q[2]).strip()
        # "Fields" can describe scientific disciplines, professions, or
        # physical fields, not just dataset attributes. Only commit to a
        # structured schema route when there is an authorized source binding
        # or an explicit structured locator. A missing explicit dataset still
        # fails closed instead of being answered from unrelated prose.
        ambiguous_fields = bool(re.match(r"^(?:(?:which|what)\s+|list\s+(?:the\s+)?)fields\b", text, re.I))
        explicit_locator = bool(re.search(r"\b(?:dataset|csv|workbook|spreadsheet|table|sheet)\b|\.(?:csv|xlsx|tsv)\b", src_text, re.I))
        try:
            identity, columns = _columns(src_text, sources, commits, hard_scoped,
                                         explicit_structured=not ambiguous_fields or explicit_locator)
        except _BindingError as exc:
            if ambiguous_fields and not explicit_locator and str(exc) == "explicit_table_required":
                return None
            raise
        if identity is None:
            return None
        return StructuredPlan(
            plan_id=plan_id,
            operation="schema",
            select_columns=tuple(c[1] for c in columns),
            **identity,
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
    if row_count := re.fullmatch(r"(?:row|record) count (?:in|from|of) (.+)", text, re.I):
        text = f"count rows in {row_count[1]}"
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
            (c for c in columns if _matches_column(c,name)),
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
            _, cid, types, *_ = column(match[1])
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

def _source_scoped_table_lookup(requirement, sources, commits, hard_scoped, *, budget, dependencies):
    """Select an exact field/record across the entire bounded authorized scope.

    A candidate header or high-ranked row does not establish uniqueness. Only
    an independently loaded complete canonical grid may bind the selector.
    Explicit source syntax is handled first by the ordinary structured binder.
    """
    match = re.fullmatch(r"what is (?:the )?(.+?)\s+for (?:row |record )?(.+)",
                         requirement.text.strip().rstrip("?"),re.I)
    selector=SelectorRequest.from_requirement(requirement)
    if requirement.section_hint or requirement.planning_reason or (not match and selector is None):
        return None
    target_key=value=None
    if match:
        target,value = match.groups()
        value = " ".join(value.strip().strip('"').split())
        target_key = _column_key(target)
        if not target_key or not value or re.search(r"\b(?:and|or|where)\b",value,re.I):
            return None
    # Preserve direct exact field syntax. For other orders, enumerate only
    # literal field anchors actually present in the question.
    def matching_columns(block):
        headers = (block.model_extra or {}).get("headers") or []
        if not isinstance(headers,(list,tuple)) or any(not isinstance(h,str) for h in headers):
            raise _BindingError("invalid_table_headers")
        columns = tuple((str(n),i,(),a) for i,(n,a) in enumerate(
            zip(headers,_header_aliases(block,headers),strict=True),1))
        if target_key is not None:
            return [c for c in columns if any(_column_key(alias)==target_key for alias in (c[0],*c[3],metric_header_unit(c[0])[0]))]
        return [c for c in columns if c[1]>1 and selector.field_spans(c)]
    from phase2.contracts import CanonicalArtifact
    from .structured_grid import load_verified_pdf_grid, verified_pdf_data_rows, metric_header_unit
    found = []
    known = []
    blocked = []
    missing_schema = False
    partial_selector = False
    # Uniqueness depends on the eligible PDF publications, including ones
    # whose committed map says they have no tables. The delivery fence must
    # revalidate every such dependency, not just the selected source.
    for pointer,doc in sources:
        if pointer.kind != "document":
            continue
        if monotonic() >= budget.deadline:
            raise _BindingError("query_deadline_exceeded")
        dependencies.add(pointer.document_id)
        refs = {ref.id:ref for ref in doc.blocks if ref.type=="table"}
        if not refs:
            continue
        retained = commits.canonical_publication(pointer)
        if retained is None or retained.digest != pointer.canonical_digest or not retained.matches(
                (pointer.document_id,pointer.source_version,pointer.published_version)):
            raise _BindingError("canonical_artifact_unavailable")
        budget.bytes_left -= len(retained.chunked) + len(retained.manifest)
        if budget.bytes_left < 0:
            raise _BindingError("structured_lookup_scan_budget_exceeded")
        artifact = CanonicalArtifact.model_validate_json(retained.chunked)
        if set(refs) != {key for key,blk in artifact.blocks.items() if blk.type=="table"}:
            raise _BindingError("canonical_artifact_unavailable")
        scanned = set()
        for ref_id,ref in refs.items():
            if monotonic() >= budget.deadline:
                raise _BindingError("query_deadline_exceeded")
            block = artifact.blocks.get(ref_id)
            if block is None or block.status != ref.status:
                raise _BindingError("canonical_artifact_unavailable")
            if not (block.model_extra or {}).get("headers"):
                if (block.status == "evidence" and (block.model_extra or {}).get("native_grid_proof") == "physical_cells_and_span_occupancy"):
                    missing_schema = True
                continue
            if not matching_columns(block):
                continue
            # Resolve actual continuations through the existing committed
            # chain, never infer a missing header or flatten a neighboring row.
            root_id = ref_id
            seen = set()
            while previous := (artifact.blocks[root_id].model_extra or {}).get("continues_block_id"):
                previous = str(previous)
                if previous in seen or previous==root_id or previous not in refs:
                    raise _BindingError("incomplete_table_continuation")
                seen.add(root_id)
                root_id = previous
            if root_id in scanned:
                continue
            root = artifact.blocks[root_id]
            selected = matching_columns(root)
            if not selected or (target_key is not None and len(selected)!=1):
                raise _BindingError("ambiguous_column" if selected else "incomplete_table_header_binding")
            if (root.status != "evidence" or (root.model_extra or {}).get("grid_verified") is not True
                    or (root.model_extra or {}).get("table_provenance")!="source_positions"):
                if target_key is not None:raise _BindingError("table_grid_unverified")
                # An unverified matching schema blocks any proposed global
                # table selector, but doesn't establish an unrelated prose
                # question as a table query by its header alone.
                blocked.append("table_grid_unverified");scanned.add(root_id);continue
            # Restrict metadata binding to this already-authorized publication;
            # the grid loader independently validates the exact continuation.
            identity,columns = _columns(f"{pointer.document_id} table {root_id}",((pointer,doc),),
                                         commits,True,explicit_structured=True)
            if not columns or any(c[1]==columns[0][1] for c in selected):
                raise _BindingError("ambiguous_row_label")
            block_ids=(root_id,*identity.get("continuation_block_ids",()))
            for bid in block_ids:
                if (bid not in refs or {c[1] for c in matching_columns(artifact.blocks[bid])}!={c[1] for c in selected}):
                    raise _BindingError("incomplete_table_header_binding")
            scan_rows=sum(len((artifact.blocks[bid].model_extra or {}).get("rows") or []) for bid in block_ids)
            if not scan_rows or scan_rows>budget.rows_left:
                raise _BindingError("structured_lookup_scan_budget_exceeded")
            grid,reason = load_verified_pdf_grid(pointer,retained,block_id=root_id,
                  continuation_block_ids=identity.get("continuation_block_ids",()),
                  max_rows=budget.rows_left,deadline=budget.deadline)
            budget.rows_left -= scan_rows
            if grid is None:
                if target_key is not None:raise _BindingError(reason or "structured_table_unavailable")
                blocked.append(reason or "structured_table_unavailable");scanned.add(root_id);continue
            if any((artifact.blocks[bid].model_extra or {}).get("table_provenance")!="source_positions" for bid in block_ids):
                raise _BindingError("table_grid_unverified")
            data_rows,header_reason=verified_pdf_data_rows(grid,artifact,block_ids)
            if data_rows is None:
                raise _BindingError(header_reason or "native_table_header_source_unverified")
            scanned.add(root_id)
            caption=artifact.blocks.get(str((root.model_extra or {}).get("caption_id","")))
            context=[]
            if caption and caption.type=="caption" and caption.status=="evidence" and caption.content:
                context.append(caption.content)
                if label:=re.match(r"^table\s+[\w.-]+",caption.content,re.I):context.append(label[0].rstrip("."))
            for column in selected:
                column_id=column[1]
                known.append((identity,columns[0][1],column_id,len(data_rows)==len(grid.rows)))
                for row in data_rows:
                    key=row.cells[0]
                    if key.is_null:continue
                    direct=bool(value is not None and key.raw.casefold()==value.casefold())
                    anchored=selector.check(column,key.raw,row_header=columns[0][0],context_labels=context) if selector else "none"
                    if anchored=="partial":partial_selector=True
                    compound = selector.compound_filters(column,row,columns,context_labels=context) if selector else None
                    if not direct and anchored!="complete" and compound is None:continue
                    # A more specific compound binding takes precedence over the
                    # same row's simple binding; competing rows stay ambiguous.
                    filters = compound or ((columns[0][1],key.raw),)
                    found.append((identity,column_id,filters,row.cells[column_id-1].is_null))
    # A known headerless grid cannot establish that another matched row is
    # unique across the entire authorized scope. Explicit narrower scope is
    # still available to the caller; never manufacture missing header roles.
    if missing_schema and found:
        raise _BindingError("native_table_header_role_unverified")
    if blocked and (found or partial_selector or (selector and (selector.table_hint or selector.direct_row_shape))):
        raise _BindingError(blocked[0])
    if len(found)>1:
        raise _BindingError("ambiguous_structured_table_or_row")
    if not found:
        # Preserve the existing named-single-table explicit no-row diagnostic
        # through the typed executor; in a broad unbound prose question no
        # matching record means this implicit table route has no binding.
        if target_key is not None and hard_scoped and len(known)==1 and known[0][3] and _to_decimal(value) is None:
            identity,row_column,column_id,_=known[0]
            filters=((row_column,value),)
        elif partial_selector:
            raise _BindingError("unbound_structured_selector_qualifier")
        elif known and (target_key is not None or (selector and selector.table_hint)):
            # A verified schema was explicitly matched. Falling through to
            # lexical table support could mistake a printed header row for
            # a record, or substitute an unrelated value.
            raise _BindingError("row_label_not_found")
        elif missing_schema and selector and selector.table_hint:
            raise _BindingError("native_table_header_role_unverified")
        else:
            return None
    else:
        identity,column_id,filters,is_null=found[0]
        if is_null:
            raise _BindingError("selected_table_value_null")
    return StructuredPlan(plan_id=requirement.id,operation="select",select_columns=(column_id,),
        predicates=tuple(ColumnPredicate(column=cid,op="eq",value=value) for cid,value in filters),
        unique_selection=True,**identity)

# Preserve established machine-readable public reason codes for failures of
# existing typed contracts. New rejection reasons use a dedicated namespace.
_DATASET_LEGACY_FAILURES = frozenset({
    "ambiguous_column", "mixed_predicate_column_types", "structured_source_unavailable",
})


def bind_dataset_requirement(requirement: Requirement, sources: tuple[Source, ...],
                             *, hard_scoped: bool):
    """Recognize a complete schema-bound dataset computation without PDF routing.

    The caller supplies an already authorized/pinned scope. Ambiguity stops the
    typed requirement rather than rerouting it into a narrative verifier.
    Existing explicit arithmetic/selection grammar remains a separate path.
    """
    if requirement.kind == "compare" or requirement.planning_reason == "requirement_budget_exceeded":
        return None, None
    from .dataset_natural_binding import bind_natural_dataset
    try:
        return bind_natural_dataset(requirement, sources, hard_scoped=hard_scoped), None
    except _BindingError as exc:
        reason = str(exc)
        if reason in _DATASET_LEGACY_FAILURES:
            return None, reason
        if reason.startswith("ambiguous"):
            return None, "ambiguous_structured_dataset:" + reason
        return None, "structured_dataset:" + reason


def is_dataset_binding_failure(reason: str | None) -> bool:
    return bool(reason and (
        reason in _DATASET_LEGACY_FAILURES
        or reason.startswith(("ambiguous_structured_dataset:", "structured_dataset:"))
    ))


def bind_structured_requirement(
    requirement: Requirement, sources: tuple[Source, ...], commits: PublicationCommitStore, *, hard_scoped: bool,
    budget: StructuredBudget | None = None, dependencies: set[str] | None = None,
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
        natural, natural_reason = bind_dataset_requirement(requirement, sources, hard_scoped=hard_scoped)
        if natural is not None or natural_reason:
            return natural, natural_reason
        explicit = _bind_single(requirement.text,requirement.id,sources,commits,hard_scoped)
        if explicit is not None:
            return explicit,None
        return _source_scoped_table_lookup(requirement,sources,commits,hard_scoped,
            budget=budget if budget is not None else StructuredBudget(deadline=monotonic()+8),
            dependencies=dependencies if dependencies is not None else set()),None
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
