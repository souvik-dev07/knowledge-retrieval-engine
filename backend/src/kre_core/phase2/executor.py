"""Restricted deterministic executor over registered TabularDataset instances (no eval/SQL/shell)."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Literal, Sequence

from .structured import ColumnDescriptor, ColumnType, StructuredRecord, TabularDataset

__all__ = [
    "ALLOWED_AGG_FNS",
    "ALLOWED_DERIVED_OPS",
    "ALLOWED_PRED_OPS",
    "ALLOWED_ZERO_DENOM_POLICIES",
    "AggregateSpec",
    "BOOL_OPS",
    "COMPARISON_OPS",
    "DerivedMetricSpec",
    "ExecutionResult",
    "LLM_ALLOWED_PLAN_FIELDS",
    "LLM_RESTRICTED_EXECUTOR_FIELDS",
    "NULL_OPS",
    "PredicateNode",
    "StructuredPlan",
    "execute_structured_plan",
    "validate_predicate_arity",
]

PredicateOp = Literal[
    "eq", "ne", "lt", "lte", "gt", "gte", "in",
    "is_null", "not_null", "between",
    "and", "or", "not",
]
AggFn = Literal["count_rows", "count_non_null", "sum", "avg", "min", "max"]
MetricOp = Literal["delta", "ratio", "percent", "percentage_change", "percentage_point_diff"]

COMPARISON_OPS = frozenset({"eq", "ne", "lt", "lte", "gt", "gte", "in", "between"})
NULL_OPS = frozenset({"is_null", "not_null"})
BOOL_OPS = frozenset({"and", "or", "not"})
ALLOWED_PRED_OPS = COMPARISON_OPS | NULL_OPS | BOOL_OPS
ALLOWED_AGG_FNS = frozenset({"count_rows", "count_non_null", "sum", "avg", "min", "max"})
ALLOWED_DERIVED_OPS = frozenset({"delta", "ratio", "percent", "percentage_change", "percentage_point_diff"})
ALLOWED_ZERO_DENOM_POLICIES = frozenset({"undefined", "error"})

# Authoritative top-level fields accepted in LLM-generated plans.
# Logical queries use compact request-scoped dataset_ref; workspace_id/dataset_id/sheet_id/source_version
# remain accepted strictly for backward-compatible validation against trusted workspace state.
# Presentation hints rounding_decimals/unit are consumed by ValidatedStructuredPlanResult, never StructuredPlan.
LLM_ALLOWED_PLAN_FIELDS = frozenset({
    "status", "reason", "dataset_ref", "workspace_id", "dataset_id", "sheet_id", "source_version",
    "predicate", "group_by", "aggregates", "derived_metrics",
    "sort_by", "sort_desc", "limit", "rounding_decimals", "unit",
})
# Executor fields deliberately restricted from untrusted LLM-generated plans.
LLM_RESTRICTED_EXECUTOR_FIELDS = frozenset({
    "top_k", "bottom_k", "cursor", "max_groups", "max_seconds", "fail_on_rejected_rows",
})

_COMPARISON_OPS = COMPARISON_OPS
_NULL_OPS = NULL_OPS
_BOOL_OPS = BOOL_OPS
_AGG_FNS = ALLOWED_AGG_FNS


def validate_predicate_arity(op: str, child_count: int) -> str | None:
    """Single authoritative Boolean operator arity check shared by validator and executor."""
    if op == "not" and child_count != 1:
        return "not_requires_one_child"
    if op in {"and", "or"} and child_count < 2:
        return f"{op}_requires_two_or_more_children"
    return None


@dataclass(frozen=True)
class PredicateNode:
    """Validated AST predicate with explicit 3-valued null logic (True, False, None=UNKNOWN)."""

    op: PredicateOp
    column_id: str | None = None
    value: Any = None
    upper: Any = None
    children: tuple[PredicateNode, ...] = ()


@dataclass(frozen=True)
class AggregateSpec:
    alias: str
    fn: AggFn
    column_id: str | None = None
    filter: PredicateNode | None = None


@dataclass(frozen=True)
class DerivedMetricSpec:
    alias: str
    op: MetricOp
    left_alias: str
    right_alias: str
    scale: int = 6
    zero_denominator_policy: Literal["undefined", "error"] = "undefined"


@dataclass(frozen=True)
class StructuredPlan:
    workspace_id: str
    dataset_id: str
    sheet_id: str
    source_version: str
    predicate: PredicateNode | None = None
    group_by: tuple[str, ...] = ()
    aggregates: tuple[AggregateSpec, ...] = ()
    derived_metrics: tuple[DerivedMetricSpec, ...] = ()
    sort_by: str | None = None
    sort_desc: bool = False
    top_k: int | None = None
    bottom_k: int | None = None
    limit: int = 100
    cursor: str | None = None
    max_groups: int = 5000
    max_seconds: float = 10.0
    fail_on_rejected_rows: bool = False


@dataclass(frozen=True)
class ExecutionResult:
    status: Literal["COMPLETE", "INCOMPLETE_EXECUTION", "REJECTED_PLAN", "EMPTY"]
    schema_version: str
    dataset_id: str
    sheet_id: str
    source_version: str
    examined_rows: int
    eligible_rows: int
    matched_rows: int
    rejected_rows: int
    rows: tuple[dict[str, Any], ...] = ()
    aggregates: dict[str, Any] = field(default_factory=dict)
    aggregate_matched_counts: dict[str, int] = field(default_factory=dict)
    units: dict[str, str | None] = field(default_factory=dict)
    null_counts: dict[str, int] = field(default_factory=dict)
    selection_digest: str = ""
    record_locators: tuple[dict[str, Any], ...] = ()
    winning_records: tuple[dict[str, Any], ...] = ()
    next_cursor: str | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None


def _as_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    try:
        dec = Decimal(str(val).replace(",", "").strip())
        return dec if dec.is_finite() else None
    except InvalidOperation:
        return None


def _cell_comparable(cell: dict[str, Any]) -> tuple[str, Any]:
    ct = str(cell.get("type", ColumnType.NULL.value))
    if ct in {ColumnType.NULL.value, ColumnType.EMPTY.value, ColumnType.INVALID.value}:
        return "null", None
    if ct in {ColumnType.INT.value, ColumnType.DECIMAL.value}:
        dec = _as_decimal(cell.get("value"))
        return ("num", dec) if dec is not None else ("null", None)
    if ct == ColumnType.BOOL.value:
        return "bool", bool(cell.get("value"))
    return "str", str(cell.get("value", ""))


def _eval_predicate(node: PredicateNode, rec: StructuredRecord) -> bool | None:
    if node.op in _BOOL_OPS:
        if node.op == "not":
            res = _eval_predicate(node.children[0], rec)
            return None if res is None else (not res)
        vals = [_eval_predicate(ch, rec) for ch in node.children]
        if node.op == "and":
            if any(v is False for v in vals):
                return False
            if any(v is None for v in vals):
                return None
            return True
        if any(v is True for v in vals):
            return True
        if any(v is None for v in vals):
            return None
        return False

    assert node.column_id is not None
    cell = rec.values.get(node.column_id) or {"type": ColumnType.NULL.value, "value": None}
    ct = str(cell.get("type", ColumnType.NULL.value))
    if node.op == "is_null":
        return ct == ColumnType.NULL.value
    if node.op == "not_null":
        return ct != ColumnType.NULL.value

    kind, lhs = _cell_comparable(cell)
    if kind == "null":
        return None

    if node.op == "in":
        targets = node.value if isinstance(node.value, (list, tuple, set, frozenset)) else ()
        saw_unknown = False
        for tgt in targets:
            if kind == "num":
                rd = _as_decimal(tgt)
                if rd is None:
                    saw_unknown = True
                elif lhs == rd:
                    return True
            elif kind == "bool":
                if isinstance(tgt, bool) and lhs == tgt:
                    return True
            else:
                if lhs == str(tgt):
                    return True
        return None if saw_unknown else False

    if node.op == "between":
        if kind == "num":
            lo, hi = _as_decimal(node.value), _as_decimal(node.upper)
            if lo is None or hi is None:
                return None
            return lo <= lhs <= hi
        return str(node.value) <= str(lhs) <= str(node.upper)

    if kind == "num":
        rhs = _as_decimal(node.value)
        if rhs is None:
            return None
    elif kind == "bool":
        rhs = node.value if isinstance(node.value, bool) else None
        if rhs is None:
            return None
    else:
        rhs = str(node.value)

    if node.op == "eq":
        return lhs == rhs
    if node.op == "ne":
        return lhs != rhs
    if node.op == "lt":
        return lhs < rhs
    if node.op == "lte":
        return lhs <= rhs
    if node.op == "gt":
        return lhs > rhs
    if node.op == "gte":
        return lhs >= rhs
    return None


def _validate_predicate(node: PredicateNode, valid_cols: set[str]) -> str | None:
    if node.op in _BOOL_OPS:
        arity_err = validate_predicate_arity(node.op, len(node.children))
        if arity_err:
            return arity_err
        for ch in node.children:
            err = _validate_predicate(ch, valid_cols)
            if err:
                return err
        return None
    if node.op not in (_COMPARISON_OPS | _NULL_OPS):
        return f"unsupported_operator:{node.op}"
    if node.column_id not in valid_cols:
        return f"unknown_column:{node.column_id}"
    if node.op == "between" and (node.value is None or node.upper is None):
        return "between_requires_bounds"
    return None


def _compute_null_counts(recs: Sequence[StructuredRecord], aggs: Sequence[AggregateSpec]) -> dict[str, int]:
    """Count NULL/EMPTY cells per referenced aggregate column across selected records."""
    counts: dict[str, int] = {}
    for a in aggs:
        if a.column_id is None or a.column_id in counts:
            continue
        counts[a.column_id] = sum(
            1 for r in recs
            if str((r.values.get(a.column_id) or {}).get("type")) in {ColumnType.NULL.value, ColumnType.EMPTY.value}
        )
    return counts


def _compute_agg_group(
    recs: Sequence[StructuredRecord],
    aggs: Sequence[AggregateSpec],
    col_map: dict[str, ColumnDescriptor],
) -> tuple[dict[str, Any], dict[str, str | None], list[str], str | None, dict[str, StructuredRecord], dict[str, int], dict[str, int]]:
    out: dict[str, Any] = {}
    units: dict[str, str | None] = {}
    extra_warnings: list[str] = []
    selected_map: dict[str, StructuredRecord] = {}
    per_agg_nulls: dict[str, int] = {}
    agg_counts: dict[str, int] = {}
    for a in aggs:
        sub_recs = [r for r in recs if _eval_predicate(a.filter, r) is True] if a.filter is not None else list(recs)
        agg_counts[a.alias] = len(sub_recs)
        for sr in sub_recs:
            selected_map.setdefault(sr.record_id, sr)
        if a.fn == "count_rows":
            out[a.alias] = len(sub_recs)
            units[a.alias] = "rows"
            if a.filter is not None and not sub_recs:
                extra_warnings.append(f"empty_aggregate_subset:{a.alias}")
            continue
        assert a.column_id is not None
        cdesc = col_map[a.column_id]
        units[a.alias] = cdesc.currency or cdesc.unit
        if a.fn == "count_non_null":
            nn = sum(
                1 for r in sub_recs
                if str((r.values.get(a.column_id) or {}).get("type")) not in {ColumnType.NULL.value, ColumnType.EMPTY.value}
            )
            out[a.alias] = nn
            if a.filter is not None:
                per_agg_nulls[f"agg:{a.alias}"] = len(sub_recs) - nn
            continue
        if not sub_recs:
            out[a.alias] = None
            extra_warnings.append(f"empty_aggregate_subset:{a.alias}")
            continue
        # Validate every selected cell in the filtered subset strictly:
        # never silently discard suppression markers, invalid cells, or mixed currencies.
        nums: list[Decimal] = []
        subset_currencies: set[str] = set()
        non_num_markers: list[str] = []
        invalid_cnt = null_cnt = empty_cnt = zero_cnt = 0
        for r in sub_recs:
            cell = r.values.get(a.column_id) or {"type": ColumnType.NULL.value, "value": None}
            ct = str(cell.get("type", ColumnType.NULL.value))
            if ct == ColumnType.NULL.value:
                null_cnt += 1
            elif ct == ColumnType.EMPTY.value:
                empty_cnt += 1
            elif ct == ColumnType.INVALID.value:
                invalid_cnt += 1
            elif ct in {ColumnType.INT.value, ColumnType.DECIMAL.value}:
                dv = _as_decimal(cell.get("value"))
                if dv is None:
                    invalid_cnt += 1
                else:
                    nums.append(dv)
                    if dv == 0:
                        zero_cnt += 1
                    cur = cell.get("currency")
                    if cur:
                        subset_currencies.add(str(cur))
            else:
                raw_m = str(cell.get("raw") if cell.get("raw") is not None else cell.get("value", "")).strip()
                non_num_markers.append(raw_m or ct)
        if a.filter is not None:
            per_agg_nulls[f"agg:{a.alias}"] = null_cnt + empty_cnt
        if a.fn in {"sum", "avg", "min", "max"}:
            if non_num_markers:
                sample = ",".join(sorted(set(non_num_markers))[:6])
                return {}, {}, extra_warnings, f"non_numeric_values_in_selected_subset:{a.column_id}:markers={sample}", selected_map, per_agg_nulls, agg_counts
            if invalid_cnt > 0:
                return {}, {}, extra_warnings, f"invalid_values_in_selected_subset:{a.column_id}:count={invalid_cnt}", selected_map, per_agg_nulls, agg_counts
            if len(subset_currencies) > 1:
                curs = ",".join(sorted(subset_currencies))
                return {}, {}, extra_warnings, f"mixed_currencies_in_selected_subset:{a.column_id}:currencies={curs}", selected_map, per_agg_nulls, agg_counts
            if cdesc.data_type is ColumnType.MIXED and nums:
                resolved_u = next(iter(subset_currencies), cdesc.currency or cdesc.unit)
                units[a.alias] = resolved_u
                extra_warnings.append(
                    f"mixed_column_subset_verified_numeric:{a.column_id}:rows={len(nums)}:zeros={zero_cnt}:nulls={null_cnt}:empties={empty_cnt}"
                )
        if not nums:
            out[a.alias] = None
            extra_warnings.append(f"all_null_operand:{a.alias}")
            continue
        if a.fn == "sum":
            out[a.alias] = str(sum(nums, Decimal("0")))
        elif a.fn == "avg":
            out[a.alias] = str((sum(nums, Decimal("0")) / Decimal(len(nums))).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))
        elif a.fn == "min":
            out[a.alias] = str(min(nums))
        elif a.fn == "max":
            out[a.alias] = str(max(nums))
    return out, units, extra_warnings, None, selected_map, per_agg_nulls, agg_counts


def _make_cursor(plan: StructuredPlan, offset: int) -> str:
    raw = f"{plan.source_version}|{plan.sheet_id}|{plan.sort_by or ''}|{int(plan.sort_desc)}|{offset}"
    return raw


def _parse_cursor(cursor: str | None, plan: StructuredPlan) -> int | None:
    if not cursor:
        return 0
    parts = cursor.split("|")
    if len(parts) != 5:
        return None
    if parts[0] != plan.source_version or parts[1] != plan.sheet_id or parts[2] != (plan.sort_by or "") or parts[3] != str(int(plan.sort_desc)):
        return None
    try:
        off = int(parts[4])
        return off if off >= 0 else None
    except ValueError:
        return None


def _reject(plan: StructuredPlan, desc_ver: str, msg: str, *, examined: int = 0, rejected_rows: int = 0) -> ExecutionResult:
    return ExecutionResult(
        status="REJECTED_PLAN",
        schema_version=desc_ver,
        dataset_id=plan.dataset_id,
        sheet_id=plan.sheet_id,
        source_version=plan.source_version,
        examined_rows=examined,
        eligible_rows=0,
        matched_rows=0,
        rejected_rows=rejected_rows,
        error=msg,
    )


def execute_structured_plan(dataset: TabularDataset, plan: StructuredPlan) -> ExecutionResult:
    """Execute a validated typed plan deterministically over ALL eligible records."""
    desc = dataset.descriptor
    # Hard authorization, identity, and schema version validation.
    if plan.workspace_id != desc.workspace_id:
        return _reject(plan, desc.schema_version, "workspace_mismatch")
    if plan.dataset_id != desc.dataset_id or plan.sheet_id != desc.sheet_id:
        return _reject(plan, desc.schema_version, "dataset_or_sheet_mismatch")
    if plan.source_version != desc.source_version:
        return _reject(plan, desc.schema_version, "source_version_mismatch")
    if plan.limit < 1 or plan.limit > 1000:
        return _reject(plan, desc.schema_version, "limit_out_of_bounds")
    if plan.top_k is not None and plan.bottom_k is not None:
        return _reject(plan, desc.schema_version, "cannot_combine_top_k_and_bottom_k")

    col_map = {c.column_id: c for c in desc.columns}
    valid_cols = set(col_map.keys())
    if plan.predicate is not None:
        err = _validate_predicate(plan.predicate, valid_cols)
        if err:
            return _reject(plan, desc.schema_version, err)
    for g in plan.group_by:
        if g not in valid_cols:
            return _reject(plan, desc.schema_version, f"unknown_group_column:{g}")
    for a in plan.aggregates:
        if a.fn not in _AGG_FNS:
            return _reject(plan, desc.schema_version, f"unsupported_aggregate:{a.fn}")
        if a.fn != "count_rows" and a.column_id not in valid_cols:
            return _reject(plan, desc.schema_version, f"unknown_aggregate_column:{a.column_id}")
        if a.filter is not None:
            ferr = _validate_predicate(a.filter, valid_cols)
            if ferr:
                return _reject(plan, desc.schema_version, f"invalid_aggregate_filter:{a.alias}:{ferr}")
    offset = _parse_cursor(plan.cursor, plan)
    if offset is None:
        return _reject(plan, desc.schema_version, "invalid_or_stale_cursor")
    if plan.fail_on_rejected_rows and desc.rejected_row_count > 0:
        return ExecutionResult(
            status="INCOMPLETE_EXECUTION",
            schema_version=desc.schema_version,
            dataset_id=plan.dataset_id,
            sheet_id=plan.sheet_id,
            source_version=plan.source_version,
            examined_rows=desc.examined_rows,
            eligible_rows=len(dataset.records),
            matched_rows=0,
            rejected_rows=desc.rejected_row_count,
            warnings=desc.warnings,
            error="rejected_rows_present",
        )

    deadline = time.monotonic() + plan.max_seconds
    warnings = list(desc.warnings)
    matched: list[StructuredRecord] = []
    examined = 0
    for rec in dataset.records:
        if time.monotonic() >= deadline:
            return ExecutionResult(
                status="INCOMPLETE_EXECUTION",
                schema_version=desc.schema_version,
                dataset_id=plan.dataset_id,
                sheet_id=plan.sheet_id,
                source_version=plan.source_version,
                examined_rows=examined,
                eligible_rows=len(dataset.records),
                matched_rows=len(matched),
                rejected_rows=desc.rejected_row_count,
                warnings=tuple(warnings + ["deadline_exceeded"]),
                error="scan_deadline_exceeded",
            )
        examined += 1
        if plan.predicate is None or _eval_predicate(plan.predicate, rec) is True:
            matched.append(rec)

    if desc.incomplete:
        return ExecutionResult(
            status="INCOMPLETE_EXECUTION",
            schema_version=desc.schema_version,
            dataset_id=plan.dataset_id,
            sheet_id=plan.sheet_id,
            source_version=plan.source_version,
            examined_rows=examined,
            eligible_rows=len(dataset.records),
            matched_rows=len(matched),
            rejected_rows=desc.rejected_row_count,
            warnings=tuple(warnings + ["source_dataset_incomplete"]),
            error="source_dataset_incomplete",
        )

    digest = hashlib.sha256(",".join(r.record_id for r in matched).encode("utf-8")).hexdigest()[:24]

    # Aggregates without GROUP BY.
    if plan.aggregates and not plan.group_by:
        aggs, units, agg_warns, err, sel_map, per_agg_nulls, agg_counts = _compute_agg_group(matched, plan.aggregates, col_map)
        if err:
            return _reject(plan, desc.schema_version, err, examined=examined, rejected_rows=desc.rejected_row_count)
        warnings.extend(agg_warns)
        for dm in plan.derived_metrics:
            if dm.left_alias not in aggs or dm.right_alias not in aggs:
                return _reject(plan, desc.schema_version, f"unknown_metric_operand:{dm.alias}")
            lu, ru = units.get(dm.left_alias), units.get(dm.right_alias)
            if lu != ru and None not in (lu, ru):
                return _reject(plan, desc.schema_version, f"incompatible_units:{lu}!={ru}")
            lv, rv = _as_decimal(aggs[dm.left_alias]), _as_decimal(aggs[dm.right_alias])
            if lv is None or rv is None:
                aggs[dm.alias] = None
                warnings.append(f"undefined_derived_metric:{dm.alias}:null_operand")
            elif dm.op == "delta":
                aggs[dm.alias] = str(lv - rv)
                units[dm.alias] = lu or ru
            elif dm.op == "ratio":
                if rv == 0:
                    if dm.zero_denominator_policy == "error":
                        return _reject(plan, desc.schema_version, f"zero_denominator:{dm.alias}")
                    aggs[dm.alias] = None
                    warnings.append(f"zero_denominator_undefined:{dm.alias}")
                else:
                    q = Decimal(10) ** (-dm.scale)
                    aggs[dm.alias] = str((lv / rv).quantize(q, rounding=ROUND_HALF_UP))
                    units[dm.alias] = "ratio"
            elif dm.op == "percent":
                if rv == 0:
                    if dm.zero_denominator_policy == "error":
                        return _reject(plan, desc.schema_version, f"zero_denominator:{dm.alias}")
                    aggs[dm.alias] = None
                    warnings.append(f"zero_denominator_undefined:{dm.alias}")
                else:
                    # Exact Decimal: divide first, multiply by 100, round ONLY at final boundary.
                    q = Decimal(10) ** (-dm.scale)
                    aggs[dm.alias] = str(((lv / rv) * Decimal("100")).quantize(q, rounding=ROUND_HALF_UP))
                    units[dm.alias] = "percent"
            elif dm.op == "percentage_change":
                if rv == 0:
                    if dm.zero_denominator_policy == "error":
                        return _reject(plan, desc.schema_version, f"zero_denominator:{dm.alias}")
                    aggs[dm.alias] = None
                    warnings.append(f"zero_denominator_undefined:{dm.alias}")
                else:
                    q = Decimal(10) ** (-dm.scale)
                    aggs[dm.alias] = str((((lv - rv) / abs(rv)) * Decimal("100")).quantize(q, rounding=ROUND_HALF_UP))
                    units[dm.alias] = "percent_change"
            elif dm.op == "percentage_point_diff":
                if (lu not in {"%", "percent", "percentage_points", None}) or (ru not in {"%", "percent", "percentage_points", None}):
                    return _reject(plan, desc.schema_version, f"incompatible_units_for_percentage_point_diff:{lu}!={ru}")
                q = Decimal(10) ** (-dm.scale)
                aggs[dm.alias] = str((lv - rv).quantize(q, rounding=ROUND_HALF_UP))
                units[dm.alias] = "percentage_points"
        null_counts = _compute_null_counts(matched, plan.aggregates)
        null_counts.update(per_agg_nulls)
        sel_ordered = [sel_map[k] for k in sorted(sel_map.keys())] if any(a.filter is not None for a in plan.aggregates) else matched
        winning_recs: list[dict[str, Any]] = []
        winning_locs: list[dict[str, Any]] = []
        seen_win_keys: set[str] = set()
        for a in plan.aggregates:
            if a.fn not in {"min", "max"} or not a.column_id:
                continue
            target_dec = _as_decimal(aggs.get(a.alias))
            if target_dec is None:
                continue
            sub_rows = [r for r in matched if _eval_predicate(r, a.filter, col_map)] if a.filter is not None else matched
            for r in sorted(sub_rows, key=lambda rec: rec.record_id):
                cell = r.values.get(a.column_id) or {}
                if cell.get("is_null") or cell.get("is_empty") or cell.get("is_invalid"):
                    continue
                c_dec = _as_decimal(cell.get("value"))
                if c_dec is not None and c_dec == target_dec:
                    wkey = f"{a.alias}:{r.record_id}"
                    if wkey in seen_win_keys:
                        continue
                    seen_win_keys.add(wkey)
                    winning_locs.append(r.row_locator)
                    if len(winning_recs) < 10:
                        winning_recs.append({
                            "alias": a.alias,
                            "record_id": r.record_id,
                            "values": {cid: (v.get("value") if isinstance(v, dict) else v) for cid, v in r.values.items()},
                            "row_locator": r.row_locator,
                        })
        all_locs = winning_locs + [r.row_locator for r in sel_ordered if r.row_locator not in winning_locs]
        has_count_agg = any(a.fn in {"count_rows", "count_non_null"} for a in plan.aggregates)
        non_count_empty = [
            a.alias for a in plan.aggregates
            if a.fn not in {"count_rows", "count_non_null"} and agg_counts.get(a.alias, 0) == 0
        ]
        all_none = bool(aggs) and all(v is None for v in aggs.values())
        any_undefined = any(
            w.startswith(("zero_denominator_undefined:", "undefined_derived_metric:"))
            for w in warnings
        )
        if not matched and not any(a.fn == "count_rows" for a in plan.aggregates):
            exec_status: Literal["COMPLETE", "INCOMPLETE_EXECUTION", "REJECTED_PLAN", "EMPTY"] = "EMPTY"
        elif all_none and not has_count_agg:
            exec_status = "EMPTY"
        elif any_undefined or non_count_empty or any(w.startswith("all_null_operand:") for w in warnings):
            exec_status = "INCOMPLETE_EXECUTION"
        else:
            exec_status = "COMPLETE"
        return ExecutionResult(
            status=exec_status,
            schema_version=desc.schema_version,
            dataset_id=plan.dataset_id,
            sheet_id=plan.sheet_id,
            source_version=plan.source_version,
            examined_rows=examined,
            eligible_rows=len(dataset.records),
            matched_rows=len(matched),
            rejected_rows=desc.rejected_row_count,
            aggregates=aggs,
            aggregate_matched_counts=agg_counts,
            units=units,
            null_counts=null_counts,
            selection_digest=digest,
            record_locators=tuple(all_locs[:20]),
            winning_records=tuple(winning_recs),
            warnings=tuple(warnings),
        )

    # Grouped aggregates.
    if plan.group_by:
        groups: dict[tuple[str, ...], list[StructuredRecord]] = {}
        for r in matched:
            gkey = tuple(str((r.values.get(g) or {}).get("value")) for g in plan.group_by)
            if gkey not in groups and len(groups) >= plan.max_groups:
                return ExecutionResult(
                    status="INCOMPLETE_EXECUTION",
                    schema_version=desc.schema_version,
                    dataset_id=plan.dataset_id,
                    sheet_id=plan.sheet_id,
                    source_version=plan.source_version,
                    examined_rows=examined,
                    eligible_rows=len(dataset.records),
                    matched_rows=len(matched),
                    rejected_rows=desc.rejected_row_count,
                    warnings=tuple(warnings + ["group_cardinality_exceeded"]),
                    error="group_cardinality_exceeded",
                )
            groups.setdefault(gkey, []).append(r)
        grouped_rows: list[dict[str, Any]] = []
        units: dict[str, str | None] = {}
        grp_agg_counts: dict[str, int] = {a.alias: 0 for a in plan.aggregates}
        for gkey in sorted(groups.keys()):
            aggs, g_units, g_warns, err, _, _, g_counts = _compute_agg_group(groups[gkey], plan.aggregates, col_map)
            if err:
                return _reject(plan, desc.schema_version, err, examined=examined, rejected_rows=desc.rejected_row_count)
            for ak, cnt in g_counts.items():
                grp_agg_counts[ak] = grp_agg_counts.get(ak, 0) + cnt
            warnings.extend(g_warns)
            units.update(g_units)
            row_obj: dict[str, Any] = {g: gkey[i] for i, g in enumerate(plan.group_by)}
            row_obj.update(aggs)
            grouped_rows.append(row_obj)
        if plan.sort_by:
            grouped_rows.sort(
                key=lambda row: (
                    row.get(plan.sort_by) is None,
                    _as_decimal(row.get(plan.sort_by)) if _as_decimal(row.get(plan.sort_by)) is not None else str(row.get(plan.sort_by) or ""),
                    tuple(str(row.get(g) or "") for g in plan.group_by),
                ),
                reverse=plan.sort_desc,
            )
        page = grouped_rows[offset : offset + plan.limit]
        nxt = _make_cursor(plan, offset + plan.limit) if offset + plan.limit < len(grouped_rows) else None
        # Collect reproducible bounded source locators from the returned page of groups in deterministic record_id order.
        page_keys = {tuple(str(row.get(g)) for g in plan.group_by) for row in page}
        page_source_recs = sorted(
            (r for gkey, grecs in groups.items() if gkey in page_keys for r in grecs),
            key=lambda r: r.record_id,
        )
        return ExecutionResult(
            status="COMPLETE" if grouped_rows else "EMPTY",
            schema_version=desc.schema_version,
            dataset_id=plan.dataset_id,
            sheet_id=plan.sheet_id,
            source_version=plan.source_version,
            examined_rows=examined,
            eligible_rows=len(dataset.records),
            matched_rows=len(matched),
            rejected_rows=desc.rejected_row_count,
            rows=tuple(page),
            aggregate_matched_counts=grp_agg_counts,
            units=units,
            null_counts=_compute_null_counts(matched, plan.aggregates),
            selection_digest=digest,
            record_locators=tuple(r.row_locator for r in page_source_recs[:20]),
            next_cursor=nxt,
            warnings=tuple(warnings),
        )

    # Row-level deterministic sorting, top/bottom with tie preservation, and cursor pagination.
    ordered = list(matched)
    if plan.sort_by:
        if plan.sort_by not in valid_cols:
            return _reject(plan, desc.schema_version, f"unknown_sort_column:{plan.sort_by}")
        def _sort_key(r: StructuredRecord) -> tuple[Any, ...]:
            kind, val = _cell_comparable(r.values.get(plan.sort_by or "") or {})
            if kind == "null":
                return (1, "", r.record_id)
            return (0, val, r.record_id)
        non_null = [r for r in ordered if _cell_comparable(r.values.get(plan.sort_by) or {})[0] != "null"]
        nulls = [r for r in ordered if _cell_comparable(r.values.get(plan.sort_by) or {})[0] == "null"]
        # Stable sort keeps record_id ascending tie-breaking even when sort_desc=True.
        non_null.sort(key=lambda r: r.record_id)
        non_null.sort(key=lambda r: _cell_comparable(r.values.get(plan.sort_by or "") or {})[1], reverse=plan.sort_desc)
        # Nulls always sort last.
        ordered = non_null + sorted(nulls, key=lambda r: r.record_id)

    if plan.top_k is not None:
        ordered = ordered[: plan.top_k]
    elif plan.bottom_k is not None:
        ordered = ordered[-plan.bottom_k :]

    page_recs = ordered[offset : offset + plan.limit]
    next_cur = _make_cursor(plan, offset + plan.limit) if offset + plan.limit < len(ordered) else None
    out_rows = tuple(
        {
            "record_id": r.record_id,
            "row_number": r.row_number,
            "row_group": r.row_group,
            "values": {cid: v.get("value") for cid, v in r.values.items()},
            "raw_values": {cid: v.get("raw") for cid, v in r.values.items()},
            "cell_types": {cid: v.get("type") for cid, v in r.values.items()},
        }
        for r in page_recs
    )
    return ExecutionResult(
        status="COMPLETE" if matched else "EMPTY",
        schema_version=desc.schema_version,
        dataset_id=plan.dataset_id,
        sheet_id=plan.sheet_id,
        source_version=plan.source_version,
        examined_rows=examined,
        eligible_rows=len(dataset.records),
        matched_rows=len(matched),
        rejected_rows=desc.rejected_row_count,
        rows=out_rows,
        units={c.column_id: (c.currency or c.unit) for c in desc.columns},
        selection_digest=digest,
        record_locators=tuple(r.row_locator for r in page_recs),
        next_cursor=next_cur,
        warnings=tuple(warnings),
    )
