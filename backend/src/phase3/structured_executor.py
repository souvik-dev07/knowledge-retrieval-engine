"""Typed streaming executor over DatasetProvider and verified canonical PDF grids."""

from __future__ import annotations

import base64
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from datetime import date, datetime
from operator import eq, ne, gt, ge, lt, le
from hashlib import sha256
import json
import re
import sys
from time import monotonic

from phase1.datasets.contracts import Cell, ColumnProfile
from phase2.datasets.contracts import DatasetProvider
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer

from .structured_contracts import (
    ArithmeticPlan,
    ColumnPredicate,
    SortKey,
    StructuredExecutionResult,
    StructuredGroupValue,
    StructuredLineage,
    StructuredOp,
    StructuredPlan,
    StructuredRowCitation,
    StructuredSourceKind,
    StructuredStatus,
)
from .structured_grid import load_verified_pdf_grid, verified_pdf_data_rows


@dataclass(frozen=True, slots=True)
class _TypedCell:
    is_null: bool
    display: str | None
    sort_value: tuple[int, Decimal | str | int]
    numeric: Decimal | None
    unit: str | None
    unverified_formula: bool = False
    kind: str = "text"


@dataclass(frozen=True, slots=True)
class _NormalizedRow:
    row_number: int
    page: int | None
    block_id: str | None
    cell_coordinates: tuple[tuple[int, int, int], ...]
    cells: tuple[_TypedCell, ...]


def _digest(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256(raw).hexdigest()


@dataclass(slots=True)
class StructuredBudget:
    deadline: float
    rows_left: int = 100_000
    groups_left: int = 1_000
    bytes_left: int = 16 * 1024 * 1024


_MAX_EXACT_DECIMAL_DIGITS = 1_000


def _bounded_decimal(value: Decimal) -> bool:
    return (value.is_finite() and len(value.as_tuple().digits) <= _MAX_EXACT_DECIMAL_DIGITS
            and value.as_tuple().exponent >= -_MAX_EXACT_DECIMAL_DIGITS
            and value.adjusted() <= _MAX_EXACT_DECIMAL_DIGITS)


def _format_decimal(value: Fraction | Decimal, scale: int | None) -> str:
    fraction = Fraction(value)
    numerator, denominator = fraction.numerator, fraction.denominator
    if scale is None:
        rest, twos, fives = denominator, 0, 0
        while rest % 2 == 0:
            rest //= 2
            twos += 1
        while rest % 5 == 0:
            rest //= 5
            fives += 1
        if rest != 1:
            return f"{numerator}/{denominator}"
        scale = max(twos, fives)
    rounded = round(fraction * 10**scale)
    sign = "-" if rounded < 0 else ""
    digits = str(abs(rounded)).zfill(scale + 1)
    return f"{sign}{digits[:-scale]}.{digits[-scale:]}" if scale else f"{sign}{digits}"


def _ratio(value: Fraction | Decimal) -> tuple[str, str]:
    fraction = Fraction(value)
    return str(fraction.numerator), str(fraction.denominator)


def _cell_from_dataset(cell: Cell) -> _TypedCell:
    if cell.cache_status in ("unverified", "missing", "unavailable"):
        return _TypedCell(True, None, (3, ""), None, cell.unit, unverified_formula=True)
    if cell.type == "null" or cell.value is None or (cell.type == "string" and not str(cell.value).strip()):
        return _TypedCell(True, None, (3, ""), None, cell.unit)
    if cell.type in ("integer", "decimal"):
        dec = Decimal(str(cell.value))
        return _TypedCell(False, str(cell.value), (0, dec), dec, cell.unit, kind="number")
    if cell.type == "boolean":
        return _TypedCell(False, "true" if cell.value else "false", (1, int(bool(cell.value))), None,
                          cell.unit, kind="boolean")
    text = str(cell.value)
    return _TypedCell(False, text, (2, text.casefold()), None, cell.unit,
                      kind=str(cell.type) if cell.type in ("date", "datetime") else "text")


_NUMERIC_LITERAL = re.compile(r"[-+]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+(?:[eE][-+]?\d+)?")


def _to_decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        text = str(value).strip()
        if not _NUMERIC_LITERAL.fullmatch(text):
            return None
        number = Decimal(text.replace(",", ""))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


_ORDERED = {"gt", "gte", "lt", "lte"}
_COMPARISONS = {"eq": eq, "ne": ne, "gt": gt, "gte": ge, "lt": lt, "lte": le}


def _predicate_values(pred: ColumnPredicate, kind: str) -> tuple[object, ...]:
    if pred.op in ("is_null", "is_not_null"):
        if pred.value is not None:
            raise ValueError("null predicate takes no value")
        return ()
    if pred.op == "in":
        if not isinstance(pred.value, list) or not pred.value:
            raise ValueError("membership requires a nonempty list")
        values = pred.value
    else:
        if pred.value is None or isinstance(pred.value, list):
            raise ValueError("predicate requires one scalar")
        values = [pred.value]
    if (pred.op == "contains" and kind != "text") or (kind == "boolean" and pred.op in _ORDERED):
        raise ValueError("operator cannot compare this type")
    if kind == "number":
        numbers = tuple(_to_decimal(value) for value in values)
        if any(number is None for number in numbers):
            raise ValueError("invalid numeric operand")
        return numbers
    if kind == "boolean":
        if any(type(value) is not bool for value in values):
            raise ValueError("invalid boolean operand")
        return tuple(values)
    if any(not isinstance(value, str) for value in values):
        raise ValueError("comparison requires text or an ISO date")
    if kind == "date":
        return tuple(date.fromisoformat(value) for value in values)
    if kind == "datetime":
        return tuple(datetime.fromisoformat(value) for value in values)
    return tuple(value.casefold() for value in values)


def _matches_predicate(
    cell: _TypedCell, pred: ColumnPredicate, operands: dict[str, tuple[object, ...]],
) -> bool:
    if pred.op in ("is_null", "is_not_null"):
        return cell.is_null == (pred.op == "is_null")
    if cell.is_null:
        return False
    rhs = operands[cell.kind]
    if cell.kind == "number":
        lhs = cell.numeric
    elif cell.kind == "boolean":
        lhs = cell.display == "true"
    elif cell.kind == "date":
        lhs = date.fromisoformat(cell.display)
    elif cell.kind == "datetime":
        lhs = datetime.fromisoformat(cell.display)
    else:
        lhs = cell.display.casefold()
    if pred.op == "in":
        return lhs in rhs
    if pred.op == "contains":
        return rhs[0] in lhs
    return _COMPARISONS[pred.op](lhs, rhs[0])


def _encode_select_cursor(binding: str, offset: int) -> str:
    body = {"p": binding, "o": offset}
    body["c"] = _digest(body)
    return base64.urlsafe_b64encode(json.dumps(body, sort_keys=True).encode("utf-8")).decode("ascii")


def _decode_select_cursor(cursor: str, binding: str) -> int | None:
    try:
        body = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8"))
        if not isinstance(body, dict) or set(body) != {"c", "p", "o"}:
            return None
        chk = body.pop("c")
        if chk != _digest(body) or body["p"] != binding:
            return None
        offset = body["o"]
        return offset if type(offset) is int and offset > 0 else None
    except (ValueError, TypeError):
        return None


def _error_result(
    requirement_id: str,
    plan: StructuredPlan,
    *,
    status: StructuredStatus,
    reason: str,
    document_id: str,
    artifact_id: str = "",
    source_version: str = "",
    published_version: str = "",
    sheet_id: str | None = None,
    block_id: str | None = None,
    scanned_rows: int = 0,
    expected_total_rows: int = 0,
) -> StructuredExecutionResult:
    p_digest = _digest(plan.model_dump(mode="json"))
    r_digest = _digest({"status": status, "reason": reason, "plan_digest": p_digest})
    return StructuredExecutionResult(
        requirement_id=requirement_id,
        status=status,
        reason=reason,
        plan_digest=p_digest,
        result_digest=r_digest,
        source_kind=plan.source_kind,
        document_id=document_id,
        artifact_id=artifact_id,
        source_version=source_version,
        published_version=published_version,
        sheet_id=sheet_id,
        block_id=block_id,
        operation=plan.operation,
        complete=False,
        scanned_rows=scanned_rows,
        expected_total_rows=expected_total_rows,
        matched_rows=0,
    )


def _resolve_column_index(
    selector: str | int,
    *,
    col_names: tuple[str, ...],
    col_ids: tuple[str, ...] | None = None,
    names_confirmed: bool = True,
) -> tuple[int | None, str | None]:
    if type(selector) is int:
        if 1 <= selector <= len(col_names):
            return selector - 1, None
        return None, "unknown_column"
    if col_ids is not None and selector in col_ids:
        return col_ids.index(selector), None
    if not names_confirmed:
        return None, "unconfirmed_column_headers"
    exact = [i for i, name in enumerate(col_names) if name == selector]
    if len(exact) == 1:
        return exact[0], None
    if len(exact) > 1:
        return None, "ambiguous_column"
    norm = " ".join(selector.strip().split()).casefold()
    folded = [i for i, name in enumerate(col_names) if " ".join(name.strip().split()).casefold() == norm]
    if len(folded) == 1:
        return folded[0], None
    if len(folded) > 1:
        return None, "ambiguous_column"
    return None, "unknown_column"


def _execute_rows(
    requirement_id: str,
    plan: StructuredPlan,
    *,
    rows_iter: Iterable[_NormalizedRow],
    expected_total_rows: int,
    col_names: tuple[str, ...],
    col_ids: tuple[str, ...],
    column_kinds: tuple[frozenset[str], ...],
    names_confirmed: bool,
    source_kind: StructuredSourceKind,
    pointer: CommitPointer,
    budget: StructuredBudget | None,
    document_id: str,
    artifact_id: str,
    source_version: str,
    published_version: str,
    sheet_id: str | None = None,
    block_id: str | None = None,
    literal_pdf_row_key: bool = False,
) -> StructuredExecutionResult:
    p_digest = _digest(plan.model_dump(mode="json"))

    def fail(status: StructuredStatus, reason: str, scanned: int = 0) -> StructuredExecutionResult:
        return _error_result(
            requirement_id,
            plan,
            status=status,
            reason=reason,
            document_id=document_id,
            artifact_id=artifact_id,
            source_version=source_version,
            published_version=published_version,
            sheet_id=sheet_id,
            block_id=block_id,
            scanned_rows=scanned,
            expected_total_rows=expected_total_rows,
        )

    if plan.operation == "arithmetic" or (
        plan.operation not in ("select", "schema") and (plan.select_columns or plan.sort_keys)
    ) or (plan.operation != "group_by" and plan.group_by_columns):
        return fail("unsupported", "incompatible_plan_fields")
    if plan.unique_selection and plan.operation != "select":
        return fail("unsupported", "incompatible_plan_fields")
    if budget is not None and monotonic() >= budget.deadline:
        return fail("over_budget", "query_deadline_exceeded")
    cursor_digest = _digest(plan.model_dump(mode="json", exclude={"cursor"}))

    def resolve_sel(sel: str | int) -> tuple[int | None, str | None]:
        return _resolve_column_index(sel, col_names=col_names, col_ids=col_ids, names_confirmed=names_confirmed)

    pred_indices: list[tuple[int, ColumnPredicate, dict[str, tuple[object, ...]]]] = []
    for pred in plan.predicates:
        idx, err = resolve_sel(pred.column)
        if err is not None or idx is None:
            return fail("ambiguous" if err == "ambiguous_column" else "unsupported", err or "unknown_column")
        if literal_pdf_row_key:
            if pred.op!="eq" or not isinstance(pred.value,str):
                return fail("unsupported","incompatible_literal_row_selector")
            pred_indices.append((idx,pred,{"literal_pdf_row_key":(" ".join(pred.value.split()).casefold(),)}))
            continue
        if len(column_kinds[idx]) > 1 and pred.op not in ("is_null", "is_not_null"):
            return fail("ambiguous", "mixed_predicate_column_types")
        try:
            operands = {kind: _predicate_values(pred, kind) for kind in column_kinds[idx] or {"text"}}
        except ValueError:
            return fail("unsupported", "invalid_predicate_type")
        pred_indices.append((idx, pred, operands))

    target_idx: int | None = None
    if plan.target_column is not None:
        target_idx, err = resolve_sel(plan.target_column)
        if err is not None or target_idx is None:
            return fail("ambiguous" if err == "ambiguous_column" else "unsupported", err or "unknown_column")
    elif plan.operation in ("sum", "avg", "min", "max"):
        return fail("unsupported", "missing_target_column")

    group_indices: list[int] = []
    for gcol in plan.group_by_columns:
        idx, err = resolve_sel(gcol)
        if err is not None or idx is None:
            return fail("ambiguous" if err == "ambiguous_column" else "unsupported", err or "unknown_column")
        group_indices.append(idx)
    if plan.operation == "group_by" and not group_indices:
        return fail("unsupported", "missing_group_by_columns")
    if any(len(column_kinds[idx]) > 1 for idx in group_indices):
        return fail("ambiguous", "mixed_group_key_types")

    select_indices: list[int] = []
    if plan.select_columns:
        for scol in plan.select_columns:
            idx, err = resolve_sel(scol)
            if err is not None or idx is None:
                return fail("ambiguous" if err == "ambiguous_column" else "unsupported", err or "unknown_column")
            select_indices.append(idx)
    else:
        select_indices = list(range(len(col_names)))

    sort_indices: list[tuple[int, SortKey]] = []
    for skey in plan.sort_keys:
        idx, err = resolve_sel(skey.column)
        if err is not None or idx is None:
            return fail("ambiguous" if err == "ambiguous_column" else "unsupported", err or "unknown_column")
        sort_indices.append((idx, skey))

    if plan.cursor is not None and plan.operation != "select":
        return fail("unsupported", "cursor_only_supported_for_select")
    if plan.operation in ("select", "schema") and len({col_names[i] for i in select_indices}) != len(select_indices):
        return fail("ambiguous", "duplicate_projected_column")
    used_indices = sorted({
        *(select_indices if plan.operation in ("select", "schema") else ()),
        *(idx for idx, _, _ in pred_indices), *(idx for idx, _ in sort_indices), *group_indices,
        *((target_idx,) if target_idx is not None else ()),
    })
    identity = {
        "workspace_id": pointer.workspace_id, "document_id": document_id, "publication_id": pointer.publication_id,
        "artifact_id": artifact_id, "source_version": source_version, "published_version": published_version,
        "sheet_id": sheet_id, "grid_block_ids": (block_id, *plan.continuation_block_ids) if block_id else (),
        "column_ids": tuple(col_ids[i] for i in used_indices), "plan_digest": cursor_digest,
        "source_kind": source_kind,
    }
    selection = sha256()

    scanned = 0
    matched = 0
    non_null_count = 0
    null_count = 0
    working_bytes = 0
    observed_units: set[str | None] = set()
    total_sum = Fraction(0)
    min_val: Decimal | None = None
    max_val: Decimal | None = None

    # group_key -> [count, non_null, null, sum]
    groups: dict[tuple[str | None, ...], list] = {}
    selected_rows: list[_NormalizedRow] = []

    for row in (() if plan.operation == "schema" else rows_iter):
        if budget is not None:
            if monotonic() >= budget.deadline:
                return fail("over_budget", "query_deadline_exceeded", scanned)
            if budget.rows_left <= 0:
                return fail("over_budget", "query_scan_row_budget_exceeded", scanned)
            budget.rows_left -= 1
        scanned += 1
        if scanned > plan.max_scanned_rows:
            return fail("over_budget", "scan_row_budget_exceeded", scanned)

        if any(row.cells[idx].unverified_formula for idx, _, _ in pred_indices):
            return fail("unsupported", "unverified_formula_cell", scanned)
        try:
            if not all(
                (not row.cells[idx].is_null and row.cells[idx].display is not None
                 and " ".join(row.cells[idx].display.split()).casefold()==operands["literal_pdf_row_key"][0])
                if "literal_pdf_row_key" in operands else _matches_predicate(row.cells[idx],pred,operands)
                for idx,pred,operands in pred_indices):
                continue
        except (KeyError, ValueError, TypeError):
            return fail("unsupported", "invalid_predicate_type", scanned)

        matched += 1
        if target_idx is not None:
            tcell = row.cells[target_idx]
            if tcell.unverified_formula:
                return fail("unsupported", "unverified_formula_cell", scanned)
            if tcell.is_null:
                null_count += 1
            else:
                numeric_operation = plan.operation in ("sum", "avg", "min", "max", "group_by")
                if numeric_operation and tcell.numeric is None:
                    return fail("unsupported", "non_numeric_target_cell", scanned)
                if numeric_operation:
                    normalized_unit = tcell.unit.casefold() if tcell.unit else None
                    observed_units.add(normalized_unit)
                    if plan.expected_unit and normalized_unit is None:
                        return fail("unsupported", "unknown_unit", scanned)
                    if len(observed_units) > 1 or (
                        plan.expected_unit and normalized_unit != plan.expected_unit.casefold()
                    ):
                        return fail("conflicting", "incompatible_units", scanned)
                non_null_count += 1
                if numeric_operation and tcell.numeric is not None:
                    if not _bounded_decimal(tcell.numeric):
                        return fail("over_budget", "numeric_precision_budget_exceeded", scanned)
                    total_sum += Fraction(tcell.numeric)
                    if min_val is None or tcell.numeric < min_val:
                        min_val = tcell.numeric
                    if max_val is None or tcell.numeric > max_val:
                        max_val = tcell.numeric

        if plan.operation == "group_by":
            if any(row.cells[gi].unverified_formula for gi in group_indices):
                return fail("unsupported", "unverified_formula_cell", scanned)
            gkey = tuple(row.cells[gi].display for gi in group_indices)
            acc = groups.get(gkey)
            if acc is None:
                if len(groups) >= plan.max_groups:
                    return fail("over_budget", "group_budget_exceeded", scanned)
                if budget is not None:
                    if budget.groups_left <= 0:
                        return fail("over_budget", "query_group_budget_exceeded", scanned)
                    budget.groups_left -= 1
                acc = [0, 0, 0, Fraction(0)]
                groups[gkey] = acc
                size = sys.getsizeof(gkey) + sum(sys.getsizeof(key) for key in gkey) + 128
                working_bytes += size
                if budget is not None:
                    budget.bytes_left -= size
            acc[0] += 1
            if target_idx is not None:
                tcell = row.cells[target_idx]
                if tcell.is_null:
                    acc[2] += 1
                else:
                    acc[1] += 1
                    if tcell.numeric is not None:
                        acc[3] += Fraction(tcell.numeric)
            if working_bytes > plan.max_working_bytes or (budget is not None and budget.bytes_left < 0):
                return fail("over_budget", "working_memory_budget_exceeded", scanned)

        if plan.operation == "select":
            if any(row.cells[si].unverified_formula for si in used_indices):
                return fail("unsupported", "unverified_formula_cell", scanned)
            row_bytes = sum(sys.getsizeof(c) + sys.getsizeof(c.display) + sys.getsizeof(c.sort_value)
                            for c in row.cells) + sys.getsizeof(row)
            working_bytes += row_bytes
            if budget is not None:
                budget.bytes_left -= row_bytes
            if working_bytes > plan.max_working_bytes or (budget is not None and budget.bytes_left < 0):
                return fail("over_budget", "working_memory_budget_exceeded", scanned)
            selected_rows.append(row)

        selection.update(bytes.fromhex(_digest([
            row.block_id, row.row_number, row.page,
            [row.cell_coordinates[i] for i in used_indices] if row.cell_coordinates else [],
            [[row.cells[i].kind, row.cells[i].is_null, row.cells[i].display, row.cells[i].unit] for i in used_indices],
        ])))

    if budget is not None and monotonic() >= budget.deadline:
        return fail("over_budget", "query_deadline_exceeded", scanned)
    if plan.operation != "schema" and scanned != expected_total_rows:
        return fail("unavailable", "incomplete_selection", scanned)

    if plan.unique_selection and matched != 1:
        return fail("ambiguous" if matched > 1 else "unsupported",
                    "ambiguous_row_label" if matched > 1 else "row_label_not_found", scanned)
    if literal_pdf_row_key and any(selected_rows[0].cells[i].is_null for i in select_indices):
        return fail("unsupported","selected_table_value_null",scanned)
    if literal_pdf_row_key and len(select_indices)==1:
        from .structured_grid import metric_header_unit
        cell = selected_rows[0].cells[select_indices[0]]
        _, declared_unit = metric_header_unit(col_names[select_indices[0]])
        if declared_unit and cell.unit and declared_unit.casefold() != cell.unit.casefold():
            return fail("conflicting", "incompatible_units", scanned)
        if cell.unit:
            observed_units.add(cell.unit.casefold())
        if plan.expected_unit and cell.unit and plan.expected_unit.casefold()!=cell.unit.casefold():
            return fail("conflicting","incompatible_units",scanned)
    if plan.expected_unit and not observed_units:
        return fail("unsupported", "unknown_unit", scanned)
    unit = next(iter(observed_units), None)
    selected_col_names = tuple(col_names[i] for i in select_indices) if plan.operation in ("select", "schema") else tuple(
        col_names[i] for i in used_indices
    )
    lineage = StructuredLineage(**identity, scanned_rows=scanned, matched_rows=matched,
                                selection_sha256=selection.hexdigest())
    cursor_binding = _digest(lineage.model_dump(mode="json"))
    offset = 0
    if plan.cursor is not None:
        decoded = _decode_select_cursor(plan.cursor, cursor_binding)
        if decoded is None or decoded >= matched:
            return fail("unsupported", "invalid_or_mismatched_cursor", scanned)
        offset = decoded

    scalar_value: str | None = None
    exact_ratio: tuple[str, str] | None = None
    group_results: list[StructuredGroupValue] = []
    out_rows: list[dict[str, str | bool | None]] = []
    row_citations: list[StructuredRowCitation] = []
    next_cursor: str | None = None
    has_more = False

    if plan.operation == "count":
        count_val = matched if target_idx is None else non_null_count
        scalar_value = str(count_val)
        exact_ratio = (scalar_value, "1")
    elif plan.operation == "sum":
        if non_null_count:
            scalar_value = _format_decimal(total_sum, plan.display_scale)
            exact_ratio = _ratio(total_sum)
    elif plan.operation == "avg":
        if non_null_count > 0:
            exact_ratio = (_format_decimal(total_sum, None), str(non_null_count))
            avg_dec = total_sum / non_null_count
            scalar_value = _format_decimal(avg_dec, plan.display_scale)
    elif plan.operation == "min":
        if min_val is not None:
            scalar_value = _format_decimal(min_val, plan.display_scale)
            exact_ratio = _ratio(min_val)
    elif plan.operation == "max":
        if max_val is not None:
            scalar_value = _format_decimal(max_val, plan.display_scale)
            exact_ratio = _ratio(max_val)
    elif plan.operation == "group_by":
        for gkey in sorted(groups.keys(), key=lambda k: tuple("" if x is None else x for x in k)):
            cnt, nnc, nc, gsum = groups[gkey]
            g_val = str(cnt) if target_idx is None else (_format_decimal(gsum, plan.display_scale) if nnc > 0 else None)
            group_results.append(
                StructuredGroupValue(
                    group_key=gkey,
                    count=cnt,
                    non_null_count=nnc,
                    null_count=nc,
                    value=g_val,
                    exact_ratio=(str(cnt), "1") if target_idx is None else (_ratio(gsum) if nnc else None),
                )
            )
    elif plan.operation == "schema":
        out_rows.append({"columns": ", ".join(col_names[si] for si in select_indices)})
    elif plan.operation == "select":
        if sort_indices:
            for idx, skey in reversed(sort_indices):
                selected_rows.sort(key=lambda row: row.cells[idx].sort_value, reverse=skey.order == "desc")
                selected_rows.sort(key=lambda row: row.cells[idx].is_null)
        page_rows = selected_rows[offset : offset + plan.limit]
        has_more = offset + plan.limit < len(selected_rows)
        if has_more:
            next_cursor = _encode_select_cursor(cursor_binding, offset + len(page_rows))
        for r in page_rows:
            out_rows.append({col_names[si]: r.cells[si].display for si in select_indices})
            row_citations.append(
                StructuredRowCitation(
                    document_id=document_id,
                    source_version=source_version,
                    published_version=published_version,
                    artifact_id=artifact_id,
                    sheet_id=sheet_id,
                    block_id=r.block_id or block_id,
                    row_number=r.row_number,
                    page=r.page,
                    cell_coordinates=tuple(r.cell_coordinates[i] for i in select_indices) if r.cell_coordinates else (),
                )
            )

    r_digest = _digest({
        "plan_digest": p_digest,
        "scanned": scanned,
        "matched": matched,
        "scalar": scalar_value,
        "exact_ratio": exact_ratio,
        "groups": [g.model_dump(mode="json") for g in group_results],
        "rows": out_rows,
        "lineage": lineage.model_dump(mode="json"),
        "row_citations": [c.model_dump(mode="json") for c in row_citations],
    })
    return StructuredExecutionResult(
        requirement_id=requirement_id,
        status="supported",
        plan_digest=p_digest,
        result_digest=r_digest,
        source_kind=source_kind,
        document_id=document_id,
        artifact_id=artifact_id,
        source_version=source_version,
        published_version=published_version,
        sheet_id=sheet_id,
        block_id=block_id,
        operation=plan.operation,
        selected_columns=selected_col_names,
        unit=unit,
        complete=True,
        scanned_rows=scanned,
        expected_total_rows=expected_total_rows,
        matched_rows=matched,
        non_null_count=non_null_count,
        null_count=null_count,
        scalar_value=scalar_value,
        exact_ratio=exact_ratio,
        rows=tuple(out_rows),
        groups=tuple(group_results),
        row_citations=tuple(row_citations),
        next_cursor=next_cursor,
        has_more=has_more,
        working_bytes=working_bytes,
        lineage=(lineage,),
        execution_plan=plan,
    )


def execute_dataset_plan(
    provider: DatasetProvider,
    workspace_id: str,
    pointer: CommitPointer,
    plan: StructuredPlan,
    *,
    requirement_id: str,
    budget: StructuredBudget | None = None,
) -> StructuredExecutionResult:
    """Execute a typed structured plan over a pinned Phase 2 DatasetProvider."""
    if plan.document_id != pointer.document_id or plan.source_kind != "dataset" or workspace_id != pointer.workspace_id:
        return _error_result(requirement_id, plan, status="unavailable", reason="source_plan_mismatch", document_id=pointer.document_id)
    if not pointer.dataset_id or not pointer.dataset_artifact_id:
        return _error_result(requirement_id, plan, status="unavailable", reason="missing_dataset_id", document_id=pointer.document_id)
    try:
        discovery_ref, sheet = provider.resolve_sheet(
            workspace_id,
            pointer.dataset_id,
            plan.sheet_id,
            expected_artifact_id=pointer.dataset_artifact_id,
            expected_source_version=pointer.source_version,
        )
    except (OSError, KeyError, ValueError):
        return _error_result(
            requirement_id,
            plan,
            status="unavailable",
            reason="dataset_unavailable",
            document_id=pointer.document_id,
        )

    if (discovery_ref.workspace_id, discovery_ref.document_id, discovery_ref.dataset_id, discovery_ref.artifact_id,
            discovery_ref.source_version, discovery_ref.published_generation) != (
        workspace_id, pointer.document_id, pointer.dataset_id, pointer.dataset_artifact_id,
        pointer.source_version, pointer.published_version,
    ):
        return _error_result(requirement_id, plan, status="unavailable", reason="dataset_version_mismatch",
                             document_id=pointer.document_id)
    if not discovery_ref.capabilities.record_streaming or sheet.coverage != "complete":
        return _error_result(
            requirement_id,
            plan,
            status="unsupported",
            reason="dataset_incomplete_or_streaming_disabled",
            document_id=pointer.document_id,
            artifact_id=discovery_ref.artifact_id,
            source_version=pointer.source_version,
            published_version=pointer.published_version,
            sheet_id=sheet.sheet_id,
        )
    if plan.operation in ("sum", "avg", "min", "max", "group_by") and not discovery_ref.capabilities.exact_calculations:
        return _error_result(
            requirement_id,
            plan,
            status="unsupported",
            reason="exact_calculations_unavailable",
            document_id=pointer.document_id,
            artifact_id=discovery_ref.artifact_id,
            source_version=pointer.source_version,
            published_version=pointer.published_version,
            sheet_id=sheet.sheet_id,
        )

    cols: tuple[ColumnProfile, ...] = sheet.columns
    col_names = tuple(c.name for c in cols)
    col_ids = tuple(c.column_id for c in cols)
    names_confirmed = sheet.header_detection == "confirmed"

    total_streamed = 0

    def _iter_rows() -> Iterable[_NormalizedRow]:
        nonlocal total_streamed
        stream = provider.stream_records(
            workspace_id,
            pointer.dataset_id,  # type: ignore[arg-type]
            sheet.sheet_id,
            include_headers=True,
            expected_artifact_id=pointer.dataset_artifact_id,
            expected_source_version=pointer.source_version,
        )
        for rec in stream:
            total_streamed += 1
            if rec.kind == "header":
                continue
            yield _NormalizedRow(
                row_number=rec.source_row,
                page=None,
                block_id=None,
                cell_coordinates=(),
                cells=tuple(_cell_from_dataset(c) for c in rec.cells),
            )

    try:
        res = _execute_rows(
            requirement_id,
            plan,
            rows_iter=_iter_rows(),
            expected_total_rows=max(0, sheet.record_count - (1 if sheet.header_row is not None else 0)),
            col_names=col_names,
            col_ids=col_ids,
            column_kinds=tuple(frozenset(
                "number" if kind in ("integer", "decimal") else kind if kind in ("boolean", "date", "datetime") else "text"
                for kind in col.types if kind != "null"
            ) for col in cols),
            names_confirmed=names_confirmed,
            source_kind="dataset",
            pointer=pointer,
            budget=budget,
            document_id=pointer.document_id,
            artifact_id=discovery_ref.artifact_id,
            source_version=pointer.source_version,
            published_version=pointer.published_version,
            sheet_id=sheet.sheet_id,
        )
    except (OSError, ValueError):
        return _error_result(
            requirement_id, plan, status="unavailable", reason="incomplete_selection",
            document_id=pointer.document_id, artifact_id=discovery_ref.artifact_id,
            source_version=pointer.source_version, published_version=pointer.published_version,
            sheet_id=sheet.sheet_id, scanned_rows=max(0, total_streamed - (sheet.header_row is not None)),
            expected_total_rows=sheet.row_count,
        )
    if plan.operation != "schema" and res.status == "supported" and total_streamed != sheet.record_count:
        return _error_result(
            requirement_id,
            plan,
            status="unavailable",
            reason="incomplete_selection",
            document_id=pointer.document_id,
            artifact_id=discovery_ref.artifact_id,
            source_version=pointer.source_version,
            published_version=pointer.published_version,
            sheet_id=sheet.sheet_id,
            scanned_rows=total_streamed,
            expected_total_rows=sheet.record_count,
        )
    return res


def execute_pdf_grid_plan(
    commits: PublicationCommitStore,
    pointer: CommitPointer,
    plan: StructuredPlan,
    *,
    requirement_id: str,
    budget: StructuredBudget | None = None,
) -> StructuredExecutionResult:
    """Execute a typed structured plan over a verified canonical PDF table grid."""
    if plan.document_id != pointer.document_id or plan.source_kind != "pdf_table" or pointer.kind != "document":
        return _error_result(requirement_id, plan, status="unavailable", reason="source_plan_mismatch", document_id=pointer.document_id)
    if not plan.block_id:
        return _error_result(requirement_id, plan, status="unsupported", reason="missing_table_block_id", document_id=pointer.document_id)
    retained = commits.canonical_publication(pointer)
    if retained is None:
        return _error_result(requirement_id, plan, status="unavailable", reason="canonical_artifact_unavailable", document_id=pointer.document_id)
    grid, err = load_verified_pdf_grid(
        pointer,
        retained,
        block_id=plan.block_id,
        continuation_block_ids=plan.continuation_block_ids,
        max_rows=min(plan.max_scanned_rows, budget.rows_left) if budget else plan.max_scanned_rows,
        deadline=budget.deadline if budget else None,
    )
    if err is not None or grid is None:
        return _error_result(
            requirement_id,
            plan,
            status=("over_budget" if err in {"scan_row_budget_exceeded", "query_deadline_exceeded"} else
                    "unavailable" if err == "missing_table_block" else "unsupported"),
            reason=err or "unverified_table_grid",
            document_id=pointer.document_id,
            artifact_id=retained.digest,
            source_version=pointer.source_version,
            published_version=pointer.published_version,
            block_id=plan.block_id,
        )

    # An existing named PDF row lookup selects a literal source record, not
    # a numeric predicate over a column. Preserve row labels (001 != 1),
    # mixed text/number labels and exact physical coordinates. No change to
    # generic dataset, aggregate, range or other column comparison semantics.
    literal_key=False
    if plan.unique_selection and plan.operation=="select" and plan.predicates and len(plan.select_columns)==1:
        ids=tuple(str(i+1) for i in range(len(grid.headers)))
        filters = [_resolve_column_index(pred.column,col_names=grid.headers,col_ids=ids) for pred in plan.predicates]
        indexes = [idx for idx,_ in filters]
        target,target_reason=_resolve_column_index(plan.select_columns[0],col_names=grid.headers,col_ids=ids)
        literal_key=(0 in indexes and len(set(indexes))==len(indexes)
                     and all(idx is not None and reason is None for idx,reason in filters)
                     and target is not None and target not in indexes and target_reason is None
                     and all(pred.op=="eq" and isinstance(pred.value,str) for pred in plan.predicates))
    data_rows=grid.rows
    if literal_key:
        from phase2.contracts import CanonicalArtifact
        artifact=CanonicalArtifact.model_validate_json(retained.chunked)
        data_rows,reason=verified_pdf_data_rows(grid,artifact,(grid.block_id,*plan.continuation_block_ids))
        if data_rows is None:
            return _error_result(requirement_id,plan,status="unsupported",reason=reason or "native_table_header_source_unverified",
                                 document_id=pointer.document_id,artifact_id=grid.artifact_id,source_version=grid.source_version,
                                 published_version=grid.published_version,block_id=grid.block_id)

    def _iter_rows() -> Iterable[_NormalizedRow]:
        for row in data_rows:
            yield _NormalizedRow(
                row_number=row.row_number,
                page=row.page_number,
                block_id=row.block_id,
                cell_coordinates=row.cell_coordinates,
                cells=tuple(
                    _TypedCell(
                        is_null=c.is_null,
                        display=None if c.is_null else c.raw,
                        sort_value=(3, "") if c.is_null else ((0, c.numeric) if c.numeric is not None else (2, c.raw.casefold())),
                        kind="number" if c.numeric is not None else "text",
                        numeric=c.numeric,
                        unit=c.unit,
                    )
                    for c in row.cells
                ),
            )

    return _execute_rows(
        requirement_id,
        plan,
        rows_iter=_iter_rows(),
        expected_total_rows=len(data_rows),
        col_names=grid.headers,
        col_ids=tuple(str(i + 1) for i in range(len(grid.headers))),
        column_kinds=tuple(frozenset(
            "number" if row.cells[i].numeric is not None else "text" for row in data_rows if not row.cells[i].is_null
        ) for i in range(len(grid.headers))),
        names_confirmed=True,
        source_kind="pdf_table",
        pointer=pointer,
        budget=budget,
        document_id=pointer.document_id,
        artifact_id=grid.artifact_id,
        source_version=grid.source_version,
        published_version=grid.published_version,
        block_id=grid.block_id,
        literal_pdf_row_key=literal_key,
    )


def execute_arithmetic_plan(
    *,
    requirement_id: str,
    plan: ArithmeticPlan,
    left_result: StructuredExecutionResult,
    right_result: StructuredExecutionResult,
) -> StructuredExecutionResult:
    """Compute exact Decimal delta, ratio, or pct_change between two verified structured operands."""
    p_digest = _digest(plan.model_dump(mode="json"))

    def fail(status: StructuredStatus, reason: str) -> StructuredExecutionResult:
        return StructuredExecutionResult(
            requirement_id=requirement_id,
            status=status,
            reason=reason,
            plan_digest=p_digest,
            result_digest=_digest({"status": status, "reason": reason, "plan_digest": p_digest}),
            source_kind=left_result.source_kind,
            document_id=f"{left_result.document_id}+{right_result.document_id}",
            artifact_id=f"{left_result.artifact_id}+{right_result.artifact_id}",
            source_version=f"{left_result.source_version}+{right_result.source_version}",
            published_version=f"{left_result.published_version}+{right_result.published_version}",
            operation="arithmetic",
            complete=False,
            scanned_rows=left_result.scanned_rows + right_result.scanned_rows,
            expected_total_rows=left_result.expected_total_rows + right_result.expected_total_rows,
            matched_rows=left_result.matched_rows + right_result.matched_rows,
        )

    for operand, result in ((plan.left, left_result), (plan.right, right_result)):
        if result.status != "supported" or not result.complete:
            return fail(result.status if result.status != "supported" else "unsupported",
                        f"operand_failed:{result.reason or 'incomplete'}")
        if not result.lineage or result.plan_digest != _digest(operand.model_dump(mode="json")):
            return fail("unsupported", "operand_plan_mismatch")
        if not result.exact_ratio:
            return fail("unsupported", "missing_operand_value")

    try:
        a, b = (Fraction(Decimal(result.exact_ratio[0])) / Fraction(Decimal(result.exact_ratio[1]))
                for result in (left_result, right_result))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return fail("unsupported", "invalid_operand_value")
    lu, ru = left_result.unit, right_result.unit
    # Dataset percentages retain their fractional storage, while verified PDF cells
    # retain the printed magnitude. Equal labels cannot establish a shared scale.
    if lu == ru == "%" and left_result.source_kind != right_result.source_kind:
        return fail("conflicting", "incompatible_unit_representation")
    if lu is None or ru is None:
        left, right = left_result.lineage[0], right_result.lineage[0]
        same_measure = (
            (left.publication_id, left.sheet_id, left.grid_block_ids, left_result.selected_columns)
            == (right.publication_id, right.sheet_id, right.grid_block_ids, right_result.selected_columns)
            and plan.left.target_column == plan.right.target_column
        )
        if lu != ru or not (same_measure or (plan.left.operation == plan.right.operation == "count")):
            return fail("unsupported", "unknown_operand_unit")
    if plan.op in ("delta", "pct_change") and lu != ru:
        return fail("conflicting", "incompatible_units")
    if plan.op != "delta" and not b:
        return fail("unsupported", "division_by_zero")

    if plan.op == "delta":
        out, unit = a - b, lu
    elif plan.op == "ratio":
        out, unit = a / b, None if lu == ru else f"{lu}/{ru}"
    else:
        out, unit = (a - b) * 100 / b, "%"
    exact_ratio = _ratio(out)
    scalar = _format_decimal(out, plan.display_scale)
    r_digest = _digest({
        "plan_digest": p_digest, "left": left_result.result_digest, "right": right_result.result_digest,
        "scalar": scalar, "exact_ratio": exact_ratio, "unit": unit,
    })
    return StructuredExecutionResult(
        requirement_id=requirement_id,
        status="supported",
        plan_digest=p_digest,
        result_digest=r_digest,
        source_kind=left_result.source_kind,
        document_id=f"{left_result.document_id}+{right_result.document_id}",
        artifact_id=f"{left_result.artifact_id}+{right_result.artifact_id}",
        source_version=f"{left_result.source_version}+{right_result.source_version}",
        published_version=f"{left_result.published_version}+{right_result.published_version}",
        operation="arithmetic",
        unit=unit,
        complete=True,
        scanned_rows=left_result.scanned_rows + right_result.scanned_rows,
        expected_total_rows=left_result.expected_total_rows + right_result.expected_total_rows,
        matched_rows=left_result.matched_rows + right_result.matched_rows,
        non_null_count=2,
        scalar_value=scalar,
        exact_ratio=exact_ratio,
        row_citations=left_result.row_citations + right_result.row_citations,
        lineage=left_result.lineage + right_result.lineage,
        execution_plan=plan,
    )
