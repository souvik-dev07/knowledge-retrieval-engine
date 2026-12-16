"""Typed streaming executor over DatasetProvider and verified canonical PDF grids."""

from __future__ import annotations

import base64
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from hashlib import sha256
import json
import sys

from phase1.datasets.contracts import Cell, ColumnProfile, RowRecord
from phase2.datasets.contracts import DatasetProvider
from phase2.pipeline import PublicationCommitStore
from phase2.pipeline.contracts import CommitPointer

from .structured_contracts import (
    ArithmeticPlan,
    ColumnPredicate,
    SortKey,
    StructuredExecutionResult,
    StructuredGroupValue,
    StructuredOp,
    StructuredPlan,
    StructuredRowCitation,
    StructuredSourceKind,
    StructuredStatus,
)
from .structured_grid import load_verified_pdf_grid


@dataclass(frozen=True, slots=True)
class _TypedCell:
    is_null: bool
    display: str | None
    sort_value: tuple[int, object]
    numeric: Decimal | None
    unit: str | None
    unverified_formula: bool = False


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


def _format_decimal(value: Decimal, scale: int | None) -> str:
    if scale is not None:
        q = Decimal(10) ** -scale
        return str(value.quantize(q, rounding=ROUND_HALF_EVEN))
    normalized = value.normalize()
    s = format(normalized, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def _cell_from_dataset(cell: Cell) -> _TypedCell:
    if cell.cache_status in ("unverified", "missing", "unavailable"):
        return _TypedCell(True, None, (1, ""), None, cell.unit, unverified_formula=True)
    if cell.type == "null" or cell.value is None or (cell.type == "string" and not str(cell.value).strip()):
        return _TypedCell(True, None, (1, ""), None, cell.unit)
    if cell.type in ("integer", "decimal"):
        dec = Decimal(str(cell.value))
        return _TypedCell(False, str(cell.value), (0, dec), dec, cell.unit)
    if cell.type == "boolean":
        return _TypedCell(False, "true" if cell.value else "false", (0, int(bool(cell.value))), None, cell.unit)
    text = str(cell.value)
    return _TypedCell(False, text, (0, text.casefold()), None, cell.unit)


def _to_decimal(val: object) -> Decimal | None:
    if isinstance(val, Decimal):
        return val
    if isinstance(val, bool) or val is None:
        return None
    try:
        return Decimal(str(val).strip().replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


def _matches_predicate(cell: _TypedCell, pred: ColumnPredicate) -> bool:
    if pred.op == "is_null":
        return cell.is_null
    if pred.op == "is_not_null":
        return not cell.is_null
    if cell.is_null:
        return False

    if pred.op == "in":
        if not isinstance(pred.value, list):
            return False
        if cell.numeric is not None:
            targets = [_to_decimal(v) for v in pred.value]
            return any(t is not None and cell.numeric == t for t in targets)
        return (cell.display or "").casefold() in {str(v).casefold() for v in pred.value}

    if pred.op == "contains":
        return str(pred.value or "").casefold() in (cell.display or "").casefold()

    if cell.numeric is not None:
        rhs = _to_decimal(pred.value)
        if rhs is not None:
            if pred.op == "eq":
                return cell.numeric == rhs
            if pred.op == "ne":
                return cell.numeric != rhs
            if pred.op == "gt":
                return cell.numeric > rhs
            if pred.op == "gte":
                return cell.numeric >= rhs
            if pred.op == "lt":
                return cell.numeric < rhs
            if pred.op == "lte":
                return cell.numeric <= rhs
            return False

    lhs_str = (cell.display or "").casefold()
    rhs_str = str(pred.value if pred.value is not None else "").casefold()
    if pred.op == "eq":
        return lhs_str == rhs_str
    if pred.op == "ne":
        return lhs_str != rhs_str
    if pred.op == "gt":
        return lhs_str > rhs_str
    if pred.op == "gte":
        return lhs_str >= rhs_str
    if pred.op == "lt":
        return lhs_str < rhs_str
    if pred.op == "lte":
        return lhs_str <= rhs_str
    return False


def _encode_select_cursor(plan_digest: str, offset: int) -> str:
    body = {"p": plan_digest, "o": offset}
    body["c"] = _digest(body)
    return base64.urlsafe_b64encode(json.dumps(body, sort_keys=True).encode("utf-8")).decode("ascii")


def _decode_select_cursor(cursor: str, plan_digest: str) -> int | None:
    try:
        body = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8"))
        chk = body.pop("c", None)
        if chk != _digest(body) or body.get("p") != plan_digest:
            return None
        offset = body.get("o")
        return offset if type(offset) is int and offset >= 0 else None
    except Exception:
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
    cursor_digest = _digest(plan.model_dump(mode="json", exclude={"cursor"}))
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
    col_ids: tuple[str, ...] | None,
    names_confirmed: bool,
    source_kind: StructuredSourceKind,
    document_id: str,
    artifact_id: str,
    source_version: str,
    published_version: str,
    sheet_id: str | None = None,
    block_id: str | None = None,
) -> StructuredExecutionResult:
    p_digest = _digest(plan.model_dump(mode="json"))
    cursor_digest = _digest(plan.model_dump(mode="json", exclude={"cursor"}))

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

    def resolve_sel(sel: str | int) -> tuple[int | None, str | None]:
        return _resolve_column_index(sel, col_names=col_names, col_ids=col_ids, names_confirmed=names_confirmed)

    pred_indices: list[tuple[int, ColumnPredicate]] = []
    for pred in plan.predicates:
        idx, err = resolve_sel(pred.column)
        if err is not None or idx is None:
            return fail("ambiguous" if err == "ambiguous_column" else "unsupported", err or "unknown_column")
        pred_indices.append((idx, pred))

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

    offset = 0
    if plan.cursor is not None:
        if plan.operation != "select":
            return fail("unsupported", "cursor_only_supported_for_select")
        decoded = _decode_select_cursor(plan.cursor, cursor_digest)
        if decoded is None:
            return fail("unsupported", "invalid_or_mismatched_cursor")
        offset = decoded

    scanned = 0
    matched = 0
    non_null_count = 0
    null_count = 0
    working_bytes = 0
    observed_units: set[str] = set()
    total_sum = Decimal(0)
    min_val: Decimal | None = None
    max_val: Decimal | None = None

    # group_key -> [count, non_null, null, sum, min, max]
    groups: dict[tuple[str | None, ...], list] = {}
    selected_rows: list[_NormalizedRow] = []

    for row in rows_iter:
        scanned += 1
        if scanned > plan.max_scanned_rows:
            return fail("over_budget", "scan_row_budget_exceeded", scanned)

        if any(row.cells[idx].unverified_formula for idx, _ in pred_indices):
            return fail("unsupported", "unverified_formula_cell", scanned)
        if not all(_matches_predicate(row.cells[idx], pred) for idx, pred in pred_indices):
            continue

        matched += 1
        if target_idx is not None:
            tcell = row.cells[target_idx]
            if tcell.unverified_formula:
                return fail("unsupported", "unverified_formula_cell", scanned)
            if tcell.unit:
                observed_units.add(tcell.unit)
                if len(observed_units) > 1:
                    return fail("conflicting", "incompatible_units", scanned)
                if plan.expected_unit and tcell.unit.casefold() != plan.expected_unit.casefold():
                    return fail("conflicting", "incompatible_units", scanned)
            if tcell.is_null:
                null_count += 1
            else:
                if plan.operation in ("sum", "avg", "min", "max") and tcell.numeric is None:
                    return fail("unsupported", "non_numeric_target_cell", scanned)
                non_null_count += 1
                if tcell.numeric is not None:
                    total_sum += tcell.numeric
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
                acc = [0, 0, 0, Decimal(0), None, None]
                groups[gkey] = acc
                working_bytes += sys.getsizeof(gkey) + 128
            acc[0] += 1
            if target_idx is not None:
                tcell = row.cells[target_idx]
                if tcell.is_null:
                    acc[2] += 1
                else:
                    acc[1] += 1
                    if tcell.numeric is not None:
                        acc[3] += tcell.numeric
                        acc[4] = tcell.numeric if acc[4] is None or tcell.numeric < acc[4] else acc[4]
                        acc[5] = tcell.numeric if acc[5] is None or tcell.numeric > acc[5] else acc[5]
            if working_bytes > plan.max_working_bytes:
                return fail("over_budget", "working_memory_budget_exceeded", scanned)

        if plan.operation == "select":
            if any(row.cells[si].unverified_formula for si in select_indices):
                return fail("unsupported", "unverified_formula_cell", scanned)
            row_bytes = sum(len((row.cells[si].display or "").encode("utf-8")) + 32 for si in select_indices) + 64
            working_bytes += row_bytes
            if working_bytes > plan.max_working_bytes:
                return fail("over_budget", "working_memory_budget_exceeded", scanned)
            selected_rows.append(row)

    if scanned != expected_total_rows:
        return fail("unavailable", "incomplete_selection", scanned)

    unit = next(iter(observed_units)) if len(observed_units) == 1 else plan.expected_unit
    selected_col_names = tuple(col_names[i] for i in select_indices)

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
    elif plan.operation == "sum":
        scalar_value = _format_decimal(total_sum, plan.display_scale) if non_null_count > 0 else None
    elif plan.operation == "avg":
        if non_null_count > 0:
            exact_ratio = (_format_decimal(total_sum, None), str(non_null_count))
            avg_dec = total_sum / Decimal(non_null_count)
            scalar_value = _format_decimal(avg_dec, plan.display_scale)
    elif plan.operation == "min":
        scalar_value = _format_decimal(min_val, plan.display_scale) if min_val is not None else None
    elif plan.operation == "max":
        scalar_value = _format_decimal(max_val, plan.display_scale) if max_val is not None else None
    elif plan.operation == "group_by":
        for gkey in sorted(groups.keys(), key=lambda k: tuple("" if x is None else x for x in k)):
            cnt, nnc, nc, gsum, _gmin, _gmax = groups[gkey]
            g_val = str(cnt) if target_idx is None else (_format_decimal(gsum, plan.display_scale) if nnc > 0 else None)
            group_results.append(
                StructuredGroupValue(
                    group_key=gkey,
                    count=cnt,
                    non_null_count=nnc,
                    null_count=nc,
                    value=g_val,
                )
            )
    elif plan.operation == "select":
        if sort_indices:
            for idx, skey in reversed(sort_indices):
                reverse = skey.order == "desc"
                selected_rows.sort(
                    key=lambda r: (
                        r.cells[idx].is_null if not reverse else not r.cells[idx].is_null,
                        r.cells[idx].sort_value,
                        r.row_number,
                    ),
                    reverse=reverse,
                )
        page_rows = selected_rows[offset : offset + plan.limit]
        has_more = offset + plan.limit < len(selected_rows)
        if has_more:
            next_cursor = _encode_select_cursor(cursor_digest, offset + len(page_rows))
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
                    cell_coordinates=r.cell_coordinates,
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
    )


def execute_dataset_plan(
    provider: DatasetProvider,
    workspace_id: str,
    pointer: CommitPointer,
    plan: StructuredPlan,
    *,
    requirement_id: str,
) -> StructuredExecutionResult:
    """Execute a typed structured plan over a pinned Phase 2 DatasetProvider."""
    if not pointer.dataset_id:
        return _error_result(requirement_id, plan, status="unavailable", reason="missing_dataset_id", document_id=pointer.document_id)
    try:
        discovery_ref, sheet = provider.resolve_sheet(
            workspace_id,
            pointer.dataset_id,
            plan.sheet_id,
            expected_artifact_id=pointer.dataset_artifact_id,
            expected_source_version=pointer.source_version,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        return _error_result(
            requirement_id,
            plan,
            status="unavailable",
            reason=f"dataset_unavailable:{exc}",
            document_id=pointer.document_id,
        )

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
    header_rows = 0

    def _iter_rows() -> Iterable[_NormalizedRow]:
        nonlocal total_streamed, header_rows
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
                header_rows += 1
                continue
            yield _NormalizedRow(
                row_number=rec.source_row,
                page=None,
                block_id=None,
                cell_coordinates=(),
                cells=tuple(_cell_from_dataset(c) for c in rec.cells),
            )

    res = _execute_rows(
        requirement_id,
        plan,
        rows_iter=_iter_rows(),
        expected_total_rows=max(0, sheet.record_count - (1 if sheet.header_row is not None else 0)),
        col_names=col_names,
        col_ids=col_ids,
        names_confirmed=names_confirmed,
        source_kind="dataset",
        document_id=pointer.document_id,
        artifact_id=discovery_ref.artifact_id,
        source_version=pointer.source_version,
        published_version=pointer.published_version,
        sheet_id=sheet.sheet_id,
    )
    if res.status == "supported" and total_streamed != sheet.record_count:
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
) -> StructuredExecutionResult:
    """Execute a typed structured plan over a verified canonical PDF table grid."""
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
    )
    if err is not None or grid is None:
        return _error_result(
            requirement_id,
            plan,
            status="unsupported" if err != "missing_table_block" else "unavailable",
            reason=err or "unverified_table_grid",
            document_id=pointer.document_id,
            artifact_id=retained.digest,
            source_version=pointer.source_version,
            published_version=pointer.published_version,
            block_id=plan.block_id,
        )

    def _iter_rows() -> Iterable[_NormalizedRow]:
        for row in grid.rows:
            yield _NormalizedRow(
                row_number=row.row_number,
                page=row.page_number,
                block_id=row.block_id,
                cell_coordinates=row.cell_coordinates,
                cells=tuple(
                    _TypedCell(
                        is_null=c.is_null,
                        display=None if c.is_null else c.raw,
                        sort_value=(1, "") if c.is_null else ((0, c.numeric) if c.numeric is not None else (0, c.raw.casefold())),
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
        expected_total_rows=len(grid.rows),
        col_names=grid.headers,
        col_ids=None,
        names_confirmed=True,
        source_kind="pdf_table",
        document_id=pointer.document_id,
        artifact_id=grid.artifact_id,
        source_version=grid.source_version,
        published_version=grid.published_version,
        block_id=grid.block_id,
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
    cursor_digest = _digest(plan.model_dump(mode="json", exclude={"cursor"}))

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

    if left_result.status != "supported" or right_result.status != "supported":
        return fail("unsupported", f"operand_failed:{left_result.reason or right_result.reason}")
    if left_result.scalar_value is None or right_result.scalar_value is None:
        return fail("unsupported", "missing_operand_value")

    a = _to_decimal(left_result.scalar_value)
    b = _to_decimal(right_result.scalar_value)
    if a is None or b is None:
        return fail("unsupported", "non_numeric_operand_value")

    lu = (left_result.unit or "").casefold()
    ru = (right_result.unit or "").casefold()
    if plan.op in ("delta", "pct_change") and lu != ru:
        return fail("conflicting", "incompatible_units")

    if plan.op == "delta":
        out = a - b
        unit = left_result.unit
        exact_ratio = None
    elif plan.op == "ratio":
        if b == 0:
            return fail("unsupported", "division_by_zero")
        out = a / b
        unit = None if lu == ru else f"{left_result.unit or '1'}/{right_result.unit or '1'}"
        exact_ratio = (str(a), str(b))
    else:  # pct_change
        if b == 0:
            return fail("unsupported", "division_by_zero")
        out = ((a - b) / b) * Decimal(100)
        unit = "%"
        exact_ratio = (str((a - b) * Decimal(100)), str(b))

    scalar = _format_decimal(out, plan.display_scale)
    r_digest = _digest({
        "plan_digest": p_digest,
        "op": plan.op,
        "left": left_result.result_digest,
        "right": right_result.result_digest,
        "scalar": scalar,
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
    )
