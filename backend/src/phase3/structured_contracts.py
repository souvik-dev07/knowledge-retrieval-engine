"""Typed contracts for Phase 3 Slice 4 structured planning and execution."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

StructuredOp = Literal["select", "count", "sum", "avg", "min", "max", "group_by", "arithmetic", "schema"]
FilterOp = Literal["eq", "ne", "gt", "gte", "lt", "lte", "in", "contains", "is_null", "is_not_null"]
ArithmeticOp = Literal["delta", "ratio", "pct_change"]
SortOrder = Literal["asc", "desc"]
StructuredSourceKind = Literal["dataset", "pdf_table"]
StructuredStatus = Literal["supported", "unsupported", "ambiguous", "over_budget", "unavailable", "conflicting"]


class ColumnPredicate(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    column: str | int
    op: FilterOp
    value: str | int | float | bool | list[str | int | float] | None = None


class SortKey(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    column: str | int
    order: SortOrder = "asc"


class StructuredPlan(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    plan_id: str
    source_kind: StructuredSourceKind
    document_id: str
    sheet_id: str | int | None = None
    block_id: str | None = None
    continuation_block_ids: tuple[str, ...] = ()
    operation: StructuredOp
    select_columns: tuple[str | int, ...] = ()
    unique_selection: bool = False
    target_column: str | int | None = None
    group_by_columns: tuple[str | int, ...] = ()
    predicates: tuple[ColumnPredicate, ...] = ()
    sort_keys: tuple[SortKey, ...] = ()
    display_scale: int | None = Field(default=None, ge=0, le=12)
    expected_unit: str | None = None
    limit: int = Field(default=50, ge=1, le=50)
    cursor: str | None = None
    max_scanned_rows: int = Field(default=100_000, ge=1, le=100_000)
    max_groups: int = Field(default=1_000, ge=1, le=1_000)
    max_working_bytes: int = Field(default=16 * 1024 * 1024, ge=1024, le=16 * 1024 * 1024)


class ArithmeticPlan(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    plan_id: str
    op: ArithmeticOp
    left: StructuredPlan
    right: StructuredPlan
    display_scale: int | None = Field(default=None, ge=0, le=12)


class StructuredRowCitation(BaseModel, frozen=True):
    document_id: str
    source_version: str
    published_version: str
    artifact_id: str
    sheet_id: str | None = None
    block_id: str | None = None
    row_number: int
    page: int | None = None
    cell_coordinates: tuple[tuple[int, int, int], ...] = ()


class StructuredGroupValue(BaseModel, frozen=True):
    group_key: tuple[str | None, ...]
    count: int
    non_null_count: int
    null_count: int
    value: str | None = None
    exact_ratio: tuple[str, str] | None = None


class StructuredLineage(BaseModel, frozen=True):
    source_kind: StructuredSourceKind
    workspace_id: str
    document_id: str
    publication_id: str
    artifact_id: str
    source_version: str
    published_version: str
    sheet_id: str | None = None
    grid_block_ids: tuple[str, ...] = ()
    column_ids: tuple[str, ...]
    plan_digest: str
    scanned_rows: int
    matched_rows: int
    selection_sha256: str


class StructuredExecutionResult(BaseModel, frozen=True):
    requirement_id: str
    status: StructuredStatus
    reason: str | None = None
    plan_digest: str
    result_digest: str
    source_kind: StructuredSourceKind
    document_id: str
    artifact_id: str
    source_version: str
    published_version: str
    sheet_id: str | None = None
    block_id: str | None = None
    operation: StructuredOp
    selected_columns: tuple[str, ...] = ()
    unit: str | None = None
    complete: bool
    scanned_rows: int
    expected_total_rows: int
    matched_rows: int
    non_null_count: int = 0
    null_count: int = 0
    scalar_value: str | None = None
    exact_ratio: tuple[str, str] | None = None
    rows: tuple[dict[str, str | bool | None], ...] = ()
    groups: tuple[StructuredGroupValue, ...] = ()
    row_citations: tuple[StructuredRowCitation, ...] = ()
    next_cursor: str | None = None
    has_more: bool = False
    working_bytes: int = 0
    lineage: tuple[StructuredLineage, ...] = ()
    execution_plan: StructuredPlan | ArithmeticPlan | None = None
