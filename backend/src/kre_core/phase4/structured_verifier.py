"""Independent Phase 4 verification of deterministic structured execution results."""

from __future__ import annotations

import re
from typing import Any, Sequence

from src.kre_core.phase2 import CommittedSnapshotReader, ExecutionResult
from src.kre_core.phase3 import DirectStructuredResult, HybridPlanningOutcome

from .contracts import StructuredVerificationResult

__all__ = [
    "verify_direct_structured_result",
    "verify_execution_result",
]

_AVG_QUERY_RE = re.compile(r"\b(?:average|avg|mean)\b", re.IGNORECASE)
_SUM_QUERY_RE = re.compile(r"\b(?:sum|total|combined)\b", re.IGNORECASE)
_PCT_CHANGE_RE = re.compile(r"\b(?:percentage|percent|%)\s+change\b|\bgrowth\s+rate\b", re.IGNORECASE)
_DELTA_QUERY_RE = re.compile(r"\b(?:difference|delta|change\s+in\s+(?:amount|count|value)|how\s+much\s+more|how\s+much\s+less)\b", re.IGNORECASE)


def _check_locators(locators: Sequence[dict[str, Any]], source_format: str) -> tuple[str, list[str]]:
    if not locators:
        return "none", []
    reasons: list[str] = []
    kinds: set[str] = set()
    for loc in locators:
        if not isinstance(loc, dict):
            reasons.append("non_dict_record_locator")
            continue
        k = str(loc.get("kind", "")).lower()
        kinds.add(k)
        if k == "csv_row" or source_format == "csv":
            rn = loc.get("row_number")
            le = loc.get("line_end")
            if not isinstance(rn, int) or isinstance(rn, bool) or rn < 1:
                reasons.append("csv_missing_row_number")
            if le is not None and (not isinstance(le, int) or isinstance(le, bool) or le < (rn or 0)):
                reasons.append("csv_invalid_line_end")
        elif source_format in {"xlsx", "xls"} or "xlsx" in k or "sheet" in loc:
            if loc.get("row_number") is None and not loc.get("sheet_id") and not loc.get("sheet_name"):
                reasons.append("xlsx_missing_sheet_or_row_locator")
        elif source_format == "pdf":
            if loc.get("pdf_page_number") is None and loc.get("row_number") is None:
                reasons.append("pdf_table_missing_page_or_row_locator")
    kind_label = sorted(kinds)[0] if len(kinds) == 1 else ("mixed" if kinds else "unknown")
    return kind_label, list(dict.fromkeys(reasons))


def _check_intent_consistency(query: str, computed_values: dict[str, Any], units: dict[str, str | None]) -> list[str]:
    warns: list[str] = []
    if not query or not computed_values:
        return warns
    keys_low = " ".join(computed_values.keys()).lower()
    units_low = " ".join(str(v or "") for v in units.values()).lower()
    if _PCT_CHANGE_RE.search(query) and not ("pct" in keys_low or "percent" in keys_low or "%" in units_low or "change" in keys_low):
        warns.append("query_requests_percentage_change_check_metric_unit")
    elif _DELTA_QUERY_RE.search(query) and not _PCT_CHANGE_RE.search(query) and "%" in units_low and "delta" not in keys_low and "diff" not in keys_low:
        warns.append("query_requests_delta_but_result_uses_percent_unit")
    if _AVG_QUERY_RE.search(query) and not _SUM_QUERY_RE.search(query) and any(t in keys_low for t in ("sum", "total")) and "avg" not in keys_low and "mean" not in keys_low:
        warns.append("query_requests_average_but_alias_indicates_sum")
    return warns


def verify_direct_structured_result(
    direct: DirectStructuredResult,
    *,
    requirement_id: str,
    query: str,
    reader: CommittedSnapshotReader,
    live_sources_by_id: dict[str, dict[str, Any]],
    explicit_source_ids: tuple[str, ...] | None = None,
    hybrid_outcome: HybridPlanningOutcome | None = None,
) -> StructuredVerificationResult:
    """Verify DirectStructuredResult independently against live snapshot, contracts, and locators."""
    reasons: list[str] = []
    warnings: list[str] = list(direct.warnings or ())

    if hybrid_outcome is not None and hybrid_outcome.status in {"rejected", "clarification_required", "unresolved", "budget_exceeded"}:
        reasons.append(f"planner_status:{hybrid_outcome.status}:{hybrid_outcome.validation_error}")

    if explicit_source_ids is not None and direct.source_id not in set(explicit_source_ids):
        reasons.append(f"unauthorized_source:{direct.source_id}")

    src = live_sources_by_id.get(direct.source_id)
    if src is None:
        reasons.append(f"source_missing_in_live_snapshot:{direct.source_id}")
        src_fmt = ""
    else:
        src_fmt = str(src.get("source_format", "")).lower()
        live_ver = str(src.get("source_version", ""))
        if live_ver and direct.source_version != live_ver:
            reasons.append(f"stale_source_version:{direct.source_version}!={live_ver}")

    if direct.status != "COMPLETE":
        reasons.append(f"exec_status:{direct.status}")
    if not direct.direct_answer_eligible:
        reasons.extend(direct.ineligibility_reasons or ("not_direct_answer_eligible",))
    if not direct.selection_digest:
        reasons.append("missing_selection_digest")

    for k, cnt in (direct.aggregate_matched_counts or {}).items():
        if not isinstance(cnt, int) or cnt < 0:
            reasons.append(f"invalid_aggregate_matched_count:{k}")
        if cnt == 0 and direct.computed_values.get(k) is None:
            reasons.append(f"empty_aggregate_subset:{k}")

    is_pure_count_zero = (
        bool(direct.computed_values)
        and direct.matched_rows == 0
        and all(v == 0 and (direct.units or {}).get(k) == "rows" for k, v in direct.computed_values.items())
    )
    loc_kind, loc_errs = _check_locators(direct.record_locators, src_fmt)
    if not direct.record_locators and not is_pure_count_zero:
        reasons.append("missing_record_locators")
    reasons.extend(loc_errs)

    if direct.computed_values and all(v is None for v in direct.computed_values.values()):
        reasons.append("all_computed_values_null")
    elif direct.computed_values and any(v is None for v in direct.computed_values.values()):
        reasons.append("partial_null_computed_value")

    if not direct.computed_values and len(direct.rows) == 0:
        reasons.append("no_computed_values_or_rows")

    # Confirm non-revoked source via live reader snapshot.
    try:
        reader.assert_active_and_authorized(source_ids=(direct.source_id,))
    except (PermissionError, RuntimeError) as exc:
        reasons.append(f"live_auth_failed:{exc}")

    warnings.extend(_check_intent_consistency(query, direct.computed_values, direct.units))
    if direct.rejected_rows > 0:
        warnings.append(f"rejected_rows_present:{direct.rejected_rows}")

    dedup_reasons = tuple(dict.fromkeys(reasons))
    return StructuredVerificationResult(
        requirement_id=requirement_id,
        verified=not dedup_reasons,
        status=direct.status,
        direct_answer_eligible=direct.direct_answer_eligible and not dedup_reasons,
        planning_mode=direct.planning_mode,
        source_id=direct.source_id,
        source_version=direct.source_version,
        dataset_id=direct.dataset_id,
        sheet_id=direct.sheet_id,
        computed_values=dict(direct.computed_values),
        rows=tuple(direct.rows),
        units=dict(direct.units),
        aggregate_matched_counts=dict(direct.aggregate_matched_counts),
        null_counts=dict(direct.null_counts),
        selection_digest=direct.selection_digest,
        record_locators=tuple(direct.record_locators),
        locator_kind=loc_kind,
        reasons=dedup_reasons,
        warnings=tuple(dict.fromkeys(warnings)),
        extrema_labels=dict(getattr(direct, "extrema_labels", {}) or {}),
    )


def verify_execution_result(
    exec_res: ExecutionResult,
    *,
    requirement_id: str,
    source_id: str,
    query: str,
    reader: CommittedSnapshotReader,
    live_sources_by_id: dict[str, dict[str, Any]],
    explicit_source_ids: tuple[str, ...] | None = None,
    dataset: Any | None = None,
) -> StructuredVerificationResult:
    """Adapt and verify a raw Phase 2 ExecutionResult emitted inside Slice3QueryResult."""
    from src.kre_core.phase3 import format_direct_structured_result

    direct = format_direct_structured_result(
        exec_res,
        source_id=source_id,
        source_version=exec_res.source_version,
        planning_mode="deterministic_zero_llm",
        dataset=dataset,
        query=query,
    )
    return verify_direct_structured_result(
        direct,
        requirement_id=requirement_id,
        query=query,
        reader=reader,
        live_sources_by_id=live_sources_by_id,
        explicit_source_ids=explicit_source_ids,
    )
