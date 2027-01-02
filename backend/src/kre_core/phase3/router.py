"""Capability-aware Slice 2 router grounded strictly in committed workspace metadata."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Sequence

from src.kre_core.phase2 import (
    AggregateSpec,
    CommittedSnapshotReader,
    DatasetValueIndex,
    FORMAT_CAPABILITIES,
    PredicateNode,
    StructuredPlan,
    TabularDataset,
    TrustLevel,
    detect_and_parse_logs,
    ingest_csv_streaming,
    ingest_xlsx_workbook,
    pdf_table_to_dataset,
)

from .planner import PlannedRequirement, QueryPlanResult, RouteCapability, StructuredOperationSpec

__all__ = [
    "CapabilityRouteDecision",
    "RegisteredDatasetEntry",
    "load_registered_datasets_from_reader",
    "route_requirements",
]


@dataclass(frozen=True)
class RegisteredDatasetEntry:
    """Authorized tabular dataset registered for deterministic Phase 3 execution."""

    workspace_id: str
    source_id: str
    source_version: str
    source_format: str
    dataset: TabularDataset


@dataclass(frozen=True)
class CapabilityRouteDecision:
    requirement_id: str
    capability: RouteCapability
    status: Literal["routed", "ambiguous", "unsupported", "unresolved", "unavailable"]
    candidate_source_ids: tuple[str, ...] = ()
    matched_dataset_id: str | None = None
    matched_sheet_id: str | None = None
    matched_columns: tuple[str, ...] = ()
    km_soft_boosts: dict[str, float] | None = None
    structured_plan: StructuredPlan | None = None
    matched_dataset: TabularDataset | None = None
    reason: str = ""
    ambiguity_candidates: tuple[dict[str, Any], ...] = ()


def _norm_tok(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _col_matches(hint: str, col_header: str, col_norm: str) -> bool:
    h = _norm_tok(hint)
    if not h:
        return False
    hdr = _norm_tok(col_header)
    nm = _norm_tok(col_norm)
    if h == hdr or h == nm:
        return True
    # Match prefix tokens before parenthesized unit suffix (e.g., "amount" -> "amount (USD)").
    hdr_base = _norm_tok(col_header.split("(", 1)[0])
    if h == hdr_base:
        return True
    return h in nm.split() or h in hdr_base.split()


def _is_log_source(src_meta: dict[str, Any], regions: Sequence[dict[str, Any]]) -> bool:
    sid = str(src_meta.get("source_id", ""))
    fmt = str(src_meta.get("source_format", "")).lower()
    if sid.lower().endswith(".log"):
        return True
    if fmt != "txt":
        return False
    sample_lines = [
        str(r.get("raw_text", ""))
        for r in regions
        if str(r.get("source_id", "")) == sid and r.get("disposition") != "excluded"
    ][:25]
    if not sample_lines:
        return False
    parsed = detect_and_parse_logs(sample_lines)
    return parsed.parsed_count > 0


def _collect_pdf_table_datasets(
    reader: CommittedSnapshotReader,
    allowed_sources: set[str],
    existing_keys: set[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, TabularDataset]], list[str]]:
    out: list[tuple[str, str, TabularDataset]] = []
    errors: list[str] = []
    for r in reader.get_regions():
        if r.get("kind") != "table" or r.get("trust_level") != str(TrustLevel.VERIFIED):
            continue
        sid = str(r.get("source_id", ""))
        if sid not in allowed_sources:
            continue
        ev_id = str(r.get("evidence_id", ""))
        # Skip already-registered verified PDF tables to prevent duplicate candidate entries.
        if (sid, ev_id, ev_id) in existing_keys:
            continue
        # Non-PDF tables (e.g., DOCX tables with `rows` instead of `records`) must not emit PDF table load errors.
        sd = r.get("structured_data") or {}
        if isinstance(sd, dict) and (sd.get("excerpt_only") or (sd.get("rows") and "records" not in sd)):
            continue
        try:
            ds = reader.get_table_dataset(ev_id)
        except Exception as exc:
            errors.append(f"{sid}:{ev_id}:{type(exc).__name__}:{exc}")
            continue
        out.append((sid, "pdf_table", ds))
    return out, errors


def _value_index_narrow_keys(
    clause: str,
    value_index: DatasetValueIndex | None,
    allowed_sources: set[str],
    workspace_id: str,
) -> tuple[set[tuple[str, str, str]], bool]:
    """Return authorized (source_id, dataset_id, sheet_id) keys matched by value index, plus hit flag."""
    if value_index is None:
        return set(), False
    v_res = value_index.discover_for_query(
        clause,
        workspace_id=workspace_id,
        allowed_source_ids=sorted(allowed_sources),
    )
    if not v_res.candidates:
        return set(), False
    keys = {
        (c.source_id, c.dataset_id, c.sheet_id)
        for c in v_res.candidates
        if c.source_id in allowed_sources
    }
    return keys, bool(keys)


def _resolve_structured_route(
    pr: PlannedRequirement,
    sspec: StructuredOperationSpec,
    *,
    workspace_id: str,
    reader: CommittedSnapshotReader,
    registered_datasets: Sequence[RegisteredDatasetEntry],
    allowed_sources: set[str],
    src_meta_map: dict[str, dict[str, Any]],
    km_boosts: dict[str, float],
    value_index: DatasetValueIndex | None = None,
) -> CapabilityRouteDecision:
    candidates: list[tuple[str, str, TabularDataset]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    stale_version_hits: list[str] = []
    for entry in registered_datasets:
        if entry.workspace_id != workspace_id or entry.source_id not in allowed_sources:
            continue
        active_meta = src_meta_map.get(entry.source_id)
        if active_meta is None:
            continue
        active_ver = str(active_meta.get("source_version", ""))
        active_hash = str(active_meta.get("content_hash", ""))
        if (
            entry.source_version != active_ver
            or entry.dataset.descriptor.source_version != active_ver
            or entry.dataset.descriptor.content_hash != active_hash
        ):
            stale_version_hits.append(f"{entry.source_id}:{entry.source_version}!={active_ver}")
            continue
        key = (entry.source_id, entry.dataset.descriptor.dataset_id, entry.dataset.descriptor.sheet_id)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        cap_kind = "pdf_table" if entry.source_format == "pdf_table" else "structured_csv_xlsx"
        candidates.append((entry.source_id, cap_kind, entry.dataset))
    pdf_tables, table_load_errors = _collect_pdf_table_datasets(reader, allowed_sources, seen_keys)
    for sid, cap_kind, ds in pdf_tables:
        key = (sid, ds.descriptor.dataset_id, ds.descriptor.sheet_id)
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append((sid, cap_kind, ds))

    # Optional sheet/source narrowing strictly from metadata matches.
    if sspec.sheet_hint:
        sh = _norm_tok(sspec.sheet_hint)
        narrowed = [
            item for item in candidates
            if sh == _norm_tok(item[2].descriptor.sheet_name)
            or sh == _norm_tok(item[2].descriptor.sheet_id)
            or sh in _norm_tok(item[0])
        ]
        if narrowed:
            candidates = narrowed
    # Also narrow by dataset/source alias mentioned in the query (hyphen/underscore-agnostic).
    _q_norm_src = _norm_tok(sspec.raw_clause or pr.requirement.target)
    if _q_norm_src and len(candidates) > 1:
        _src_hits = []
        for item in candidates:
            _sid_toks = _norm_tok(item[0].rsplit("-", 1)[0] if "-" in item[0] else item[0]).split()
            if len(_sid_toks) >= 2 and " ".join(_sid_toks[:2]) in _q_norm_src:
                _src_hits.append(item)
            elif _sid_toks and len(_sid_toks[0]) >= 5 and _sid_toks[0] in _q_norm_src:
                _src_hits.append(item)
        if _src_hits:
            candidates = _src_hits

    # Never match an unanchored count_rows (no metric, no group_by, no filters) against every dataset.
    is_unanchored = (
        sspec.metric_hint is None
        and sspec.group_by_hint is None
        and not sspec.filter_hints
    )
    if is_unanchored and sspec.agg_fn == "count_rows":
        val_keys, has_val_hits = _value_index_narrow_keys(
            sspec.raw_clause or pr.requirement.target,
            value_index,
            allowed_sources,
            workspace_id,
        )
        if has_val_hits:
            narrowed_v = [
                item for item in candidates
                if (item[0], item[2].descriptor.dataset_id, item[2].descriptor.sheet_id) in val_keys
            ]
            if narrowed_v:
                candidates = narrowed_v
        elif not (len(candidates) == 1 and sspec.sheet_hint):
            err_suffix = f";table_load_errors={';'.join(table_load_errors)}" if table_load_errors else ""
            return CapabilityRouteDecision(
                requirement_id=pr.requirement.requirement_id,
                capability="structured_csv_xlsx",
                status="unavailable",
                candidate_source_ids=tuple(sorted(allowed_sources)),
                km_soft_boosts=km_boosts,
                reason=f"no_authorized_verified_dataset_or_column_match;unanchored_structured_query{err_suffix}",
            )

    matched_targets: list[tuple[str, str, TabularDataset, str | None, str | None, list[tuple[str, str, str]]]] = []
    for sid, cap_kind, ds in candidates:
        cols = ds.descriptor.columns
        col_id: str | None = None
        if sspec.metric_hint:
            hits = [c for c in cols if _col_matches(sspec.metric_hint, c.original_header, c.normalized_name)]
            if not hits:
                continue
            if len(hits) > 1:
                return CapabilityRouteDecision(
                    requirement_id=pr.requirement.requirement_id,
                    capability=cap_kind,  # type: ignore[arg-type]
                    status="ambiguous",
                    candidate_source_ids=(sid,),
                    matched_dataset_id=ds.descriptor.dataset_id,
                    matched_sheet_id=ds.descriptor.sheet_id,
                    reason=f"ambiguous_column:{sspec.metric_hint}",
                    ambiguity_candidates=tuple(
                        {"source_id": sid, "sheet_id": ds.descriptor.sheet_id, "column_id": c.column_id, "header": c.original_header}
                        for c in hits
                    ),
                )
            col_id = hits[0].column_id
        elif sspec.agg_fn != "count_rows":
            continue

        grp_id: str | None = None
        if sspec.group_by_hint:
            ghits = [c for c in cols if _col_matches(sspec.group_by_hint, c.original_header, c.normalized_name)]
            if not ghits:
                continue
            if len(ghits) > 1:
                return CapabilityRouteDecision(
                    requirement_id=pr.requirement.requirement_id,
                    capability=cap_kind,  # type: ignore[arg-type]
                    status="ambiguous",
                    candidate_source_ids=(sid,),
                    matched_dataset_id=ds.descriptor.dataset_id,
                    matched_sheet_id=ds.descriptor.sheet_id,
                    reason=f"ambiguous_group_column:{sspec.group_by_hint}",
                )
            grp_id = ghits[0].column_id

        resolved_filters: list[tuple[str, str, str]] = []
        filters_ok = True
        for fcol, fop, fval in sspec.filter_hints:
            fhits = [c for c in cols if _col_matches(fcol, c.original_header, c.normalized_name)]
            if len(fhits) != 1:
                filters_ok = False
                break
            resolved_filters.append((fhits[0].column_id, fop, fval))
        if not filters_ok:
            continue
        matched_targets.append((sid, cap_kind, ds, col_id, grp_id, resolved_filters))

    if not matched_targets:
        if stale_version_hits and not candidates:
            return CapabilityRouteDecision(
                requirement_id=pr.requirement.requirement_id,
                capability="structured_csv_xlsx",
                status="unavailable",
                candidate_source_ids=tuple(sorted(allowed_sources)),
                km_soft_boosts=km_boosts,
                reason=f"stale_source_version:{','.join(stale_version_hits)}",
            )
        stale_suffix = f";stale_skipped={','.join(stale_version_hits)}" if stale_version_hits else ""
        err_suffix = f";table_load_errors={';'.join(table_load_errors)}" if table_load_errors else ""
        return CapabilityRouteDecision(
            requirement_id=pr.requirement.requirement_id,
            capability="structured_csv_xlsx",
            status="unavailable",
            candidate_source_ids=tuple(sorted(allowed_sources)),
            km_soft_boosts=km_boosts,
            reason=f"no_authorized_verified_dataset_or_column_match{stale_suffix}{err_suffix}",
        )
    if len(matched_targets) > 1:
        # Try value-index narrowing when multiple datasets share generic columns or filters.
        val_keys, has_val_hits = _value_index_narrow_keys(
            sspec.raw_clause or pr.requirement.target,
            value_index,
            allowed_sources,
            workspace_id,
        )
        if has_val_hits:
            narrowed_m = [
                m for m in matched_targets
                if (m[0], m[2].descriptor.dataset_id, m[2].descriptor.sheet_id) in val_keys
            ]
            if narrowed_m:
                matched_targets = narrowed_m
    if len(matched_targets) > 1:
        return CapabilityRouteDecision(
            requirement_id=pr.requirement.requirement_id,
            capability=matched_targets[0][1],  # type: ignore[arg-type]
            status="ambiguous",
            candidate_source_ids=tuple(dict.fromkeys(m[0] for m in matched_targets)),
            reason="multiple_matching_datasets_or_sheets",
            ambiguity_candidates=tuple(
                {"source_id": m[0], "dataset_id": m[2].descriptor.dataset_id, "sheet_id": m[2].descriptor.sheet_id, "sheet_name": m[2].descriptor.sheet_name}
                for m in matched_targets
            ),
        )

    # Never emit an unfiltered deterministic count_rows plan when the query has real row filters
    # or ambiguous target sheets. Allow deterministic zero-LLM execution ONLY for an unambiguous
    # single-sheet full row count with no remaining filter qualifiers (e.g. "excluding the header").
    if is_unanchored and sspec.agg_fn == "count_rows":
        allow_det_full_count = False
        if len(matched_targets) == 1 and not sspec.group_by_hint and not sspec.filter_hints:
            from .hybrid_planner import _has_unparsed_filter_qualifier as _has_unp
            _m_ds = matched_targets[0][2]
            _tmp_plan = StructuredPlan(
                workspace_id=workspace_id,
                dataset_id=_m_ds.descriptor.dataset_id,
                sheet_id=_m_ds.descriptor.sheet_id,
                source_version=_m_ds.descriptor.source_version,
                aggregates=(AggregateSpec(alias="row_count", fn="count_rows"),),
            )
            _q_text = pr.requirement.target
            _has_quotes = ("\"" in _q_text) or ("'" in _q_text)
            _q_for_digits = _q_text.replace(_m_ds.descriptor.sheet_name, " ").replace(_m_ds.descriptor.source_id, " ")
            _has_filter_digits = bool(re.search(r"\b(?:19|20)\d{2}\b|\b\d{2,}\b", _q_for_digits))
            if not _has_quotes and not _has_filter_digits and not _has_unp(_q_text, _tmp_plan, _m_ds):
                allow_det_full_count = True
        if not allow_det_full_count and len(matched_targets) >= 1:
            return CapabilityRouteDecision(
                requirement_id=pr.requirement.requirement_id,
                capability=matched_targets[0][1],  # type: ignore[arg-type]
                status="ambiguous",
                candidate_source_ids=tuple(dict.fromkeys(m[0] for m in matched_targets)),
                matched_dataset_id=matched_targets[0][2].descriptor.dataset_id if len(matched_targets) == 1 else None,
                matched_sheet_id=matched_targets[0][2].descriptor.sheet_id if len(matched_targets) == 1 else None,
                reason="unanchored_structured_query_requires_planner",
                ambiguity_candidates=tuple(
                    {"source_id": m[0], "dataset_id": m[2].descriptor.dataset_id, "sheet_id": m[2].descriptor.sheet_id, "sheet_name": m[2].descriptor.sheet_name}
                    for m in matched_targets
                ),
            )

    sid, cap_kind, ds, col_id, grp_id, res_filters = matched_targets[0]
    # Single-record metric lookups must go through the planner/executor with entity filter binding
    # rather than executing an unanchored deterministic sum across all rows.
    if sspec.is_metric_lookup and not res_filters:
        return CapabilityRouteDecision(
            requirement_id=pr.requirement.requirement_id,
            capability=cap_kind,  # type: ignore[arg-type]
            status="ambiguous",
            candidate_source_ids=(sid,),
            matched_dataset_id=ds.descriptor.dataset_id,
            matched_sheet_id=ds.descriptor.sheet_id,
            reason="metric_lookup_requires_entity_filter_binding",
            ambiguity_candidates=({"source_id": sid, "dataset_id": ds.descriptor.dataset_id, "sheet_id": ds.descriptor.sheet_id, "sheet_name": ds.descriptor.sheet_name},),
        )
    pred: PredicateNode | None = None
    if len(res_filters) == 1:
        fc, fop, fv = res_filters[0]
        pred = PredicateNode(op=fop, column_id=fc, value=fv)  # type: ignore[arg-type]
    elif len(res_filters) > 1:
        pred = PredicateNode(op="and", children=tuple(PredicateNode(op=fop, column_id=fc, value=fv) for fc, fop, fv in res_filters))  # type: ignore[arg-type]

    plan = StructuredPlan(
        workspace_id=workspace_id,
        dataset_id=ds.descriptor.dataset_id,
        sheet_id=ds.descriptor.sheet_id,
        source_version=ds.descriptor.source_version,
        predicate=pred,
        group_by=(grp_id,) if grp_id else (),
        aggregates=(AggregateSpec(alias="metric", fn=sspec.agg_fn, column_id=col_id),),
        sort_by="metric" if grp_id else None,
        sort_desc=bool(grp_id),
    )
    matched_cols = tuple(c for c in (col_id, grp_id) if c)
    return CapabilityRouteDecision(
        requirement_id=pr.requirement.requirement_id,
        capability=cap_kind,  # type: ignore[arg-type]
        status="routed",
        candidate_source_ids=(sid,),
        matched_dataset_id=ds.descriptor.dataset_id,
        matched_sheet_id=ds.descriptor.sheet_id,
        matched_columns=matched_cols,
        km_soft_boosts=km_boosts,
        structured_plan=plan,
        matched_dataset=ds,
        reason=f"matched_{cap_kind}:{ds.descriptor.sheet_name}",
    )


def load_registered_datasets_from_reader(
    reader: CommittedSnapshotReader,
    *,
    explicit_source_ids: tuple[str, ...] | None = None,
) -> tuple[tuple[RegisteredDatasetEntry, ...], DatasetValueIndex]:
    """Load authorized CSV/XLSX datasets directly from committed source_artifacts metadata."""
    sources = reader.list_sources()
    allow = set(explicit_source_ids) if explicit_source_ids is not None else None
    entries: list[RegisteredDatasetEntry] = []
    vidx = DatasetValueIndex()
    ws_id = reader.workspace_id
    for src in sources:
        sid = str(src.get("source_id", ""))
        if allow is not None and sid not in allow:
            continue
        fmt = str(src.get("source_format", "")).lower()
        ver = str(src.get("source_version", "v1"))
        chash = str(src.get("content_hash", ""))
        arts = src.get("source_artifacts") or {}
        if not isinstance(arts, dict):
            continue
        if fmt == "csv" and arts.get("local_csv"):
            fp = Path(str(arts["local_csv"]))
            if not fp.is_file():
                continue
            try:
                ds = ingest_csv_streaming(fp, workspace_id=ws_id, source_id=sid, source_version=ver)
            except Exception:
                ds = ingest_csv_streaming(fp, workspace_id=ws_id, source_id=sid, source_version=ver, encoding="cp1252")
            if chash and ds.descriptor.content_hash != chash:
                continue
            entries.append(RegisteredDatasetEntry(ws_id, sid, ver, "csv", ds))
            vidx.add_dataset(ds)
        elif fmt in {"xlsx", "xlsm", "xls"}:
            fp_raw = arts.get("local_xlsx") or arts.get("converted_xlsx")
            if not fp_raw:
                continue
            fp = Path(str(fp_raw))
            if not fp.is_file():
                continue
            orig_sha = chash
            prov_raw = arts.get("provenance")
            if prov_raw and Path(str(prov_raw)).is_file():
                try:
                    prov_sha = str(json.loads(Path(str(prov_raw)).read_text(encoding="utf-8")).get("original_sha256", ""))
                    if prov_sha and chash and prov_sha != chash:
                        continue
                    orig_sha = prov_sha or chash
                except Exception:
                    continue
            for ds in ingest_xlsx_workbook(fp, workspace_id=ws_id, source_id=sid, source_version=ver):
                if orig_sha and arts.get("converted_xlsx") and not arts.get("local_xlsx"):
                    ds = replace(ds, descriptor=replace(ds.descriptor, content_hash=orig_sha))
                elif chash and ds.descriptor.content_hash != chash:
                    continue
                entries.append(RegisteredDatasetEntry(ws_id, sid, ver, "xlsx", ds))
                vidx.add_dataset(ds)
    # Also register strictly VERIFIED PDF table regions with structured records (never uncertain tables).
    for reg in reader.get_regions():
        if reg.get("kind") != "table" or reg.get("trust_level") != str(TrustLevel.VERIFIED):
            continue
        sid = str(reg.get("source_id", ""))
        if allow is not None and sid not in allow:
            continue
        if not ((reg.get("structured_data") or {}).get("records")):
            continue
        try:
            ds = pdf_table_to_dataset(reg)
        except Exception:
            continue
        entries.append(RegisteredDatasetEntry(ws_id, sid, str(reg.get("source_version", "v1")), "pdf_table", ds))
        vidx.add_dataset(ds)
    return tuple(entries), vidx


def route_requirements(
    plan_result: QueryPlanResult,
    reader: CommittedSnapshotReader,
    *,
    registered_datasets: Sequence[RegisteredDatasetEntry] = (),
    explicit_source_ids: tuple[str, ...] | None = None,
    value_index: DatasetValueIndex | None = None,
) -> tuple[CapabilityRouteDecision, ...]:
    """Route every planned requirement using actual workspace metadata and capability registries."""
    sources = reader.list_sources()
    all_ws_sources = {str(s["source_id"]) for s in sources}
    hard_scope = set(explicit_source_ids) if explicit_source_ids is not None else all_ws_sources
    regions = reader.get_regions()
    src_meta_map = {str(s["source_id"]): s for s in sources}
    decisions: list[CapabilityRouteDecision] = []

    for pr in plan_result.planned_requirements:
        if pr.route_capability == "unsupported":
            decisions.append(
                CapabilityRouteDecision(
                    requirement_id=pr.requirement.requirement_id,
                    capability="unsupported",
                    status="unsupported",
                    candidate_source_ids=tuple(sorted(hard_scope)),
                    reason=pr.unresolved_reason or "unsupported_capability",
                )
            )
            continue

        req_scope = hard_scope
        if explicit_source_ids is None and pr.requirement.source_constraints:
            narrowed = set(pr.requirement.source_constraints) & hard_scope
            if narrowed:
                req_scope = narrowed

        km_boosts = reader.score_map_boost(pr.requirement.target)

        if pr.structured_spec is not None:
            decisions.append(
                _resolve_structured_route(
                    pr,
                    pr.structured_spec,
                    workspace_id=reader.workspace_id,
                    reader=reader,
                    registered_datasets=registered_datasets,
                    allowed_sources=req_scope,
                    src_meta_map=src_meta_map,
                    km_boosts=km_boosts,
                    value_index=value_index,
                )
            )
            continue

        # Detect TXT log sources from actual workspace metadata and content profiles.
        if req_scope and all(sid in src_meta_map and _is_log_source(src_meta_map[sid], regions) for sid in req_scope):
            decisions.append(
                CapabilityRouteDecision(
                    requirement_id=pr.requirement.requirement_id,
                    capability="txt_log",
                    status="routed",
                    candidate_source_ids=tuple(sorted(req_scope)),
                    km_soft_boosts=km_boosts,
                    reason=f"txt_log_profiles={','.join(FORMAT_CAPABILITIES['txt_logs']['profiles'])}",
                )
            )
            continue

        decisions.append(
            CapabilityRouteDecision(
                requirement_id=pr.requirement.requirement_id,
                capability=pr.route_capability,
                status="routed" if req_scope else "unavailable",
                candidate_source_ids=tuple(sorted(req_scope)),
                km_soft_boosts=km_boosts,
                reason=f"routed_{pr.route_capability}",
            )
        )
    return tuple(decisions)
