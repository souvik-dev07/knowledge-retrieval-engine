"""Select bounded residual repair work in dispatch priority order."""

import shutil
from dataclasses import dataclass, replace

from aws.payroll import Scope, UsageLedger
from phase1.repair.contracts import (
    RepairIssue,
    _DamagedRegion,
    _Heading,
    _ImageAsset,
)
from phase1.repair.plan import FigureTargets, RepairChanges, RepairPlan
from phase1.repair.source import RepairSource


@dataclass(frozen=True, slots=True)
class PendingTargets:
    pending_headings: list[_Heading]
    pending_regions: list[_DamagedRegion]
    pending_source_figures: list[str]
    pending_assets: list[_ImageAsset]
    dispatch_limit: int


def available_image_requests(ledger: UsageLedger | None, scope: Scope) -> int | None:
    if ledger is None:
        return None
    try:
        local = ledger.snapshot(scope)
    except KeyError:
        local = None
    bounds = []
    for snapshot in (local, ledger.global_snapshot()):
        if snapshot is None:
            continue
        spent = snapshot.confirmed + snapshot.uncertain + snapshot.reserved
        bounds.append(0 if snapshot.blocked else max(0, snapshot.limit.calls - spent.calls))
        if snapshot.limit.image_requests:
            bounds.append(max(0, snapshot.limit.image_requests - spent.image_requests))
    return min(bounds) if bounds else None


def _select_images(source, figures, changes, regions, figure_ids, assets, capacity, *, local_ocr_ids=()):
    """Rank source regions before rendering and account for page-batched repairs."""
    used = set()
    kept_regions, kept_figures, kept_assets = [], [], []
    local_ocr = set(local_ocr_ids)

    def defer(key):
        if key in used:
            return "duplicate_repair_region"
        if capacity is not None and len(used) >= capacity:
            return "image_budget_deferred"
        used.add(key)
        return None

    def add_region(reg):
        if reg.target_id in local_ocr:
            # Deterministic local Tesseract OCR uses zero paid provider image quota.
            kept_regions.append(reg)
            return
        batch = reg.target_id.startswith("fragment-")
        key = ("page_batch", reg.page) if batch else (
            reg.kind, reg.page, tuple(reg.bbox or ()), reg.start_line, reg.end_line
        )
        if batch and key in used:
            kept_regions.append(reg)
        elif reason := defer(key):
            changes.issues.append(RepairIssue(reg.kind, reg.start_line + 1 if reg.start_line < len(source.lines) else None,
                                              reg.page, reg.target_id, reason))
        else:
            kept_regions.append(reg)

    def add_figure(ident):
        figure = figures.source_figures[ident]
        key = ("figure", figure.page, tuple(figure.bbox or ())) if figure.bbox else ("figure", ident)
        if reason := defer(key):
            changes.issues.extend(replace(issue, reason=reason) for issue in figure.issues)
        else:
            kept_figures.append(ident)

    if capacity is None:
        for reg in regions:
            add_region(reg)
        for ident in figure_ids:
            add_figure(ident)
    else:
        structural = {"ocr", "formula", "table"}
        for reg in regions:
            if reg.kind in structural:
                add_region(reg)
        for ident in figure_ids:
            if ident.startswith("figure-"):
                add_figure(ident)
        for reg in regions:
            if reg.kind not in structural:
                add_region(reg)
        for ident in figure_ids:
            if not ident.startswith("figure-"):
                add_figure(ident)
    for asset in assets:
        if capacity is not None and len(used) >= capacity:
            changes.issues.extend(replace(issue, reason="image_budget_deferred") for issue in figures.images[asset])
        else:
            used.add(("asset", asset))
            kept_assets.append(asset)
    return kept_regions, kept_figures, kept_assets


def select_pending_targets(
    source: RepairSource, plan: RepairPlan, figures_to_repair: FigureTargets, changes: RepairChanges,
    max_pending_tasks: int, deterministic_only: bool, *, image_capacity: int | None = None,
) -> PendingTargets:
    pending_headings = plan.headings
    pending_regions = plan.damaged_regions
    pending_source_figures = list(figures_to_repair.source_figures)
    pending_assets = list(figures_to_repair.images)
    dispatch_limit = max(0, max_pending_tasks)
    if not deterministic_only:
        pending_regions = []
        for reg in plan.damaged_regions:
            reason = None
            if source.source_pdf is None:
                reason = "source_pdf_required"
            elif reg.page not in source.physical_pages:
                reason = "ambiguous_or_missing_page"
            elif reg.kind == "table":
                grid = plan.local_table_candidates.get(reg.target_id)
                has_attestation = reg.target_id in plan.attestations
                if grid is None and not has_attestation:
                    reason = "insufficient_source_table_grid"
                elif grid is not None and reg.start_line < reg.end_line and not grid.matches_extraction(
                    "".join(source.lines[reg.start_line:reg.end_line])
                ):
                    reason = "table_source_span_unverified"
            if reason:
                changes.issues.append(RepairIssue(reg.kind, reg.start_line + 1 if reg.start_line < len(source.lines) else None,
                                          reg.page, reg.target_id, reason))
            else:
                pending_regions.append(reg)

        pending_regions, deferred_regions = pending_regions[:dispatch_limit], pending_regions[dispatch_limit:]
        remaining = dispatch_limit - len(pending_regions)
        pending_headings, deferred_headings = plan.headings[:remaining], plan.headings[remaining:]
        remaining -= len(pending_headings)
        pending_source_figures, deferred_figures = pending_source_figures[:remaining], pending_source_figures[remaining:]
        remaining -= len(pending_source_figures)
        pending_assets, deferred_assets = pending_assets[:remaining], pending_assets[remaining:]
        changes.issues.extend(RepairIssue(reg.kind, reg.start_line + 1 if reg.start_line < len(source.lines) else None,
                                  reg.page, reg.target_id, "pending_limit_exceeded") for reg in deferred_regions)
        changes.issues.extend(RepairIssue("heading", h.line, h.page, h.target_id, "pending_limit_exceeded")
                      for h in deferred_headings)
        changes.issues.extend(replace(issue, reason="pending_limit_exceeded")
                      for tid in deferred_figures for issue in figures_to_repair.source_figures[tid].issues)
        changes.issues.extend(replace(issue, reason="pending_limit_exceeded")
                      for asset in deferred_assets for issue in figures_to_repair.images[asset])

        local_ocr_ids = (
            {
                reg.target_id for reg in pending_regions
                if reg.kind == "ocr" and reg.target_id not in plan.attestations
            }
            if shutil.which("tesseract") is not None
            else set()
        )
        pending_regions, pending_source_figures, pending_assets = _select_images(
            source, figures_to_repair, changes, pending_regions, pending_source_figures, pending_assets, image_capacity,
            local_ocr_ids=local_ocr_ids,
        )
    return PendingTargets(
        pending_headings=pending_headings,
        pending_regions=pending_regions,
        pending_source_figures=pending_source_figures,
        pending_assets=pending_assets,
        dispatch_limit=dispatch_limit,
    )
