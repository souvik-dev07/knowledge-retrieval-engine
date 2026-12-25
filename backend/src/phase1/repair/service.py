"""Orchestrate source-backed PDF repair without changing publication contracts."""

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from uuid import uuid4

from aws.bedrock import (
    BedrockClient,
)
from aws.payroll import Scope, Usage, UsageLedger
from aws.payroll_persistence import PersistentUsageLedger
from config import settings
from phase1.audit.telemetry import JobTelemetry, StageTimings
from phase1.extraction.odl import ODLExtractionResult
from phase1.repair.contracts import (
    PDFRepairResult,
    RegionAttestation,
    RepairIssue,
    RepairPatch,
)
from phase1.repair.job import RepairRun, _peak_rss_bytes
from phase1.repair.line_detection import (
    detect_headings_and_figures,
    record_unaligned_figures,
)
from phase1.repair.pending import available_image_requests, select_pending_targets
from phase1.repair.plan import FigureTargets, RepairChanges, RepairPlan
from phase1.repair.reconcile import reconcile_targets
from phase1.repair.region_detection import (
    add_damaged_blocks,
    add_missing_pages,
    add_source_image_pages,
    detect_regions,
)
from phase1.repair.report import publish_repair
from phase1.repair.source import read_source
from phase1.repair.vision.crops import render_repair_crops
from phase1.repair.vision.description import (
    _download_image,
)
from phase1.repair.vision.rendering import (
    render_page_crops,
)
from phase1.repair.vision.worker import run_model_repairs


class PDFRepair:
    """Plan local edits, dispatch bounded parallel calls, verify patches, and emit versioned output."""

    def __init__(
        self,
        bedrock_factory: Callable[[], BedrockClient] = BedrockClient,
        *,
        load_image: Callable[[str], bytes] = _download_image,
        verify_patch: Callable[[RepairPatch, str], bool] | None = None,
    ) -> None:
        self._bedrock_factory = bedrock_factory
        self._load_image = load_image
        self._verify_patch = verify_patch

    def repair(
        self,
        extraction: ODLExtractionResult,
        *,
        source_pdf: Path | None = None,
        workspace_id: str = "default",
        job_id: str | None = None,
        source_version: str | None = None,
        budget: Usage | None = None,
        ledger: UsageLedger | None = None,
        budget_state_path: Path | None = None,
        region: str = settings.AWS_REGION,
        max_workers: int = 4,
        max_pending_tasks: int = 64,
        image_allocation: int | None = None,
        max_buffered_bytes: int = 32 * 1024 * 1024,
        max_temp_disk_bytes: int = 64 * 1024 * 1024,
        max_decoded_pixels: int = 120_000_000,
        max_job_seconds: float = 120.0,
        stubbed: bool = False,
        deterministic_only: bool = False,
        attestations: Mapping[str, RegionAttestation] | None = None,
        upload_ms: float = 0.0,
        odl_ms: float = 0.0,
    ) -> PDFRepairResult:
        if image_allocation is not None and (type(image_allocation) is not int or image_allocation < 0):
            raise ValueError("Image allocation must be a nonnegative integer")
        t_start = time.perf_counter()
        active_job_id = job_id or uuid4().hex
        active_version = source_version or extraction.source_version or "unversioned"

        if not extraction.markdown.strip() and source_pdf is None:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            telemetry = JobTelemetry.from_calls(
                job_id=active_job_id,
                document_id=extraction.document_id,
                source_version=active_version,
                region=region,
                stubbed=stubbed,
                timings=StageTimings(upload_ms=upload_ms, odl_ms=odl_ms, total_wall_ms=total_ms),
                peak_rss_bytes=_peak_rss_bytes(),
                peak_rss_scope="process_ru_maxrss",
                peak_temp_disk_bytes=0,
                pages_rendered=0,
                crops_sent=0,
                calls=[],
            )
            return PDFRepairResult(
                extraction.markdown,
                (RepairIssue("extraction", reason="empty_markdown"),),
                source_version=active_version,
                telemetry=telemetry,
                document_status="FAILED",
            )

        run = RepairRun(
            t_start=t_start, active_job_id=active_job_id, active_version=active_version,
            workspace_id=workspace_id, region=region, stubbed=stubbed, deterministic_only=deterministic_only,
            upload_ms=upload_ms, odl_ms=odl_ms, deadline=t_start + max_job_seconds,
        )
        t_detect0 = time.perf_counter()
        source = read_source(extraction, source_pdf)
        plan = RepairPlan(attestations=dict(attestations or {}))
        figures = FigureTargets()
        changes = RepairChanges()
        detect_regions(source, plan, changes)
        detect_headings_and_figures(source, plan, figures, changes, active_version)
        add_missing_pages(source, plan)
        add_source_image_pages(source, plan, changes)
        if source.lines:
            record_unaligned_figures(source, figures, changes)
        add_damaged_blocks(source, plan, changes)
        resolved = reconcile_targets(source, plan, figures, changes)
        detection_ms = (time.perf_counter() - t_detect0) * 1000.0
        scope = Scope(workspace_id, active_job_id)
        if budget is not None and not deterministic_only:
            state_path = budget_state_path or (settings.PHASE1_REPAIR_BUDGET_STATE if ledger is None else None)
            if state_path is not None:
                if ledger is not None:
                    raise ValueError("Supply either a repair ledger or a budget state path")
                ledger = PersistentUsageLedger(state_path)
                ledger.configure_global(budget)
            elif isinstance(ledger, PersistentUsageLedger):
                if ledger.global_snapshot() is None:
                    ledger.configure_global(budget)
            elif not stubbed:
                raise ValueError("Bounded repair requires a persistent budget state path or ledger")
            elif ledger is None:
                ledger = UsageLedger()
            ledger.configure(scope, budget)
        available = available_image_requests(ledger, scope)
        # Global ledger cost, token, call, retry, and deadline bounds govern image dispatch.
        # Keep image_allocation accepted for CLI signature compatibility without imposing a fixed per-doc cap.
        _ = image_allocation
        pending = select_pending_targets(
            source, plan, figures, changes, max_pending_tasks, deterministic_only,
            image_capacity=available,
        )
        crops = render_repair_crops(
            source_pdf, source.physical_pages, pending.pending_regions, pending.pending_source_figures,
            figures.source_figures, changes.local_tables.keys() | resolved.deterministic_formulas.keys(),
            deterministic_only=deterministic_only, deadline=run.deadline,
            max_decoded_pixels=max_decoded_pixels, max_buffered_bytes=max_buffered_bytes,
            max_temp_disk_bytes=max_temp_disk_bytes, render=render_page_crops,
        )
        model = run_model_repairs(
            source, plan, figures, changes, resolved, pending, run, crops, bedrock_factory=self._bedrock_factory,
            load_image=self._load_image, verify_patch=self._verify_patch, ledger=ledger, budget=budget,
            max_workers=max_workers,
        )
        return publish_repair(extraction, source, plan, figures, changes, resolved, run, model, crops, detection_ms)


if __name__ == "__main__":
    from phase1.repair.cli import main

    main()
