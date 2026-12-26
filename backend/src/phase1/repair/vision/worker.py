"""Dispatch bounded provider work and collect repair results in source order."""

import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from threading import Event, Lock

from aws.bedrock import (
    BedrockClient,
)
from aws.payroll import Scope, Usage, UsageLedger
from phase1.audit.telemetry import CallRecord
from phase1.repair.contracts import (
    RepairIssue,
    RepairPatch,
    _DamagedRegion,
)
from phase1.repair.dispatch import _LedgerAdapter
from phase1.repair.job import RepairRun
from phase1.repair.pending import PendingTargets
from phase1.repair.plan import FigureTargets, RepairChanges, RepairPlan
from phase1.repair.reconcile import ResolvedTargets
from phase1.repair.source import RepairSource
from phase1.repair.vision.apply_descriptions import apply_descriptions
from phase1.repair.vision.crops import CropBatch
from phase1.repair.vision.description import (
    FigureDescription,
    _escape_description,
)
from phase1.repair.vision.independent_evidence import (
    build_local_ocr_attestation,
)
from phase1.repair.vision.review import review_structure
from phase1.repair.vision.structure_requests import (
    _repair_fragment_batch,
    _repair_headings,
    _repair_region,
)


@dataclass(frozen=True, slots=True)
class ModelRepairs:
    calls: list[CallRecord]
    queued: set[str]
    verify_ms: float
    model_calls_ms: float
    published_regions: dict[str, str]


def run_model_repairs(
    source: RepairSource, plan: RepairPlan, figures_to_repair: FigureTargets, changes: RepairChanges,
    resolved: ResolvedTargets, pending: PendingTargets, run: RepairRun, crop_batch: CropBatch,
    *, bedrock_factory: Callable[[], BedrockClient], load_image: Callable[[str], bytes],
    verify_patch: Callable[[RepairPatch, str], bool] | None, ledger: UsageLedger | None, budget: Usage | None,
    max_workers: int,
) -> ModelRepairs:
    # Stage 3: Bounded parallel model calls & independent verification
    t_model0 = time.perf_counter()
    rendered_crops = crop_batch.crops
    render_failures = crop_batch.failures
    active_ledger = ledger
    if budget is not None:
        if active_ledger is None:
            active_ledger = UsageLedger()
        active_ledger.configure(Scope(run.workspace_id, run.active_job_id), budget)

    adapter: _LedgerAdapter | None = None
    verify_ms = 0.0
    queued: set[str] = set()

    published_regions = dict(resolved.deterministic_formulas)
    local_ocr_published: set[str] = set()
    for reg in pending.pending_regions:
        attestation = plan.attestations.get(reg.target_id)
        acquired_locally = False
        if attestation is None and reg.kind == "ocr" and reg.target_id in rendered_crops and source.source_sha256:
            # Acquire independent local Tesseract OCR attestation from the exact rendered crop bytes.
            attestation = build_local_ocr_attestation(
                pdf_sha256=source.source_sha256,
                page=reg.page or 0,
                bbox=tuple(float(v) for v in (reg.bbox or ())),
                crop_bytes=rendered_crops[reg.target_id],
            )
            if attestation is not None:
                plan.attestations[reg.target_id] = attestation
                acquired_locally = True
        if attestation is None or reg.target_id not in rendered_crops:
            continue
        if (attestation.pdf_sha256 == source.source_sha256 and attestation.page == reg.page
                and tuple(attestation.bbox) == tuple(reg.bbox or ())
                and attestation.crop_sha256 == sha256(rendered_crops[reg.target_id]).hexdigest()
                and attestation.transcription.strip()):
            plan.verified_regions.add(reg.target_id)
            if acquired_locally and reg.kind == "ocr" and not run.deterministic_only:
                # High-confidence local OCR is already independently verified; honor custom verifier
                # before publishing directly and skipping a redundant LLM call.
                replacement = _escape_description(" ".join(attestation.transcription.split()))
                if replacement.startswith(("#", "!", ">", "-", "+")):
                    replacement = "\\" + replacement
                local_patch = RepairPatch(
                    target_id=reg.target_id,
                    workspace_id=run.workspace_id,
                    source_version=run.active_version,
                    kind="ocr",
                    replacement=replacement,
                    evidence_text=attestation.transcription,
                )
                if verify_patch is not None and not verify_patch(local_patch, reg.suspect_text):
                    changes.issues.append(RepairIssue(
                        reg.kind,
                        reg.start_line + 1 if reg.start_line < len(source.lines) else None,
                        reg.page,
                        reg.target_id,
                        "custom_verifier_rejected",
                    ))
                    local_ocr_published.add(reg.target_id)
                else:
                    changes.range_edits.append((reg.start_line, reg.end_line, replacement))
                    published_regions[reg.target_id] = replacement.rstrip("\r\n")
                    local_ocr_published.add(reg.target_id)
        else:
            rendered_crops.pop(reg.target_id)
            render_failures[reg.target_id] = "source_attestation_mismatch"

    renderable_regions = [
        reg for reg in pending.pending_regions
        if reg.target_id not in local_ocr_published and (run.deterministic_only or reg.target_id in rendered_crops)
    ]
    if not run.deterministic_only:
        for reg in pending.pending_regions:
            if reg.target_id not in rendered_crops:
                changes.issues.append(RepairIssue(reg.kind, reg.start_line + 1 if reg.start_line < len(source.lines) else None,
                                          reg.page, reg.target_id,
                                          render_failures.get(reg.target_id, "source_render_unavailable")))
        for tid in pending.pending_source_figures:
            if tid not in rendered_crops and tid not in figures_to_repair.source_figure_assets:
                changes.issues.extend(replace(issue, reason=render_failures.get(tid, "source_render_unavailable"))
                              for issue in figures_to_repair.source_figures[tid].issues)
    if run.deterministic_only:
        for r in renderable_regions:
            changes.issues.append(RepairIssue(
                r.kind,
                line=r.start_line + 1 if r.start_line < len(source.lines) else None,
                page=r.page,
                target_id=r.target_id,
                reason="deterministic_only_unresolved",
            ))
        for h in plan.headings:
            changes.issues.append(RepairIssue("heading", line=h.line, page=h.page, target_id=h.target_id, reason="deterministic_only_unresolved"))
        has_work = False
    else:
        has_work = bool(pending.pending_headings or pending.pending_assets or renderable_regions or any(
            tid in rendered_crops or tid in figures_to_repair.source_figure_assets for tid in pending.pending_source_figures
        ))

    if has_work:
        adapter = _LedgerAdapter(
            bedrock_factory(),
            region=run.region,
            workspace_id=run.workspace_id,
            job_id=run.active_job_id,
            ledger=active_ledger,
            dispatch_limit=pending.dispatch_limit,
            deadline=run.deadline,
        )

        image_cache: dict[str, tuple[str | None, str | None]] = {}
        image_inflight: dict[str, Event] = {}
        image_cache_lock = Lock()
        describe_image = FigureDescription(load_image)
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            heading_job = pool.submit(_repair_headings, adapter, pending.pending_headings) if pending.pending_headings else None
            fragment_by_page: dict[int, list[_DamagedRegion]] = defaultdict(list)
            single_regions: list[_DamagedRegion] = []
            for reg in renderable_regions:
                if reg.target_id.startswith("fragment-") and reg.page is not None:
                    fragment_by_page[reg.page].append(reg)
                else:
                    single_regions.append(reg)

            region_jobs = {
                reg.target_id: pool.submit(
                    _repair_region,
                    adapter,
                    reg,
                    rendered_crops[reg.target_id],
                    workspace_id=run.workspace_id,
                    source_version=run.active_version,
                )
                for reg in single_regions
            }
            fragment_page_images = {
                pg: rendered_crops[regs[0].target_id] for pg, regs in fragment_by_page.items()
            }
            fragment_batch_jobs = {
                pg: pool.submit(
                    _repair_fragment_batch,
                    adapter,
                    pg,
                    regs,
                    fragment_page_images[pg],
                    captions=[caption[:800] for _, caption in source.figure_captions[pg]],
                    figure_targets={reg.target_id: plan.fragment_figures[reg.target_id] for reg in regs if reg.target_id in plan.fragment_figures},
                    workspace_id=run.workspace_id,
                    source_version=run.active_version,
                )
                for pg, regs in sorted(fragment_by_page.items())
            }
            image_jobs = {
                asset: pool.submit(describe_image._describe_image_url, adapter, asset, tuple(
                    issue.target_id for issue in figures_to_repair.images[asset] if issue.target_id is not None
                ), image_cache=image_cache, image_inflight=image_inflight, image_cache_lock=image_cache_lock)
                for asset in pending.pending_assets
            }
            source_fig_jobs = {}
            for fig_id in pending.pending_source_figures:
                if fig_id in rendered_crops:
                    describe = partial(describe_image._describe_image_bytes, adapter, rendered_crops[fig_id])
                elif fig_id in figures_to_repair.source_figure_assets:
                    describe = partial(describe_image._describe_image_url, adapter, figures_to_repair.source_figure_assets[fig_id])
                else:
                    continue
                source_fig_jobs[fig_id] = pool.submit(
                    describe, (fig_id,), image_cache=image_cache, image_inflight=image_inflight,
                    image_cache_lock=image_cache_lock,
                )
            queued.update(region_jobs)
            for regs in fragment_by_page.values():
                queued.update(r.target_id for r in regs)
            queued.update(source_fig_jobs)
            queued.update(heading.target_id for heading in pending.pending_headings)
            queued.update(issue.target_id for asset in pending.pending_assets for issue in figures_to_repair.images[asset] if issue.target_id)

            proposals = heading_job.result() if heading_job else {}
            resolved_region_patches: dict[str, RepairPatch | None] = {
                tid: fut.result() for tid, fut in region_jobs.items()
            }
            for fut in fragment_batch_jobs.values():
                resolved_region_patches.update(fut.result())

            t_ver0 = time.perf_counter()
            review_structure(
                source, plan, pending.pending_headings, changes, adapter, renderable_regions,
                proposals, resolved_region_patches, run.workspace_id, run.active_version, verify_patch, published_regions,
                fragment_page_hashes={page: sha256(image).hexdigest() for page, image in fragment_page_images.items()},
            )
            verify_ms = (time.perf_counter() - t_ver0) * 1000.0
            apply_descriptions(
                source, figures_to_repair, changes, resolved, adapter, image_jobs, source_fig_jobs, run.active_version,
                crop_batch.paths, attestations=plan.attestations,
            )

    # Release rendered crops immediately
    rendered_crops.clear()
    model_calls_ms = (time.perf_counter() - t_model0) * 1000.0 - verify_ms
    return ModelRepairs(
        calls=adapter.calls if adapter else [], queued=queued, verify_ms=verify_ms,
        model_calls_ms=model_calls_ms, published_regions=published_regions,
    )
