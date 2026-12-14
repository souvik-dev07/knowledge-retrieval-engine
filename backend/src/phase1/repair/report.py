"""Publish verified edits and assemble coverage, timing, and target outcomes."""

import time
from collections import defaultdict

from phase1.audit.pages import (
    PageAuditRecord,
    select_page_scope,
)
from phase1.audit.telemetry import JobTelemetry, StageTimings
from phase1.extraction.odl import ODLExtractionResult
from phase1.publication import FIGURE_TYPES
from phase1.publication.coverage import verified_visual_description
from phase1.publication.edits import apply_edits
from phase1.publication.repaired import project_repair
from phase1.repair.contracts import (
    PDFRepairResult,
    RepairIssue,
    RepairTarget,
    RepairTargetOutcome,
)
from phase1.repair.job import RepairRun, _peak_rss_bytes
from phase1.repair.plan import FigureTargets, RepairChanges, RepairPlan
from phase1.repair.reconcile import ResolvedTargets
from phase1.repair.source import RepairSource
from phase1.repair.vision.crops import CropBatch
from phase1.repair.vision.worker import ModelRepairs


def _image_rejections(blocks, descriptions, version, source_sha256):
    if source_sha256 is None:
        return {}
    canonical = {str(block.get("figure_id", block["id"])): block for block in blocks
                 if block["type"] in FIGURE_TYPES and block["status"] != "excluded"}
    rejections = {}
    for tid, record in descriptions.items():
        block = canonical.get(tid, {})
        if block.get("status") != "evidence":
            rejections[tid] = block.get("reason") or "figure_description_missing_or_unbound"
        elif not verified_visual_description(record, block, version, source_sha256):
            rejections[tid] = "visual_description_unverified"
    return rejections

def publish_repair(
    extraction: ODLExtractionResult, source: RepairSource, plan: RepairPlan,
    figures_to_repair: FigureTargets, changes: RepairChanges, resolved: ResolvedTargets,
    run: RepairRun, model: ModelRepairs, crop_batch: CropBatch, detection_ms: float,
) -> PDFRepairResult:
    # Stage 4: Apply all non-overlapping edits in a single descending pass
    t_pub0 = time.perf_counter()
    sent = {tid for call in model.calls for tid in call.target_ids}
    crops_sent = sum(
        any(tid in crop_batch.paths for tid in call.target_ids) for call in model.calls
    )
    applied = apply_edits(source.lines, changes.edits, changes.range_edits, changes.issues)
    final_markdown, region_origins, conflicts = applied.markdown, applied.line_origins, applied.conflicts

    projection = project_repair(
        final_markdown=final_markdown, region_origins=region_origins, conflicts=conflicts,
        edits=changes.edits, matched_blocks=source.matched_blocks, structured=source.structured, det_report=resolved.det_report,
        unresolved_table_fragments=plan.unresolved_table_fragments, all_regions=resolved.all_regions,
        fragment_figures=plan.fragment_figures, local_tables=changes.local_tables, published_regions=model.published_regions,
        positioned_tables=plan.positioned_tables, geometric_figures=resolved.geometric_figures,
        figure_blocks=source.figure_blocks, page_layout=source.page_layout if source.source_pdf else None,
        figure_descriptions=changes.figure_descriptions, document_id=extraction.document_id,
        active_version=run.active_version, issues=changes.issues, source_sha256=source.source_sha256,
        verified_regions={tid: plan.attestations[tid] for tid in plan.verified_regions}, source_pdf=source.source_pdf,
    )
    final_markdown = projection.markdown
    blocks = projection.blocks
    published_version = projection.version
    versioned_blocks = projection.versioned_blocks
    versioned_headings = projection.headings
    insertions = projection.insertions
    publish_ms = (time.perf_counter() - t_pub0) * 1000.0
    total_wall_ms = (time.perf_counter() - run.t_start) * 1000.0

    telemetry = JobTelemetry.from_calls(
        job_id=run.active_job_id,
        document_id=extraction.document_id,
        source_version=run.active_version,
        region=run.region,
        stubbed=run.stubbed,
        timings=StageTimings(
            upload_ms=run.upload_ms,
            odl_ms=run.odl_ms,
            detection_ms=detection_ms,
            rendering_ms=crop_batch.elapsed_ms,
            model_calls_ms=max(0.0, model.model_calls_ms),
            verification_ms=model.verify_ms,
            publish_ms=publish_ms,
            total_wall_ms=total_wall_ms,
        ),
        peak_rss_bytes=_peak_rss_bytes(),
        peak_rss_scope="process_ru_maxrss",
        peak_temp_disk_bytes=crop_batch.peak_temp_disk,
        pages_rendered=crop_batch.pages_rendered,
        crops_sent=crops_sent,
        calls=model.calls,
    )
    page_report: tuple[PageAuditRecord, ...] = ()
    if source.physical_pages:
        odl_counts_by_page: dict[int, int] = defaultdict(int)
        for _, pg in source.source_blocks:
            if pg is not None:
                odl_counts_by_page[pg] += 1
        defect_pages = {r.page for r in plan.damaged_regions if r.page is not None}
        missing_pages_set = {r.page for r in plan.damaged_regions if r.kind == "missing_page" and r.page is not None}
        unclear_pages = {r.page for r in plan.damaged_regions if r.bbox is None and r.page is not None}
        ocr_pages = {issue.page for issue in changes.issues if issue.kind == "ocr"} | {
            r.page for r in plan.damaged_regions if r.kind == "ocr"
        }
        page_report = tuple(
            PageAuditRecord(p_num, odl_counts_by_page.get(p_num, 0), 0, "healthy", (plan.page_dispositions[p_num],))
            if p_num in plan.page_dispositions else
            PageAuditRecord(p_num, odl_counts_by_page.get(p_num, 0), 0, "full_page",
                            ("source_image_ocr",), "repaired" if f"ocr-{p_num}" in model.published_regions else "unresolved")
            if p_num in ocr_pages else select_page_scope(
                page=p_num,
                odl_block_count=odl_counts_by_page.get(p_num, 0),
                source_text_chars=len(source.independent_page_texts.get(p_num, "")),
                has_localized_defects=p_num in defect_pages,
                has_missing_page=p_num in missing_pages_set,
                has_unclear_bounds=p_num in unclear_pages,
            )
            for p_num in sorted(source.physical_pages)
        )

    for fig_id in figures_to_repair.image_eligible - changes.figure_descriptions.keys():
        if fig_id not in {issue.target_id for issue in changes.issues}:
            figure = source.figure_blocks.get(fig_id) or next((row for row in insertions if row["id"] == fig_id), {})
            changes.issues.append(RepairIssue("image", page=figure.get("page"), target_id=fig_id,
                                      reason="deterministic_only_unresolved" if run.deterministic_only else "source_render_unavailable"))
    for reason in extraction.incomplete_reasons:
        if reason in {"empty_markdown", "missing_markdown"} and final_markdown.strip():
            continue
        if reason == "incomplete_page_coverage" and (reported := extraction.page_metadata.get("reported_page_count")):
            published_pages = {block.get("page") for block in versioned_blocks} | plan.page_dispositions.keys()
            if type(reported) is int and sum(
                type(page) is int and 1 <= page <= reported for page in published_pages
            ) == reported:
                continue
        changes.issues.append(RepairIssue("extraction", reason=reason))
    document_status = "PARTIAL" if changes.issues or any(block["status"] == "unresolved" for block in blocks) else "COMPLETE"
    if not final_markdown.strip() and not plan.page_dispositions:
        document_status = "FAILED"
    targets: dict[str, RepairTarget] = {
        heading.target_id: {"kind": "heading", "page": heading.page, "line": heading.line,
                            "bbox": heading.bbox, "path": "heading_batch"}
        for heading in [*resolved.all_headings, *plan.source_headings.values()]
    }
    for target_id in plan.source_headings:
        targets[target_id]["path"] = "source_word_positions"
    targets.update({
        reg.target_id: {"kind": reg.kind, "page": reg.page, "line": reg.start_line + 1,
                        "end_line": reg.end_line, "bbox": reg.bbox,
                        "path": crop_batch.paths.get(reg.target_id)}
        for reg in resolved.all_regions
    })
    for image_issue in [issue for rows in figures_to_repair.images.values() for issue in rows] + [
        issue for figure in figures_to_repair.source_figures.values() for issue in figure.issues
    ]:
        if image_issue.target_id:
            targets[image_issue.target_id] = {
                "kind": "image", "page": image_issue.page, "line": image_issue.line,
                "path": crop_batch.paths.get(image_issue.target_id, "asset"),
            }
    for fig_id, reason in figures_to_repair.image_skips.items():
        targets[fig_id] = {"kind": "image", "page": source.figure_blocks.get(fig_id, {}).get("page"),
                           "skip_reason": reason}
    for tid, display in plan.source_displays.items():
        targets[tid] = {"kind": "formula", "page": display["page"], "bbox": display["bbox"],
                        "path": "source_word_positions"}
    for tid, check in figures_to_repair.axis_checks.items():
        targets[tid] = {"kind": "image", "page": check.page, "bbox": check.bbox,
                        "path": "independent_visual_check"}
    for heading in resolved.all_headings:
        if heading.line - 1 in resolved.resolved_lines or heading.target_id in changes.verified_unchanged_headings:
            targets[heading.target_id]["skip_reason"] = (
                "superseded_by_source_repair" if heading.line - 1 in resolved.resolved_lines else "verified_unchanged"
            )
    failed = {issue.target_id: issue for issue in changes.issues if issue.target_id}
    for tid, issue in failed.items():
        targets.setdefault(tid, {"kind": issue.kind, "page": issue.page, "line": issue.line})
    for outcome in resolved.det_report.outcomes:
        if outcome.status == "accepted":
            key = outcome.target_id
            if key in figures_to_repair.image_skips and figures_to_repair.image_skips[key] == "source_figure_component":
                key = f"figure-{outcome.page}-{key}"
            targets.setdefault(key, {"kind": "deterministic", "page": outcome.page, "path": "deterministic_rule"})
            targets[key]["rule_id"] = outcome.rule_id
    image_rejections = _image_rejections(blocks, changes.figure_descriptions, run.active_version, source.source_sha256)
    verified_images = changes.figure_descriptions.keys() - image_rejections.keys()
    target_outcomes: list[RepairTargetOutcome] = []
    pending_region_ids = {reg.target_id for reg in plan.damaged_regions}
    for tid, row in targets.items():
        issue = failed.get(tid)
        reason = issue.reason if issue else image_rejections.get(tid)
        if row["kind"] in {"table", "formula", "missing_page", "key_value"} and tid not in plan.source_displays and tid not in changes.local_tables and tid not in model.published_regions and not reason:
            if tid not in pending_region_ids:
                row["skip_reason"] = "superseded_by_source_repair"
            else:
                reason = "repair_unavailable"
        if row.get("line") in conflicts:
            reason = "edit_conflict"
        skip = row.get("skip_reason")
        if row["kind"] == "image" and tid not in changes.figure_descriptions and not reason and not skip:
            reason = "source_render_unavailable"
        target_outcomes.append({
            **row, "target_id": tid, "queued": tid in model.queued, "sent": tid in sent,
            "accepted": reason is None and not skip, "unresolved": reason is not None,
            "outcome": "skipped" if skip else "accepted" if reason is None else "rejected" if tid in sent else "skipped",
            "reason": reason or skip,
        })
    return PDFRepairResult(
        final_markdown,
        tuple(sorted(changes.issues, key=lambda issue: (issue.line or 0, issue.page or 0))),
        source_version=run.active_version,
        published_version=published_version,
        blocks=versioned_blocks,
        headings=versioned_headings,
        figure_descriptions=changes.figure_descriptions,
        telemetry=telemetry,
        page_report=page_report,
        source_sha256=source.source_sha256,
        document_status=document_status,
        target_outcomes=tuple(target_outcomes),
        image_counts={
            "eligible": len(figures_to_repair.image_eligible), "skipped": len(figures_to_repair.image_skips),
            "attempted": len(figures_to_repair.image_eligible & sent),
            "successful": len(figures_to_repair.image_eligible & verified_images),
            "unresolved": len(figures_to_repair.image_eligible - verified_images),
        },
        image_requests_avoided=(
            sum(reason != "grouped_source_fragment" for reason in figures_to_repair.image_skips.values())
            + sum(max(0, len({row.target_id for row in targets}) - 1) for targets in figures_to_repair.images.values())
        ),
    )
