"""Apply source-backed proposals before queuing residual vision repairs."""

from dataclasses import dataclass
from functools import partial
from typing import Any
from collections import Counter

from phase1.publication import (
    align_lines,
)
from phase1.publication.coverage import source_text_issue
from phase1.publication.source_displays import recover_numbered_displays
from phase1.repair.contracts import (
    RepairIssue,
    SourceFigureTarget,
    _DamagedRegion,
    _Heading,
)
from phase1.repair.deterministic.rules import RuleProposal
from phase1.repair.deterministic.service import (
    DeterministicRepairReport,
    run_deterministic_repair,
)
from phase1.repair.plan import FigureTargets, RepairChanges, RepairPlan
from phase1.repair.source import RepairSource
from phase1.repair.structure.figures import (
    figure_proposals,
    read_positioned_words,
)
from phase1.repair.structure.formulas import (
    display_equations,
    extracted_equations,
)
from phase1.repair.structure.chart_extents import chart_regions
from phase1.repair.structure.geometric_figures import geometric_figure_proposals


@dataclass(frozen=True, slots=True)
class ResolvedTargets:
    all_regions: list[_DamagedRegion]
    all_headings: list[_Heading]
    det_report: DeterministicRepairReport
    deterministic_formulas: dict[str, str]
    resolved_lines: set[int]
    geometric_figures: dict[str, dict[str, Any]]


def _covered_by_source_display(
    reg: _DamagedRegion, source: RepairSource, anchors: dict[int, dict],
    verified_components: dict[tuple[int, str], str],
) -> bool:
    if reg.kind != "formula":
        return False
    if reg.start_line == reg.end_line:
        return (reg.page, reg.target_id) in verified_components
    lines = [line for line in range(reg.start_line, reg.end_line) if source.lines[line].strip()]
    if not lines or any(line not in anchors for line in lines):
        return False
    displays = {verified_components.get((reg.page, str(anchors[line]["id"]))) for line in lines}
    return len(displays) == 1 and None not in displays


def reconcile_targets(
    source: RepairSource, plan: RepairPlan, figures_to_repair: FigureTargets, changes: RepairChanges,
) -> ResolvedTargets:
    source_anchors = {index: source.structured[ordinal] for index, ordinal in source.matched_blocks.items()}
    for block in source.figure_blocks.values():
        if line := block.get("markdown_line"):
            source_anchors[line - 1] = block
    structural = list(figure_proposals(
        source.lines, dict(source.active), source.structured, source_anchors, source.page_layout, source.independent_page_texts,
        tick_words=partial(read_positioned_words, source.source_pdf),
    )) if source.source_pdf else []
    if source.source_pdf:
        geometric_anchors = {
            line: source.structured[ordinal] for ordinal, line in align_lines(source.structured, source.lines, dict(source.active)).items()
        }
        geometric_anchors.update(source_anchors)
        structural.extend(geometric_figure_proposals(
            source.lines, source.structured, geometric_anchors, source.page_layout, source.independent_page_texts,
        ))
    for reg in plan.damaged_regions:
        if reg.target_id in plan.positioned_tables:
            caption_ordinal, _ = plan.positioned_tables[reg.target_id]
            caption = source.structured[caption_ordinal]
            grid = changes.local_tables[reg.target_id]
            structural.append(RuleProposal(
                "R10", reg.target_id, "table", reg.start_line, reg.end_line,
                f"{grid.caption}\n\n{grid.markdown()}\n", reg.page, "source_word_positions_table", 91,
                {str(caption["id"]): {"type": "caption", "content": grid.caption,
                                     "_repair_origin": reg.start_line}},
            ))
        if (equations := plan.formula_source.get(reg.target_id)) and equations == extracted_equations(reg.suspect_text):
            structural.append(RuleProposal(
                "R12", reg.target_id, "formula", reg.start_line, reg.end_line,
                display_equations(equations) + "\n", reg.page, "source_formula_layout", 91,
            ))
    reserved: list[tuple[str | None, set[int]]] = [
        (reg.target_id, {i for start, end in (
            plan.fragment_figures[reg.target_id].covered_ranges if reg.target_id in plan.fragment_figures
            else ((reg.start_line, reg.end_line),)
        ) for i in range(start, end)})
        for reg in plan.damaged_regions
    ]
    reserved.extend((None, {index}) for index in changes.edits)
    det_report = run_deterministic_repair(
        source.lines, source.structured, anchors=source_anchors, page_layout=source.page_layout if source.source_pdf else None,
        local_tables={tid: grid for tid, grid in changes.local_tables.items() if tid not in plan.positioned_tables},
        damaged_regions=plan.damaged_regions, reserved=reserved,
        structural_proposals=structural, page_texts=source.independent_page_texts,
    )
    deterministic_formulas = {
        reg.target_id: display_equations(plan.formula_source[reg.target_id])
        for reg in plan.damaged_regions if reg.target_id in det_report.resolved_target_ids
        and reg.target_id in plan.formula_source
    }
    resolved_lines = {i for start, end, _ in det_report.range_edits for i in range(start, end)}
    handled_figures = {tid for tid, delta in det_report.block_updates.items() if delta.get("figure_id")
                       or delta.get("figure_provenance")}
    changes.range_edits.extend(det_report.range_edits)
    changes.local_tables = {tid: table for tid, table in changes.local_tables.items() if tid in det_report.resolved_target_ids}
    accepted_figures = [
        proposal for proposal in structural
        if proposal.kind == "figure" and proposal.target_id in det_report.resolved_target_ids
    ]
    geometric_figures = {
        proposal.target_id: proposal.block_updates[proposal.target_id]
        for proposal in accepted_figures if proposal.reason == "source_geometric_figure_components_attached"
    }
    if source.source_pdf:
        charts = list(chart_regions(source.structured, source.page_layout))
        claims = Counter(ident for chart in charts for ident in chart["source_block_ids"])
        for chart in charts:
            if any(claims[ident] != 1 or str(ident) in handled_figures for ident in chart["source_block_ids"]):
                continue
            tid = chart["id"]
            title_id, *parts = chart["source_block_ids"]
            title_line = next((i for i, b in source_anchors.items() if b["id"] == title_id), -1)
            chart["_repair_origin"] = title_line
            geometric_figures[tid] = chart
            handled_figures.update(map(str, parts))
            for block in source.structured:
                if block["id"] in parts:
                    block.update(figure_id=tid, exclusion_reason="source_figure_component")
    all_regions = plan.damaged_regions
    if source.source_pdf:
        displays = recover_numbered_displays([dict(block) for block in source.structured], source.page_layout)
        plan.source_displays.update(
            (str(block["id"]), block) for block in displays if block.get("formula_provenance")
        )
    verified_components = {
        (block["page"], str(component)): tid
        for tid, block in plan.source_displays.items() if source_text_issue(block) is None
        for component in block["source_block_ids"]
    }
    plan.damaged_regions = [
        reg for reg in all_regions if reg.target_id not in det_report.resolved_target_ids
        and not _covered_by_source_display(reg, source, source_anchors, verified_components)
        and not (reg.start_line < reg.end_line and any(
            proposal.start_line <= reg.start_line and reg.end_line <= proposal.end_line
            for proposal in accepted_figures
        ))
    ]
    all_headings = plan.headings
    plan.headings = [heading for heading in plan.headings if heading.line - 1 not in resolved_lines]
    figures_to_repair.images = {asset: pending for asset, targets in figures_to_repair.images.items()
              if (pending := [issue for issue in targets if issue.target_id not in handled_figures])}
    figures_to_repair.source_figures = {tid: item for tid, item in figures_to_repair.source_figures.items() if tid not in handled_figures}
    for tid in handled_figures & source.figure_blocks.keys():
        figures_to_repair.image_skips[tid] = "source_figure_component"
        changes.figure_descriptions.pop(tid, None)
    figures_to_repair.image_eligible.difference_update(handled_figures)
    for tid, block in geometric_figures.items():
        if block.get("figure_description_required"):
            pg = block["page"]
            figures_to_repair.source_figures[tid] = SourceFigureTarget(
                pg, block["bbox"], [RepairIssue("image", page=pg, target_id=tid)],
            )
            figures_to_repair.image_eligible.add(tid)
    changes.issues = [issue for issue in changes.issues if issue.target_id not in handled_figures
              and issue.target_id not in det_report.resolved_target_ids]
    for tid, display in plan.source_displays.items():
        if reason := source_text_issue(display):
            if tid in plan.attestations:
                anchor = next((line for line, block in sorted(source_anchors.items())
                               if block.get("page") == display["page"] and block.get("bbox")
                               and block["bbox"][3] < display["bbox"][1]), len(source.lines))
                reg = _DamagedRegion(tid, "formula", anchor, anchor, display["content"],
                                     display["page"], display["bbox"])
                plan.damaged_regions.append(reg)
                all_regions.append(reg)
            else:
                changes.issues.append(RepairIssue("formula", page=display["page"], target_id=tid, reason=reason))
    for proposal in accepted_figures:
        figure = proposal.block_updates[proposal.target_id]
        if figure.get("unverified_tick_glyphs"):
            # A model description cannot establish missing signs. Preserve a
            # localized independent-check target without sending a description call.
            tid = f"axis-{proposal.target_id}"
            issue = RepairIssue("image", page=proposal.page, target_id=tid,
                                reason="axis_tick_glyphs_need_visual_verification")
            figures_to_repair.axis_checks[tid] = SourceFigureTarget(proposal.page, figure["bbox"], [issue])
            changes.issues.append(issue)

    return ResolvedTargets(
        all_regions=all_regions,
        all_headings=all_headings,
        det_report=det_report,
        deterministic_formulas=deterministic_formulas,
        resolved_lines=resolved_lines,
        geometric_figures=geometric_figures,
    )
