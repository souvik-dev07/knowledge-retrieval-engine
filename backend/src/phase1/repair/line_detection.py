"""Identify heading edits and figures at their source Markdown lines."""

import re

from phase1.repair.contracts import (
    HeadingProposal,
    RepairIssue,
    SourceFigureTarget,
    _Heading,
)
from phase1.repair.markdown_patterns import (
    _FIGURE_CAPTION,
    _GENERIC_ALT,
    _HEADING,
    _IMAGE,
    _LIST_ITEM,
    _MERGED_HEADING,
    _NUMBERED,
)
from phase1.repair.plan import FigureTargets, RepairChanges, RepairPlan
from phase1.repair.source import RepairSource
from phase1.repair.structure.layout import (
    heading_prefix,
    text_rows_in_box,
)
from phase1.repair.vision.description import (
    DESCRIPTION_LABEL,
)
from phase1.repair.vision.eligibility import (
    exclusion_reason,
    fragment_sized_image,
    unreadable,
)
from phase1.repair.vision.rendering import (
    normalize_odl_bbox,
)


def detect_headings_and_figures(
    source: RepairSource, plan: RepairPlan, figures_to_repair: FigureTargets, changes: RepairChanges,
    active_version: str,
) -> None:
    previous_level = 0
    for index, raw in source.active:
        if index in plan.consumed_lines:
            continue
        heading = _HEADING.fullmatch(raw)
        marker = heading or _LIST_ITEM.fullmatch(raw)
        if marker:
            text = marker[2].rstrip()
            if heading:
                text = re.sub(r"[ \t]+#+$", "", text)
            level = len(marker[1]) if heading else 0
            evidence = source.headings_by_text[" ".join(text.split())]
            block, page = evidence[0] if len(evidence) == 1 else ({}, None)
            odl_level = block.get("heading level")
            odl_level = odl_level if type(odl_level) is int else None
            number = _NUMBERED.match(text)
            if not heading and block.get("type") == "list item" and number and number[1].isdigit():
                rows = text_rows_in_box(source.page_layout(page), block.get("bounding box"))
                if rows and len(rows[0]) >= 2:
                    label, body = rows[0][:2]
                    if label.text == number[1] and label.height < body.height and label.y + 1 < body.y:
                        continue
            suspected_merge = len(text.split()) > 5 and _MERGED_HEADING.search(text)
            depth = number[1].rstrip(".").count(".") + 2 if number else None
            heading_candidate = suspected_merge and (
                (depth is not None and depth <= 6 and (heading or (number and number[1].rstrip(".") in source.parents)))
                or (depth is None and 1 <= level <= 5)
            )
            bbox = block.get("bounding box")
            if (
                heading_candidate and index in source.matched_blocks and page in source.physical_pages
                and normalize_odl_bbox(bbox, source.physical_pages[page]) is not None
                and (title := heading_prefix(source.page_layout(page), bbox, text, require_size_change=depth is None))
            ):
                candidate = _Heading(index + 1, level, text, page, odl_level, f"h-{index + 1}", block.get("bounding box"))
                repaired_level = depth if depth is not None else level
                replacement = candidate.repair_with(HeadingProposal(repaired_level, title))
                if replacement is not None:
                    changes.edits[index] = replacement
                    plan.source_headings[candidate.target_id] = candidate
                    previous_level = repaired_level
                    continue
            if not heading:
                if number and number[1].rstrip(".") in source.parents:
                    plan.headings.append(_Heading(index + 1, level, text, page, odl_level, target_id=f"h-{index + 1}", bbox=block.get("bounding box")))
            elif depth is not None and depth <= 6 and not suspected_merge:
                if depth != level:
                    changes.edits[index] = f"{'#' * depth} {text}"
                    level = depth
            elif (suspected_merge or depth is not None or level == 6 and previous_level < 5
                  or odl_level is not None and odl_level > 6 or text.lower().startswith("arxiv:")):
                plan.headings.append(_Heading(index + 1, level, text, page, odl_level, target_id=f"h-{index + 1}", bbox=block.get("bounding box")))
            if heading:
                previous_level = level

        table_image = raw.startswith("|") and raw.endswith("|")
        if image := _IMAGE.fullmatch(raw[1:-1].strip() if table_image else raw):
            alt, ref = image[1].strip(), image[2].strip("<>")
            asset = source.assets.get(ref) or source.assets.get(ref.partition("?")[0])
            evidence_ref = ref.partition("?")[0]
            candidates = source.figures.get(evidence_ref) or (source.figures.get(asset.url.partition("?")[0]) if asset else None)
            if table_image:
                if not candidates:
                    continue
                figures_to_repair.table_image_lines.add(index + 1)
            if candidates:
                position = figures_to_repair.figure_references_seen[evidence_ref]
                alt_source, page, fig_id, fig_bbox = candidates[min(position, len(candidates) - 1)]
                figures_to_repair.figure_references_seen[evidence_ref] += 1
            else:
                alt_source, page, fig_id, fig_bbox = None, None, f"fig-{index + 1}", None
            existing = next((line for line in source.lines[index + 1:index + 3] if line.strip()), "")
            native_figure = source.figure_blocks.get(fig_id, {})
            if native_figure:
                # Publish the durable key when supplied instead of an expiring signed URL.
                native_figure["source"] = asset.uri if asset else ref.partition("?")[0]
                native_figure["markdown_line"] = index + 1
            reason = exclusion_reason(
                native_figure, source.page_layout(page) if native_figure.get("role") == "text" else None,
            )
            if reason:
                native_figure["exclusion_reason"] = reason
                figures_to_repair.image_skips[fig_id] = reason
                continue
            if fragment_sized_image(fig_bbox) and (
                native_figure.get("caption") or _FIGURE_CAPTION.fullmatch(existing.rstrip())
            ):
                # The caption can describe a larger figure than the raster tile covers.
                figures_to_repair.image_eligible.add(fig_id)
                native_figure["structural_unresolved_reason"] = "figure_extent_unverified"
                changes.issues.append(RepairIssue("image", index + 1, page, fig_id, "figure_extent_unverified"))
                continue
            if native_figure and alt and not _GENERIC_ALT.fullmatch(alt):
                native_figure["alt_text"] = alt
            previous_description = existing.removeprefix(DESCRIPTION_LABEL).strip()
            if existing.startswith(DESCRIPTION_LABEL) and previous_description and not unreadable(previous_description):
                if native_figure:
                    changes.figure_descriptions[fig_id] = {
                        "figure_id": fig_id, "page": page, "description": previous_description,
                        "source_version": active_version,
                        "generation_origin": "published_markdown",
                    }
                figures_to_repair.image_skips[fig_id] = "existing_description"
                continue
            if alt_source != "missing" and alt and not _GENERIC_ALT.fullmatch(alt) and not unreadable(alt):
                figures_to_repair.image_skips[fig_id] = "source_alt_text"
                continue
            figures_to_repair.image_eligible.add(fig_id)
            issue = RepairIssue("image", index + 1, page, target_id=fig_id)
            if page is not None and page in source.physical_pages and (
                asset is None or normalize_odl_bbox(fig_bbox, source.physical_pages[page]) is not None
            ):
                if fig_id not in figures_to_repair.source_figures:
                    figures_to_repair.source_figures[fig_id] = SourceFigureTarget(page, fig_bbox, [])
                figures_to_repair.source_figures[fig_id].issues.append(issue)
                if asset is not None:
                    figures_to_repair.source_figure_assets[fig_id] = asset
            elif asset is not None:
                figures_to_repair.images[asset].append(issue)
            else:
                changes.issues.append(RepairIssue("image", index + 1, page, target_id=fig_id, reason="missing_asset_or_page"))


def record_unaligned_figures(
    source: RepairSource, figures_to_repair: FigureTargets, changes: RepairChanges,
) -> None:
    for fig_id, native_figure in source.figure_blocks.items():
        if fig_id not in figures_to_repair.image_eligible and fig_id not in figures_to_repair.image_skips:
            pg = native_figure.get("page")
            reason = exclusion_reason(
                native_figure, source.page_layout(pg) if native_figure.get("role") == "text" else None,
            )
            if reason:
                figures_to_repair.image_skips[fig_id] = reason
                native_figure["exclusion_reason"] = reason
            elif not native_figure.get("content"):
                figures_to_repair.image_eligible.add(fig_id)
                fig_bbox = native_figure.get("bbox")
                page_info = source.physical_pages.get(pg) if pg is not None else None
                if (
                    source.source_pdf is not None
                    and page_info is not None
                    and isinstance(fig_bbox, (list, tuple))
                    and len(fig_bbox) == 4
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in fig_bbox)
                ):
                    mx0, my0, mx1, my1 = page_info.cropbox
                    fx0, fy0, fx1, fy1 = (float(v) for v in fig_bbox)
                    clamped = (max(mx0, fx0), max(my0, fy0), min(mx1, fx1), min(my1, fy1))
                    resolved_bbox = (
                        fig_bbox
                        if normalize_odl_bbox(fig_bbox, page_info) is not None
                        else (clamped if clamped[0] < clamped[2] and clamped[1] < clamped[3] else None)
                    )
                    if resolved_bbox is not None:
                        if fig_id not in figures_to_repair.source_figures:
                            figures_to_repair.source_figures[fig_id] = SourceFigureTarget(pg, resolved_bbox, [])
                        figures_to_repair.source_figures[fig_id].issues.append(
                            RepairIssue("image", None, pg, target_id=fig_id)
                        )
                        continue
                changes.issues.append(RepairIssue("image", page=pg, target_id=fig_id,
                                          reason="figure_not_aligned_to_markdown"))
