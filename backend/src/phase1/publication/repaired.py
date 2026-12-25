"""Project accepted repairs into versioned canonical blocks."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from phase1.publication import (
    publication_version,
    reconcile_markdown,
    repair_projection,
)
from phase1.publication.coverage import annotate_blocks
from phase1.publication.grounding import ground_source_blocks
from phase1.publication.native_source_binding import bind_native_source, glyphs
from phase1.publication.source_column_order import restore_verified_column_order
from phase1.repair.structure.panel_tables import recover_panel_tables
from phase1.publication.identity import canonical_headings
from phase1.repair.contracts import FigureDescriptionRecord, RepairIssue, _DamagedRegion
from phase1.repair.deterministic.service import DeterministicRepairReport
from phase1.repair.markdown_patterns import _HEADING, _IMAGE
from phase1.repair.structure.fragments import FragmentFigure
from phase1.repair.structure.layout import PageLayout, SourceTable, text_rows_in_box


@dataclass(frozen=True, slots=True)
class RepairProjection:
    markdown: str
    blocks: list[dict[str, Any]]
    version: str
    versioned_blocks: tuple[dict[str, Any], ...]
    headings: tuple[dict[str, Any], ...]
    insertions: list[dict[str, Any]]


def project_repair(
    *, final_markdown: str, region_origins: dict[int, int], conflicts: set[int], edits: dict[int, str],
    matched_blocks: dict[int, int], structured: list[dict[str, Any]], det_report: DeterministicRepairReport,
    unresolved_table_fragments: dict[int, str], all_regions: list[_DamagedRegion],
    fragment_figures: dict[str, FragmentFigure], local_tables: dict[str, SourceTable],
    published_regions: dict[str, str], positioned_tables: dict[str, tuple[int, list[int]]],
    geometric_figures: dict[str, dict[str, Any]], figure_blocks: dict[str, dict[str, Any]],
    page_layout: Callable[[int | None], PageLayout | None] | None,
    figure_descriptions: dict[str, FigureDescriptionRecord], document_id: str, active_version: str,
    issues: list[RepairIssue], source_sha256: str | None = None, verified_regions=None, source_pdf=None,
) -> RepairProjection:
    # Project the verified replacements without dropping source structure and identity.
    retired_blocks: set[int] = set()
    block_updates: dict[int, list[dict[str, Any]]] = {}
    insertions = []
    for index, replacement in edits.items():
        if index not in matched_blocks or index not in region_origins or index + 1 in conflicts:
            continue
        ordinal = matched_blocks[index]
        block = structured[ordinal]
        if block["type"] not in {"heading", "list item"}:
            continue
        title, _, body = replacement.partition("\n\n")
        heading = _HEADING.fullmatch(title)
        if not heading and _IMAGE.fullmatch(title):
            continue
        block_updates[ordinal] = [{
            **block, "type": "heading" if heading else "paragraph",
            "content": heading[2] if heading else title,
            "markdown_line": region_origins[index],
            **({"level": len(heading[1])} if heading else {}),
        }]
        if body:
            body_bbox=None
            if page_layout is not None and block.get("bbox") and block.get("page"):
                layout=page_layout(block["page"])
                rows=text_rows_in_box(layout,block["bbox"])
                if layout is not None and rows:
                    partitions=[]
                    for cut in range(1,len(rows)):
                        left=[span for row in rows[:cut] for span in row]
                        right=[span for row in rows[cut:] for span in row]
                        if (glyphs("".join(span.text for span in left))==glyphs(heading[2] if heading else title)
                                and glyphs("".join(span.text for span in right))==glyphs(body)):
                            partitions.append((left,right))
                    if len(partitions)==1:
                        def box(spans):
                            return [min(span.x for span in spans),layout.height-max(span.y+span.height for span in spans),
                                    max(span.right for span in spans),layout.height-min(span.y for span in spans)]
                        left,right=partitions[0]
                        block_updates[ordinal][0]["bbox"]=box(left)
                        body_bbox=box(right)
            block_updates[ordinal].append({
                "id": f"h-{index + 1}-body", "type": "paragraph", "page": block["page"],
                "bbox": body_bbox, "content": body, "source_block_ids": [block["id"]],
                "locator": block["locator"], "parent_id": block["parent_id"],
                "markdown_line": region_origins[index] + 2,
            })

    for ordinal, source in enumerate(structured):
        tid = str(source["id"])
        if tid in det_report.retired_block_ids:
            retired_blocks.add(ordinal)
        if delta := det_report.block_updates.get(tid):
            block = {**source, **delta}
            block.pop("markdown_line", None)
            origin = block.pop("_repair_origin", None)
            if origin in region_origins:
                block["markdown_line"] = region_origins[origin]
            if block["type"] != "heading":
                block.pop("level", None)
            block_updates[ordinal] = [block]

    for ordinal, tid in unresolved_table_fragments.items():
        if ordinal not in block_updates:
            block_updates[ordinal] = [{
                **structured[ordinal], "type": "table_fragment", "table_id": tid,
                "structural_unresolved_reason": "table_source_span_unverified",
            }]

    for reg in all_regions:
        if reg.start_line + 1 in conflicts:
            continue
        figure = fragment_figures.get(reg.target_id)
        table = local_tables.get(reg.target_id)
        block: dict[str, Any]
        if table is not None:
            block = {
                "type": "table", "content": table.markdown(), "headers": table.headers,
                "rows": [[asdict(cell) for cell in row] for row in table.rows],
                "table_provenance": "source_layout", "grid_verified": True,
                **({"header_rows": [[asdict(cell) for cell in row] for row in table.header_rows]}
                   if table.header_rows else {}),
            }
        elif reg.target_id in published_regions:
            block = {"type": "figure" if figure else "paragraph" if reg.kind == "ocr" else reg.kind,
                     "content": published_regions[reg.target_id]}
            if verified_regions and reg.target_id in verified_regions:
                block.update(evidence_origin="independent_source_crop",
                             crop_sha256=verified_regions[reg.target_id].crop_sha256)
            if figure:
                block["caption"] = figure.caption
        else:
            continue
        spans = figure.covered_ranges if figure else ((reg.start_line, reg.end_line),)
        ordinals = sorted({
            matched_blocks[line] for start, end in spans for line in range(start, end) if line in matched_blocks
        })
        origin = figure.caption_line if figure else reg.start_line if reg.start_line < reg.end_line else -(reg.start_line + 1)
        resolved_bbox = reg.bbox
        if resolved_bbox is None and ordinals:
            boxes = [structured[i]["bbox"] for i in ordinals if len(structured[i].get("bbox") or ()) == 4]
            if boxes:
                resolved_bbox = [
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                ]
        block.update(id=reg.target_id, page=reg.page, bbox=resolved_bbox,
                     markdown_line=region_origins.get(origin))
        if reg.target_id in positioned_tables:
            assert table is not None
            caption_ordinal, body_ordinals = positioned_tables[reg.target_id]
            caption = structured[caption_ordinal]
            block.update(caption=table.caption, caption_id=caption["id"],
                         source_block_ids=[structured[i]["id"] for i in [caption_ordinal, *body_ordinals]],
                         source_fragments=[{key: structured[i].get(key) for key in ("id", "bbox", "locator", "content")}
                                           for i in [caption_ordinal, *body_ordinals]],
                         markdown_line=region_origins[origin] + 2)
            retired_blocks.update(body_ordinals)
            insertions.append(block)
        elif ordinals:
            source = structured[ordinals[0]]
            block.update(parent_id=source["parent_id"], locator=source["locator"],
                         source_block_ids=[structured[i]["id"] for i in ordinals])
            block_updates[ordinals[0]] = [block]
            retired_blocks.update(ordinals)
        else:
            # ODL may flag a native element without its own Markdown line.
            same_id = next((i for i, row in enumerate(structured) if str(row["id"]) == reg.target_id), None)
            if same_id is None:
                insertions.append(block)
            else:
                block_updates[same_id] = [{**structured[same_id], **block}]

    for block in geometric_figures.values():
        block = dict(block)
        block["markdown_line"] = region_origins.get(block.pop("_repair_origin"))
        insertions.append(block)

    for block in figure_blocks.values():
        original_line = block.pop("markdown_line", None)
        if original_line is not None and original_line - 1 in region_origins:
            block["markdown_line"] = region_origins[original_line - 1]

    final_markdown, blocks = reconcile_markdown(
        final_markdown, repair_projection(structured, block_updates, retired_blocks, insertions),
        page_layout=page_layout,
    )
    if page_layout is not None:
        blocks = ground_source_blocks(blocks, page_layout)
        blocks = recover_panel_tables(blocks, page_layout, source_pdf)
        blocks = restore_verified_column_order(blocks, source_pdf)
        blocks = bind_native_source(blocks, source_pdf)
        group_lines = {b.get("markdown_line") for b in blocks if b.get("structural_role") == "table_group_label"}
        if group_lines:
            final_markdown = "".join(
                line.lstrip("#").lstrip(" ") if i in group_lines and _HEADING.fullmatch(line.rstrip("\r\n")) else line
                for i, line in enumerate(final_markdown.splitlines(keepends=True), 1)
            )
    annotate_blocks(blocks, figure_descriptions, active_version, source_sha256=source_sha256)
    published_version = publication_version(
        document_id, active_version, final_markdown, blocks, figure_descriptions,
    )
    versioned_blocks = tuple(
        {**block, "source_version": active_version, "published_version": published_version} for block in blocks
    )
    versioned_headings = tuple(canonical_headings(final_markdown, blocks, active_version, published_version))
    reported = {issue.target_id for issue in issues}
    for block in blocks:
        if block.get("unverified_tick_glyphs") and f"axis-{block['id']}" not in reported:
            issues.append(RepairIssue(
                "image", block.get("markdown_line"), block["page"], f"axis-{block['id']}",
                "axis_tick_glyphs_need_visual_verification",
            ))
    return RepairProjection(final_markdown, blocks, published_version, versioned_blocks, versioned_headings, insertions)
