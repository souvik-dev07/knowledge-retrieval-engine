"""Identify formula, table, fragment, and missing page repair targets."""

import re
import shutil
from collections import Counter
from typing import Literal

from phase1.audit.pages import (
    detect_short_line_runs,
)
from phase1.publication import (
    align_lines,
)
from phase1.repair.contracts import (
    BoundingBox,
    RepairIssue,
    _DamagedRegion,
)
from phase1.repair.markdown_patterns import (
    _FIGURE_CAPTION,
    _FORMULA_HINT,
    _HEADING,
    _IMAGE,
    _TABLE_CAPTION,
)
from phase1.repair.structure.page_furniture import verified_page_disposition
from phase1.repair.plan import RepairChanges, RepairPlan
from phase1.repair.source import RepairSource
from phase1.repair.structure.caption_tables import (
    table_above_caption,
    table_below_caption,
)
from phase1.repair.structure.formulas import (
    extracted_equations,
    source_equations,
)
from phase1.repair.structure.fragments import group_figure_fragments
from phase1.repair.structure.layout import (
    table_extraction_glyphs,
)
from phase1.repair.structure.positioned_tables import (
    extraction_table_end,
    table_from_caption,
)
from phase1.repair.structure.region_segmenter import (
    RegionKind,
    segment_page_regions,
)
from phase1.repair.vision.rendering import (
    normalize_odl_bbox,
)


def detect_regions(
    source: RepairSource, plan: RepairPlan, changes: RepairChanges,
) -> None:
    # Detect damaged formula blocks (e.g. split positional encoding equation) separately from headings.
    for pos, (index, raw) in enumerate(source.active):
        if index in plan.consumed_lines:
            continue
        heading = _HEADING.fullmatch(raw)
        if heading and _FORMULA_HINT.search(heading[2]):
            end_pos = pos + 1
            while end_pos < len(source.active) and source.active[end_pos][0] <= source.active[end_pos - 1][0] + 2:
                _, nxt_raw = source.active[end_pos]
                if not nxt_raw.strip():
                    end_pos += 1
                elif (continuation := _HEADING.fullmatch(nxt_raw)) and (
                    _FORMULA_HINT.search(continuation[2]) or continuation[2].strip() in {")", "(", "model", "k", "d"}
                ):
                    end_pos += 1
                elif nxt_raw.strip() in ("model", "k", ")", "d"):
                    end_pos += 1
                else:
                    break
            end_line_idx = source.active[end_pos - 1][0] + 1
            while end_line_idx > index + 1 and not source.lines[end_line_idx - 1].strip():
                end_line_idx -= 1
            suspect = "".join(source.lines[index:end_line_idx]).strip()
            plan.consumed_lines.update(range(index, end_line_idx))
            # Try matching page from ODL blocks
            norm_txt = " ".join(heading[2].split())
            ev = source.headings_by_text.get(norm_txt, [])
            blk, pg = ev[0] if len(ev) == 1 else ({}, None)
            target_id = f"formula-{index + 1}"
            bbox = blk.get("bounding box")
            if extracted_equations(suspect):
                boxes: list[BoundingBox | None] = [
                    source.source_blocks[source.matched_blocks[line]][0].get("bounding box")
                    for line in range(index, end_line_idx) if line in source.matched_blocks
                    and source.source_blocks[source.matched_blocks[line]][1] == pg
                ]
                if pg is not None and pg in source.physical_pages:
                    valid_boxes = [box for box in boxes if box is not None and normalize_odl_bbox(box, source.physical_pages[pg])]
                    if valid_boxes:
                        left, bottom, right, top = zip(*valid_boxes)
                        bbox = (min(left), min(bottom), max(right), max(top))
                    layout = source.page_layout(pg)
                    if source.independent_page_texts.get(pg, "").strip() or (layout and layout.rows):
                        plan.formula_source[target_id] = source_equations(layout, bbox)
            plan.damaged_regions.append(_DamagedRegion(
                target_id=target_id, kind="formula", start_line=index, end_line=end_line_idx,
                suspect_text=suspect, page=pg, bbox=bbox,
            ))

    if source.source_pdf:
        table_anchors = {line: ordinal for ordinal, line in align_lines(source.structured, source.lines, dict(source.active)).items()}
        table_anchors.update(source.matched_blocks)
        for index, raw in source.active:
            if index in plan.consumed_lines or not _TABLE_CAPTION.match(raw) or index not in table_anchors:
                continue
            ordinal = table_anchors[index]
            caption = source.structured[ordinal]
            pg = caption["page"]
            layout = source.page_layout(pg)
            if layout is None or len(caption.get("bbox") or ()) != 4:
                continue
            grid = table_from_caption(layout, caption["bbox"])
            if grid is None:
                continue
            tid = f"table-{index + 1}"
            end = extraction_table_end(source.lines, index, grid)
            assert grid.bbox is not None
            left, bottom, right, top = grid.bbox
            body_ordinals = {
                i for i, block in enumerate(source.structured) if block["page"] == pg and i != ordinal
                and (box := block.get("bbox")) and len(box) == 4 and block.get("content")
                and left - 2 <= box[0] <= box[2] <= right + 2
                and bottom - 2 <= box[1] <= box[3] <= top + 2
            }
            if end is None:
                if caption["content"] != grid.caption:
                    body_ordinals.add(ordinal)
                plan.unresolved_table_fragments.update(dict.fromkeys(body_ordinals, tid))
                plan.consumed_lines.add(index)
                plan.consumed_lines.update(line for line, i in table_anchors.items() if i in body_ordinals)
                changes.issues.append(RepairIssue("table", index + 1, pg, tid, "table_source_span_unverified"))
                continue
            ordinals = body_ordinals | {i for line, i in table_anchors.items() if index < line < end}
            plan.positioned_tables[tid] = ordinal, sorted(ordinals)
            changes.local_tables[tid] = grid
            plan.consumed_lines.update(range(index, end))
            plan.damaged_regions.append(_DamagedRegion(
                tid, "table", index, end, "".join(source.lines[index:end]), pg, grid.bbox,
            ))

    # Captions can follow the source grid. Require an exact extraction
    # match ending at the caption before replacing the preceding lines.
    above_captions = set()
    for index, raw in source.active:
        if index in plan.consumed_lines or not _TABLE_CAPTION.match(raw) or index not in source.matched_blocks:
            continue
        ordinal = source.matched_blocks[index]
        block = source.structured[ordinal]
        pg, bbox = block["page"], block["bbox"]
        grid = table_above_caption(source.page_layout(pg), bbox)
        if grid is None:
            continue
        expected = table_extraction_glyphs(grid.extraction_text or "")
        body = ""
        matched_span: tuple[int, int] | None = None
        for start in range(index - 1, max(-1, index - 250), -1):
            body = table_extraction_glyphs(source.lines[start]) + body
            if not expected.endswith(body) or start in plan.consumed_lines:
                break
            if body == expected:
                matched_span = (start, index)
                break
        if matched_span is None and expected:
            # Handle side-by-side layouts where ODL interleaves prose between the flattened table line and caption.
            for cand in range(index - 1, max(-1, index - 10), -1):
                if cand in plan.consumed_lines or source.line_pages.get(cand) != pg:
                    continue
                if table_extraction_glyphs(source.lines[cand]) == expected:
                    matched_span = (cand, cand + 1)
                    break
        if matched_span is None and expected:
            # Handle ODL reordering table header fragments while keeping all table glyphs intact.
            # Also tolerate Markdown heading markers/backticks emitted around table headers or code tokens.
            def _norm_tbl_glyphs(s: str) -> str:
                return table_extraction_glyphs(re.sub(r"^\s*#{1,6}\s+", "", s).replace("`", ""))

            norm_expected = _norm_tbl_glyphs(expected)
            acc = ""
            expected_counts = Counter(norm_expected)
            for start in range(index - 1, max(-1, index - 30), -1):
                if start in plan.consumed_lines:
                    break
                line_pg = source.line_pages.get(start)
                if line_pg is not None and line_pg != pg:
                    break
                acc = _norm_tbl_glyphs(source.lines[start]) + acc
                if len(acc) == len(norm_expected) and Counter(acc) == expected_counts:
                    # Also verify every body row cell text is present in the matched span.
                    if all(
                        Counter(_norm_tbl_glyphs(cell.text)) <= expected_counts
                        for row in grid.rows for cell in row if cell.text.strip()
                    ):
                        matched_span = (start, index)
                        break
                if len(acc) > len(norm_expected):
                    break
        if matched_span is not None:
            start, end = matched_span
            tid = f"table-{index + 1}"
            changes.local_tables[tid] = grid
            plan.damaged_regions.append(_DamagedRegion(tid, "table", start, end, "".join(source.lines[start:end]), pg, bbox))
            plan.consumed_lines.update(range(start, end))
            above_captions.add(index)

    # Also recover tables where ODL merged the flattened table body and its trailing "Table N:" caption onto one line.
    _inline_cap = re.compile(r"^(.+?)\s+(Table\s+\d+\s*:.+)$", re.IGNORECASE)
    for index, raw in source.active:
        if index in plan.consumed_lines or index in above_captions or index not in source.matched_blocks:
            continue
        match = _inline_cap.match(raw.strip())
        if not match:
            continue
        body_prefix, cap_text = match[1], match[2]
        ordinal = source.matched_blocks[index]
        block = source.structured[ordinal]
        pg, blk_bbox = block["page"], block["bbox"]
        layout = source.page_layout(pg)
        if layout is None or not blk_bbox or len(blk_bbox) != 4:
            continue
        cap_prefix = cap_text[:20].lower()
        cap_row = next(
            (r for r in layout.rows if cap_prefix in " ".join(s.text for s in r).lower()),
            None,
        )
        if cap_row is None:
            continue
        cap_y_top = layout.height - min(s.y for s in cap_row)
        cap_y_bot = layout.height - max(s.y + s.height for s in cap_row)
        cap_bbox = (float(blk_bbox[0]), cap_y_bot, float(blk_bbox[2]), cap_y_top)
        grid = table_above_caption(layout, cap_bbox)
        if grid is None:
            continue
        if table_extraction_glyphs(body_prefix) != table_extraction_glyphs(grid.extraction_text or ""):
            continue
        tid = f"table-{index + 1}"
        changes.local_tables[tid] = grid
        plan.damaged_regions.append(_DamagedRegion(tid, "table", index, index + 1, body_prefix, pg, cap_bbox))
        plan.consumed_lines.add(index)
        above_captions.add(index)

    # Detect flattened tables: generic "Table N:" caption followed by non-Markdown tabular rows.
    for pos, (index, raw) in enumerate(source.active):
        if index in plan.consumed_lines or index in above_captions or not _TABLE_CAPTION.match(raw):
            continue
        body_indices: list[int] = []
        for nxt_idx, nxt_raw in source.active[pos + 1:]:
            if nxt_idx in plan.consumed_lines:
                break
            stripped = nxt_raw.strip()
            if not stripped:
                if body_indices and nxt_idx > body_indices[-1] + 2:
                    break
                continue
            if stripped.startswith("|") and stripped.endswith("|"):
                body_indices.clear()
                break
            if _HEADING.fullmatch(nxt_raw) or _TABLE_CAPTION.match(nxt_raw) or _IMAGE.fullmatch(nxt_raw) or _FIGURE_CAPTION.fullmatch(nxt_raw):
                break
            # Do not swallow narrative prose paragraphs (even if they mention numbers like "Llama 2" or "7B").
            if len(stripped.split()) > 15 and stripped.endswith(".") and "|" not in stripped and "\t" not in stripped:
                break
            if body_indices and len(stripped.split()) > 12 and stripped.endswith(".") and not re.search(r"\d", stripped):
                break
            body_indices.append(nxt_idx)
            if len(body_indices) >= 12:
                break
        if body_indices:
            end_line_idx = body_indices[-1] + 1
            plan.consumed_lines.update(range(body_indices[0], end_line_idx))
            suspect = "".join(source.lines[index:end_line_idx]).strip()
            cap_norm = " ".join(re.sub(r"^[-*]\s+", "", raw).split())
            ev = source.headings_by_text.get(cap_norm, [])
            blk, pg = ev[0] if len(ev) == 1 else ({}, None)
            if pg is None:
                # Try matching page from any ODL element containing the caption prefix
                prefix = cap_norm[:30]
                matches = [
                    (block, page) for block, page in source.source_blocks
                    if isinstance(block.get("content"), str) and block["content"].lstrip().startswith(prefix)
                ]
                if len(matches) == 1:
                    blk, pg = matches[0]
            table_id = f"table-{index + 1}"
            bbox = blk.get("bounding box")
            if source.source_pdf is not None and pg is not None and pg in source.physical_pages:
                layout = source.page_layout(pg)
                if layout is not None and pg not in plan.layout_regions:
                    plan.layout_regions[pg] = segment_page_regions(layout)
                grid = table_below_caption(layout, bbox)
                if grid is not None:
                    plan.local_table_candidates[table_id] = grid
                    for last_line in body_indices:
                        if grid.matches_extraction("".join(source.lines[body_indices[0]:last_line + 1])):
                            changes.local_tables[table_id] = grid
                            end_line_idx = last_line + 1
                            break
                elif pg in plan.layout_regions and bbox is not None and len(bbox) == 4 and layout is not None:
                    bx0, bbot, bx1, btop = (float(v) for v in bbox)
                    top_y = layout.height - btop
                    bot_y = layout.height - bbot
                    overlapping = [
                        reg for reg in plan.layout_regions[pg]
                        if reg.bbox[0] < bx1 and reg.bbox[2] > bx0 and reg.bbox[1] < bot_y and reg.bbox[3] > top_y
                    ]
                    if overlapping and all(
                        reg.kind in {RegionKind.MULTI_COLUMN_PROSE, RegionKind.FORMULA, RegionKind.KEY_VALUE}
                        for reg in overlapping
                    ):
                        # Layout evidence contradicts table classification; preserve original text.
                        plan.consumed_lines.difference_update(range(body_indices[0], end_line_idx))
                        changes.issues.append(RepairIssue(
                            "table", index + 1, pg, table_id, f"layout_classified_{overlapping[0].kind.value}",
                        ))
                        continue
            plan.damaged_regions.append(_DamagedRegion(
                target_id=table_id,
                kind="table",
                start_line=body_indices[0],
                end_line=end_line_idx,
                suspect_text=suspect,
                page=pg,
                bbox=bbox,
            ))

    # One description per source-confirmed caption, while batching by physical page.
    runs = [
        run for run in detect_short_line_runs(source.active, source.line_pages)
        if not any(ln in plan.consumed_lines for ln in range(run.start_line, run.end_line))
    ]
    grouped_figures = group_figure_fragments(runs, source.figure_captions, source.independent_page_texts, source.lines)
    additional_panels = {run.start_line for fig in grouped_figures.values() for run in fig.runs[1:]}
    for run in runs:
        if run.start_line in additional_panels:
            continue
        if run.page is None or (source.physical_pages and run.page not in source.physical_pages):
            changes.issues.append(RepairIssue("extraction", line=run.start_line + 1, page=run.page, reason="ambiguous_fragmented_run"))
            continue
        target_id = f"fragment-{run.start_line + 1}"
        figure = grouped_figures.get(run.start_line)
        panels = figure.runs if figure else (run,)
        if figure:
            plan.fragment_figures[target_id] = figure
            plan.consumed_lines.update(figure.labels)
        for panel in panels:
            plan.consumed_lines.update(range(panel.start_line, panel.end_line))
        suspect = "\n".join("".join(source.lines[panel.start_line:panel.end_line]).strip() for panel in panels)
        frag_lines = {ln for panel in panels for ln in range(panel.start_line, panel.end_line)}
        if figure:
            frag_lines.update(figure.labels)
            frag_lines.add(figure.caption_line)
        nonblank_frag_lines = {ln for ln in frag_lines if ln < len(source.lines) and source.lines[ln].strip()}
        valid_frag_boxes: list[tuple[float, float, float, float]] = []
        covered_frag_lines: set[int] = set()
        if run.page in source.physical_pages:
            page_info = source.physical_pages[run.page]
            for ln in nonblank_frag_lines:
                if ln not in source.matched_blocks:
                    continue
                blk, blk_pg = source.source_blocks[source.matched_blocks[ln]]
                box = blk.get("bounding box")
                if blk_pg == run.page and box is not None and normalize_odl_bbox(box, page_info) is not None:
                    valid_frag_boxes.append((float(box[0]), float(box[1]), float(box[2]), float(box[3])))
                    covered_frag_lines.add(ln)
        # Require complete coverage of every non-blank target line; otherwise fall back to None (full_page)
        # so no part of the fragment target is ever cropped out.
        frag_bbox = (
            (
                min(b[0] for b in valid_frag_boxes),
                min(b[1] for b in valid_frag_boxes),
                max(b[2] for b in valid_frag_boxes),
                max(b[3] for b in valid_frag_boxes),
            )
            if valid_frag_boxes and covered_frag_lines == nonblank_frag_lines
            else None
        )
        plan.damaged_regions.append(_DamagedRegion(
            target_id=target_id, kind="key_value", start_line=run.start_line, end_line=panels[-1].end_line,
            suspect_text=suspect, page=run.page, bbox=frag_bbox,
        ))


def add_source_image_pages(source: RepairSource, plan: RepairPlan, changes: RepairChanges) -> None:
    readable = {block["page"] for block in source.structured
                if block["type"] not in {"image", "figure", "picture"}
                and len(re.findall(r"[^\W\d_]+", block.get("content") or "")) >= 3
                and not block.get("damaged")}
    for page in sorted(source.image_pages - readable):
        if page not in source.physical_pages:
            continue
        tid = f"ocr-{page}"
        plan.damaged_regions[:] = [reg for reg in plan.damaged_regions
                                    if reg.kind != "missing_page" or reg.page != page]
        if tid not in plan.attestations and shutil.which("tesseract") is None:
            changes.issues.append(RepairIssue("ocr", page=page, target_id=tid,
                                              reason="independent_transcription_required"))
            continue
        start = next((source.page_first_line[p] for p in sorted(source.page_first_line) if p > page),
                     len(source.lines))
        plan.damaged_regions.append(_DamagedRegion(tid, "ocr", start, start, "", page,
                                                   source.physical_pages[page].cropbox))


def add_missing_pages(source: RepairSource, plan: RepairPlan) -> None:
    native = {}
    for block in getattr(source, "structured", ()):
        native.setdefault(block.get("page"), []).append(block)
    for page in sorted(source.physical_pages):
        missing = page not in source.pages_in_odl
        blocks = native.get(page, ())
        labels = [block for block in blocks if (block.get("content") or "").strip()]
        possible_folio = (len(labels) == 1 and labels[0]["content"].strip() == str(page)
                          and not any(block["type"] in {"image", "figure", "table"} for block in blocks))
        if not missing and not possible_folio:
            continue
        if disposition := verified_page_disposition(source, page):
            plan.verified_blank_pages.add(page)
            plan.page_dispositions[page] = disposition
            for block in labels:
                block["running_header_footer"] = True
            continue
        if not missing:
            continue
        insert_at = next((source.page_first_line[p] for p in sorted(source.page_first_line) if p > page),
                         len(source.lines))
        plan.damaged_regions.append(_DamagedRegion(
            target_id=f"missing-page-{page}", kind="missing_page",
            start_line=insert_at, end_line=insert_at, suspect_text="", page=page, bbox=None,
        ))


def add_damaged_blocks(
    source: RepairSource, plan: RepairPlan, changes: RepairChanges,
) -> None:
    existing_by_id = {reg.target_id: idx for idx, reg in enumerate(plan.damaged_regions)}
    for blk_idx, (blk, pg) in enumerate(source.damaged_odl_blocks):
        btype = blk.get("type")
        kind: Literal["table", "formula", "key_value"] = (
            "table" if btype == "table" else "key_value" if btype in ("key_value", "form") else "formula"
        )
        tid = str(blk.get("id") or f"{kind}-{blk_idx}")
        suspect = str(blk.get("content") or "")
        if pg is None or (source.physical_pages and pg not in source.physical_pages):
            if tid not in existing_by_id:
                changes.issues.append(RepairIssue(kind, page=pg, target_id=tid, reason="invalid_or_missing_page"))
            continue
        if tid in existing_by_id:
            # Backfill missing page/bbox from the real ODL block while keeping original line span.
            pos = existing_by_id[tid]
            cur = plan.damaged_regions[pos]
            if cur.page is None or cur.bbox is None:
                plan.damaged_regions[pos] = _DamagedRegion(
                    target_id=cur.target_id,
                    kind=cur.kind,
                    start_line=cur.start_line,
                    end_line=cur.end_line,
                    suspect_text=cur.suspect_text or suspect,
                    page=cur.page if cur.page is not None else pg,
                    bbox=cur.bbox if cur.bbox is not None else blk.get("bounding box"),
                )
            continue
        existing_by_id[tid] = len(plan.damaged_regions)
        # Prefer the original block line position instead of appending to EOF.
        start_line = len(source.lines)
        end_line = len(source.lines)
        for line_idx, ordinal in source.matched_blocks.items():
            matched_blk, matched_pg = source.source_blocks[ordinal]
            if matched_pg == pg and str(matched_blk.get("id") or "") == tid:
                start_line = line_idx
                end_line = line_idx + 1
                break
        plan.damaged_regions.append(_DamagedRegion(
            target_id=tid,
            kind=kind,
            start_line=start_line,
            end_line=end_line,
            suspect_text=suspect,
            page=pg,
            bbox=blk.get("bounding box"),
        ))
