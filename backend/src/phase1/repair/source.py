"""Read source evidence and align extraction blocks to Markdown lines."""

import hashlib
import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from phase1.extraction.odl import ODLExtractionResult, iter_blocks
from phase1.publication import (
    FIGURE_TYPES,
    native_blocks,
)
from phase1.publication.source_proofs import proof_square_boxes, proof_stroke_collector
from phase1.repair.contracts import (
    BoundingBox,
    _ImageAsset,
)
from phase1.repair.markdown_patterns import (
    _FIGURE_CAPTION,
    _HEADING,
    _NUMBERED,
    _active_lines,
)
from phase1.repair.structure.layout import (
    PageLayout,
    read_page_layout,
)
from phase1.repair.structure.positioned_tables import (
    rule_collector,
)
from phase1.repair.vision.rendering import (
    PdfPageInfo,
    inspect_pdf_pages,
)


@dataclass(frozen=True, slots=True)
class RepairSource:
    source_pdf: Path | None
    lines: list[str]
    headings_by_text: dict[str, list[tuple[dict[str, Any], int | None]]]
    figures: dict[str, list[tuple[object, int | None, str, BoundingBox | None]]]
    pages_in_odl: set[int]
    damaged_odl_blocks: list[tuple[dict[str, Any], int | None]]
    source_blocks: list[tuple[dict[str, Any], int | None]]
    structured: list[dict[str, Any]]
    figure_blocks: dict[str, dict[str, Any]]
    physical_pages: dict[int, PdfPageInfo]
    independent_page_texts: dict[int, str]
    source_sha256: str | None
    assets: dict[str, _ImageAsset]
    page_layout: Callable[[int | None], PageLayout | None]
    active: list[tuple[int, str]]
    parents: set[str]
    page_first_line: dict[int, int]
    matched_blocks: dict[int, int]
    line_pages: dict[int, int | None]
    figure_captions: dict[int, list[tuple[int, str]]]
    image_pages: set[int] = field(default_factory=set)


def read_source(extraction: ODLExtractionResult, source_pdf: Path | None) -> RepairSource:
    lines = extraction.markdown.splitlines(keepends=True)
    headings_by_text: dict[str, list[tuple[dict, int | None]]] = defaultdict(list)
    figures: dict[str, list[tuple[object, int | None, str, BoundingBox | None]]] = defaultdict(list)
    pages_in_odl: set[int] = set()
    damaged_odl_blocks: list[tuple[dict, int | None]] = []

    source_blocks = list(iter_blocks(extraction.elements))
    structured = native_blocks(extraction.elements)
    figure_blocks = {}
    for idx, (block, page) in enumerate(source_blocks):
        if page is not None:
            pages_in_odl.add(page)
        btype = block.get("type")
        if btype in ("heading", "list item") and isinstance(text := block.get("content"), str):
            headings_by_text[" ".join(text.split())].append((block, page))
        if btype in FIGURE_TYPES:
            fig_id = str(structured[idx]["id"])
            figure_blocks[fig_id] = structured[idx]
            if isinstance(ref := block.get("source"), str):
                reference = ref.partition("?")[0]
                structured[idx]["source"] = reference
                figures[reference].append((block.get("alt_source"), page, fig_id, block.get("bounding box")))
        if btype in ("table", "formula", "equation", "key_value", "form") and block.get("damaged"):
            damaged_odl_blocks.append((block, page))

    native_image_boxes: dict[int, list[BoundingBox]] = defaultdict(list)
    for figure in figure_blocks.values():
        if figure.get("page") and figure.get("bbox") and not figure.get("source"):
            native_image_boxes[figure["page"]].append(figure["bbox"])
    physical_pages: dict[int, PdfPageInfo] = {}
    independent_page_texts: dict[int, str] = {}
    page_rules: dict[int, tuple[tuple[float, float, float], ...]] = {}
    page_strokes: dict[int, tuple[tuple[float, float, float, float], ...]] = {}
    source_sha256: str | None = None
    image_pages: set[int] = set()
    if source_pdf is not None:
        source_sha256 = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
        physical_pages = inspect_pdf_pages(source_pdf)
        proof_boxes = proof_square_boxes(structured)
        try:
            from pypdf import PdfReader as _PdfReader
            _reader = _PdfReader(str(source_pdf), strict=False)
            for p_idx, p_obj in enumerate(_reader.pages, start=1):
                strokes, proof_visitor = proof_stroke_collector(proof_boxes[p_idx]) if p_idx in proof_boxes else ((), None)
                rules, visit = rule_collector(
                    float(p_obj.mediabox.height), page_width=float(p_obj.mediabox.width),
                    rotation=p_obj.rotation, origin=(float(p_obj.mediabox.left), float(p_obj.mediabox.bottom)),
                    min_width=3, extra_visitor=proof_visitor,
                )
                independent_page_texts[p_idx] = p_obj.extract_text(visitor_operand_before=visit) or ""
                boxes = native_image_boxes.get(p_idx, ())
                crop = physical_pages[p_idx].cropbox
                image_area = sum(max(0, min(crop[2], b[2])-max(crop[0], b[0]))
                                 * max(0, min(crop[3], b[3])-max(crop[1], b[1])) for b in boxes)
                if (not lines or p_idx not in pages_in_odl
                        or image_area >= .55 * (crop[2]-crop[0]) * (crop[3]-crop[1])) and len(p_obj.images):
                    image_pages.add(p_idx)
                page_rules[p_idx] = tuple(rules)
                page_strokes[p_idx] = tuple(strokes)
        except Exception:
            independent_page_texts = {}

    assets = {
        ref: asset
        for data in extraction.image_s3_keys
        if (asset := _ImageAsset.from_odl(data)) is not None
        for ref in (asset.url, asset.url.partition("?")[0], asset.uri)
    }
    source_layouts: dict[int, PageLayout | None] = {}

    def page_layout(page: int | None) -> PageLayout | None:
        if source_pdf is None or page is None or page not in physical_pages:
            return None
        if page not in source_layouts:
            layout = read_page_layout(source_pdf, page)
            rules = page_rules.get(page, ())
            source_layouts[page] = replace(
                layout,
                horizontal_rules=tuple(rule for rule in rules if rule[2] - rule[0] >= 40),
                math_rules=tuple(rule for rule in rules if rule[2] - rule[0] < 40),
                proof_strokes=page_strokes.get(page, ()),
            ) if layout is not None else layout
        return source_layouts[page]

    active = list(_active_lines(lines))
    parents = {
        number[1].rstrip(".").rpartition(".")[0]
        for _, raw in active
        if (heading := _HEADING.fullmatch(raw)) and (number := _NUMBERED.match(heading[2]))
    }

    # Match blocks in document order so repeated labels can anchor different pages.
    lines_by_prefix: dict[str, list[int]] = defaultdict(list)
    for line_index, raw in active:
        text = re.sub(r"^\s*(?:#{1,6}|[-*+]|\d+[.)])\s+", "", raw)
        if prefix := " ".join(text.split())[:40]:
            lines_by_prefix[prefix].append(line_index)

    page_first_line: dict[int, int] = {}
    last_matched_line = -1
    matched_blocks: dict[int, int] = {}
    for ordinal, (blk, pg) in enumerate(source_blocks):
        if isinstance(content := blk.get("content"), str):
            matches = lines_by_prefix.get(" ".join(content.split())[:40])
            if matches:
                match_index = bisect_right(matches, last_matched_line)
                if match_index < len(matches):
                    last_matched_line = matches[match_index]
                    if pg is not None:
                        page_first_line.setdefault(pg, last_matched_line)
                    matched_blocks[last_matched_line] = ordinal

    # Map each line to its physical page using ODL page_first_line anchors
    line_pages: dict[int, int | None] = {}
    figure_captions: dict[int, list[tuple[int, str]]] = defaultdict(list)
    sorted_anchors = sorted((ln, pg) for pg, ln in page_first_line.items())
    cur_pg: int | None = None
    anchor_idx = 0
    for l_idx, raw in active:
        while anchor_idx < len(sorted_anchors) and l_idx >= sorted_anchors[anchor_idx][0]:
            cur_pg = sorted_anchors[anchor_idx][1]
            anchor_idx += 1
        line_pages[l_idx] = cur_pg
        if cur_pg is not None and (caption := _FIGURE_CAPTION.fullmatch(raw)):
            figure_captions[cur_pg].append((l_idx, caption[1]))

    return RepairSource(
        source_pdf=source_pdf,
        lines=lines,
        headings_by_text=headings_by_text,
        figures=figures,
        pages_in_odl=pages_in_odl,
        damaged_odl_blocks=damaged_odl_blocks,
        source_blocks=source_blocks,
        structured=structured,
        figure_blocks=figure_blocks,
        physical_pages=physical_pages,
        independent_page_texts=independent_page_texts,
        source_sha256=source_sha256,
        assets=assets,
        page_layout=page_layout,
        active=active,
        parents=parents,
        page_first_line=page_first_line,
        matched_blocks=matched_blocks,
        line_pages=line_pages,
        figure_captions=figure_captions,
        image_pages=image_pages,
    )
