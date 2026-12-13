"""Locate one vector plot when native extraction split off its axes and title."""

import re
from collections import defaultdict
from itertools import pairwise

from phase1.publication.alignment import FIGURE_TYPES
from phase1.publication.coverage import _has_meaningful_table_content
from phase1.repair.structure.figures import _bounds
from phase1.repair.structure.layout import text_rows_in_box

_NUM = re.compile(r"[+\-−]?\d+(?:[.,]\d+)?%?")


def _numbers(text):
    pieces = text.split()
    return bool(pieces) and all(_NUM.fullmatch(piece) for piece in pieces)


def _matches(block, layout):
    source = " ".join(span.text for row in text_rows_in_box(layout, block["bbox"]) for span in row)
    return "".join(source.split()) == "".join((block.get("content") or "").split())


def chart_regions(blocks, page_layout):
    pages = defaultdict(list)
    for block in blocks:
        if block.get("page") and len(block.get("bbox") or ()) == 4 and not block.get("exclusion_reason"):
            pages[block["page"]].append(block)
    for page, rows in pages.items():
        candidates = [
            block for block in rows if block["type"] == "table" and block.get("rows")
            and not block.get("grid_verified") and not _has_meaningful_table_content(block)
        ]
        if not candidates or (layout := page_layout(page)) is None:
            continue
        for body in candidates:
            left, bottom, right, top = body["bbox"]
            if right - left < 65 or top - bottom < 55:
                continue
            vertical, horizontal, titles = [], [], []
            for block in rows:
                x0, y0, x1, y1 = block["bbox"]
                text = (block.get("content") or "").strip()
                if _numbers(text) and _matches(block, layout):
                    if left-40 <= x0 < x1 <= left+2 and bottom-12 <= (y0+y1)/2 <= top+12:
                        vertical.append(block)
                    elif left-14 <= x0 < x1 <= right+18 and bottom-28 <= y0 < y1 <= bottom+2:
                        horizontal.append(block)
                elif (block["type"] in {"heading", "caption"} and 3 <= len(text) <= 180
                      and top <= y0 < y1 <= top+70 and left <= (x0+x1)/2 <= right
                      and _matches(block, layout)):
                    titles.append(block)
            if len(vertical) < 3 or len(titles) != 1:
                continue
            vertical.sort(key=lambda b: b["bbox"][1])
            if vertical[-1]["bbox"][3] - vertical[0]["bbox"][1] < .65 * (top-bottom):
                continue
            if sum(len(block["content"].split()) for block in horizontal) < 3:
                continue
            horizontal.sort(key=lambda b: b["bbox"][0])
            if (horizontal[-1]["bbox"][2]-horizontal[0]["bbox"][0] < .65*(right-left)
                    or any(a["bbox"][2] > b["bbox"][0]+2 for a,b in pairwise(horizontal))):
                continue

            title = titles[0]
            members = [body, *vertical, *horizontal]
            for block in rows:
                if block is title or block in members:
                    continue
                x0, y0, x1, y1 = block["bbox"]
                if left-45 <= x0 < x1 <= right+18 and top-2 <= y0 < y1 <= title["bbox"][1]+3:
                    if block["type"] in FIGURE_TYPES or (block["type"] == "paragraph" and _matches(block, layout)):
                        members.append(block)
            yield {
                "id": f"figure-{title['id']}", "type": "figure", "page": page,
                "bbox": _bounds([title, *members]), "caption_id": title["id"], "caption": title["content"],
                "source_block_ids": [b["id"] for b in [title, *members]],
                "source_fragments": [{k: b.get(k) for k in ("id", "type", "bbox", "locator", "content")}
                                     for b in [title, *members]],
                "figure_provenance": "source_layout", "figure_description_required": True,
                "chart_extent_verified": True,
            }
