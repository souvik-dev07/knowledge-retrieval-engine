"""Bind figures and retire their extracted fragments using physical page geometry."""

import re
from collections import defaultdict
from difflib import SequenceMatcher
from statistics import median

from phase1.publication.alignment import FIGURE_TYPES
from phase1.repair.structure.layout import text_rows_in_box

_CAPTION = re.compile(r"^\s*fig(?:ure|\.)\s+([A-Z]?\d+(?:\.\d+)*[a-z]?)\s*[:.]", re.I)
_AXIS = re.compile(r"[−+\-]?\d+(?:\.\d+)?(?:\s+[−+\-]?\d+(?:\.\d+)?)*")
_PANELS = re.compile(r"\((left|right)\)\s*([^()]+)", re.I)


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _overlap(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def _children(block):
    if isinstance(block, dict):
        yield block
        for key in ("rows", "cells", "kids", "list items"):
            yield from _children(block.get(key))
    elif isinstance(block, list):
        for item in block:
            yield from _children(item)


def _plot_table(block):
    if block["type"] != "table" or block.get("grid_verified") or not block.get("rows"):
        return None
    descendants = list(_children(block["rows"]))
    raster = [row for row in descendants if row.get("type") in FIGURE_TYPES
              and len(row.get("bounding box") or ()) == 4]
    box = block["bbox"]
    dominant = [row for row in raster if _area(_overlap(box, row["bounding box"])) >= .62 * _area(box)]
    if dominant:
        return dominant
    cells = [row for row in descendants if row.get("type") == "table cell"]
    occupied = [cell for cell in cells if any(
        item.get("content") for item in _children(cell.get("kids")) if item.get("type") not in FIGURE_TYPES
    )]
    if len(cells) >= 4 and len(occupied) <= 2 and any(
        (bounds := cell.get("bounding box")) and _area(_overlap(box, bounds)) >= .75 * _area(box)
        for cell in occupied
    ):
        return []
    return None


def _caption_for(box, captions):
    matches = []
    for caption, source_text in captions:
        loc = caption["bbox"]
        gap = box[1] - loc[3]
        horizontal = min(box[2], loc[2]) - max(box[0], loc[0])
        if -2 <= gap <= max(18, min(65, (box[3] - box[1]) * .55)):
            if horizontal >= .65 * min(box[2] - box[0], loc[2] - loc[0]):
                matches.append((gap, caption, source_text))
        side_gap = max(box[0] - loc[2], loc[0] - box[2])
        if 0 <= side_gap <= 65 and abs(loc[1] - box[1]) <= 5 and loc[3] <= box[3] + 5:
            matches.append((side_gap + 8, caption, source_text))
    matches.sort(key=lambda item: item[0])
    if matches and (len(matches) == 1 or matches[1][0] - matches[0][0] > 7):
        return matches[0][1:]
    return None


def _axis_fragments(blocks, panel):
    left, bottom, right, top = panel["bbox"]
    vertical = []
    horizontal = []
    for row in blocks:
        if (row["type"] not in {"paragraph", "text block", "list item", "caption"}
                or not _AXIS.fullmatch(" ".join((row.get("content") or "").split()))):
            continue
        x0, y0, x1, y1 = row["bbox"]
        if left - 16 <= x0 <= x1 <= left + 2 and bottom - 3 <= y0 <= y1 <= top + 4:
            vertical.append(row)
        elif (left - 3 <= x0 <= x1 <= right + 3 and bottom - 18 <= y0 <= y1 <= bottom + 3
              and len(row["content"].split()) >= 3):
            horizontal.append(row)
    return [*(vertical if len(vertical) >= 3 else []), *horizontal]



def _glyphs(text):
    return "".join(text.split())


def _positioned_caption_match(expected, rows):
    """Exact glyph equivalence; permit only printed typography additions.

    Native extraction can omit line-end discretionary hyphens or a small
    superscript/subscript glyph. Those glyphs are ACCEPTED into the recovered
    source text, never silently dropped. Missing native text and ordinary
    added words remain mismatches.
    """
    source = []
    optional = set()
    offset = 0
    for i, row in enumerate(rows):
        typical_height = median(span.height for span in row)
        for j, span in enumerate(row):
            part = _glyphs(span.text)
            start = offset
            offset += len(part)
            source.append(part)
            if (j == len(row)-1 and i+1 < len(rows) and len(part) >= 2
                    and part.endswith("-") and part[-2].isalpha()
                    and _glyphs(rows[i+1][0].text)[:1].isalpha()):
                optional.add(offset-1)
            if (part.isdigit() and len(part) <= 2 and span.height < .85*typical_height
                    and j > 0 and row[j-1].right + 3 >= span.x):
                optional.update(range(start, offset))
    actual = "".join(source)
    if actual == expected:
        return True
    for tag, a, b, c, d in SequenceMatcher(None, expected, actual, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag != "insert" or any(k not in optional for k in range(c,d)):
            return False
    return True


def _complete_caption(block, layout):
    """Match the complete native caption in a small, bounded physical box.

    A label prefix is not proof of the text that follows it. Poppler spans can
    extend fractions of a point beyond a native bounding box. Recover only
    when the entire original glyph sequence is present, with no added text.
    """
    original = block.get("native_caption") or block.get("content") or ""
    if not isinstance(original, str) or not _CAPTION.match(original):
        return None
    expected = _glyphs(original)
    if not expected:
        return None
    box = block["bbox"]
    for margin in (0, 4):
        expanded = [box[0]-margin, box[1]-margin, box[2]+margin, box[3]+margin]
        positioned = text_rows_in_box(layout, expanded)
        spans = [span for row in positioned for span in row]
        source_text = " ".join(span.text for span in spans)
        if not spans or not _positioned_caption_match(expected, positioned):
            continue
        measured = [min(w.x for w in spans), layout.height-max(w.y+w.height for w in spans),
                    max(w.right for w in spans), layout.height-min(w.y for w in spans)]
        if any(measured[i] < box[i]-4 for i in (0, 1)) or any(
                measured[i] > box[i]+4 for i in (2, 3)):
            continue
        corrected = [min(box[0], measured[0]), min(box[1], measured[1]),
                     max(box[2], measured[2]), max(box[3], measured[3])]
        return (original if _glyphs(source_text) == expected else source_text), corrected, source_text
    return None

def bind_source_figures(blocks, page_layout):
    by_page = defaultdict(list)
    for block in blocks:
        if block.get("page") and len(block.get("bbox") or ()) == 4 and _area(block["bbox"]) > 0:
            by_page[block["page"]].append(block)
    insertions = {}
    ids = {str(block["id"]) for block in blocks}
    for page, rows in by_page.items():
        captions = []
        for block in rows:
            if block["type"] not in {"caption", "paragraph", "text block"}:
                continue
            if _CAPTION.match(block.get("native_caption") or block.get("content") or "") is None:
                continue
            verified = _complete_caption(block, page_layout(page))
            if verified:
                original, bounds, layout_label = verified
                if bounds != block["bbox"]:
                    block.setdefault("native_caption_bbox", block["bbox"])
                    block["bbox"] = bounds
                if block["content"] != original and _glyphs(block["content"]) != _glyphs(original):
                    block.setdefault("native_caption", block["content"])
                    block["content"] = original
                # The stable layout label is for linkage/navigation; the
                # caption's actual content undergoes independent raw proof.
                captions.append((block, layout_label))
            elif block["type"] == "caption" or block.get("caption_provenance") == "source_caption_geometry":
                # A stale geometry label must not keep incomplete text
                # claimable after the source has been independently checked.
                block.pop("caption_provenance", None)
                block["caption_native_proof_required"] = True
                block["structural_unresolved_reason"] = "native_text_source_caption_incomplete"
                block["proof_scope"] = "discovery_only"
        if not captions:
            continue
        groups = defaultdict(list)
        for item in rows:
            if item.get("exclusion_reason"):
                continue
            figure = item["type"] in FIGURE_TYPES
            raster = None if figure else _plot_table(item)
            if not figure and raster is None:
                continue
            if (binding := _caption_for(item["bbox"], captions)) is not None:
                caption, source_text = binding
                groups[str(caption["id"])].append((item, caption, source_text, raster))
        for members in groups.values():
            _, caption, source_text, _ = members[0]
            # Preserve the independently matched full native glyph sequence.
            # The native PDF proof pass will recover actual printed whitespace,
            # source bytes and offsets from the original page.
            caption["type"] = "caption"
            caption["caption_provenance"] = "source_caption_geometry"
            caption["caption_native_proof_required"] = True
            # Derived panel labels are navigation text only. The underlying
            # caption is the evidence; no unverified figure content is added.
            panels = _PANELS.findall(source_text)
            disjoint_pair = len(members) == 2 and _area(_overlap(members[0][0]["bbox"], members[1][0]["bbox"])) == 0
            panel_labels = [text.strip() for _, text in panels] if disjoint_pair and len(panels) == 2 else []
            if not panel_labels and all(raster is None for _, _, _, raster in members):
                for item, _, _, _ in members:
                    item.update(caption_id=caption["id"], caption=source_text,
                                caption_provenance="source_caption_geometry")
                continue
            ident = f"figure-{caption['id']}"
            if ident in ids:
                continue
            participants = []
            fragments = []
            for item, _, _, raster in members:
                participants.append(item["id"])
                item.update(exclusion_reason="source_figure_component", figure_id=ident)
                fragments.append({
                    "id": item["id"], "bbox": item["bbox"], "locator": item.get("locator"),
                    "source": (item.get("source") or "").partition("?")[0] or None,
                })
                if raster is not None:
                    fragments.extend({"id": child.get("id"), "bbox": child["bounding box"],
                                      "source": (child.get("source") or "").partition("?")[0],
                                      "locator": {"owner": item["id"], "kind": "native_cell_image"}}
                                     for child in raster)
                    for axis in _axis_fragments(rows, item):
                        axis.update(exclusion_reason="source_figure_axis", figure_id=ident)
                        participants.append(axis["id"])
            boxes = [item["bbox"] for item, _, _, _ in members]
            insertions[str(caption["id"])] = {
                "id": ident, "type": "figure", "page": page,
                "bbox": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                         max(b[2] for b in boxes), max(b[3] for b in boxes)],
                "caption": source_text, "caption_id": caption["id"],
                "caption_provenance": "source_caption_geometry",
                "source_block_ids": list(dict.fromkeys(participants)), "source_fragments": fragments,
                "figure_description_required": not panel_labels, "figure_provenance": "source_layout",
                **({"source_labels": panel_labels} if panel_labels else {}),
            }
    return [item for block in blocks for item in (block, *(
        [insertions[str(block["id"])]] if str(block["id"]) in insertions else []
    ))]
