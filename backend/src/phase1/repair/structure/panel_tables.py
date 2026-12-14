"""Reconstruct independently bounded grids with repeated, exact cell positions."""

import re
from bisect import bisect_right
from collections import defaultdict
from itertools import pairwise
from statistics import median

from phase1.repair.structure.layout import SourceTable, TableCell
from phase1.repair.structure.source_words import visible_words

_NUMBER = re.compile(r"[-+−]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?%?")


def _numeric(word):
    return bool(_NUMBER.fullmatch(word.text))


def _rows(words):
    rows = []
    for word in sorted(words, key=lambda w: w.y + w.height / 2):
        center = word.y + word.height / 2
        if not rows or center - rows[-1][0] > max(1.1, word.height * .35):
            rows.append((center, []))
        rows[-1][1].append(word)
    return [sorted(row, key=lambda w: w.x) for _, row in rows]


def panel_grid(words, edges, height):
    left, top, right, bottom = edges
    rows = _rows(w for w in words if left <= w.x and w.right <= right
                 and top <= w.y + w.height/2 <= bottom)
    start = next((i for i, row in enumerate(rows) if len(row) >= 3 and all(map(_numeric, row))), None)
    if start is None:
        return None
    body = []
    labels = [row[0] for row, following in pairwise(rows)
              if len(row) == 1 and _numeric(row[0]) and len(following) == len(rows[start])
              and all(map(_numeric, following))
              and row[0].text.replace(",", "") == following[0].text.replace(",", "")]
    for row in rows[start:]:
        if len(row) == 1 and row[0] in labels:
            continue
        elif len(row) == len(rows[start]) and all(map(_numeric, row)):
            body.append(row)
        else:
            return None
    if len(body) < 3:
        return None
    ends = [median(col) for col in zip(*(tuple(w.right for w in row) for row in body), strict=True)]
    if any(abs(w.right-x) > 3 for row in body for w,x in zip(row, ends, strict=True)):
        return None
    step = median(b-a for a,b in pairwise(ends))
    if step < 12:
        return None
    cuts = [end - step * .22 for end in ends[:-1]]
    headers, seed = None, None
    previous = None
    for row in rows[:start]:
        if len(row) == 1 and row[0] in labels:
            continue
        columns = [[] for _ in ends]
        for word in row:
            columns[bisect_right(cuts, word.x)].append(word)
        if headers is None:
            if all(col and any(c.isalpha() for w in col for c in w.text) for col in columns):
                headers = [" ".join(w.text for w in col) for col in columns]
                seed = [col[0].x for col in columns]
                previous = row[0]
        else:
            columns = [[] for _ in ends]
            for word in row:
                columns[max(0, bisect_right([x-3 for x in seed], word.x)-1)].append(word)
            if (row[0].y - previous.y > 1.6 * previous.height
                    or not all(not col or abs(col[0].x-x) < 3 for col,x in zip(columns, seed, strict=True))):
                break
            for i, col in enumerate(columns):
                if col:
                    suffix = " ".join(w.text for w in col)
                    headers[i] = headers[i][:-1]+suffix if headers[i].endswith("-") else headers[i]+" "+suffix
            previous = row[0]
    if headers is None or len(set(headers)) != len(headers):
        return None
    grid = SourceTable(tuple(headers), tuple(tuple(TableCell(w.text) for w in row) for row in body),
                       bbox=(left, height-bottom, right, height-top))
    return grid, labels


def _ruled_panels(layout):
    by_width = defaultdict(list)
    for left, y, right in layout.horizontal_rules:
        if 0 <= y < layout.height:
            by_width[round(left), round(right)].append(y)
    confirmed_extents = []
    for (left, right), baselines in by_width.items():
        top, bottom = min(baselines), max(baselines)
        if len(set(baselines)) >= 2 and bottom-top >= 48:
            # A split header can have separate horizontal strokes on the same baseline.
            starts = defaultdict(list)
            for x0, y, x1 in layout.horizontal_rules:
                if 0 <= y <= top and top-y <= 140 and left-1 <= x0 < x1 <= right+1:
                    starts[round(y, 1)].append((x0, x1))
            full = [y for y, pairs in starts.items() if min(a for a,b in pairs) <= left+1
                    and max(b for a,b in pairs) >= right-1 and sum(b-a for a,b in pairs) >= right-left-2]
            confirmed_extents.append((left, min(full, default=top), right, bottom))
    yield from confirmed_extents
    for (left, right), baselines in by_width.items():
        if len(set(baselines)) != 1:
            continue
        [bottom] = set(baselines)
        peers = [top for x0, top, x1, edge in confirmed_extents
                 if abs(edge-bottom) <= 1 and abs((x1-x0)-(right-left)) <= 3 and (x1 <= left or x0 >= right)]
        if peers and max(peers)-min(peers) <= 2:
            top = min(peers)
            spans = [(x0,x1) for x0,y,x1 in layout.horizontal_rules
                     if abs(y-top) <= 1 and left-1 <= x0 < x1 <= right+1]
            if spans and sum(x1-x0 for x0,x1 in spans) >= right-left-2:
                yield left, top, right, bottom


def _table_group_label(block, words, panels, height):
    """Confirm a heading is a local panel label even if the entire grid is ambiguous."""
    if block["type"] != "heading" or not _NUMBER.fullmatch((block.get("content") or "").strip()):
        return False
    x0, y0, x1, y1 = block["bbox"]
    text = block["content"].strip()
    for left, top, right, bottom in panels:
        if not (left <= x0 <= x1 <= right and top <= height-y1 < height-y0 <= bottom):
            continue
        rows = _rows(w for w in words if left <= w.x and w.right <= right
                     and height-y1-1 <= w.y+w.height/2 <= min(bottom, height-y0+45))
        if len(rows) < 4 or len(rows[0]) != 1 or rows[0][0].text != text:
            continue
        first, second, third = rows[1:4]
        if (first[0].text == text and len(first) >= 3 and len(first) == len(second) == len(third)
                and all(_numeric(word) for row in (first, second, third) for word in row)
                and all(max(w.right for w in col)-min(w.right for w in col) <= 3
                        for col in zip(first, second, third, strict=True))):
            return True
    return False


def _matches_positioned_caption(block, words, height):
    x0, y0, x1, y1 = block["bbox"]
    rows = _rows(w for w in words if x0-2 <= w.x and w.right <= x1+2
                 and height-y1-2 <= w.y+w.height/2 <= height-y0+2)
    return len(rows) == 1 and [w.text for w in rows[0]] == block["content"].split()


def recover_panel_tables(blocks, page_layout, pdf):
    if pdf is None:
        return blocks
    by_page = defaultdict(list)
    for block in blocks:
        if block.get("page") and len(block.get("bbox") or ()) == 4:
            by_page[block["page"]].append(block)
    added = []
    for page, native in by_page.items():
        numeric = [b for b in native if sum(bool(_NUMBER.fullmatch(w))
                   for w in (b.get("content") or "").split()) >= 5]
        if len(numeric) < 3 or (layout := page_layout(page)) is None:
            continue
        panels = list(_ruled_panels(layout))
        captions = [b for b in native if (caption := (b.get("content") or "").strip())
                    and caption[-1] not in ".?!" and re.search(r"\btable\b", caption, re.I)]
        if not panels and not captions:
            continue
        positioned = visible_words(pdf, page)
        if positioned is None:
            continue
        width, height, words = positioned
        if abs(height-layout.height) > 1:
            continue
        captions = [b for b in captions if _matches_positioned_caption(b, words, height)]
        for block in native:
            if _table_group_label(block, words, panels, height):
                block.update(type="paragraph", structural_role="table_group_label",
                             exclusion_reason="source_table_component")
                block.pop("level", None)
        for caption in captions:
            x0, _, _, y1 = caption["bbox"]
            top = height-y1
            below = [panel[1] for panel in panels if panel[0] <= x0 <= panel[2] and panel[1] > top+5]
            panels.append((x0-2, top, width-6, min([top+90, *below])))
        taken = [b["bbox"] for b in native if b.get("grid_verified")]
        for edges in sorted(set(panels)):
            result = panel_grid(words, edges, height)
            if not result:
                continue
            grid, labels = result
            left, bottom, right, top = grid.bbox
            if any(min(right, e[2])-max(left, e[0]) > 2 and min(top, e[3])-max(bottom, e[1]) > 2 for e in taken):
                continue
            taken.append(grid.bbox)
            label_texts = {w.text for w in labels}
            members = [b for b in native if b in numeric or (b.get("content") or "").strip() in label_texts
                       if left-1 <= b["bbox"][0] <= b["bbox"][2] <= right+1
                       and bottom-1 <= b["bbox"][1] <= b["bbox"][3] <= top+1]
            if not members and not captions:
                continue
            ident = f"panel-table-{page}-{round(left*10)}-{round(top*10)}"
            for b in members:
                b.update(exclusion_reason="source_table_component", table_id=ident)
                if b.get("content", "").strip() in label_texts:
                    b.update(type="paragraph", structural_role="table_group_label")
                    b.pop("level", None)
            added.append({
                "id": ident, "type": "table", "page": page, "bbox": list(grid.bbox),
                "headers": list(grid.headers), "rows": [[{"text": cell.text} for cell in row] for row in grid.rows],
                "table_provenance": "source_positions", "grid_verified": True,
                "group_labels": [{"text": w.text, "bbox": [w.x, height-w.y-w.height,w.right,height-w.y]} for w in labels],
                "source_block_ids": [b["id"] for b in members],
                "locator": {"page": page, "bbox": list(grid.bbox)},
            })
    return [*blocks, *added]
