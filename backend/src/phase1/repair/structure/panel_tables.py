"""Reconstruct independently bounded grids with repeated, exact cell positions."""

import re
from bisect import bisect_right
from collections import defaultdict
from itertools import pairwise
from statistics import median

from phase1.repair.structure.layout import SourceTable, TableCell
from phase1.repair.structure.grouped_tables import recover_grouped_grid, recover_centered_grid, recover_ruled_grid_above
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
    preheader = []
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
                preheader.append(row)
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
    context=[]
    # Source-located spanning headings above explicit paired interval columns.
    # Keep their wording, never infer what the numeric interval represents.
    bounds_names=tuple(" ".join(h.casefold().split()) for h in headers[:2])
    if len(headers)>=3 and bounds_names in {("at least","but less than"),("minimum","maximum"),("lower bound","upper bound")}:
        separator=seed[2]-2
        for predicate in (lambda word:word.right<=separator,lambda word:word.x>=separator):
            label=" ".join(w.text for row in preheader for w in row if predicate(w))
            if label:context.append(label)
    grid = SourceTable(tuple(headers), tuple(tuple(TableCell(w.text,bbox=(w.x,height-w.y-w.height,w.right,height-w.y)) for w in row) for row in body),
                       bbox=(left, height-bottom, right, height-top),context_labels=tuple(context))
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
    return (
        1 <= len(rows) <= (8 if re.match(r"^Table\s+[A-Z]?\d+(?:\.\d+)*\s*[:.]",block["content"],re.I) else 3)
        and [w.text for row in rows for w in row] == block["content"].split()
        and all(b[0].y - a[0].y <= max(20, 2.2 * max(w.height for w in a))
                for a, b in pairwise(rows))
    )


def associate_panel_captions(panels, captions, *, page_height=None, page_width=None):
    """Associate only uniquely verified leading titles with a coherent panel group."""
    if len(captions) != 1:
        # Distinguish a physical page title from captions inside independently
        # bounded example grids. Require a broad, coherent multi-panel group.
        if not page_height or not page_width:
            return
        groups=[]
        for panel in panels:
            if not panel.get("grid_verified"):continue
            group=next((g for g in groups if g[0]["headers"]==panel["headers"]
                        and abs(g[0]["bbox"][3]-panel["bbox"][3])<=2),None)
            if group is None:groups.append([panel])
            else:group.append(panel)
        for group in groups:
            if len(group)<2:continue
            sorted_group=sorted(group,key=lambda b:b["bbox"][0])
            if any(a["bbox"][2]>b["bbox"][0]+2 for a,b in pairwise(sorted_group)):
                continue
            if sorted_group[-1]["bbox"][2]-sorted_group[0]["bbox"][0]<.6*page_width:
                continue
            top=group[0]["bbox"][3]
            choices=[]
            for cand in captions:
                x0,y0,x1,y1=cand["bbox"]
                if not (y1>=.8*page_height and 0<=y0-top<=.2*page_height
                        and any(min(x1,p["bbox"][2])>max(x0,p["bbox"][0]) for p in group)):
                    continue
                if any(p not in group and p["bbox"][0]-2<=x0<=x1<=p["bbox"][2]+2
                       and p["bbox"][1]-2<=y0<=y1<=p["bbox"][3]+2 for p in panels):
                    continue
                choices.append(cand)
            if len(choices)==1:
                cap=choices[0];cap["type"]="caption";cap["caption_provenance"]="source_caption_geometry"
                for panel in group:panel["caption_id"]=cap["id"]
        return
    caption = captions[0]
    x0, bottom, x1, _ = caption["bbox"]
    anchors = [panel for panel in panels if panel.get("grid_verified") and panel["page"] == caption["page"]
               and 0 <= bottom - panel["bbox"][3] <= 65
               and min(x1, panel["bbox"][2]) > max(x0, panel["bbox"][0])]
    if not anchors:
        return
    first = anchors[0]
    if any(panel["headers"] != first["headers"] or abs(panel["bbox"][3] - first["bbox"][3]) > 2
           for panel in anchors):
        return
    for panel in panels:
        if (panel.get("grid_verified") and panel["page"] == caption["page"]
                and panel["headers"] == first["headers"] and abs(panel["bbox"][3] - first["bbox"][3]) <= 2):
            panel["caption_id"] = caption["id"]
            caption["type"] = "caption"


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
        if (layout := page_layout(page)) is None:
            continue
        panels = list(_ruled_panels(layout))
        captions = [b for b in native if (caption := (b.get("content") or "").strip())
                    and (re.match(r"^Table\s+[A-Z]?\d+(?:\.\d+)*\s*[:.]",caption,re.I)
                         or caption[-1] not in ".?!" and re.search(r"\btable\b", caption, re.I))]
        if not captions and (not panels or len(numeric) < 3):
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
        added_on_page = len(added)
        for caption in captions:
            grid = recover_grouped_grid(layout, words, caption) or recover_centered_grid(layout, caption)
            above = grid is None
            if above:
                grid = recover_ruled_grid_above(layout,caption)
            if grid is None:
                continue
            left, bottom, right, top = grid.bbox
            if any(min(right,e[2])-max(left,e[0])>2 and min(top,e[3])-max(bottom,e[1])>2 for e in taken):
                continue
            tolerance=4 if above else 1
            members = [b for b in native if b is not caption and b["type"] in {"table_fragment", "paragraph", "heading", "text block"}
                       and left-tolerance <= b["bbox"][0] <= b["bbox"][2] <= right+tolerance
                       and bottom-tolerance <= b["bbox"][1] <= b["bbox"][3] <= top+tolerance]
            if above:
                from collections import Counter
                def tokens(t):
                    return Counter(re.findall(r"\w+|[^\w\s]",t))
                source_tokens=tokens(grid.extraction_text or "")
                members=[b for b in members if not tokens(b.get("content") or "")-source_tokens]
            if not members:
                continue
            ident = f"grouped-table-{page}-{caption['id']}"
            caption["type"] = "caption"
            caption.pop("structural_unresolved_reason", None)
            # Independent physical grid; retire only fragments wholly contained
            # within the verified source rectangle, not adjacent notes.
            for member in members:
                member.update(exclusion_reason="source_table_component", table_id=ident)
            def cell_dict(cell):
                return {"text": cell.text, "rowspan": cell.rowspan, "colspan": cell.colspan,
                        **({"bbox": list(cell.bbox)} if cell.bbox is not None else {})}
            added.append({"id": ident, "type": "table", "page": page, "bbox": list(grid.bbox),
                          "headers": list(grid.headers), "rows": [[cell_dict(c) for c in row] for row in grid.rows],
                          "header_rows": [[cell_dict(c) for c in row] for row in grid.header_rows],
                          "non_data_row_numbers": [i for i, row in enumerate(grid.rows, 1)
                                                   if len(row) == 1 and row[0].colspan == len(grid.headers)],
                          "caption_id": caption["id"], "caption": caption["content"],
                          "table_provenance": "source_positions", "grid_verified": True,
                          **({"unnamed_stub_column": True} if grid.headers[0] == "" else {}),
                          "source_block_ids": [b["id"] for b in members],
                          "locator": {"page": page, "bbox": list(grid.bbox)}})
            taken.append(grid.bbox)
        if len(numeric) < 3:
            continue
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
                "headers": list(grid.headers), "rows": [[{"text": cell.text, **({"bbox":list(cell.bbox)} if cell.bbox else {})} for cell in row] for row in grid.rows],
                **({"table_context": list(grid.context_labels)} if grid.context_labels else {}),
                "table_provenance": "source_positions", "grid_verified": True,
                "group_labels": [{"text": w.text, "bbox": [w.x, height-w.y-w.height,w.right,height-w.y]} for w in labels],
                "source_block_ids": [b["id"] for b in members],
                "locator": {"page": page, "bbox": list(grid.bbox)},
            })
        associate_panel_captions(added[added_on_page:], captions,page_height=height,page_width=width)
    return [*blocks, *added]
