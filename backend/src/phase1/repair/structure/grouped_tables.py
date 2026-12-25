"""Recover source-bounded multi-column grids from explicit group underlines.

Only physical text and strokes determine cell placement. Missing cells remain
empty; a conflicting or unassigned numeric word rejects the whole grid.
"""
from collections import defaultdict
from itertools import pairwise
from statistics import median
import re

from .layout import SourceTable, TableCell

_NUMBER = re.compile(r"[-+−]?\d+(?:[.,]\d+)*(?:[–—−-][-+−]?\d+(?:[.,]\d+)*)?%?")
_CAPTION = re.compile(r"^table\s+[A-Z]?\d+(?:\.\d+)*\s*[:.](?=\s|$)", re.I)


def _rows(words):
    rows = []
    for word in sorted(words, key=lambda w: w.y + w.height / 2):
        center = word.y + word.height / 2
        if not rows or center - rows[-1][0] > max(1.1, word.height * .35):
            rows.append((center, []))
        rows[-1][1].append(word)
    return [sorted(row, key=lambda w: w.x) for _, row in rows]


def _text(words):
    # Preserve physically superscripted footnote markers; do not collapse
    # them into the literal group/row identifier.
    from .caption_tables import _cell_text
    return _cell_text(words)


def _box(words, height):
    if not words:
        return None
    return (min(w.x for w in words), height-max(w.y+w.height for w in words),
            max(w.right for w in words), height-min(w.y for w in words))


def _inside(word, left, right):
    return left - .5 <= word.x and word.right <= right + .5


def recover_grouped_grid(layout, words, caption):
    if not _CAPTION.match(caption.get("content") or ""):
        return None
    x0, bottom, x1, _ = caption["bbox"]
    caption_bottom = layout.height - bottom
    spans = defaultdict(set)
    for a, y, b in layout.horizontal_rules:
        if a <= x0 + 3 and b >= x1 - 3 and y >= caption_bottom - 1:
            spans[round(a), round(b)].add(y)
    result = []
    for (left, right), lines in spans.items():
        lines = sorted(lines)
        if len(lines) < 3 or not 0 <= lines[0]-caption_bottom <= 65:
            continue
        top, header_bottom, edge = lines[0], lines[1], lines[-1]
        if not 15 <= header_bottom-top <= 100 or edge-header_bottom < 20:
            continue
        levels = defaultdict(list)
        for a, y, b in layout.horizontal_rules:
            if top+3 < y < header_bottom-3 and left <= a < b <= right+1:
                levels[round(y)].append((a,b))
        for y, intervals in levels.items():
            # A composite overlapping stroke cannot be a group boundary.
            intervals = sorted(set(intervals))
            groups = [s for s in intervals if not any(
                s[0] <= t[0]+1 and s[1] >= t[1]-1 and s[1]-s[0] > t[1]-t[0]+5
                for t in intervals if t!=s)]
            if len(groups)<2 or any(b[0]-a[1]<1 for a,b in pairwise(groups)):
                continue
            grid = _grouped_grid(layout.height, words, (left,top,right,edge), header_bottom, y, groups)
            if grid:
                result.append(grid)
    return result[0] if len(result)==1 else None


def _grouped_grid(height, words, bounds, header_bottom, group_y, groups):
    left,top,right,edge=bounds
    region=[w for w in words if _inside(w,left,right) and top < w.y+w.height/2 < edge]
    if any("\ufffd" in w.text for w in region):
        return None
    upper=[w for w in region if w.y+w.height/2 < group_y]
    lower=[w for w in region if group_y <= w.y+w.height/2 < header_bottom]
    stub_edge=groups[0][0]
    stub=[w for w in [*upper,*lower] if w.right <= stub_edge]
    if not stub or len(_rows(stub))!=1:
        return None
    headers=[_text(stub)]
    group_headers=[TableCell(headers[0], rowspan=2,bbox=_box(stub,height))]
    leaf_headers=[]
    centers=[]
    used=set(stub)
    for a,b in groups:
        labels=[w for w in upper if _inside(w,a,b)]
        leaves=[w for w in lower if _inside(w,a,b)]
        if not labels or not leaves or len(_rows(labels))!=1:
            return None
        rows=_rows(leaves)
        seeds=rows[0]
        if len(seeds)<2 or any(y.center-x.center<10 for x,y in pairwise(seeds)):
            return None
        local=[w.center for w in seeds]
        titles=[w.text for w in seeds]
        leaf_words=[[w] for w in seeds]
        for row in rows[1:]:
            mapped=set()
            for word in row:
                matches=[i for i,x in enumerate(local) if abs(word.center-x)<=4]
                if len(matches)!=1 or matches[0] in mapped:
                    return None
                i=matches[0]
                titles[i]+=" "+word.text
                leaf_words[i].append(word)
                mapped.add(i)
        name=_text(labels)
        if not name or len(set(titles))!=len(titles):
            return None
        group_headers.append(TableCell(name,colspan=len(titles),bbox=_box(labels,height)))
        leaf_headers.extend(TableCell(t,bbox=_box(v,height)) for t,v in zip(titles,leaf_words,strict=True))
        headers.extend(name+" "+title for title in titles)
        centers.extend(local)
        used.update(labels);used.update(leaves)
    if used != set(upper+lower) or len(set(headers))!=len(headers):
        return None
    gaps=[b-a for a,b in pairwise(centers)]
    if not gaps or min(gaps)<10:
        return None
    body=[]
    complete=0
    pending=[]
    for row in _rows(w for w in region if w.y+w.height/2>=header_bottom):
        label=[w for w in row if w.right<=stub_edge]
        cells=[w for w in row if w not in label]
        if not label:
            return None
        if not cells:
            pending.append(label)
            continue
        if pending:
            # Explicit standalone row-group labels, not a guessed data value.
            body.append((TableCell(" ".join(_text(line) for line in pending),colspan=len(headers),
                                   bbox=_box([w for line in pending for w in line],height)),))
            pending=[]
        values=[None]*len(centers)
        for word in cells:
            if not _NUMBER.fullmatch(word.text):
                return None
            matches=[i for i,x in enumerate(centers) if abs(word.center-x)<=min(8,min(gaps)*.42)]
            if len(matches)!=1 or values[matches[0]]:
                return None
            values[matches[0]]=word
        if sum(bool(v) for v in values)<2:
            return None
        complete+=all(values)
        body.append((TableCell(_text(label),bbox=_box(label,height)),
                     *(TableCell(w.text,bbox=_box([w],height)) if w else TableCell("") for w in values)))
    if pending or complete<2:
        return None
    return SourceTable(tuple(headers),tuple(body),
        extraction_text=" ".join(w.text for w in region),
        header_rows=(tuple(group_headers),tuple(leaf_headers)),
        bbox=(left,height-edge,right,height-top))


def recover_centered_grid(layout, caption):
    """Two-tier headers over a regularly aligned ruled body.

    Unlike explicitly underlined groups, this form needs a unique partition of
    child header centers. The first column may be an unlabeled text stub.
    """
    from .caption_tables import _cells
    if not _CAPTION.match(caption.get("content") or ""):
        return None
    left_cap, bottom_cap, right_cap, _ = caption["bbox"]
    cap_y=layout.height-bottom_cap
    spans=defaultdict(set)
    for a,y,b in layout.horizontal_rules:
        if a <= left_cap+3 and b >= right_cap-3 and cap_y < y:
            spans[round(a),round(b)].add(y)
    candidates=[]
    for (left,right), lines in spans.items():
        lines=sorted(lines)
        if len(lines)<2 or lines[0]-cap_y>105:
            continue
        # Double rules mark the same boundary. No inferred row boundary.
        header_end=lines[0]
        body_top=max(y for y in lines if y-header_end<=4)
        edge=lines[-1]
        if edge-body_top<25:
            continue
        head=[];body=[]
        for row in layout.rows:
            y=median(w.y+w.height/2 for w in row)
            cells=_cells(tuple(w for w in row if _inside(w,left,right)))
            if not cells:
                continue
            if cap_y+2 < y < header_end:
                head.append(cells)
            elif body_top<y<edge:
                body.append(cells)
        if len(head)!=2 or len(body)<2:
            continue
        sample=body[0]
        if not (3<=len(sample)<=40 and not _NUMBER.fullmatch(sample[0].text)
                and all(_NUMBER.fullmatch(c.text) for c in sample[1:])):
            continue
        if any(len(row)!=len(sample) or _NUMBER.fullmatch(row[0].text)
               or any(not _NUMBER.fullmatch(c.text) for c in row[1:])
               or abs(row[0].x-sample[0].x)>3
               or any(abs(a.center-b.center)>7 for a,b in zip(row[1:],sample[1:],strict=True))
               for row in body):
            continue
        leaf=head[1]
        # Unlabeled stub is a physical layout fact, never an invented header.
        if len(leaf)!=len(sample)-1 or any(abs(a.center-b.center)>10 for a,b in zip(leaf,sample[1:],strict=True)):
            continue
        if any(b.center-a.center<13 for a,b in pairwise(leaf)):
            continue
        groups=head[0]
        partitions=[]
        def walk(i,j,parts):
            if len(partitions)>1:
                return
            if i==len(groups):
                if j==len(leaf):partitions.append(parts)
                return
            for end in range(j+1,len(leaf)-(len(groups)-i-1)+1):
                center=(leaf[j].center+leaf[end-1].center)/2
                if abs(groups[i].center-center)<=10:
                    walk(i+1,end,[*parts,(j,end)])
        walk(0,0,[])
        if len(partitions)!=1:
            continue
        names=[""];group_rows=[TableCell("",rowspan=2)];leaf_rows=[]
        for group,(start,end) in zip(groups,partitions[0],strict=True):
            group_rows.append(TableCell(group.text,colspan=end-start,bbox=_box([group],layout.height)))
            for cell in leaf[start:end]:
                names.append(group.text+" "+cell.text);leaf_rows.append(TableCell(cell.text,bbox=_box([cell],layout.height)))
        if len(set(names))!=len(names):
            continue
        candidates.append(SourceTable(tuple(names),tuple(tuple(
            TableCell(cell.text,bbox=_box([cell],layout.height)) for cell in row) for row in body),
            extraction_text=" ".join(cell.text for row in [*head,*body] for cell in row),
            header_rows=(tuple(group_rows),tuple(leaf_rows)),
            bbox=(left,layout.height-edge,right,layout.height-min(c.y for row in head for c in row))))
    return candidates[0] if len(candidates)==1 else None


def recover_ruled_grid_above(layout, caption):
    """Recover a simple ruled table above its caption inside its own column."""
    from .caption_tables import _cells
    if not _CAPTION.match(caption.get("content") or ""):
        return None
    x0,_,x1,cap_top=caption["bbox"]
    cap_y=layout.height-cap_top
    spans=defaultdict(set)
    for a,y,b in layout.horizontal_rules:
        if y < cap_y and min(x1,b)-max(x0,a)>=.8*min(x1-x0,b-a):
            spans[round(a),round(b)].add(y)
    recovered=[]
    for (left,right),lines in spans.items():
        lines=sorted(lines)
        if len(lines)<3 or not 0<=cap_y-lines[-1]<=24 or lines[-1]-lines[0]<25:
            continue
        top,separator,edge=lines[0],lines[1],lines[-1]
        headers=[];body=[]
        for row in layout.rows:
            contents=_cells(tuple(w for w in row if _inside(w,left,right)))
            if not contents:continue
            y=median(w.y+w.height/2 for w in contents)
            if top<y<separator:headers.append(contents)
            elif separator<=y<edge:body.append(contents)
        if len(headers)!=1 or len(body)<2:
            continue
        header=headers[0]
        if not 2<=len(header)<=25 or any(not c.text.strip() for c in header):
            continue
        if any(b.center-a.center<12 for a,b in pairwise(header)):
            continue
        if any(len(row)!=len(header) or not any(ch.isdigit() for cell in row[1:] for ch in cell.text)
               for row in body):
            continue
        alignment=[{"x","right","center"} for _ in header]
        for row in body:
            for choices,h,c in zip(alignment,header,row,strict=True):
                choices.intersection_update(side for side in choices if abs(getattr(h,side)-getattr(c,side))<=5)
        if not all(alignment):continue
        recovered.append(SourceTable(tuple(c.text for c in header),
            tuple(tuple(TableCell(c.text,bbox=_box([c],layout.height)) for c in row) for row in body),
            extraction_text=" ".join(c.text for row in [header,*body] for c in row),
            bbox=(left,layout.height-edge,right,layout.height-top)))
    return recovered[0] if len(recovered)==1 else None
