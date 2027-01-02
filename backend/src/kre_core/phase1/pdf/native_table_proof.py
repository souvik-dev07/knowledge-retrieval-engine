"""Conservative proof for simple explicit native-PDF table grids."""
from __future__ import annotations

import re
from typing import Sequence, Any

from .deterministic_repair import VisualLine, _is_valid_bbox


def verify_simple_native_table(markdown: str, lines: Sequence[VisualLine], bbox: list[float]) -> dict[str, Any] | None:
    """Prove every cell against ordered source rows and disjoint physical columns.

    No OCR guesses, merged cells, blank cells, or cross-page matches are admitted.
    Only suitable for a one-line-per-row rectangular table with unique headers.
    """
    if not _is_valid_bbox(bbox):
        return None
    raw = [s.strip() for s in markdown.splitlines() if s.strip()]
    if len(raw) < 3 or any(not s.startswith('|') or not s.endswith('|') or '\\|' in s for s in raw):
        return None
    rows = [tuple(' '.join(c.split()) for c in s[1:-1].split('|')) for s in raw]
    headers = rows[0]
    width = len(headers)
    if width < 2 or len(set(h.casefold() for h in headers)) != width:
        return None
    if len(rows[1]) != width or not all(re.fullmatch(r':?-{3,}:?', v) for v in rows[1]):
        return None
    data = [headers, *rows[2:]]
    if any(len(r)!=width or not all(r) for r in data):
        return None
    source_rows = []
    for line in lines:
        x0,y0,x1,y1 = line.bbox_pdf
        if x1 <= bbox[0] or x0 >= bbox[2] or y1 <= bbox[1] or y0 >= bbox[3]:
            continue
        if x0 < bbox[0] or x1 > bbox[2] or y0 < bbox[1] or y1 > bbox[3]:
            return None
        source_rows.append((y1,line.split_cells()))
    source_rows.sort(key=lambda r: -r[0])
    if len(source_rows) != len(data) or any(len(cells)!=width for _,cells in source_rows):
        return None
    for expected, (_, cells) in zip(data, source_rows):
        if expected != tuple(' '.join(text.split()) for _,_,text in cells):
            return None
    # Across all rows, each physical column must be separate from its neighbor.
    if any(max(cells[c][1] for _,cells in source_rows) >= min(cells[c+1][0] for _,cells in source_rows) for c in range(width-1)):
        return None
    return {'source':'deterministic_source_verified','header_rows':[list(headers)],'records':[{'row_index':i,'row_group':None,'values':dict(zip(headers,row))} for i,row in enumerate(data[1:],1)],'row_groups':[],'source_proof':'ordered_native_cells_v1'}


def verify_native_table_excerpt(markdown: str, lines: Sequence[VisualLine], bbox: list[float]) -> dict[str, Any] | None:
    """Prove an ordered, non-executable excerpt of a multi-line-header table.

    A verified excerpt is not a complete dataset. Blank spacer rows carry no facts.
    Require exact contiguous source rows, distinct physical columns and exact headers.
    A trailing nonnumeric source label may be outside the excerpt; never invent it.
    """
    if not _is_valid_bbox(bbox):
        return None
    def norm(s):
        return ' '.join(s.replace('’', "'").split())
    raw = [s.strip() for s in markdown.splitlines() if s.strip()]
    if len(raw)<3 or any(not s.startswith('|') or not s.endswith('|') or '\\|' in s for s in raw):
        return None
    rows = [tuple(norm(c) for c in s[1:-1].split('|')) for s in raw]
    headers = rows[0]
    width = len(headers)
    if width<3 or headers[0] or not all(headers[1:]) or len(set(headers[1:]))!=width-1:
        return None
    if len(rows[1])!=width or not all(re.fullmatch(r':?-{3,}:?',v) for v in rows[1]):
        return None
    if any(len(r)!=width for r in rows):
        return None
    data=[r for r in rows[2:] if any(r)]
    if not data or any(not r[0] or (any(r[1:]) and not all(r[1:])) for r in data):
        return None
    source=[]
    tol=.025  # PDF bounding boxes in the report were rounded to 2 decimals.
    for ln in lines:
        x,y,X,Y=ln.bbox_pdf
        if X<=bbox[0] or x>=bbox[2] or Y<=bbox[1] or y>=bbox[3]:
            continue
        if x<bbox[0]-tol or X>bbox[2]+tol or y<bbox[1]-tol or Y>bbox[3]+tol:
            return None
        source.append((Y,ln.split_cells()))
    source.sort(key=lambda r:-r[0])
    cells=[c for _,c in source]
    # Find exact ordered multi-line header, followed by all excerpt rows.
    for n in range(1,min(4,len(cells))+1):
        if any(len(c)!=width-1 for c in cells[:n]):
            continue
        combined=tuple(norm(' '.join(c[j][2] for c in cells[:n])) for j in range(width-1))
        if combined!=headers[1:]:
            continue
        body=cells[n:n+len(data)]
        if len(body)!=len(data):
            continue
        ok=True
        full=[]
        for expected, actual in zip(data,body):
            labels=tuple(norm(t) for _,_,t in actual)
            if not any(expected[1:]):
                if labels!=(expected[0],):
                    ok=False; break
            else:
                if labels!=expected or not all(re.fullmatch(r'[\d$€£₹.,()%+−\- ]+', s) and re.search(r'\d',s) for s in expected[1:]):
                    ok=False; break
                full.append(actual)
        if not ok or not full:
            continue
        # Every header component lies within the same non-overlapping column
        # bands as body data. Labels/group banners may not function as data.
        aligned=full + [[(0.,0.,'')]+c for c in cells[:n]]
        if any(max(c[j][1] for c in aligned)>=min(c[j+1][0] for c in aligned) for j in range(width-1)):
            continue
        tail=cells[n+len(data):]
        if any(len(c)!=1 or re.search(r'\d',c[0][2]) for c in tail):
            continue
        return {'source_proof':'ordered_native_excerpt_v1','source':'native_verified_excerpt','header_rows':[list(headers)],'records':[],'row_groups':[],'excerpt_only':True}
    return None
