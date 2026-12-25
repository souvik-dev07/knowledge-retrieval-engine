"""Propose a narrow physical repair for an erroneously merged native grid cell.

All boundaries come from a complete, aligned row of the same native grid and
the independently positioned direct child rectangles of the merged cell.
The caller must revalidate the ENTIRE resulting grid against the original
PDF words and original page text. This is geometry, not header-role inference.
"""
from math import isfinite

_X_MARGIN = 0.75
_Y_MARGIN = 2.0


def _box(value):
    return (isinstance(value, (list, tuple)) and len(value) == 4 and
            all(type(v) in (int, float) and isfinite(v) for v in value) and
            value[0] < value[2] and value[1] < value[3])


def _contained(inner, outer, *, x_margin=0.0, y_margin=0.0):
    return (outer[0]-x_margin <= inner[0] <= inner[2] <= outer[2]+x_margin and
            outer[1]-y_margin <= inner[1] <= inner[3] <= outer[3]+y_margin)


def propose_adjacent_native_cell_splits(block):
    """Return a candidate only where every original child owns one column band.

    Preserve native title/row headers without declaring them. A genuine single
    merged cell, overlapping child rectangles, ambiguous axes, nested children,
    or any missing child location cannot be split. A valid original grid is
    handled by its ordinary verifier, never passed here.
    """
    n,m = block.get('number of rows'),block.get('number of columns')
    rows = block.get('rows')
    if (type(n) is not int or type(m) is not int or not 1 <= n <= 2000 or not 2 <= m <= 200
            or n*m > 10000 or not isinstance(rows,list) or len(rows)!=n
            or not _box(block.get('bbox'))):
        return None
    references = []
    for ri,row in enumerate(rows,1):
        if not isinstance(row,dict) or row.get('row number')!=ri or not isinstance(cells:=row.get('cells'),list):
            return None
        if any(not isinstance(cell,dict) for cell in cells):
            return None
        if len(cells)!=m:
            continue
        if any(cell.get('row number')!=ri or cell.get('page number')!=block.get('page')
               or cell.get('column number')!=ci or cell.get('row span')!=1 or cell.get('column span')!=1
               or not _box(cell.get('bounding box')) for ci,cell in enumerate(cells,1)):
            continue
        bounds = tuple((cell['bounding box'][0],cell['bounding box'][2]) for cell in cells)
        if any(abs(a[1]-b[0])>_X_MARGIN for a,b in zip(bounds,bounds[1:])):
            return None
        references.append(bounds)
    if not references:
        return None
    axes=references[0]
    if any(any(abs(a-x)>_X_MARGIN or abs(b-y)>_X_MARGIN
               for (a,b),(x,y) in zip(axes,other,strict=True)) for other in references[1:]):
        return None
    out=[]; repairs=[]
    for ri,row in enumerate(rows,1):
        checked=[]
        for cell in row['cells']:
            cs=cell.get('column span');rs=cell.get('row span');ci=cell.get('column number')
            kids=cell.get('kids')
            # A true merged cell can remain a merged cell. Only a direct,
            # nonempty paragraph split across all covered columns is proposed.
            if (type(cs) is not int or cs<2 or rs!=1 or type(ci) is not int or ci<1 or ci+cs-1>m
                    or not isinstance(kids,list) or len(kids)!=cs
                    or not _box(cb:=cell.get('bounding box'))):
                checked.append(cell)
                continue
            region=axes[ci-1:ci+cs-1]
            if abs(cb[0]-region[0][0])>_X_MARGIN or abs(cb[2]-region[-1][1])>_X_MARGIN:
                checked.append(cell)
                continue
            if any(cell.get(key) not in (None,"") for key in ('text','content')):
                checked.append(cell)
                continue
            assigned={}
            for child in kids:
                if (not isinstance(child,dict) or child.get('type') not in ('paragraph','text block')
                        or any(child.get(k) for k in ('kids','children','list items','rows','cells'))
                        or not isinstance(child.get('content'),str) or not child['content'].strip()
                        or child.get('page number') not in (None,block.get('page'))
                        or not _box(kb:=child.get('bounding box'))
                        or not _contained(kb,cb,x_margin=_X_MARGIN,y_margin=_Y_MARGIN)):
                    assigned={}
                    break
                owners=[offset for offset,(left,right) in enumerate(region)
                        if left <= kb[0] < kb[2] <= right]
                if len(owners)!=1 or owners[0] in assigned:
                    assigned={}
                    break
                assigned[owners[0]]=child
            if len(assigned)!=cs:
                checked.append(cell)
                continue
            # The candidate uses the complete row's explicit physical column
            # intervals, retaining the merged parent's vertical bounds, not
            # arbitrary cuts through a paragraph or inferred values.
            for offset,(left,right) in enumerate(region):
                child=assigned[offset]
                checked.append({**cell,'column number':ci+offset,'row span':1,'column span':1,
                                'rowspan':1,'colspan':1,'bounding box':[left,cb[1],right,cb[3]],
                                'kids':[child],'source_merged_cell':{"row":ri,"column":ci,"span":cs,
                                "bbox":list(cb),"child_bbox":list(child['bounding box'])}})
            repairs.append({"row":ri,"column":ci,"original_column_span":cs})
        out.append({**row,'cells':checked})
    if not repairs:
        return None
    # Physically separated labels do not create a verified schema. Record
    # any extraction-side header assertion separately until an independent
    # original source-role proof is available.
    candidate={k:v for k,v in block.items() if k not in ('headers','header_rows')}
    if block.get('headers') or block.get('header_rows'):
        candidate['unverified_native_headers']={k:block[k] for k in ('headers','header_rows') if k in block}
    return {**candidate,'rows':out,'native_header_role_unverified':True,'native_grid_repair':{
        'kind':'adjacent_source_positioned_children_v1','splits':repairs,
        'header_role_inferred':False}}
