"""Recover only explicit native table children hidden inside a layout cell.

The outer layout grid is never admitted as a data table. Every child must
retain its original cell/page location and pass the ordinary complete physical
native-grid verifier. Header roles are not created from row order.
"""
from hashlib import sha256
from .native_cell_splitting import _box, _contained


def _overlap(a,b):
    return min(a[2],b[2])-max(a[0],b[0])>1 and min(a[3],b[3])-max(a[1],b[1])>1


def _layout_cells(block):
    rows=block.get('rows')
    n=block.get('number of rows')
    if (block.get('type')!='table' or block.get('number of columns')!=1 or type(n) is not int
            or not 1<=n<=2000 or not isinstance(rows,list) or len(rows)!=n
            or not _box(box:=block.get('bbox'))):
        return ()
    cells=[]
    for ri,row in enumerate(rows,1):
        if not isinstance(row,dict) or row.get('row number')!=ri or not isinstance(values:=row.get('cells'),list) or len(values)!=1:
            return ()
        cell=values[0]
        if (not isinstance(cell,dict) or cell.get('row number')!=ri or cell.get('column number')!=1
                or cell.get('row span')!=1 or cell.get('column span')!=1 or cell.get('page number')!=block.get('page')
                or not _box(cb:=cell.get('bounding box')) or not _contained(cb,box,x_margin=2,y_margin=2)):
            return ()
        if cells and cells[-1]['bounding box'][1]<cb[3]-1:
            return ()
        cells.append(cell)
    return tuple(cells)


def nested_native_candidates(block):
    """Only direct table children in a proven non-overlapping layout partition."""
    output=[]
    for cell in _layout_cells(block):
        kids=cell.get('kids')
        if not isinstance(kids,list):
            continue
        for i,child in enumerate(kids):
            if (not isinstance(child,dict) or child.get('type')!='table' or child.get('page number')!=block.get('page')
                    or not _box(bbox:=child.get('bounding box'))
                    or type(child.get('number of columns')) is not int or child['number of columns']<2
                    or not _contained(bbox,cell['bounding box'],x_margin=2,y_margin=2)):
                continue
            # No sibling may overlap a separately projected data-table region.
            if any(k is not child and isinstance(k,dict) and _box(kb:=k.get('bounding box')) and _overlap(bbox,kb)
                   for k in kids):
                continue
            path=[str(block["id"]),cell["row number"],cell["column number"],i]
            ident="native-nested-table-"+sha256(repr((block["page"],path)).encode()).hexdigest()[:24]
            # Reuse the native block shape rather than inventing source rows.
            # Unverified extracted header labels are retained as audit metadata
            # only; they cannot acquire exact-column proof authority.
            table={k:v for k,v in child.items()
                   if k not in {'id','kids','list items','page number','page','bounding box','url','headers','header_rows',
                                'grid_verified','native_grid_proof','table_provenance','status','structural_unresolved_reason'}}
            table.update(id=ident,page=block['page'],bbox=list(bbox),content=child.get('content'),
                         locator={'page':block['page'],'outer_table_cell_path':path,'bbox':list(bbox)},
                         native_nested_table_provenance='explicit_source_layout_cell_child_v1',
                         native_header_role_unverified=True,
                         native_nested_table_parent=str(block['id']),native_nested_table_source_id=child.get('id'),
                         source_block_ids=[block['id']])
            if child.get('headers') or child.get('header_rows'):
                table['unverified_native_headers']={k:child[k] for k in ('headers','header_rows') if k in child}
            output.append(table)
    return output


def flatten_direct_native_cell_lists(block):
    """Propose existing direct list-item text, retaining original list membership.

    No bullet/ordinal is generated. Any nested list or missing direct printed
    text stops this proposal. It is only accepted after the full independent
    native cell/occupancy proof in the caller.
    """
    rows=block.get('rows')
    if not isinstance(rows,list):
        return None
    result=[];changes=[]
    for row in rows:
        if not isinstance(row,dict) or not isinstance(cells:=row.get('cells'),list):
            return None
        checked=[]
        for cell in cells:
            if not isinstance(cell,dict) or not isinstance(kids:=cell.get('kids'),list):
                return None
            replacement=[]
            for i,kid in enumerate(kids):
                if not isinstance(kid,dict):
                    return None
                if kid.get('type')!='list':
                    replacement.append(kid)
                    continue
                items=kid.get('list items')
                declared=kid.get('number of list items',len(items) if isinstance(items,list) else None)
                if (not isinstance(items,list) or not items or len(items)>512 or declared!=len(items)
                        or not _box(lb:=kid.get('bounding box')) or not _box(cb:=cell.get('bounding box'))
                        or not _contained(lb,cb,x_margin=2,y_margin=2)):
                    return None
                for j,item in enumerate(items):
                    if (not isinstance(item,dict) or item.get('type')!='list item'
                            or not isinstance(item.get('content'),str) or not item['content'].strip()
                            or any(item.get(k) for k in ('kids','children','list items','rows','cells'))
                            or not _box(ib:=item.get('bounding box')) or not _contained(ib,lb,x_margin=2,y_margin=2)
                            or item.get('page number',block.get('page'))!=block.get('page')):
                        return None
                    replacement.append({**item,'native_list_cell_member':{
                        'list_child_index':i,'item_index':j,'list_bbox':list(lb),
                        'numbering_style':kid.get('numbering style')}})
                changes.append({'row':cell.get('row number'),'column':cell.get('column number'),
                                'list_child_index':i,'items':len(items)})
            checked.append({**cell,'kids':replacement})
        result.append({**row,'cells':checked})
    if not changes:
        return None
    return {**block,'rows':result,'native_grid_list_repair':{
        'kind':'exact_direct_list_members_v1','lists':changes}}
