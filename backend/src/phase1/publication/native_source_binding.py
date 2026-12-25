"""Independently bind native PDF text and simple ODL grids to physical source.

No inference from questions, captions or generated summaries is involved.
Unverifiable grids retain raw extraction metadata but are excluded as evidence.
"""
from functools import cache
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path
from statistics import median
import re
from phase1.extraction.offline_pdf import _continuous_prose
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from phase1.repair.structure.source_words import visible_words
from phase1.publication.source_column_order import _matches_box


def glyphs(text):
    return ''.join(c for c in text if not c.isspace())


def physical_text(content, page_text, *, min_glyphs=20):
    """A unique contiguous exact glyph sequence; recover only printed whitespace."""
    if not isinstance(content, str) or len(glyphs(content)) < min_glyphs:
        return None
    indexes = [i for i, c in enumerate(page_text) if not c.isspace()]
    stream = ''.join(page_text[i] for i in indexes)
    target = glyphs(content)
    pos = stream.find(target)
    if pos < 0 or stream.find(target, pos + 1) >= 0:
        return None
    a, b = indexes[pos], indexes[pos + len(target) - 1] + 1
    if (a and page_text[a-1].isalnum() and page_text[a].isalnum() or
            b < len(page_text) and page_text[b-1].isalnum() and page_text[b].isalnum()):
        return None
    return page_text[a:b], a, b


def _box(value):
    return (isinstance(value, (list, tuple)) and len(value) == 4
            and all(type(x) in (int, float) and isfinite(x) for x in value)
            and value[0] < value[2] and value[1] < value[3])


def _contains(box, x, y, margin=0):
    return box[0]-margin <= x <= box[2]+margin and box[1]-margin <= y <= box[3]+margin


def _cell_text(cell):
    children = cell.get('kids')
    if not isinstance(children, list) or any(
        not isinstance(k, dict) or not isinstance(k.get('content'), str) for k in children
    ):
        return None
    return '\n'.join(k['content'] for k in children)


def verify_native_grid(block, positioned, page_text=None):
    """Validate complete rectangular slot occupancy and every source cell.

    Preserve native headers/roles and merged spans; never manufacture a header.
    All source words inside the table must belong to exactly one cell.
    """
    if positioned is None or not _box(block.get('bbox')):
        return None
    width, height, words = positioned
    box = block['bbox']
    n, m = block.get('number of rows'), block.get('number of columns')
    rows = block.get('rows')
    if (type(n) is not int or type(m) is not int or not 1 <= n <= 2000
            or not 2 <= m <= 200 or n*m > 10000 or not isinstance(rows, list) or len(rows) != n
            or not _contains([0, 0, width, height], box[0], box[1], 2)
            or not _contains([0, 0, width, height], box[2], box[3], 2)):
        return None
    slots, cells, checked_rows = {}, [], []
    for ri, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.get('row number') != ri or not isinstance(row.get('cells'), list):
            return None
        checked = []
        previous = 0
        for cell in row['cells']:
            if not isinstance(cell, dict):
                return None
            ci, rs, cs = (cell.get(k) for k in ('column number', 'row span', 'column span'))
            cb = cell.get('bounding box')
            if (cell.get('row number') != ri or cell.get('page number') != block.get('page')
                    or any(type(v) is not int or v < 1 for v in (ci, rs, cs))
                    or ci <= previous or ci+cs-1 > m or ri+rs-1 > n or not _box(cb)
                    or not _contains(box, cb[0], cb[1], 2) or not _contains(box, cb[2], cb[3], 2)):
                return None
            previous = ci
            txt = _cell_text(cell)
            if txt is None:
                return None
            for r in range(ri, ri+rs):
                for c in range(ci, ci+cs):
                    if (r,c) in slots:
                        return None
                    slots[r,c] = len(cells)
            cells.append((cb, txt))
            checked.append({**cell, 'rowspan': rs, 'colspan': cs})
        checked_rows.append({**row, 'cells': checked})
    if len(slots) != n*m:
        return None
    # Logical row/column neighbors must occupy separate physical axes.
    for r in range(1,n+1):
        for c in range(1,m+1):
            a=slots[r,c]; ab=cells[a][0]
            if c<m and (b:=slots[r,c+1])!=a and ab[2]>cells[b][0][0]+1:
                return None
            if r<n and (b:=slots[r+1,c])!=a and ab[1]<cells[b][0][3]-1:
                return None
    for i,(a,_) in enumerate(cells):
        for b,_ in cells[i+1:]:
            if min(a[2],b[2])-max(a[0],b[0])>1 and min(a[3],b[3])-max(a[1],b[1])>1:
                return None
    assigned=[[] for _ in cells]
    for w in words:
        x,y=w.center,height-w.y-w.height/2
        if not _contains(box,x,y):
            continue
        owners=[i for i,(cb,_) in enumerate(cells) if _contains(cb,x,y)]
        if len(owners)!=1:
            return None
        assigned[owners[0]].append(w)
    count=0
    for (cb,txt),ws in zip(cells,assigned,strict=True):
        if any(not _contains(cb,w.x,height-w.y-w.height/2,2) or
               not _contains(cb,w.right,height-w.y-w.height/2,2) for w in ws):
            return None
        lines=[]
        for w in sorted(ws,key=lambda w:w.y+w.height/2):
            y=w.y+w.height/2
            if not lines or y-lines[-1][0]>max(1.1,w.height*.35):
                lines.append((y,[]))
            lines[-1][1].append(w)
        observed=' '.join(w.text for _,line in lines for w in sorted(line,key=lambda w:w.x))
        if glyphs(txt)!=glyphs(observed):
            return None
        count+=len(ws)
    # A table's semantic cells are not literal PDF prose. Preserve a separately
    # bound physical row view only when the whole row occurs uniquely on the
    # original page in the same order, with no inferred characters.
    if isinstance(page_text,str):
        for row in checked_rows:
            texts=[_cell_text(c) for c in row['cells']]
            if sum(bool(t and t.strip()) for t in texts)<2:
                continue
            match=physical_text(' '.join(texts),page_text,min_glyphs=8)
            if match is not None:
                raw,a,b=match
                row.update(physical_row_text=raw,physical_row_offsets=[a,b],
                           physical_row_provenance='unique_page_glyphs_and_verified_cells')
    return {'rows':checked_rows,'grid_verified': True,'table_provenance':'source_positions',
            'native_grid_proof':'physical_cells_and_span_occupancy','verified_source_word_count':count}


def complete_source_prefix(text):
    """Admit a complete source prose prefix, never a trailing fragment.
    
    Use the same complete-paragraph predicate as the offline PDF extractor,
    preserving physical whitespace and native child boundaries.
    """
    if _continuous_prose([" ".join(text.split())]):
        return text
    ends=[m.start() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z])",text)]
    return next((text[:end] for end in reversed(ends)
                 if _continuous_prose([" ".join(text[:end].split())])),None)


def recover_native_cell_prose(block, positioned, page_text, *, authored_items=None):
    """Recover self-contained native child prose, not inferred row relationships.

    A complex grid may fail structural verification although individual source
    text is recoverable. Each child has to independently match its cell box,
    its own positioned text and the original page. No flattening of cells.
    """
    if positioned is None or not _box(block.get("bbox")):
        return []
    page=block["page"]
    table_id=str(block["id"])
    width,height,words=positioned
    rows=block.get("rows") or []
    cells=[c for row in rows if isinstance(row,dict) for c in row.get("cells",[])
           if isinstance(c,dict)]
    output=[]
    locators=set()
    def walk(it,path=()):
        for i,k in enumerate(it):
            if not isinstance(k,dict):
                continue
            p=(*path,i)
            yield k,p
            for key in ("kids","list items"):
                if isinstance(nested:=k.get(key),list):
                    yield from walk(nested,(*p,key))
    for cell in cells:
        rb,cb=cell.get("row number"),cell.get("column number")
        box=cell.get("bounding box")
        if (type(rb) is not int or rb<1 or type(cb) is not int or cb<1
                or cell.get("page number")!=page or not _box(box)
                or not _contains(block["bbox"],box[0],box[1],2)
                or not _contains(block["bbox"],box[2],box[3],2)):
            continue
        if any(other is not cell and _box(ob:=other.get("bounding box"))
               and min(box[2],ob[2])-max(box[0],ob[0])>1
               and min(box[3],ob[3])-max(box[1],ob[1])>1 for other in cells):
            continue
        for child,path in walk(cell.get("kids") or []):
            text=child.get("content")
            child_box=child.get("bounding box")
            if (child.get("type") not in {"paragraph","list item"} or not isinstance(text,str)
                    or not _box(child_box)
                    or child.get("page number",page)!=page
                    or not _contains(box,child_box[0],child_box[1],2)
                    or not _contains(box,child_box[2],child_box[3],2)):
                continue
            match=physical_text(text,page_text)
            wrap_bound=False
            if match is None:
                recovered=_positioned_recovery_text({"bbox":child_box},positioned,page_text,whole_word_tolerance=2)
                if recovered is None:
                    continue
                raw,a,b,measured=recovered
                if (not _wrap_equivalent_native(raw,text)
                        or not _contains(box,measured[0],measured[1],2)
                        or not _contains(box,measured[2],measured[3],2)):
                    continue
                child_box=measured
                wrap_bound=True
            else:
                raw,a,b=match
                if not _matches_box({"bbox":child_box,"content":text},height,words):
                    continue
            authored=(authored_items or {}).get((page,glyphs(raw)))
            complete=raw if authored else complete_source_prefix(raw)
            ident=f"native-cell-{table_id}-{rb}-{cb}-"+"-".join(map(str,path))
            # Retain the previously admitted complete prefix as a separate
            # proof-capable span. The physical tail (or whole unpunctuated
            # item) is searchable/quotable only, never synthesized as a claim.
            pieces=[]
            if complete is not None:
                pieces.append((ident,complete,a,a+len(complete),"claim"))
            cut=len(complete) if complete is not None else 0
            if raw[cut:].strip():
                pieces.append((ident+"-literal",raw[cut:],a+cut,b,"literal_only"))
            for piece_id,piece,start,end,scope in pieces:
                if (start,end) in locators:
                    continue
                locators.add((start,end))
                output.append({"id":piece_id,"type":"paragraph","page":page,"bbox":child_box,
                               "content":piece,"locator":{"page":page,"table_id":table_id,
                               "row":rb,"column":cb,"child_path":list(path)},
                               "native_cell_prose_provenance":"independent_child_text_only",
                               "proof_scope":scope,
                               "physical_page_text_offsets":[start,end],"native_table_id":table_id,
                               **({"native_text_alignment":"whole_source_span_with_printed_wrap"} if wrap_bound else {}),
                               **({"authored_list_item_proof":authored} if authored else {})})
    return output


_NATIVE_TEXT_TYPES = {"paragraph", "text block", "list item", "caption", "heading"}
_PRINTED_LIST_MARKER = re.compile(r"^\s*(?:[•●▪◦‣–—*-]|\(?\d{1,3}[.)]|[a-zA-Z][.)])\s+$")


def _physical_occurrences(content, page_text, *, max_occurrences=64):
    """Return all bounded whole-glyph occurrences, with actual raw whitespace."""
    target=glyphs(content)
    if not target:return ()
    indexes=[i for i,c in enumerate(page_text) if not c.isspace()]
    stream="".join(page_text[i] for i in indexes)
    results=[];cursor=0
    while (pos:=stream.find(target,cursor))>=0:
        cursor=pos+1
        a,b=indexes[pos],indexes[pos+len(target)-1]+1
        if (a and page_text[a-1].isalnum() and page_text[a].isalnum()
                or b<len(page_text) and page_text[b-1].isalnum() and page_text[b].isalnum()):
            continue
        if results and results[-1][2]>a:return ()
        results.append((page_text[a:b],a,b))
        if len(results)>max_occurrences:return ()
    return tuple(results)


def _native_text_candidate(block):
    # Flattened ODL nodes carry a traversal-list locator, distinct from
    # independently positioned source blocks with their own locator contract.
    return (block.get("type") in _NATIVE_TEXT_TYPES
            and (isinstance(block.get("locator"), list)
                 or block.get("text_binding_provenance") == "unique_physical_page_and_bbox"
                 or block.get("native_cell_prose_provenance") == "independent_child_text_only"
                 or block.get("caption_native_proof_required") is True
                 or "native_text_source_proof" in block)
            and isinstance(block.get("content"), str) and bool(block["content"].strip()))


def _independent_text_proof(block):
    # These publishers already bind their text to independent source regions
    # or positioned lines; do not reinterpret their own proof as native ODL.
    return (
        (block.get("evidence_origin") == "independent_source_crop"
         and isinstance(digest := block.get("crop_sha256"), str)
         and bool(re.fullmatch(r"[0-9a-f]{64}",digest)))
        or (block.get("text_provenance") == "pdf_text_layer" and bool(block.get("source_line_fragments")))
        or block.get("line_group_provenance") == "positioned_contiguous_text_lines"
        or (block.get("caption_provenance") == "source_caption_geometry"
            and block.get("caption_native_proof_required") is not True)
    )


def _unproved_native_text(block, reason):
    out={**block,"native_text_source_proof_status":"unverified",
         "proof_scope":"discovery_only","structural_unresolved_reason":reason}
    for field in ("native_text_source_proof","physical_page_text_offsets","physical_page_text_offset_candidates",
                  "text_binding_provenance","native_search_text","authored_list_item_proof"):
        out.pop(field,None)
    return out


def _native_text_proof(block, raw, a, b, page_text, source_sha256, *, kind):
    """Bind the exact extracted physical page bytes and geometric locator."""
    proof={
        "kind":kind,"pdf_sha256":source_sha256,"page":block["page"],
        "page_text_sha256":sha256(page_text.encode("utf-8")).hexdigest(),
        "bbox":list(block["bbox"]),"start":a,"end":b,
        "text_sha256":sha256(raw.encode("utf-8")).hexdigest(),
    }
    out={**block,"content":raw,"native_text_source_proof_status":"verified",
         "native_text_source_proof":proof,"physical_page_text_offsets":[a,b],
         "text_binding_provenance":"unique_physical_page_and_bbox",
         # Search normalization is a derived view, never the citable text.
         "native_search_text":" ".join(raw.split())}
    out.pop("physical_page_text_offset_candidates",None)
    if raw != block.get("content"):
        out["native_extraction_content"]=block.get("native_extraction_content",block["content"])
    if block.get("type")=="heading":
        logical=block.get("logical_heading",block["content"])
        if isinstance(logical,str) and glyphs(logical)==glyphs(raw):
            # Navigation may join typographic whitespace without changing the
            # actual physical heading text or source citation.
            out["logical_heading"]=" ".join(logical.split())
    if out.get("proof_scope") == "discovery_only":
        out.pop("proof_scope",None)
    if str(out.get("structural_unresolved_reason","")).startswith("native_text_source_"):
        out.pop("structural_unresolved_reason",None)
        if str(out.get("reason","")).startswith("native_text_source_"):out.pop("reason",None)
    return out


def _repeated_native_proof(block, occurrences, page_text, source_sha256):
    # Bbox independently identifies the printed literal; the page-text
    # linearization cannot select which identical occurrence it represents.
    # Preserve every bounded candidate offset rather than guessing one.
    raw,a,b=occurrences[0]
    offsets=[[left,right] for _,left,right in occurrences]
    out=_native_text_proof(block,raw,a,b,page_text,source_sha256,kind="identical_native_page_occurrences")
    proof=out["native_text_source_proof"]
    proof.pop("start");proof.pop("end")
    proof["candidate_offsets"]=offsets
    out.pop("physical_page_text_offsets",None)
    out["physical_page_text_offset_candidates"]=offsets
    out["text_binding_provenance"]="identical_physical_page_occurrences_and_bbox"
    return out


def _derive_single_row_bbox(content, positioned):
    """Recover absent native geometry only from one unique full-word line segment."""
    width,height,words=positioned
    target=glyphs(content)
    if not target:return None
    lines=[]
    for word in sorted(words,key=lambda w:w.y+w.height/2):
        y=word.y+word.height/2
        if not lines or y-lines[-1][0]>max(1.1,word.height*.35):
            lines.append((y,[]))
        lines[-1][1].append(word)
    candidates=[]
    for _,line in lines:
        line=sorted(line,key=lambda w:w.x)
        for i in range(len(line)):
            observed=""
            for j in range(i,len(line)):
                observed+=glyphs(line[j].text)
                if not target.startswith(observed):break
                if observed==target:
                    row=line[i:j+1]
                    candidates.append([min(w.x for w in row),height-max(w.y+w.height for w in row),
                                       max(w.right for w in row),height-min(w.y for w in row)])
                    if len(candidates)>1:return None
                    break
    return candidates[0] if candidates else None


def _wrap_equivalent_native(raw, logical):
    """Allow an omitted ASCII hyphen only at an original physical line wrap.

    The original printed bytes remain the sole evidence. Keep hyphens which
    are also present in the native text, and never remove numeric, inline,
    paragraph-break or meaning-bearing non-ASCII dash glyphs.
    """
    optional = {m.start() for m in re.finditer(
        r"(?<=[^\W\d_])-(?=[ \t]*\r?\n[ \t]*[^\W\d_])", raw)}
    target=glyphs(logical);i=0;removed=False
    for at,ch in enumerate(raw):
        if ch.isspace():
            continue
        if at in optional and (i>=len(target) or target[i]!=ch):
            removed=True
            continue
        if i>=len(target) or target[i]!=ch:
            return False
        i+=1
    return removed and i==len(target)


def _bind_printed_wrap(block, positioned, page_text, source_sha256):
    """Recover exact original wording only when the *entire* native region agrees.

    ODL glyph boxes describe ink; Poppler word boxes describe a font extent.
    A small bounded (2pt) difference is safe here only because the complete
    measured word sequence, native logical text and unique raw page span all
    agree, with exclusively omitted printed line-break hyphens.
    """
    if (block.get("type") not in {"paragraph","text block","list item","caption"}
            or len(glyphs(block["content"]))<20):
        return None
    match=_positioned_recovery_text(block,positioned,page_text,whole_word_tolerance=2)
    if not match:
        return None
    raw,a,b,measured=match
    if not _wrap_equivalent_native(raw,block["content"]):
        return None
    candidate={**block,"bbox":measured,"native_reported_bbox":block["bbox"],
               "native_bbox_origin":"source_verified_printed_wrap",
               "native_recovery_origin":"original_positioned_words",
               "native_text_alignment":"whole_source_span_with_printed_wrap"}
    # Searchable exact fragments do not gain semantic assertion authority
    # merely because their letters are now bound. Preserve complete source
    # paragraphs, but keep incomplete list/text units literal-only.
    if block.get("proof_scope")=="literal_only" or (
            block.get("type") in {"paragraph","text block","list item"}
            and not _continuous_prose([" ".join(raw.split())])):
        candidate["proof_scope"]="literal_only"
    return _native_text_proof(candidate,raw,a,b,page_text,source_sha256,
                              kind="recovered_positioned_page_text")


def _bind_native_text(block, positioned, page_text, source_sha256):
    if (block.get("caption_native_proof_required") is True
            and block.get("caption_provenance") != "source_caption_geometry"):
        return _unproved_native_text(block, "native_text_source_caption_incomplete")
    if positioned is None:
        return _unproved_native_text(block,"native_text_source_geometry_unavailable")
    width,height,words=positioned
    derived=False
    if block.get("bbox") is None:
        # An absent box can be independently recovered; a supplied wrong box
        # is never replaced by another occurrence elsewhere on the page.
        if physical_text(block["content"],page_text,min_glyphs=1) is not None:
            computed=_derive_single_row_bbox(block["content"],positioned)
            if computed is not None:
                block={**block,"bbox":computed,"native_bbox_origin":"derived_unique_positioned_row"}
                derived=True
    if not _box(block.get("bbox")):
        return _unproved_native_text(block,"native_text_source_geometry_unavailable")
    box=block["bbox"]
    if not _contains([0,0,width,height],box[0],box[1],2) or not _contains([0,0,width,height],box[2],box[3],2):
        return _unproved_native_text(block,"native_text_source_geometry_unavailable")
    # A logical substring somewhere on the page is not evidence of this
    # particular native block, even when its wording happens to match.
    match=physical_text(block["content"],page_text,min_glyphs=1)
    if match is None:
        occurrences=_physical_occurrences(block["content"],page_text)
        if block.get("caption_native_proof_required") is True and len(occurrences)>1:
            return _unproved_native_text(block,"native_text_source_glyphs_unbound_or_ambiguous")
        if len(occurrences)==1:
            match=occurrences[0]
        elif (len(occurrences)>1 and len({raw for raw,_,_ in occurrences})==1
              and not derived and _matches_box({**block,"content":occurrences[0][0]},height,words)):
            return _repeated_native_proof(block,occurrences,page_text,source_sha256)
        else:
            # Exact native logical text may omit only the source's printed
            # discretionary wraps. Independently recover the whole raw region;
            # never move an asserted box to another matching occurrence.
            recovered=_bind_printed_wrap(block,positioned,page_text,source_sha256)
            if recovered is not None:
                return recovered
            return _unproved_native_text(block,"native_text_source_glyphs_unbound_or_ambiguous")
    raw,a,b=match
    if not _matches_box({**block,"content":raw},height,words):
        # ODL can omit a printed list marker. It may be retained only when
        # the actual original page prefix and the full positioned box agree.
        # Never guess a missing marker or substitute other nearby content.
        start=page_text.rfind("\n",0,a)+1
        prefix=page_text[start:a]
        if block["type"]=="list item" and _PRINTED_LIST_MARKER.fullmatch(prefix):
            candidate=page_text[start:b].lstrip()
            start+=len(page_text[start:b])-len(candidate)
            if _matches_box({**block,"content":candidate},height,words):
                raw,a=candidate,start
            else:
                return _unproved_native_text(block,"native_text_source_bbox_mismatch")
        else:
            return _unproved_native_text(block,"native_text_source_bbox_mismatch")
    kind=("recovered_positioned_page_text" if block.get("native_recovery_origin")=="original_positioned_words"
          else "unique_native_positioned_row" if derived else "unique_native_page_text")
    return _native_text_proof(block,raw,a,b,page_text,source_sha256,kind=kind)


def _overlaps(a,b):
    return bool(_box(a) and _box(b) and min(a[2],b[2])-max(a[0],b[0])>1
                and min(a[3],b[3])-max(a[1],b[1])>1)


def _positioned_recovery_text(block, positioned, page_text, *, whole_word_tolerance=1):
    """Independently read a single-column whole-word bbox, not native text."""
    if positioned is None or not _box(box:=block.get("bbox")):
        return None
    width,height,words=positioned
    if not _contains([0,0,width,height],box[0],box[1],2) or not _contains([0,0,width,height],box[2],box[3],2):
        return None
    selected=[]
    for word in words:
        wb=[word.x,height-word.y-word.height,word.right,height-word.y]
        if min(wb[2],box[2])-max(wb[0],box[0])>.5 and min(wb[3],box[3])-max(wb[1],box[1])>.5:
            if not _contains(box,wb[0],wb[1],whole_word_tolerance) or not _contains(box,wb[2],wb[3],whole_word_tolerance):
                return None  # a clipped word is not a source boundary
            selected.append(word)
    if not selected:return None
    scale=median(w.height for w in selected)
    if not scale>0:return None
    bands=[]
    for w in sorted(selected,key=lambda w:w.y+w.height/2):
        y=w.y+w.height/2
        if not bands or y-bands[-1][0]>max(1.1,w.height*.35):
            bands.append((y,[]))
        bands[-1][1].append(w)
    lines=[];previous=None
    for y,row in bands:
        row=sorted(row,key=lambda w:w.x)
        if any(b.x-a.right>3*scale or b.x<a.right-.5 for a,b in zip(row,row[1:])):
            return None  # possible columns, overlapping glyphs or a table
        left,right=row[0].x,max(w.right for w in row)
        if previous is not None:
            py,pl,pr=previous
            if y-py>3*scale or min(pr,right)<=max(pl,left):
                return None  # disjoint bands / separate panels
        previous=(y,left,right)
        lines.append(" ".join(w.text for w in row))
    if not (match:=physical_text("\n".join(lines),page_text)):
        return None
    raw,a,b=match
    measured=[min(w.x for w in selected),height-max(w.y+w.height for w in selected),
              max(w.right for w in selected),height-min(w.y for w in selected)]
    if not _matches_box({"bbox":measured,"content":raw},height,words):
        return None
    return raw,a,b,measured


def _trusted_occupied_block(block):
    return not (block.get("exclusion_reason") or block.get("structural_unresolved_reason")
                or block.get("proof_scope")=="discovery_only") and (
        block.get("native_text_source_proof_status")=="verified" or _independent_text_proof(block)
        or (block.get("type")=="table" and block.get("grid_verified") is True)
        or (block.get("type") in {"figure","chart","image"} and block.get("figure_provenance")=="source_layout"))


def _offsets_for(block):
    raw = ([block["physical_page_text_offsets"]] if isinstance(block.get("physical_page_text_offsets"),list)
           else block.get("physical_page_text_offset_candidates") or [])
    return [v for v in raw if isinstance(v,list) and len(v)==2
            and all(type(i) is int for i in v) and 0<=v[0]<v[1]]


def _recover_quarantined_regions(blocks, positions, page_text, source_sha256):
    occupied=[block for block in blocks if _trusted_occupied_block(block)]
    # Even an unresolved table/figure is a typed region, not evidence that
    # its raw printed row order constitutes a free-standing prose claim.
    typed_regions=[block for block in blocks
                   if block.get("type") in {"table","table_fragment","figure","chart","image"}
                   and _box(block.get("bbox"))]
    proposals={}
    for block in blocks:
        if (block.get("native_text_source_proof_status")!="unverified"
                or block.get("type") not in {"paragraph","text block","list item"}
                or block.get("child_ids") or block.get("native_cell_prose_provenance")
                or block.get("structural_unresolved_reason") not in {
                    "native_text_source_bbox_mismatch","native_text_source_glyphs_unbound_or_ambiguous"}):
            continue
        page=block.get("page")
        if not (match:=_positioned_recovery_text(block,positions(page),page_text(page))):
            continue
        raw,a,b,bbox=match
        if any(other.get("page")==page and _overlaps(bbox,other.get("bbox")) for other in typed_regions):
            continue
        if any(other.get("page")==page and (_overlaps(bbox,other.get("bbox"))
                   or any(left<b and a<right for left,right in _offsets_for(other))) for other in occupied):
            continue
        # The new block identifies independently observed source text, not
        # a guessed correction of the quarantined native assertion.
        ident="source-recovery-"+sha256(f"{source_sha256}:{page}:{a}:{b}".encode()).hexdigest()[:24]
        new={"id":ident,"type":"paragraph","page":page,"bbox":bbox,"content":raw,
             "locator":{"page":page,"physical_text_offsets":[a,b]},
             "native_recovery_origin":"original_positioned_words",
             "quarantined_native_id":str(block["id"]),
             "proof_scope":"claim" if _continuous_prose([" ".join(raw.split())]) else "literal_only"}
        proposals.setdefault(ident,_native_text_proof(new,raw,a,b,page_text(page),source_sha256,
                                                       kind="recovered_positioned_page_text"))
    # Reject ambiguous partial overlaps between independent proposals. An
    # identical proof id has already been deduplicated above.
    result=[]
    for candidate in proposals.values():
        a,b=candidate["physical_page_text_offsets"]
        conflict=any(other is not candidate and other["page"]==candidate["page"]
                     and (_overlaps(candidate["bbox"],other["bbox"])
                          or any(left<b and a<right for left,right in _offsets_for(other)))
                     for other in proposals.values())
        if not conflict and not any(old["id"]==candidate["id"] for old in blocks):
            result.append(candidate)
    # Preserve source ordering: place a recovered source block next to its
    # corresponding quarantined record, never append it under another section.
    by_origin={b["quarantined_native_id"]:b for b in result}
    out=[]
    for block in blocks:
        out.append(block)
        if recovered:=by_origin.get(str(block["id"])):
            out.append(recovered)
    return out


def bind_native_source(blocks,pdf):
    if pdf is None:
        # Unrevalidated legacy artifacts keep their existing contract; no
        # new source-proof assertion is invented in the absence of the PDF.
        return blocks
    pdf=Path(pdf)
    with pdf.open("rb") as handle:
        source_sha256=file_digest(handle,"sha256").hexdigest()
    reader=PdfReader(pdf,strict=False)
    @cache
    def positions(page):
        return visible_words(pdf,page)
    @cache
    def page_text(page):
        try:
            return reader.pages[page-1].extract_text() or ''
        except (PdfReadError,ValueError,KeyError,TypeError):
            # An unreadable original page has no native-text proof.
            return ''
    @cache
    def authored_items():
        from .authored_list_items import source_list_items
        return source_list_items(reader,page_text) if pdf.stat().st_size <= 32_000_000 else {}
    output=[]
    existing_ids={str(b["id"]) for b in blocks}
    recovered_children={}
    recovered_nested={}
    from .native_nested_tables import nested_native_candidates,flatten_direct_native_cell_lists
    occupied_native=[b for b in blocks if b.get("type")=="table"
                     and (b.get("grid_verified") is True or type(b.get("number of columns")) is int
                          and b["number of columns"]>=2)
                     and not b.get("native_nested_table_provenance") and _box(b.get("bbox"))]
    nested_by_parent={str(b["id"]):nested_native_candidates(b) for b in blocks}
    all_nested=[candidate for children in nested_by_parent.values() for candidate in children]
    for block in blocks:
        page=block.get('page')
        candidate=_native_text_candidate(block) and not _independent_text_proof(block)
        if type(page) is not int or not 1<=page<=len(reader.pages):
            if candidate and not block.get("exclusion_reason"):
                block=_unproved_native_text(block,"native_text_source_page_unavailable")
            output.append(block);continue
        if (block.get('type')=='table' and (not block.get('grid_verified') or block.get('native_grid_repair'))
                and 'number of rows' in block and 'number of columns' in block):
            proof=verify_native_grid(block,positions(page),page_text(page))
            if proof is None:
                # Repair an incorrectly merged native cell only if physical
                # child rectangles and established column axes uniquely agree.
                # No answer data, header roles or model output determine this.
                from .native_cell_splitting import propose_adjacent_native_cell_splits
                candidate_grid=propose_adjacent_native_cell_splits(block)
                if candidate_grid is not None:
                    proof=verify_native_grid(candidate_grid,positions(page),page_text(page))
                    if proof is not None:
                        block=candidate_grid
            block={**block,**(proof or {'grid_verified':False,'structural_unresolved_reason':'native_grid_source_unverified'})}
            if proof and block.get('structural_unresolved_reason')=='native_grid_source_unverified':
                block.pop('structural_unresolved_reason',None)
            if proof is None:
                block.pop('native_grid_proof',None)
        elif (candidate and block.get("native_cell_prose_provenance")!="independent_child_text_only"
              and not block.get("exclusion_reason")
              and (not block.get("structural_unresolved_reason")
                   or str(block["structural_unresolved_reason"]).startswith("native_text_source_"))):
            block=_bind_native_text(block,positions(page),page_text(page),source_sha256)
        output.append(block)
        if block.get("type")=="table" and block.get("structural_unresolved_reason")=="native_grid_source_unverified":
            raw_page=page_text(page)
            # A one-column layout container may contain genuine typed source
            # tables. Project only explicit nested table children with their own
            # independent original PDF cell proof and original parent locator.
            from .native_cell_splitting import propose_adjacent_native_cell_splits
            for nested in nested_by_parent.get(str(block["id"]),()):
                # A competing top-level or nested table is not resolved by
                # source traversal order. Withhold both ambiguous candidates.
                if any(other.get("page")==page and _overlaps(nested["bbox"],other["bbox"])
                       for other in occupied_native) or any(
                           other is not nested and other.get("page")==page and _overlaps(nested["bbox"],other["bbox"])
                           for other in all_nested):
                    continue
                proof=verify_native_grid(nested,positions(page),raw_page)
                if proof is None:
                    normalized=flatten_direct_native_cell_lists(nested)
                    if normalized is not None:
                        proof=verify_native_grid(normalized,positions(page),raw_page)
                        if proof is not None:
                            nested=normalized
                if proof is None:
                    split=propose_adjacent_native_cell_splits(nested)
                    if split is not None:
                        proof=verify_native_grid(split,positions(page),raw_page)
                        if proof is not None:
                            nested=split
                nested={**nested,**(proof or {"grid_verified":False,"structural_unresolved_reason":"native_grid_source_unverified"})}
                recovered_nested[nested["id"]]=nested
                if nested["id"] not in existing_ids:
                    output.append(nested)
                    existing_ids.add(nested["id"])
                if proof is not None:
                    occupied_native.append(nested)
            for child in recover_native_cell_prose(block,positions(page),raw_page,authored_items=authored_items()):
                a,b=child["physical_page_text_offsets"]
                child=_native_text_proof(child,child["content"],a,b,raw_page,source_sha256,
                                         kind="unique_native_child_text")
                recovered_children[child["id"]]=child
                if child["id"] not in existing_ids:
                    output.append(child)
                    existing_ids.add(child["id"])
    # A previously recovered native child must be tied back to the very
    # same physical parent when the original PDF is supplied for revalidation.
    result=[]
    for block in output:
        if block.get("native_nested_table_provenance")=="explicit_source_layout_cell_child_v1":
            nested=recovered_nested.get(str(block["id"]))
            if nested is None:
                block={**block,"grid_verified":False,"structural_unresolved_reason":"native_nested_table_parent_unbound"}
                block.pop("native_grid_proof",None)
            else:
                block=nested
        if block.get("native_cell_prose_provenance")=="independent_child_text_only":
            recovered=recovered_children.get(str(block["id"]))
            if recovered is None:
                block=_unproved_native_text(block,"native_text_source_parent_unbound")
            else:
                block={**block,**recovered}
                if "authored_list_item_proof" not in recovered:
                    block.pop("authored_list_item_proof",None)
                if str(block.get("structural_unresolved_reason","")).startswith("native_text_source_"):
                    block.pop("structural_unresolved_reason",None)
                    block.pop("reason",None)
        result.append(block)
    result=_recover_quarantined_regions(result,positions,page_text,source_sha256)
    with pdf.open("rb") as handle:
        if file_digest(handle,"sha256").hexdigest()!=source_sha256:
            raise ValueError("Original source PDF changed during native proof binding")
    return result
