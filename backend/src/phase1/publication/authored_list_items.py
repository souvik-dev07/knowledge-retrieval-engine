"""Conservative PDF list-item boundary attestation from original marked content.

The tree and page ParentTree must bind one leaf MCID per body/optional label.
Only then may a physically attested native child use that authored item boundary.
No text is recovered from an untagged or ambiguous subtree.
"""
from collections import Counter
from copy import copy
import re

from pypdf.errors import PdfReadError
from pypdf.generic import ArrayObject, ByteStringObject, ContentStream, NameObject
from phase1.extraction.offline_pdf import _continuous_prose

_MAX_PAGES = 80
_MAX_NODES = 12000
_MAX_ITEMS = 256
_MAX_OPS = 15000
_MAX_PAGE_CHARS = 2_000_000
_MARKER = re.compile(r"^\s*(?:[•●▪◦‣–—*\-✓]|\(?\d{1,3}[.)]|[a-zA-Z][.)])\s*")


def _ref(obj):
    ref = obj if hasattr(obj, 'idnum') else getattr(obj, 'indirect_reference', None)
    return (ref.idnum, ref.generation) if ref is not None else None


def _obj(obj):
    return obj.get_object() if hasattr(obj, 'get_object') else obj


def _children(node):
    children = _obj(node.get('/K', []))
    return list(children) if isinstance(children, list) else [children]


def _glyphs(text):
    return ''.join(ch for ch in text if not ch.isspace())


def _complete_item(text):
    """Structural membership alone is insufficient: conservative prose boundary.

    A trailing balanced parenthetical is accepted ONLY after complete prose.
    This check does not remove or alter any actual evidence bytes.
    """
    body = _MARKER.sub('', ' '.join(text.split()), count=1).strip()
    if not body or not body[0].isupper() or '\ufffd' in body:
        return False
    # A visually complete source item may add a trailing reference, exception
    # or qualifier in parentheses. Require balanced groups and full prose
    # before them; retain the original entire item when publishing.
    check = body
    while check.endswith(')'):
        depth = 0
        for i in range(len(check)-1, -1, -1):
            if check[i] == ')': depth += 1
            elif check[i] == '(':
                depth -= 1
                if depth == 0: break
        else:
            return False
        if i == 0 or not check[i-1].isspace(): break
        check = check[:i].rstrip()
    return _continuous_prose([check])


def _parent_tree(root):
    values = {}; seen = set(); visited = 0
    def walk(raw, depth=0):
        nonlocal visited
        visited += 1
        if depth > 32 or visited > _MAX_NODES: raise ValueError('tree bound')
        ref = _ref(raw)
        if ref is not None:
            if ref in seen: raise ValueError('tree cycle')
            seen.add(ref)
        node = _obj(raw)
        nums = _obj(node.get('/Nums', [])); kids = _obj(node.get('/Kids', []))
        if not isinstance(nums,list) or not isinstance(kids,list) or len(nums)%2 or len(nums)>2*_MAX_NODES:
            raise ValueError('malformed tree')
        for key, entry in zip(nums[::2],nums[1::2]):
            if not isinstance(key,int) or key in values: raise ValueError('duplicate tree key')
            values[int(key)] = _obj(entry)
        for child in kids: walk(child, depth+1)
    walk(root['/ParentTree'])
    return values


def _authored_leaves(reader):
    root = reader.trailer['/Root'].get('/StructTreeRoot')
    if root is None:return []
    root = _obj(root); parent_tree = _parent_tree(root)
    page_refs = {_ref(page): i for i,page in enumerate(reader.pages,1)}
    if None in page_refs or len(page_refs)!=len(reader.pages): return []
    usage=Counter(); seen=set(); proposed=[]; visited=0

    def page_of(node, inherited):
        return page_refs.get(_ref(node.get('/Pg'))) if '/Pg' in node else inherited

    def direct_leaf(raw, page, role):
        leaf=_obj(raw)
        if not isinstance(leaf,dict) or leaf.get('/S')!=role or _ref(raw) is None or page_of(leaf,page)!=page:
            return None
        kids=_children(leaf)
        if len(kids)!=1 or not isinstance(_obj(kids[0]),int) or int(_obj(kids[0]))<0:return None
        mcid=int(_obj(kids[0]))
        key=reader.pages[page-1].get('/StructParents')
        entries=parent_tree.get(key)
        if not isinstance(entries,list) or mcid>=len(entries) or _ref(entries[mcid])!=_ref(raw): return None
        return mcid

    def walk(raw,page=None,anc=(),depth=0):
        nonlocal visited
        visited+=1
        if depth>64 or visited>_MAX_NODES: raise ValueError('structure bound')
        ref=_ref(raw)
        node=_obj(raw)
        if isinstance(node,int):
            usage[(page,int(node))]+=1;return
        if not isinstance(node,dict):return
        if ref is not None:
            if ref in seen:raise ValueError('repeated structure node')
            seen.add(ref)
        page=page_of(node,page)
        if '/MCID' in node:
            if isinstance(node['/MCID'],int):usage[(page,int(node['/MCID']))]+=1
            return
        role=node.get('/S');kids=_children(node)
        if (role=='/LI' and page is not None and anc and anc[-1]=='/L' and '/LI' not in anc
                and ref is not None and len(kids) in (1,2)):
            roles=[_obj(k).get('/S') if isinstance(_obj(k),dict) else None for k in kids]
            if roles in [['/LBody'],['/Lbl','/LBody']]:
                ids=tuple(direct_leaf(k,page,r) for k,r in zip(kids,roles))
                if None not in ids and len(set(ids))==len(ids):proposed.append((page,ids,ref))
                if len(proposed)>_MAX_ITEMS:raise ValueError('item bound')
        for child in kids:walk(child,page,(*anc,role),depth+1)
    for child in _children(root):walk(child)
    return [(page,ids,ref) for page,ids,ref in proposed
            if all(usage[(page,mcid)]==1 for mcid in ids)]


def _extract_marked_leaf(reader,page,ops,target):
    """Extract only text operators inside a single explicit original MCID.

    Keep font and text-state operators; blank all other text operators. Do not
    enter nested marked content or XObjects. Use pypdf's bytes mode, the same
    decoding mode as PageObject.extract_text, rather than re-encoding PDF strings.
    """
    stack=[]; selected=[]; count=0
    for args, op in ops:
        if op in (b'BDC',b'BMC'):
            if target in stack:return None
            prop=args[1] if op==b'BDC' and len(args)==2 else None
            mcid=prop.get('/MCID') if isinstance(prop,dict) else None
            if op==b'BDC' and mcid is None and isinstance(prop,NameObject):
                # Named properties can carry hidden MCID values. Reject page
                # if not able to resolve that original property dictionary.
                prop=_obj(page['/Resources'].get('/Properties',{}).get(prop))
                if not isinstance(prop,dict):return None
                mcid=prop.get('/MCID')
            if mcid==target and any(x is not None for x in stack):return None
            stack.append(mcid)
            if mcid==target: count+=1
        elif op==b'EMC':
            if not stack:return None
            stack.pop()
        if target not in stack:
            if op==b'Tj':args=[ByteStringObject(b'')]
            elif op==b'TJ':args=[ArrayObject()]
            elif op==b"'":args=[ByteStringObject(b'')]
            elif op==b'"':args=[*args[:2],ByteStringObject(b'')]
            elif op in (b'Do',b'INLINE IMAGE'):continue
        elif op in (b'Do',b'INLINE IMAGE'):return None
        selected.append((args,op))
    if stack or count!=1:return None
    masked=copy(page)
    stream=ContentStream(None,reader,'bytes');stream.operations=selected
    masked[NameObject('/Contents')]=stream
    return masked.extract_text().strip()


def source_list_items(reader,page_text):
    """Return unique complete authored item proofs keyed by physical page+glyphs.

    Fail closed on unsupported/malformed structures; no provider or external PDF
    tool invocation. Whole-file uniqueness plus native bbox binding is required.
    """
    try:
        if not 1<=len(reader.pages)<=_MAX_PAGES:return {}
        candidates=_authored_leaves(reader)
        if not candidates:return {}
        texts={i:_glyphs(page_text(i)) for i in range(1,len(reader.pages)+1)}
        if any(not text for text in texts.values()) or sum(map(len,texts.values()))>_MAX_PAGE_CHARS:return {}
        by_page={}; found={}; duplicates=set()
        for number,ids,ref in candidates:
            page=reader.pages[number-1]
            if number not in by_page:
                ops=ContentStream(page.get_contents(),reader,'bytes').operations
                by_page[number]=ops if len(ops)<=_MAX_OPS else ()
            if not by_page[number]:continue
            parts=[_extract_marked_leaf(reader,page,by_page[number],mcid) for mcid in ids]
            if any(not t for t in parts) or len(parts)==2 and not _MARKER.fullmatch(parts[0].strip()):continue
            full=' '.join(parts)
            if not _complete_item(full):continue
            glyphs=_glyphs(full)
            stream=texts[number];start=stream.find(glyphs)
            if start<0 or stream.find(glyphs,start+1)>=0 or any(glyphs in t for i,t in texts.items() if i!=number):continue
            key=(number,glyphs)
            if key in found:duplicates.add(key)
            found[key]={'kind':'original_pdf_authored_list_item_v1','page':number,
                        'li_object':list(ref),'mcids':list(ids)}
        return {k:v for k,v in found.items() if k not in duplicates}
    except (AttributeError,IndexError,KeyError,TypeError,ValueError,RecursionError,RuntimeError,PdfReadError):
        return {}
