"""Restore source-proven reading order for independent side-by-side sections.

Use source glyphs and physical boxes, not the question or generated descriptions.
Only reorder a proven two-column band; otherwise preserve the original order.
"""
from collections import defaultdict
from itertools import combinations
from unicodedata import normalize
from phase1.repair.structure.source_words import visible_words

_TEXT = {'heading', 'paragraph', 'text block', 'caption'}


def _glyph(text):
    return ''.join(normalize('NFKC',text).split())


def _matches_box(block, height, words):
    x0,y0,x1,y1=block['bbox'];rows=[]
    for word in sorted((w for w in words if x0-2<=w.x and w.right<=x1+2 and height-y1-2<=w.y+w.height/2<=height-y0+2), key=lambda w:w.y+w.height/2):
        y=word.y+word.height/2
        if not rows or y-rows[-1][0]>max(1.1,word.height*.35):rows.append((y,[]))
        rows[-1][1].append(word)
    text=''.join(w.text for _,row in rows for w in sorted(row,key=lambda w:w.x))
    return bool(text and _glyph(text)==_glyph(block['content']))


def _candidate_pair(a,b):
    if a.get('level')!=b.get('level') or not isinstance(a.get('level'),int):return False
    l,r=sorted((a['bbox'],b['bbox']),key=lambda box:box[0])
    return abs(l[3]-r[3])<=5 and r[0]-l[2]>=8


def _order_page(blocks, page_indexes, pdf):
    headings=[i for i in page_indexes if blocks[i].get('type')=='heading' and blocks[i].get('bbox') and blocks[i].get('content')]
    pairs=[(a,b) for a,b in combinations(headings,2) if _candidate_pair(blocks[a],blocks[b])]
    if not pairs:return
    located=visible_words(pdf,blocks[headings[0]]['page'])
    if located is None:return
    width,height,words=located;mid=width/2
    for a,b in sorted(pairs,key=lambda ab:-max(blocks[i]['bbox'][3] for i in ab)):
        left,right=sorted((a,b),key=lambda i:blocks[i]['bbox'][0]);l,r=blocks[left]['bbox'],blocks[right]['bbox']
        if not(l[2]<=mid-2 and r[0]>=mid+2 and min(l[2]-l[0],r[2]-r[0])>=width*.16):continue
        top=max(l[3],r[3])+1
        # A cross-column text item below the anchor pair ends the band.
        crossing=[blocks[i]['bbox'][3] for i in page_indexes if blocks[i].get('type') in _TEXT and blocks[i].get('bbox') and blocks[i]['bbox'][0]<mid<blocks[i]['bbox'][2] and blocks[i]['bbox'][3]<top-2]
        bottom=max(crossing,default=0)
        band=[];sides=[[],[]];unsafe=False
        for i in page_indexes:
            v=blocks[i];box=v.get('bbox')
            if not box or not (bottom-1<=box[1] and box[3]<=top+1):continue
            if v.get('type') in {'table','table_fragment','formula','equation','list','list item'}:
                unsafe=True;break
            if v.get('type') not in _TEXT or not v.get('content'):continue
            if v.get('parent_id') or v.get('child_ids') or v.get('figure_id') or v.get('caption_id') or v.get('exclusion_reason') or v.get('structural_unresolved_reason'):
                unsafe=True;break
            side=0 if box[2]<=mid-2 else 1 if box[0]>=mid+2 else -1
            if side<0 or not _matches_box(v,height,words):unsafe=True;break
            band.append(i);sides[side].append(i)
        if unsafe or any(len(side)<2 for side in sides):continue
        sides=[sorted(side,key=lambda i:-blocks[i]['bbox'][3]) for side in sides]
        if sides[0][0]!=left or sides[1][0]!=right:continue
        if any(any(blocks[x]['bbox'][1]<blocks[y]['bbox'][3]-2 for x,y in zip(side,side[1:])) for side in sides):continue
        ordered=sides[0]+sides[1]
        if ordered==sorted(band):return
        values=[{**blocks[i],'reading_order_provenance':'source_verified_parallel_columns'} for i in ordered]
        for i,v in zip(sorted(band),values,strict=True):blocks[i]=v
        return


def restore_verified_column_order(blocks, pdf):
    """Return a new reading order while preserving all original text and IDs."""
    if pdf is None:return blocks
    result=list(blocks);pages=defaultdict(list)
    for i,block in enumerate(result):
        if isinstance(block.get('page'),int):pages[block['page']].append(i)
    for indexes in pages.values():_order_page(result,indexes,pdf)
    return result
