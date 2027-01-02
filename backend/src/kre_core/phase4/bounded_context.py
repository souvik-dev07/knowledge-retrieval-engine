"""Evidence selection hints and exact abstract windows; never proof or generation."""
from __future__ import annotations
import re
_ABSTRACT=re.compile(r'^\s*(?:#{1,6}\s*)?abstract\s*[:.]?\s*$',re.I)

def priority_abstract_text(item):
    if not getattr(item,'priority_requirement_ids',()) or getattr(item,'kind','')!='narrative':
        return None
    text=str(item.text)
    if any(_ABSTRACT.fullmatch(str(h)) for h in item.heading_path):
        body=text
    else:
        lines=text.splitlines(keepends=True)
        marker=next((i for i,line in enumerate(lines[:12]) if _ABSTRACT.fullmatch(line)),None)
        if marker is None:return None
        body=''.join(lines[marker+1:]).strip()
    # Keep the original source substring intact, rather than trimming a formula
    # or mechanism in the middle of a verified abstract.
    return body if 0<len(body)<=2000 else None

def priority_strength(item,rid=None):
    ids=getattr(item,'priority_requirement_ids',())
    if not ids or (rid is not None and rid not in ids):return 0
    return 2 if item.kind in {'table','table_row'} or priority_abstract_text(item) else 1

def bounded_windows(items,query_toks,avail_chars,window_fn,*,max_ordinary_chars):
    """Reserve whole short source abstracts, then divide remaining text budget.
    Revert to regular bounded windows when full abstracts would starve other proof.
    """
    special={i.evidence_id:t for i in items if (t:=priority_abstract_text(i)) is not None}
    ordinary=len(items)-len(special)
    avail=avail_chars-sum(map(len,special.values()))
    if avail < 320*ordinary:
        special={};ordinary=len(items);avail=avail_chars
    size=max(1,min(max_ordinary_chars,avail//max(1,ordinary)))
    return {i.evidence_id:special.get(i.evidence_id) or window_fn(i.text,query_toks,size) for i in items}
