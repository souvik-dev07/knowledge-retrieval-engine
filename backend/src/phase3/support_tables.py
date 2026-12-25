"""Exact source-verified table rows and caption mappings."""

from __future__ import annotations

from decimal import Decimal

import json

import re

from .support_text import (
    _noun_phrase,
    literal_present,
    normalized,
)

_TABLE_INTERVAL_QUESTION=re.compile(
    r"^in (?:the )?(.+?),\s*for (.+?) at least ([0-9][0-9,.]*) but less than ([0-9][0-9,.]*),"
    r"\s*what is (?:the )?(.+?)\??$",re.I)

_TABLE_ROW_QUESTION=re.compile(r"^what is (?:the )?(.+?) (?:for|with) (?:row |record )?(.+?)\??$",re.I)

def table_row_fact(req,part):
    """Exact row/column match over a verified canonical table passage."""
    query=_TABLE_ROW_QUESTION.fullmatch(req.text.strip())
    interval=_TABLE_INTERVAL_QUESTION.fullmatch(req.text.strip())
    if not (query or interval) or part.proof_scope != "claim" or not part.grid_verified or part.citation.row_index is None:
        return None
    if interval:
        title,subject,lower,upper,target=interval.groups()
        label=f"{lower}–{upper}"
        uncertainty=False
    else:
        target,label=query.groups()
        uncertainty=bool(re.search(r"\s+and\s+uncertainty$",target,re.I))
        target=re.sub(r"\s+and\s+uncertainty$","",target,flags=re.I)
    lines=part.text.splitlines()
    headers=next((s[9:] for s in lines if s.startswith("Headers: ")),None)
    row=next((s.split(": ",1)[1] for s in lines if re.match(r"^Row \d+: ",s)),None)
    if headers is None or row is None:
        return None
    try:
        raw_headers=json.loads(headers); cells=json.loads(row.partition("\tSource row: ")[0])
    except (ValueError,TypeError):
        return None
    if not isinstance(raw_headers,list) or not isinstance(cells,list) or len(raw_headers)!=len(cells):
        return None
    def cell_text(cell):
        if isinstance(cell,str):return cell
        if isinstance(cell,dict) and isinstance(cell.get("text"),str) and cell.get("colspan",1)==cell.get("rowspan",1)==1:
            return cell["text"]
        return None
    names=[cell_text(h) for h in raw_headers];values=[cell_text(c) for c in cells]
    if not names or any(v is None for v in [*names,*values]):
        return None
    if [normalized(v) for v in values]==[normalized(n) for n in names]:
        return None
    if interval:
        if not any(normalized(s)==normalized(title) for s in lines):
            return None
        context=" ".join(s[len("Source header context: "):] for s in lines if s.startswith("Source header context: "))
        if not literal_present(subject,context):
            return None
        if len(names)<3 or [normalized(n) for n in names[:2]]!=["at least","but less than"]:
            return None
        try:
            numeric=lambda x:Decimal(x.replace(",",""))
            if numeric(values[0])!=numeric(lower) or numeric(values[1])!=numeric(upper) or numeric(lower)>=numeric(upper):
                return None
        except Exception:
            return None
        # The short verified caption may name the table-wide measure.
        # A column label plus that exact measure is not a different metric.
        measure=re.search(r"([a-z]+)\s+table$",normalized(title))
        matches=[i for i,h in enumerate(names[2:],2) if normalized(h)==normalized(target)
                 or (measure and normalized(h+" "+measure[1])==normalized(target))]
    else:
        if normalized(values[0])!=normalized(label):
            return None
        matches=[i for i,h in enumerate(names) if normalized(h)==normalized(target)]
    if not matches and normalized(target).endswith(" score"):
        # A metric named in the header may be explicitly called a score
        # in the independently linked table caption.
        caption=" ".join(s for s in lines if not s.startswith(("Headers: ","Row ")))
        if literal_present(target,caption):
            matches=[i for i,h in enumerate(names) if normalized(h+" score")==normalized(target)]
    if len(matches)!=1 or matches[0]==0 or not values[matches[0]].strip():
        return None
    value=values[matches[0]]
    if normalized(value) in {"-","—","–","n/a","na","null","none"}:return None
    if uncertainty and not re.fullmatch(r"[-+−]?\d+(?:\.\d+)?\s*(?:±|\+/-)\s*\d+(?:\.\d+)?",value):
        return None
    return normalized(names[matches[0]]),normalized(label),normalized(value)

_SYMBOL_MAPPING_QUESTION=re.compile(
    r"^what is (?:the )?(?P<subject>.+?) (?P<metric>size|capacity|length) (?P<symbol>[A-Za-z])"
    r" and (?P<relation>position|index) mapping\??$",re.I)

def _symbol_mapping_caption(req,part):
    """Require both explicitly stated variable value and indexing relation."""
    query=_SYMBOL_MAPPING_QUESTION.fullmatch(req.text.strip())
    if query is None:
        return False
    # The canonical caption's object label must match the requested object.
    label=re.match(r"^(?:figure|chart)\s+[A-Z]?\d+(?:\.\d+)*[a-z]?\s*[:.]\s*(.+?)\.",part.text.strip(),re.I)
    if label is None:
        return False
    subject=_noun_phrase(query["subject"])
    qualified=subject.startswith("fixed ")
    if qualified:subject=subject[6:]
    if _noun_phrase(label[1])!=subject:
        return False
    symbol=query["symbol"]
    metric=query["metric"]
    relation=query["relation"]
    text=" ".join(part.text.split())
    declaration=re.search(rf"\b{'fixed ' if qualified else ''}{metric}\s+(?:of\s+)?{re.escape(symbol)}\s*=\s*\d+(?:\.\d+)?\b",text)
    if declaration is None:
        return False
    # Do not derive formulas: the source must explicitly state the mapping
    # and name the same declared variable in its expression.
    return bool(re.search(rf"\b{relation}\s+([A-Za-z][A-Za-z0-9_]*)\s+(?:are|is)?\s*(?:stored|mapped)\s+(?:in|to)\s+{relation}\s+\1\s+(?:mod|%)\s*{re.escape(symbol)}\b",text))
