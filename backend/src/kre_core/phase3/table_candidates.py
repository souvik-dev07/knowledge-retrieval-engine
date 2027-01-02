"""Conservative retrieval candidates for caption-labelled verified tables."""
from __future__ import annotations

import re
from typing import Sequence

from .contracts import ExactReference
from .exact_lookup import _match_caption_label


def labelled_table_candidates(refs: Sequence[ExactReference], regions: Sequence[dict], chunks: Sequence[dict], allowed: set[str], query: str) -> list[tuple[dict, float]]:
    """Find adjacent table regions on the same physical page and version.

    This is a retrieval lane, not an exact claim or a source-scope restriction.
    Cross-document duplicates remain candidates for downstream verification.
    """
    table_refs = [r for r in refs if r.ref_kind == 'table_number']
    if not table_refs:
        return []
    terms = set(re.findall(r'[a-z0-9]{3,}', query.lower())) - {'what','which','table','from','the','did','with','and','for','that','was','were','does','how'}
    def region_key(r):
        return (r.get('source_id'),r.get('source_version'),(r.get('locator') or {}).get('pdf_page_number'),r.get('order_index'))
    by_position = {region_key(r):r for r in regions if r.get('source_id') in allowed}
    table_ids = {}
    for caption in regions:
        if caption.get('source_id') not in allowed or caption.get('kind')!='caption' or caption.get('trust_level')!='verified' or caption.get('disposition')!='indexed':
            continue
        text = str(caption.get('repaired_text') or caption.get('raw_text') or '')
        sid,version,page,order = region_key(caption)
        if not any((ref.source_hint is None or ref.source_hint == sid) and (ref.page_hint is None or ref.page_hint == page) and _match_caption_label(text,'table',ref.normalized_value) for ref in table_refs):
            continue
        if not isinstance(page,int) or not isinstance(order,int):
            continue
        table = by_position.get((sid,version,page,order+1))
        if table and table.get('kind')=='table' and table.get('trust_level')=='verified' and table.get('disposition')=='indexed':
            table_ids[table['evidence_id']] = text
    out=[]
    for chunk in chunks:
        if chunk.get('source_id') not in allowed or chunk.get('kind')!='table' or chunk.get('trust_level')!='verified':
            continue
        captions=[table_ids[eid] for eid in chunk.get('source_evidence_ids',()) if eid in table_ids]
        if not captions:
            continue
        blob=' '.join([str(chunk.get('text','')),*captions]).lower()
        overlap=len(terms & set(re.findall(r'[a-z0-9]{3,}',blob)))
        if overlap >= 2:
            out.append((chunk,float(overlap)))
    return sorted(out,key=lambda x:(-x[1],str(x[0].get('chunk_id'))))
