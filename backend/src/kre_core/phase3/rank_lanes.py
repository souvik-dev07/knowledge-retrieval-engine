"""Bounded retrieval candidates from verified table structure and document roles.

These are relevance hints, not answer proofs or authorization changes. Score source
metadata and existing chunks, never use benchmark labels, filenames or gold answers.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import math
import re
from src.kre_core.phase2.bm25 import tokenize_lexical, _lexical_variants

_STOP=set("""a an the and or of for from at in by on to with what where when which who how why
is are was were did does do has have had be been as it its this that their they these
those can could would should will compare contrast difference differences different differently
purpose aim aims objective objectives goal goals paper study article document report approach
mechanism mechanisms method methods attempt attempts reduce computational cost costs computation
amount value figure number result results total""".split())
_DATE=re.compile(r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}\b',re.I)
_ABSTRACT=re.compile(r'^\s*(?:#{1,6}\s*)?abstract\s*[:.]?\s*$',re.I)
_OVERVIEW=re.compile(r'\b(?:purpose|aims?|objectives?|goals?|overview|contributions?|approach(?:es)?|mechanisms?|how)\b',re.I)

def _tokens(s):return set(tokenize_lexical(s))
def _meaningful(s):return {t for t in _tokens(s) if t not in _STOP and len(t)>1 and not t.isdigit()}
def _date_norm(s):return ' '.join(tokenize_lexical(s))

def verified_date_table_candidates(query, chunks, allowed, limit=2):
    """Exact header date + lexical row-label match; partial tables remain non-executable."""
    dates=_DATE.findall(query)
    if len(dates)!=1 or not re.search(r'\b(?:what|which|how much)\b',query,re.I):return []
    # No aggregate or comparative inference based on an incomplete excerpt.
    if re.search(r'\b(?:sum|average|difference|change|increase|decrease|percentage|ratio|compare|between)\b',query,re.I):return []
    date=_date_norm(dates[0])
    terms=_meaningful(_DATE.sub(' ',query))
    if not terms:return []
    variants={v for t in terms for v,_ in _lexical_variants(t)}
    ranked=[]
    for c in chunks:
        if c.get('source_id') not in allowed or c.get('trust_level')!='verified' or c.get('kind')!='table':continue
        lines=[line.strip() for line in str(c.get('text','')).splitlines() if line.strip().startswith('|')]
        if len(lines)<3:continue
        hdr=[x.strip() for x in lines[0].strip('|').split('|')]
        cols=[i for i,h in enumerate(hdr) if _date_norm(h)==date]
        if len(cols)!=1 or cols[0]==0:continue
        col=cols[0]
        best=0.
        for ln in lines[2:]:
            cells=[x.strip() for x in ln.strip('|').split('|')]
            if len(cells)!=len(hdr) or not re.search(r'\d',cells[col]):continue
            label=_meaningful(cells[0])
            if not label or not label.issubset(variants):continue
            overlap=sum(any(v in label for v,_ in _lexical_variants(t)) for t in terms)
            if overlap:
                best=max(best,1.+overlap/len(terms)+overlap)
        if best:ranked.append((c,best))
    ranked.sort(key=lambda x:(-x[1],str(x[0]['chunk_id'])))
    return ranked[:max(0,min(2,limit))]

def overview_candidates(query, target, other_targets, chunks, allowed, *, comparison, limit=1):
    """Resolve comparison operand to a source with exact alias or title evidence.
    Select its actual tagged/inline abstract only for overview/mechanism intent.
    Close source scores with no unique identity are not promoted.
    """
    if not comparison or not _OVERVIEW.search(query):return []
    terms=_meaningful(target)
    shared=set().union(*(_meaningful(x) for x in other_targets)) if other_targets else set()
    terms=terms-shared or terms
    if not terms:return []
    matches=defaultdict(Counter);title=defaultdict(set);abstracts=defaultdict(list)
    for c in chunks:
        sid=c.get('source_id')
        if sid not in allowed or c.get('trust_level')!='verified':continue
        text=str(c.get('text',''));hp=c.get('heading_path') or []
        matches[sid].update(terms&_tokens(text))
        if hp:title[sid].update(_tokens(str(hp[0])))
        isabs=any(_ABSTRACT.fullmatch(str(h)) for h in hp) or any(_ABSTRACT.fullmatch(line) for line in text.splitlines()[:12])
        if isabs and c.get('kind')=='narrative' and len(text.split())>=35:
            abstracts[sid].append(c)
    if not abstracts:return []
    df={t:sum(t in m for m in matches.values()) for t in terms}
    n=max(1,len(matches));scored=[]
    for sid,ab in abstracts.items():
        m=matches[sid]
        unique=sum(df[t]==1 and m.get(t,0)>=2 for t in terms)
        title_hits=terms&title[sid]
        # A decisive exact document-specific alias or >=2 title terms.
        if not unique and len(title_hits)<2:continue
        score=sum(math.log(1+n/max(1,df[t]))*(1+min(1.,m.get(t,0)/4)) for t in terms if m.get(t))
        score+=4*len(title_hits)+5*unique
        scored.append((score,sid,ab))
    scored.sort(key=lambda x:(-x[0],x[1]))
    if not scored or (len(scored)>1 and scored[0][0]-scored[1][0]<2):return []
    score,sid,ab=scored[0]
    ab.sort(key=lambda c:(-len(terms&_tokens(str(c.get('text','')))),-len(str(c.get('text',''))),str(c['chunk_id'])))
    return [(c,score) for c in ab[:max(0,min(1,limit))]]


def consensus_relevant(query, chunk):
    """Prevent dates and boilerplate alone from rescuing a distractor."""
    if chunk.get('trust_level')!='verified' or chunk.get('kind') not in {'narrative','table','table_row'}:
        return False
    months=set('january february march april may june july august september october november december'.split())
    terms=_meaningful(_DATE.sub(' ',query))-months
    blob=_tokens(str(chunk.get('text',''))+' '+' '.join(chunk.get('heading_path') or ()))
    hits=sum(any(v in blob for v,_ in _lexical_variants(t)) for t in terms)
    return bool(terms) and hits>=min(2,len(terms))
