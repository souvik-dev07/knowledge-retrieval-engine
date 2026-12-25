"""Bounded, source-only candidate selection for semantic verification."""
from __future__ import annotations
import re
from .contracts import EvidencePassage, HydratedEvidence
from .planner import Requirement
from .support import definition_focus, _entity_present, _qualifier_present, _NL_STOP, _stem_match, normalized, _sentence_spans

def _passage_score(req: Requirement, part: EvidencePassage) -> tuple[int, int, int, int]:
    """Rank only authentic primary spans; this is a preference, not a verdict."""
    text = normalized(part.text)
    entities = sum(_entity_present(entity.casefold(), text) for entity in req.entity_constraints)
    qualifiers = sum(_qualifier_present(qualifier, text) for qualifier in req.qualifiers)
    terms = {term for term in req.terms if len(term) >= 3 and term not in _NL_STOP}
    matched = sum(_stem_match(term, text) for term in terms)
    focus=definition_focus(req)
    labelled=int(bool(focus and re.match(rf"^\s*{re.escape(focus)}[.:]\s+",text)))
    return labelled, entities, qualifiers, matched


def _best_primary(req: Requirement, candidate: HydratedEvidence) -> EvidencePassage | None:
    # A legacy caller receives the entire candidate, not a source-isolated view.
    if any(p.proof_scope != "claim" for p in candidate.passages):
        return None
    return max(
        (part for part in candidate.passages if part.role == "primary" and part.proof_scope == "claim" and part.text.strip()
         and part.source_sentence_ranges != ()),
        key=lambda part: _passage_score(req, part), default=None,
    )


def reusable_evidence(req, candidates, *, sibling_ids=frozenset()):
    """Reuse physical source inputs inside this query, never sibling verdicts."""
    own = [ev for ev in candidates if ev.requirement_id == req.id]
    if req.document_hints or req.section_hint or not sibling_ids:
        return tuple(own)
    seen = {(e.document_id, e.input_id, e.evidence_id) for e in own}
    for ev in candidates:
        key = (ev.document_id, ev.input_id, ev.evidence_id)
        if ev.requirement_id not in sibling_ids or key in seen or ev.source_local_proof is not None:
            continue
        if ev.evidence_type not in {"narrative", "caption"} or not any(
                p.role=="primary" and p.proof_scope=="claim" for p in ev.passages):
            continue
        own.append(ev.model_copy(update={"requirement_id":req.id}))
        seen.add(key)
    return tuple(own)


def select_semantic_candidate(
    req: Requirement, candidates: tuple[HydratedEvidence, ...],
) -> HydratedEvidence | None:
    """Spend the single bounded verifier attempt on the best already-hydrated span."""
    ranked = [(candidate, part) for candidate in reusable_evidence(req,candidates) if candidate.requirement_id == req.id
              and candidate.evidence_type in {"narrative", "caption"}
              if (part := _best_primary(req, candidate)) is not None]
    if not ranked:
        return None
    return max(ranked, key=lambda pair: _passage_score(req, pair[1]))[0]


def semantic_candidate_packet(req: Requirement, candidates: tuple[HydratedEvidence,...], *, max_candidates: int = 4, max_bytes: int = 7500) -> tuple[tuple[HydratedEvidence,EvidencePassage],...]:
    """Keep ranking and lexical preference distinct; diversify documents, no synthetic evidence."""
    eligible=[];seen=set()
    for candidate in reusable_evidence(req,candidates):
        if candidate.evidence_type not in {"narrative","caption"} or any(p.proof_scope != "claim" for p in candidate.passages):continue
        # A hydrated chunk can contain several independent primary spans.
        # Preserve their distinct locators; taking only the best lexical span
        # silently drops other valid source evidence before semantic selection.
        parts=sorted((p for p in candidate.passages if p.role=="primary" and p.proof_scope=="claim" and p.text.strip()
                      and p.source_sentence_ranges != ()),
                     key=lambda p:_passage_score(req,p),reverse=True)
        for part in parts:
            if part.citation.document_id!=candidate.document_id:continue
            key=part.citation.citation_id
            if key in seen or len(part.text.encode('utf-8'))>max_bytes:continue
            seen.add(key);eligible.append((candidate,part))
    if not eligible:return ()
    ranked=sorted(eligible,key=lambda pair:_passage_score(req,pair[1]),reverse=True)
    # Preserve first retrieval hit and most specific lexical match before diversifying.
    chosen=[];selected_ids=set();docs=set();size=0
    first_candidate=eligible[0][0]
    same_doc=[pair for pair in ranked if pair[0] is first_candidate
              and pair[1].citation.citation_id!=eligible[0][1].citation.citation_id][:1]
    for priorities,distinct in (([eligible[0],ranked[0],*same_doc],False),(eligible,True),(ranked,False)):
        for candidate,part in priorities:
            key=part.citation.citation_id;n=len(part.text.encode('utf-8'))
            if key in selected_ids or (distinct and candidate.document_id in docs) or size+n>max_bytes:continue
            chosen.append((candidate,part));selected_ids.add(key);docs.add(candidate.document_id);size+=n
            if len(chosen)>=max_candidates:return tuple(chosen)
    return tuple(chosen)


def _quote_view(text: str, *, dehyphenate_wraps: bool = False) -> tuple[str,list[tuple[int,int]]]:
    """Normalize typography and physical line wraps without changing raw offsets."""
    from unicodedata import normalize,combining
    chars=[];offsets=[];i=0;punct={"“":'"',"”":'"',"‘":"'","’":"'"}
    while i<len(text):
        start=i
        if text[i].isspace():
            while i<len(text) and text[i].isspace():i+=1
            # Keep the strict view of printed hyphens. A second view may remove
            # only a letter-to-letter hyphen at one physical line break.
            if chars and chars[-1]=='-' and len(chars)>1 and chars[-2].isalnum() and '\n' in text[start:i] and i<len(text) and text[i].isalnum():
                if (dehyphenate_wraps and chars[-2].isalpha() and text[i].isalpha()
                        and text[offsets[-1][0]:offsets[-1][1]] == '-'
                        and re.fullmatch(r'[ \t]*\r?\n[ \t]*',text[start:i])):
                    chars.pop();offsets.pop()
                continue
            if chars and i<len(text):chars.append(' ');offsets.append((start,i))
            continue
        if dehyphenate_wraps and text[i]=='\u00ad' and chars and chars[-1].isalpha():
            j=i+1
            while j<len(text) and text[j].isspace():j+=1
            if (j<len(text) and text[j].isalpha() and
                    (j==i+1 or re.fullmatch(r'[ \t]*\r?\n[ \t]*',text[i+1:j]))):
                i=j;continue
        i+=1
        while i<len(text) and combining(text[i]):i+=1
        for ch in normalize('NFKC',text[start:i]):chars.append(punct.get(ch,ch));offsets.append((start,i))
    return ''.join(chars),offsets


def exact_source_span(text: str, quote: str) -> tuple[int,int] | None:
    """Bind exactly one raw span across strict and discretionary-wrap views."""
    needle,_=_quote_view(quote.strip())
    if not needle:return None
    regex=re.escape(needle)
    if needle[0].isalnum():regex=r'(?<!\w)'+regex
    if needle[-1].isalnum():regex+=r'(?!\w)'
    # Include overlapping matches and reject ambiguity even if one match
    # occurs in the strict view and another in the dehyphenated view.
    matches=set()
    for dehyphenate in (False, True):
        haystack,offsets=_quote_view(text,dehyphenate_wraps=dehyphenate)
        for m in re.finditer(r'(?=('+regex+r'))',haystack):
            start,end=m.span(1)
            matches.add((offsets[start][0],offsets[end-1][1]))
    return next(iter(matches)) if len(matches)==1 else None


def enclosing_source_sentences(text: str, start: int, end: int) -> tuple[int,int] | None:
    """Expand an already verified quote only to its containing canonical sentence(s)."""
    if not 0<=start<end<=len(text):return None
    spans=[(a,b) for a,b,_ in _sentence_spans(text) if a<end and b>start]
    if not spans or spans[0][0]>start or spans[-1][1]<end:return None
    return spans[0][0],spans[-1][1]


def numbered_source_sentences(text: str, ranges: tuple[tuple[int,int],...] | None = None) -> tuple[tuple[str,int,int,str],...]:
    """Return immutable candidate-local locator IDs for exact canonical slices."""
    if ranges is None:
        spans = _sentence_spans(text)
    else:
        previous = 0
        spans = []
        for a,b in ranges:
            if not previous <= a < b <= len(text) or not text[a:b].strip():
                return ()
            spans.append((a,b,text[a:b]))
            previous = b
    return tuple((f"S{i+1}",a,b,raw) for i,(a,b,raw) in enumerate(spans))


def resolve_numbered_span(text: str, ids: object, ranges: tuple[tuple[int,int],...] | None = None) -> tuple[int,int] | None:
    """Resolve a maximum of two ordered, contiguous sentences, never a model's text."""
    if not isinstance(ids, list) or not 1 <= len(ids) <= 2 or not all(isinstance(i,str) for i in ids):
        return None
    locations=numbered_source_sentences(text,ranges)
    positions={sid:i for i,(sid,_,_,_) in enumerate(locations)}
    if any(sid not in positions for sid in ids):
        return None
    indexes=[positions[sid] for sid in ids]
    if len(indexes)==2 and (indexes[1]!=indexes[0]+1
                            or text[locations[indexes[0]][2]:locations[indexes[1]][1]].strip()):
        return None
    return locations[indexes[0]][1],locations[indexes[-1]][2]


def _visible_group_bytes(parts: tuple[EvidencePassage,...]) -> int:
    return sum(len(raw.encode("utf-8")) for p in parts
               for _,_,_,raw in numbered_source_sentences(p.text,p.source_sentence_ranges))


def _compact_window(req: Requirement, parts: tuple[EvidencePassage,...], limit: int):
    """Pick one local complete-sentence window, never create a cross-block splice."""
    options=[]
    for part in parts:
        sentences=numbered_source_sentences(part.text,part.source_sentence_ranges)
        for i,(_,a,b,raw) in enumerate(sentences):
            if len(raw.encode("utf-8")) <= limit:
                options.append((_passage_score(req,part.model_copy(update={"text":raw})),part,sentences,i))
    if not options:
        return ()
    _,part,sentences,i=max(options,key=lambda item:item[0])
    left=right=i
    for j in (i-1,i+1):
        if j < 0 or j >= len(sentences):
            continue
        new_left,new_right=min(left,j),max(right,j)
        if any(part.text[sentences[k][2]:sentences[k+1][1]].strip() for k in range(new_left,new_right)):
            continue
        proposed=sentences[new_left:new_right+1]
        if sum(len(raw.encode("utf-8")) for _,_,_,raw in proposed) <= limit:
            left,right=new_left,new_right
    ranges=tuple((a,b) for _,a,b,_ in sentences[left:right+1])
    return (part.model_copy(update={"source_sentence_ranges":ranges}),)


def grouped_source_packet(req: Requirement, candidates: tuple[HydratedEvidence,...],
                          *, max_candidates: int=12,max_bytes: int=7500,baseline_only: bool=False):
    """Preserve source-located windows from ranked evidence under one byte cap.

    Preserve the established first/most-specific/diverse four-group baseline
    intact when it fits. Only spare bytes and slots admit additional anchors,
    compacting oversized groups into same-passage windows when necessary.
    Source boundary restrictions remain mandatory.
    """
    if max_candidates <= 0 or max_bytes <= 0:
        return ()
    groups=[]
    for ev in reusable_evidence(req,candidates):
        if (ev.evidence_type not in {"narrative","caption"}
                or any(p.role=="primary" and p.proof_scope!="claim" for p in ev.passages)):
            continue
        run=[];lineage=None
        for part in ev.passages:
            if part.role!="primary" or part.proof_scope!="claim":
                if run:groups.append((ev,tuple(run)));run=[];lineage=None
                continue
            c=part.citation
            identity=(c.document_id,c.publication_id,c.artifact_sha256,c.page)
            if (c.document_id!=ev.document_id
                    or not numbered_source_sentences(part.text,part.source_sentence_ranges)):
                if run:groups.append((ev,tuple(run)))
                run=[];lineage=None
                continue
            if run:
                prior=run[-1].citation
                same_block_gap=(prior.block_id==c.block_id and prior.end is not None
                                and c.start is not None and prior.end!=c.start)
                if identity!=lineage or same_block_gap:
                    groups.append((ev,tuple(run)));run=[]
            lineage=identity
            run.append(part)
        if run:groups.append((ev,tuple(run)))
    eligible=[];seen=set()
    for ev,parts in groups:
        keys=tuple(p.citation.citation_id for p in parts)
        if keys in seen:continue
        seen.add(keys)
        eligible.append((ev,parts))
    if not eligible:return ()
    def group_key(group):
        return tuple(p.citation.citation_id for p in group[1])
    def raw_size(group):
        return sum(len(p.text.encode("utf-8")) for p in group[1])

    # The original V21 selection measures the entire committed primary group
    # and ranks by the best whole-passage preference. Retain precisely this
    # baseline, rather than replacing a relevant less-lexical sentence with
    # a newly chosen topical window.
    base_eligible=[g for g in eligible if raw_size(g)<=max_bytes]
    base_ranked=sorted(base_eligible,key=lambda g:max(_passage_score(req,p) for p in g[1]),reverse=True)
    baseline=[];chosen_keys=set();docs=set();raw_total=0
    if base_eligible:
        for options,distinct in (([base_eligible[0],base_ranked[0]],False),(base_eligible,True),(base_ranked,False)):
            for group in options:
                ev,parts=group
                key=group_key(group)
                size=raw_size(group)
                if key in chosen_keys or (distinct and ev.document_id in docs) or raw_total+size>max_bytes:
                    continue
                baseline.append(group);chosen_keys.add(key);docs.add(ev.document_id);raw_total+=size
                if len(baseline)>=min(4,max_candidates):
                    break
            if len(baseline)>=min(4,max_candidates):break
    if baseline_only:
        return tuple(baseline)

    # Augmentation is monotone relative to the safe baseline: no selected
    # primary group is clipped, reordered or evicted to admit a new anchor.
    chosen=list(baseline)
    total=sum(_visible_group_bytes(parts) for _,parts in chosen)
    anchors={(ev.document_id,ev.evidence_id,ev.input_id) for ev,_ in chosen}
    order=[];secondary=[]
    for group in eligible:
        if group_key(group) in chosen_keys:continue
        ev=group[0]
        anchor=(ev.document_id,ev.evidence_id,ev.input_id)
        if anchor in anchors:
            secondary.append(group)
        else:
            order.append(group);anchors.add(anchor)
    order.extend(secondary)
    if not order or len(chosen)>=max_candidates or total>=max_bytes:
        return tuple(chosen)

    slots=min(max_candidates-len(chosen),len(order))
    share=max(1,(max_bytes-total)//slots)
    deferred=[]
    for ev,parts in order:
        if len(chosen)>=max_candidates or total>=max_bytes:break
        allowance=min(share,max_bytes-total)
        window=parts if _visible_group_bytes(parts)<=allowance else _compact_window(req,parts,allowance)
        if not window:
            deferred.append((ev,parts))
            continue
        chosen.append((ev,window));total+=_visible_group_bytes(window)
    for ev,parts in deferred:
        if len(chosen)>=max_candidates or total>=max_bytes:break
        allowance=max_bytes-total
        window=parts if _visible_group_bytes(parts)<=allowance else _compact_window(req,parts,allowance)
        if window:
            chosen.append((ev,window));total+=_visible_group_bytes(window)
    return tuple(chosen)


def grouped_sentence_locators(parts: tuple[EvidencePassage,...]):
    flat=[]
    for part in parts:
        for _,a,b,text in numbered_source_sentences(part.text,part.source_sentence_ranges):
            flat.append((f"S{len(flat)+1}",part,a,b,text))
    return tuple(flat)


def resolve_grouped_spans(parts: tuple[EvidencePassage,...], ids: object):
    """Resolve up to three consecutive source sentences; preserve each locator."""
    if not isinstance(ids,list) or not 1<=len(ids)<=3 or not all(isinstance(s,str) for s in ids):
        return None
    lineage={(p.citation.document_id,p.citation.publication_id,p.citation.source_version,
              p.citation.published_version,p.citation.artifact_sha256,p.citation.page) for p in parts}
    if len(lineage)!=1 or any(p.role!="primary" or p.proof_scope!="claim" for p in parts):
        return None
    locs=grouped_sentence_locators(parts)
    positions={sid:i for i,(sid,*_) in enumerate(locs)}
    if any(sid not in positions for sid in ids):return None
    indexes=[positions[sid] for sid in ids]
    if indexes!=list(range(indexes[0],indexes[0]+len(indexes))):return None
    selected=[]
    for i in indexes:
        _,part,a,b,_=locs[i]
        if selected and selected[-1][0] is part:
            if part.text[selected[-1][2]:a].strip():
                return None
            selected[-1]=(part,selected[-1][1],b)
        else:selected.append((part,a,b))
    return tuple(selected)

def resolve_grouped_interval(parts: tuple[EvidencePassage,...], first: object, last: object):
    """Use the exact server-owned contiguous interval, including its middle."""
    if not isinstance(first,str) or not isinstance(last,str):return None
    locs=grouped_sentence_locators(parts)
    positions={sid:i for i,(sid,*_) in enumerate(locs)}
    if first not in positions or last not in positions:return None
    left,right=positions[first],positions[last]
    if not 0<=right-left<=2:return None
    return resolve_grouped_spans(parts,[locs[i][0] for i in range(left,right+1)])


def resolve_grouped_quote(parts: tuple[EvidencePassage, ...], quote: str):
    """Recover a locator only from a unique, complete, contiguous source window."""
    if not isinstance(quote, str) or not quote.strip() or not parts:
        return None
    lineage = {(p.citation.document_id, p.citation.publication_id,
                p.citation.artifact_sha256, p.citation.page) for p in parts}
    if len(lineage) != 1 or any(p.role != "primary" for p in parts):
        return None
    locations = grouped_sentence_locators(parts)
    matches = []
    for start in range(len(locations)):
        for stop in range(start + 1, min(start + 3, len(locations)) + 1):
            selected = resolve_grouped_spans(parts, [location[0] for location in locations[start:stop]])
            if selected is None:
                continue
            exact = "\n".join(part.text[a:b] for part, a, b in selected)
            if exact_source_span(exact, quote) == (0, len(exact)):
                matches.append(selected)
                if len(matches) > 1:
                    return None
    return matches[0] if matches else None
