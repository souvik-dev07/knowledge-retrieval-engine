"""Typed, independently bound proof for explicit temporal/spatial questions.

This is deliberately a controlled grammar, not general language entailment.
The provider may propose an exact source interval and quotes; it cannot define
argument roles, supply a date/place, or link unrelated sentences by itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import re

from .contracts import EvidencePassage, HydratedEvidence, Requirement, SourceLocalAnchor, SourceLocalProof
from .semantic_candidates import _quote_view, numbered_source_sentences
from .semantic_relation_proof import _QUESTION, _AUX, _BE, _UNPROVEN, _verb_matches, _unambiguous_antecedent
from .support_text import _subspan_passage

VERSION="source-local-v1"
_ARTICLE=re.compile(r"^(?:the|an|a)\s+")
_FUTURE=re.compile(r"\b(?:will|shall|should|intends?|intended)\b",re.I)
_WORD=re.compile(r"[a-z]+(?:-[a-z]+)*\b")
_PRONOUN=re.compile(r"^(?:it|they)\b\s+")
_MONTH=r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
_YEAR=r"[12]\d{3}"
_DAY=r"(?:[12]?\d|3[01])(?:st|nd|rd|th)?"
_DATE=re.compile(rf"(?:{_MONTH}\s+{_DAY},?\s+{_YEAR}|{_DAY}\s+{_MONTH}\s+{_YEAR}|{_MONTH}\s+{_YEAR}|"
                 rf"{_MONTH}\s+{_DAY}|{_YEAR}-\d{{1,2}}-\d{{1,2}}|{_YEAR}|(?:spring|summer|autumn|fall|winter) of {_YEAR}|"
                 rf"\d{{1,2}}[/-]\d{{1,2}}[/-](?:{_YEAR}|\d{{2}})|\d{{1,2}}:\d{{2}}(?:\s+(?:am|pm))?|"
                 rf"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|noon|midnight)|{_MONTH})(?![\w-])")
_TIME_LINK=re.compile(r"(?:in|on|at|since|during|by|from|between)\s+")
_LOCATION=re.compile(r"(?:in|at|on|inside|outside|above|below|under|beside|near|behind|between|next to|across from)\s+")
_LOCATION_META=re.compile(r"^(?:this|that|the)\s+(?:section|chapter|document|table|figure|article)\b")
_CLAUSE_BREAK=re.compile(r"[,;]\s*(?:whereas|while|but|which|who|that)\b|\b(?:because|while|when|after|before|which|who|that)\b")


def _view(text):
    visible,offsets=_quote_view(text)
    chars=[];mapping=[]
    for c,offset in zip(visible,offsets,strict=True):
        folded=c.casefold();chars.extend(folded);mapping.extend([offset]*len(folded))
    return "".join(chars),mapping


def family_for_question(question: str) -> str | None:
    text,_=_view(question);match=_QUESTION.fullmatch(text.rstrip("?. "))
    if match is None:return None
    ask=match["ask"]
    if ask=="where":return "spatial"
    if ask.startswith(("when","what year","what date","what time","in what")):return "temporal"
    return None


@dataclass(frozen=True)
class _Sentence:
    part: EvidencePassage
    start: int
    end: int
    view: str
    mapping: tuple[tuple[int,int],...]

    @property
    def raw(self):return self.part.text[self.start:self.end]

    def span(self,left,right):
        if not 0<=left<right<=len(self.mapping):raise ValueError("Unbound normalized source position")
        return _Span(self.part,self.start+self.mapping[left][0],self.start+self.mapping[right-1][1])

    def full(self):return _Span(self.part,self.start,self.end)


@dataclass(frozen=True)
class _Span:
    part: EvidencePassage
    start: int
    end: int

    @property
    def raw(self):return self.part.text[self.start:self.end]

    @property
    def identity(self):return (self.part.citation.citation_id,self.start,self.end)

    def contains(self,other):return self.part is other.part and self.start<=other.start<other.end<=self.end

    def anchor(self,role,workspace):
        bound=_subspan_passage(self.part,self.start,self.end,"primary",workspace)
        return SourceLocalAnchor(role=role,text=bound.text,citation=bound.citation)


@dataclass(frozen=True)
class _Derived:
    family: str
    subject: _Span
    subject_surface: _Span
    predicate: _Span
    predicate_head: _Span
    value: _Span
    value_surface: _Span
    qualifiers: tuple[_Span,...]
    proposition: _Span
    antecedent: _Span | None

    @property
    def support(self):
        if self.antecedent and self.antecedent.part is self.proposition.part:
            return ((self.proposition.part,self.antecedent.start,self.proposition.end),)
        return tuple((p.part,p.start,p.end) for p in (self.antecedent,self.proposition) if p is not None)

    @property
    def key(self):
        return (self.subject.identity,self.predicate.identity,self.value.identity,
                 tuple(q.identity for q in self.qualifiers),self.proposition.identity,
                 self.antecedent.identity if self.antecedent else None)

    def proof(self,workspace):
        return SourceLocalProof(family=self.family,subject=self.subject.anchor("subject",workspace),
            predicate=self.predicate.anchor("predicate",workspace),value=self.value.anchor("value",workspace),
            qualifiers=tuple(q.anchor("qualifier",workspace) for q in self.qualifiers),
            proposition=self.proposition.anchor("proposition",workspace),
            antecedent=self.antecedent.anchor("antecedent",workspace) if self.antecedent else None)


def _literal_at(text,pos,phrase):
    match=re.match(re.escape(phrase)+r"(?![\w-])",text[pos:])
    return pos+match.end() if match else None


def _skip_space(text,pos):
    return pos+len(text[pos:])-len(text[pos:].lstrip())


def _article_end(text,pos=0):
    return pos+(m.end() if (m:=_ARTICLE.match(text[pos:])) else 0)


def _subject(sentence,subject):
    pos=_article_end(sentence.view)
    end=_literal_at(sentence.view,pos,subject)
    return (pos,end) if end is not None else None


def _past_form(requested,observed):
    return observed!=requested and observed.endswith(("ed","d")) and _verb_matches(requested,observed)


def _predicate(text,pos,aux,verb):
    begin=_skip_space(text,pos);pos=begin
    aux_match=_AUX.match(text[pos:]);aux_words=aux_match[0].split() if aux_match else []
    if aux_match:pos+=aux_match.end()
    if "being" in aux_words:return None
    adverb=re.match(r"[a-z]+ly\s+",text[pos:]);pos+=adverb.end() if adverb else 0
    if verb is None:
        if not aux_words or aux_words[0] not in _BE or aux_words[0]!=aux:return None
        head=re.match(r"(?:located|situated|based)\b",text[pos:])
        if head:head_start,head_end=pos,pos+head.end();pos=head_end
        else:head_start,head_end=begin,begin+len(aux_words[0]);pos=head_end
        return begin,pos,head_start,head_end
    head=_WORD.match(text,pos)
    if not head or not _verb_matches(verb,head[0]):return None
    if aux in _BE and (not aux_words or aux_words[0]!=aux):return None
    if aux=="did" and not ((aux_words and aux_words[0] in {"did","was","were","had"}) or _past_form(verb,head[0])):return None
    if aux in {"do","does"} and ((aux_words and aux_words[0] in {"did","was","were","had"}) or _past_form(verb,head[0])):return None
    if aux in {"has","have","had"} and (not aux_words or aux_words[0]!=aux):return None
    return begin,head.end(),head.start(),head.end()


def _temporal_value(text,pos,question):
    link=_TIME_LINK.match(text,pos)
    if not link or link[0].strip() not in {"in","on","at","during"}:return None
    value=_DATE.match(text,link.end())
    if not value:return None
    end=value.end()
    # Do not report a bound, relative event, or a partially selected range
    # as the actual date. Explicit question type constrains the source value.
    if re.match(r"\s*(?:,\s*)?(?:and|or|to|through|until|\d)\b",text[end:]):return None
    ask,_=_view(question);match=_QUESTION.fullmatch(ask.rstrip("?. "))
    requested=match["ask"] if match else ""
    if requested.startswith(("what year","in what year")):
        years=list(re.finditer(r"(?<!\d)"+_YEAR+r"(?!\d)",value[0]))
        if len(years)!=1:return None
        return value.start()+years[0].start(),value.start()+years[0].end(),value.start(),end
    if requested.startswith(("what date","in what date")) and not re.search(
            rf"(?:{_MONTH}\s+{_DAY}(?!\d)|{_DAY}\s+{_MONTH}|\d{{1,2}}[/-]\d{{1,2}}[/-]|{_YEAR}-\d{{1,2}}-\d{{1,2}})",value[0]):return None
    if requested.startswith(("what time","in what time")) and not re.search(r"(?:\d{1,2}:\d{2}|noon|midnight)",value[0]):return None
    return value.start(),end,pos,end


def _spatial_value(text,pos):
    link=_LOCATION.match(text,pos)
    if not link:return None
    value=text[link.end():]
    if not value or not re.search(r"[a-z]{2,}",value) or _LOCATION_META.match(value) or _DATE.match(value):return None
    # Restrict to a literal simple location phrase. Don't silently discard
    # a competing location, conditional, or event from the same proposition.
    if _CLAUSE_BREAK.search(value) or ';' in value or re.search(r"\b(?:or|but|if|unless)\b",value):return None
    if " and " in value and link[0].strip()!="between":return None
    if len(value.split())>20:return None
    return pos,len(text),pos,len(text)


def _questions(question,family):
    q,_=_view(question);match=_QUESTION.fullmatch(q.rstrip("?. "))
    if not match:return ()
    body=match["body"][_article_end(match["body"]):];words=list(re.finditer(r"\S+",body));opts=[]
    if family=="spatial" and match["aux"] in _BE:opts.append((body,None,"",match["aux"]))
    for word in words[1:]:
        if _WORD.fullmatch(word[0]):
            name=body[:word.start()].rstrip();obj=body[word.end():].strip()
            opts.append((name,word[0],obj,match["aux"]))
            # A literal locative copula expresses the same spatial property
            # as a location-only question, not a different event such as
            # installation, relocation, or construction.
            if family=="spatial" and match["aux"] in _BE and not obj and word[0] in {"located","situated","based"}:
                opts.append((name,None,"",match["aux"]))
    return opts


def _sentences(selected):
    if not selected:return ()
    out=[];lineage=set()
    for part,left,right in selected:
        c=part.citation
        if (part.role!="primary" or part.proof_scope!="claim" or c.start is None or c.end is None
                or c.end-c.start!=len(part.text) or not 0<=left<right<=len(part.text)):return ()
        lineage.add((c.document_id,c.publication_id,c.source_version,c.published_version,c.artifact_sha256,c.page))
        for _,a,b,raw in numbered_source_sentences(part.text,part.source_sentence_ranges):
            if not left<=a<b<=right or not raw.rstrip().endswith((".","!")):continue
            view,mapping=_view(raw);view=view.rstrip(".! ")
            if view:out.append(_Sentence(part,a,b,view,tuple(mapping[:len(view)])))
    return tuple(out) if len(lineage)==1 else ()


def _qualifiers(req,object_span,sentence,prior,subject,predicate,value):
    out=[object_span] if object_span else []
    for word in req.qualifiers:
        needle,_=_view(word);found=[]
        for sent in (sentence,prior):
            if sent is None:continue
            found.extend(sent.span(*m.span()) for m in re.finditer(r"(?<![\w-])"+re.escape(needle)+r"(?![\w-])",sent.view))
        if len(found)!=1:return None
        span=found[0]
        if not any(x.contains(span) for x in (subject,predicate,value,*out)):out.append(span)
    return tuple(out)


def _adjacent(before,after):
    if before.part is after.part:
        return before.end<=after.start and not before.part.text[before.end:after.start].strip()
    a,b=before.part.citation,after.part.citation
    if a.block_id==b.block_id:
        return a.start+before.end==b.start+after.start
    # Distinct committed primary blocks in a server-resolved source group;
    # require the exact touching sentence boundaries, not arbitrary excerpts.
    return before.end==len(before.part.text) and after.start==0


def _derive(req,selected):
    family=family_for_question(req.text)
    if family is None:return ()
    sentences=_sentences(selected);choices={}
    for i,sentence in enumerate(sentences):
        raw=sentence.view
        if _UNPROVEN.search(raw) or _FUTURE.search(raw):continue
        for name,verb,obj,aux in _questions(req.text,family):
            prior=None
            role=_subject(sentence,name)
            if role is not None:
                subject_sentence=sentence;pos=role[1]
            elif i and (pronoun:=_PRONOUN.match(raw)):
                preceding=sentences[i-1]
                # The source group/interval is server-resolved, same committed
                # page lineage. Only the immediately preceding independently
                # explicit, unambiguous referent is eligible.
                role=_subject(preceding,name)
                if (role is None or not _adjacent(preceding,sentence)
                        or _UNPROVEN.search(preceding.view) or _FUTURE.search(preceding.view)
                        or not _unambiguous_antecedent(preceding.view,name)):continue
                prior=subject_sentence=preceding;pos=pronoun.end()
            else:continue
            predicate=_predicate(raw,pos,aux,verb)
            if predicate is None:continue
            p_start,p_end,h_start,h_end=predicate
            pos=_skip_space(raw,p_end);object_span=None
            if obj:
                start=_article_end(raw,pos);target=obj[_article_end(obj):]
                end=_literal_at(raw,start,target)
                if end is None:continue
                object_span=sentence.span(start,end);pos=_skip_space(raw,end)
            result=_temporal_value(raw,pos,req.text) if family=="temporal" else _spatial_value(raw,pos)
            if result is None:continue
            a,b,va,vb=result
            subject=subject_sentence.span(*role)
            relation=sentence.span(p_start,p_end)
            value=sentence.span(a,b)
            qualifiers=_qualifiers(req,object_span,sentence,prior,subject,relation,value)
            if qualifiers is None:continue
            derived=_Derived(family,subject,subject_sentence.span(0,role[1]),relation,
                sentence.span(h_start,h_end),value,sentence.span(va,vb),qualifiers,
                sentence.full(),prior.full() if prior else None)
            choices[derived.key]=derived
    return tuple(choices.values())


def _quote_resolves(quote,allowed,selected):
    if not isinstance(quote,str) or not quote.strip() or len(quote)>512:return False
    needle,_=_quote_view(quote.strip())
    if not needle:return False
    pattern=re.escape(needle)
    if needle[0].isalnum():pattern=r"(?<!\w)"+pattern
    if needle[-1].isalnum():pattern+=r"(?!\w)"
    resolved=[]
    for part,a,b in selected:
        view,offsets=_quote_view(part.text[a:b])
        for match in re.finditer(pattern,view):
            resolved.append((part.citation.citation_id,a+offsets[match.start()][0],a+offsets[match.end()-1][1]))
    return len(resolved)==1 and resolved[0] in {p.identity for p in allowed}


def bind_source_local_proof(req: Requirement, selected, raw: dict, workspace: str | None, *, require_provider_anchors: bool, visible_groups=()):
    """One unique independent relation, optionally cross-checking versioned proposed anchors."""
    if workspace is None:return None,"source_local_workspace_missing"
    choices=_derive(req,selected)
    if len(choices)!=1:return None,"source_local_relation_unproven" if not choices else "source_local_relation_ambiguous"
    chosen=choices[0]
    # The model may select one of several authentic but contradictory local
    # statements. Compare only independently derived values in the already
    # dispatched source windows; never use a ranking as proof of uniqueness.
    chosen_value,_=_view(chosen.value.raw)
    for window in visible_groups:
        if any(_view(other.value.raw)[0]!=chosen_value for other in _derive(req,window)):
            return None,"source_local_relation_conflicting"
    anchor_fields={"proof_version","subject_span","predicate_span","answer_span","qualifier_spans"}
    if require_provider_anchors or anchor_fields.intersection(raw):
        if raw.get("proof_version")!=VERSION:return None,"source_local_proof_version_missing"
        if not (_quote_resolves(raw.get("subject_span"),(chosen.subject,chosen.subject_surface),selected)
                and _quote_resolves(raw.get("predicate_span"),(chosen.predicate,chosen.predicate_head),selected)
                and _quote_resolves(raw.get("answer_span"),(chosen.value,chosen.value_surface),selected)):
            return None,"source_local_anchor_mismatch"
        qualifiers=raw.get("qualifier_spans")
        if (not isinstance(qualifiers,list) or len(qualifiers)!=len(chosen.qualifiers)
                or any(not isinstance(q,str) for q in qualifiers)
                or not all(sum(_quote_resolves(q,(span,),selected) for q in qualifiers)==1 for span in chosen.qualifiers)):
            return None,"source_local_qualifier_anchor_mismatch"
    return (chosen.proof(workspace),chosen.support),None


def validate_source_local_proof(evidence: HydratedEvidence) -> bool:
    """Final delivery fence: every anchor is an exact part of a cited primary."""
    proof=evidence.source_local_proof
    if proof is None:return True
    def lineage(c):return (c.document_id,c.publication_id,c.source_version,c.published_version,c.artifact_sha256,c.page,c.block_id)
    def contains(outer,inner):
        a,b=outer.citation,inner.citation
        return (lineage(a)==lineage(b) and a.start is not None and a.end is not None
                and b.start is not None and b.end is not None and a.start<=b.start<b.end<=a.end
                and outer.text[b.start-a.start:b.end-a.start]==inner.text)
    pairs=[("subject",proof.subject),("predicate",proof.predicate),("value",proof.value),
           ("proposition",proof.proposition),*(("qualifier",q) for q in proof.qualifiers)]
    if proof.antecedent:pairs.append(("antecedent",proof.antecedent))
    for role,anchor in pairs:
        c=anchor.citation
        if (anchor.role!=role or c.start is None or c.end is None or c.end-c.start!=len(anchor.text)
                or sha256(anchor.text.encode()).hexdigest()!=c.passage_sha256
                or sum(contains(p,anchor) for p in evidence.passages if p.role=="primary" and p.proof_scope=="claim")!=1):return False
    return (contains(proof.proposition,proof.predicate) and contains(proof.proposition,proof.value)
            and contains(proof.antecedent or proof.proposition,proof.subject)
            and all(contains(proof.proposition,q) or bool(proof.antecedent and contains(proof.antecedent,q)) for q in proof.qualifiers))
