"""Explicit cardinality, anaphoric policies, encodings and precedence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256

from .support_text import (
    _NEG_EXISTENTIAL_RE,
    _NEG_WORDS,
    _NL_STOP,
    _entity_present,
    _noun_phrase,
    _qualifier_present,
    _sentence_spans,
    _stem_match,
    _subspan_passage,
    literal_present,
    normalized,
)

_CARDINAL = r"(?:[0-9]+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"

_COUNT_QUESTION = re.compile(r"^how many (.+?) does (.+?) have\??$",re.I)

_COUNT_DECL = re.compile(r"^(.+?)\s+(?:is composed of|are composed of|consists? of|comprises?|has|have)\s+(.+)$",re.I)

def cardinality_request(req):
    """Recognize exactly the existing explicit possession/count grammar."""
    question=_COUNT_QUESTION.fullmatch(req.text.strip())
    if question is None:
        return None
    item,subject=map(_noun_phrase,question.groups())
    return item,subject


_COUNT_WORDS=("zero","one","two","three","four","five","six","seven","eight","nine","ten",
              "eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen","twenty")


def _count_value(raw):
    if raw.casefold() in _COUNT_WORDS:
        return _COUNT_WORDS.index(raw.casefold())
    try:
        return int(raw)
    except (ValueError,OverflowError):
        return None


def _count_declaration(req,sentence):
    spec=cardinality_request(req)
    if not spec or not all(spec) or req.planning_reason or req.value_slots:
        return ()
    item,subject=spec
    match=_COUNT_DECL.fullmatch(sentence.rstrip("."))
    if match is None or _noun_phrase(match[1])!=subject:
        return ()
    # Exact subject/item grammar binds all explicit query qualifiers to the
    # same declaration, not a neighboring statement or heading.
    if not all(literal_present(e,subject+" "+item) for e in req.entity_constraints):
        return ()
    if not all(literal_present(q,subject+" "+item) for q in req.qualifiers):
        return ()
    # A coordinated list is part of this controlled declaration only if
    # every field is itself an explicit count and noun phrase. Do not
    # silently ignore a tail expressing another event or a condition.
    matches=[]
    for field in re.split(r",\s*|\s+and\s+",match[2]):
        field=field.strip()
        if field.casefold().startswith("and "):
            field=field[4:].strip()
        count=re.fullmatch(rf"({_CARDINAL})\s+(.+)",field,re.I)
        if count is None:
            return ()
        value=_count_value(count[1])
        noun=_noun_phrase(count[2])
        if value is None or not noun:
            return ()
        # A separate complete requested item may itself contain a qualifier.
        # An unrequested list field must be a plain noun phrase, not a
        # conditional, relative clause, denial, or source discussion.
        if noun!=item:
            words={word.strip(".,;:!?()") for word in noun.split()}
            if (words.intersection(("if","unless","whether","when","while","because","although",
                                    "that","which","who","where","or","but","according","pending"))
                    or _NEG_EXISTENTIAL_RE.search(noun) or _POLICY_MODAL_RE.search(noun)
                    or any(mark in noun for mark in (";",":","?","!"))):
                return ()
        else:
            matches.append(value)
    return tuple(matches)


def cardinality_text_values(req,text):
    """Pure controlled grammar result for diagnostic/direct relation callers."""
    return tuple(value for _,_,sent in _sentence_spans(text)
                 for value in _count_declaration(req,sent))


@dataclass(frozen=True)
class CardinalityObservation:
    part: object
    start: int
    end: int
    value: int
    occurrence: int

    @property
    def key(self):
        c=self.part.citation
        return (c.document_id,c.publication_id,c.source_version,c.published_version,c.artifact_sha256,
                c.page,c.block_id,c.start+self.start,c.start+self.end,self.occurrence)

    def passage(self,workspace_id):
        return _subspan_passage(self.part,self.start,self.end,"primary",workspace_id)


def _physical_count_windows(part,left=0,right=None):
    c=part.citation
    right=len(part.text) if right is None else right
    if (part.role!="primary" or part.proof_scope!="claim" or c.start is None or c.end is None
            or c.end-c.start!=len(part.text) or c.passage_sha256!=sha256(part.text.encode()).hexdigest()
            or not 0<=left<right<=len(part.text)):
        return ()
    ranges=part.source_sentence_ranges
    if ranges is None:
        spans=_sentence_spans(part.text)
    else:
        spans=[];previous=0
        for start,end in ranges:
            if not previous<=start<end<=len(part.text) or not part.text[start:end].strip():
                return ()
            spans.append((start,end,part.text[start:end]));previous=end
    return tuple((start,end,sent) for start,end,sent in spans if left<=start<end<=right)


def cardinality_observations(req,part,left=0,right=None):
    return tuple(CardinalityObservation(part,start,end,value,i)
                 for start,end,sent in _physical_count_windows(part,left,right)
                 for i,value in enumerate(_count_declaration(req,sent)))


def _candidate_lineage(candidate):
    primary=tuple(p for p in candidate.passages if p.role=="primary" and p.proof_scope=="claim")
    identities={(p.citation.document_id,p.citation.publication_id,p.citation.source_version,
                 p.citation.published_version,p.citation.artifact_sha256) for p in primary}
    if (not primary or len(identities)!=1
            or any(p.citation.document_id!=candidate.document_id or p.citation not in candidate.citations
                   or p.citation.start is None or p.citation.end is None
                   or p.citation.end-p.citation.start!=len(p.text)
                   or p.citation.passage_sha256!=sha256(p.text.encode()).hexdigest() for p in primary)):
        return None
    return next(iter(identities))


def cardinality_pool(req,candidates):
    """Collect only source-bound already-hydrated count observations.

    Candidate evidence is scoped by the caller's pinned authorized retrieval.
    A conflicting publication for a document cannot establish uniqueness.
    No additional corpus search or provider invocation occurs here.
    """
    observed={};lineages={}
    for ev in candidates:
        if ev.requirement_id!=req.id or ev.evidence_type!="narrative":
            continue
        lineage=_candidate_lineage(ev)
        if lineage is None:
            # A primary with invalid document/publication lineage cannot
            # be used to establish count authority.
            if any(p.role=="primary" and p.proof_scope=="claim" for p in ev.passages):
                return (),"cardinality_source_lineage_mismatch"
            continue
        if ev.document_id in lineages and lineages[ev.document_id]!=lineage:
            return (),"cardinality_source_lineage_mismatch"
        lineages[ev.document_id]=lineage
        for part in ev.passages:
            for proof in cardinality_observations(req,part):
                observed.setdefault(proof.key,(proof,ev))
    return tuple(observed.values()),None


def bind_cardinality(req,candidate,workspace_id,*,selected=None,visible=()):
    """One exact selected count proposition, shared by both proof routes."""
    if req.planning_reason or req.value_slots:
        return None,"cardinality_relation_unproven"
    if candidate.requirement_id!=req.id or candidate.evidence_type!="narrative" or _candidate_lineage(candidate) is None:
        return None,"cardinality_source_lineage_mismatch"
    # In grouped transport the server can restrict sentence ranges of a
    # passage without changing its underlying canonical text/citation.
    selected=tuple((p,0,len(p.text)) for p in candidate.passages) if selected is None else tuple(selected)
    originals={(p.citation.citation_id,p.text):p for p in candidate.passages
               if p.role=="primary" and p.proof_scope=="claim"}
    observations={}
    for part,left,right in selected:
        if part.role!="primary" or part.proof_scope!="claim":
            continue
        original=originals.get((part.citation.citation_id,part.text))
        if original is None or original.citation!=part.citation:
            return None,"cardinality_source_lineage_mismatch"
        for proof in cardinality_observations(req,original,left,right):
            observations.setdefault(proof.key,proof)
    if len(observations)!=1:
        return None,"cardinality_relation_unproven" if not observations else "cardinality_relation_ambiguous"
    chosen=next(iter(observations.values()))
    pool,reason=cardinality_pool(req,(candidate,*visible))
    if reason:
        return None,reason
    if any(proof.value!=chosen.value for proof,_ in pool):
        return None,"cardinality_relation_conflicting"
    if workspace_id is None and (chosen.start!=0 or chosen.end!=len(chosen.part.text)):
        return None,"cardinality_workspace_missing"
    proof_part=chosen.passage(workspace_id)
    return candidate.model_copy(update={"text":proof_part.text,
        "pages":(proof_part.citation.page,) if proof_part.citation.page is not None else (),
        "citations":(proof_part.citation,),"passages":(proof_part,),
        "hydrated_from":("canonical_hit",),"source_local_proof":None}),None


def _cardinality_passage(req, part, workspace_id):
    """Compatibility entry point using the same source-count authority."""
    proofs=cardinality_observations(req,part)
    if len(proofs)!=1 or (workspace_id is None and (proofs[0].start!=0 or proofs[0].end!=len(part.text))):
        return None
    return proofs[0].passage(workspace_id)


_ANAPHORIC_ROLE_RE = re.compile(r"^\s*(?:this|that)\s+([a-z][a-z-]{2,})\b", re.I)

_POLICY_MODAL_RE = re.compile(r"\b(?:must|shall|should|may|cannot|required|prohibited)\b", re.I)

_POLAR_QUESTION_RE = re.compile(r"^(?:can|may|must|is|are|does|do|should|could|would)\b", re.I)

def _bound_anaphoric_policy(req, candidate, part, workspace_id):
    """Bind a named role to an adjacent source policy, not a free-floating pronoun."""
    if req.intent not in {"lookup", "definition", "list"}:
        return None
    spans = _sentence_spans(part.text)
    for index, (start, end, sentence) in enumerate(spans):
        anaphor = _ANAPHORIC_ROLE_RE.match(sentence)
        if not anaphor or not _POLICY_MODAL_RE.search(sentence):
            continue
        role = anaphor[1].casefold()
        if role not in req.terms:
            continue
        same_part = index > 0
        antecedent_part = part
        if same_part:
            prior_spans = [spans[index - 1]]
        elif req.section_hint:
            # Cross-block binding is only allowed in an explicitly pinned section,
            # between real primary line spans with no substantial source gap.
            primaries = [p for p in candidate.passages if p.role == "primary"]
            part_index = primaries.index(part)
            if part_index == 0:
                continue
            antecedent_part = primaries[part_index - 1]
            a, b = antecedent_part.citation, part.citation
            if (a.document_id, a.publication_id, a.source_version, a.published_version, a.artifact_sha256, a.page) != (
                    b.document_id, b.publication_id, b.source_version, b.published_version, b.artifact_sha256, b.page):
                continue
            if a.line_end is None or b.line_start is None or not 0 < b.line_start - a.line_end <= 2:
                continue
            prior_spans = _sentence_spans(antecedent_part.text)
        else:
            continue
        named = re.compile(rf'["“]([^"”]{{1,80}})["”]\s+{re.escape(role)}\b', re.I)
        choices = [(a, b, label[1]) for a, b, prior in prior_spans for label in named.finditer(prior)]
        if len(choices) != 1:
            continue
        a, b, label = choices[0]
        polar = bool(_POLAR_QUESTION_RE.match(req.text.strip()))
        if polar and not literal_present(label, req.text):
            continue
        text_low = normalized(sentence)
        label_terms = set(re.findall(r"[a-z0-9_-]+", label.casefold()))
        required = {term for term in req.terms if len(term) >= 3 and term not in _NL_STOP and term not in label_terms}
        if len(required) < 2 or not all(_stem_match(term, text_low) for term in required):
            continue
        if any(not _entity_present(e.casefold(), normalized(label + " " + sentence)) for e in req.entity_constraints):
            continue
        if any(not _qualifier_present(q, text_low) for q in req.qualifiers):
            continue
        negative = bool(_NEG_EXISTENTIAL_RE.search(text_low))
        if not polar and negative != any(term in _NEG_WORDS for term in req.terms):
            continue
        if same_part:
            return (), _subspan_passage(part, a, end, "primary", workspace_id)
        return (
            (_subspan_passage(antecedent_part, a, b, "primary", workspace_id),),
            _subspan_passage(part, start, end, "primary", workspace_id),
        )
    return None

_ENCODING_QUESTION=re.compile(r"^(?:what|which) (?:character |text )?encoding (?:is required|must be used)\??$",re.I)

_PRIORITY_QUESTION=re.compile(
    r"^if (.+?) (?:appears|exists|is present|occurs) (?:at|in) (?:the )?(.+?) and (?:at|in) (?:the )?(.+?),\s*"
    r"which (?:takes precedence|has priority|must be used)\??$",re.I)

def _mandatory_encoding(req,part,workspace_id):
    if not (_ENCODING_QUESTION.fullmatch(req.text.strip()) and (req.section_hint or req.document_hints)):
        return None
    for a,b,sentence in _sentence_spans(part.text):
        text=normalized(sentence)
        matches=re.findall(r"\bmust\s+(?:be encoded (?:using|in)|use)\s+([a-z0-9][a-z0-9_-]*(?:\s+encoding)?)\b",text)
        if len(matches)!=1 or re.search(r"\bmust not\b|\bencoded\s+(?:using|in)\s+[^.;]+\s+or\s+",text):
            continue
        if not re.search(r"[a-z]",matches[0]):
            continue
        return _subspan_passage(part,a,b,"primary",workspace_id)
    return None

def _location_present(label,text):
    name=_noun_phrase(label)
    # Root/top-level are equivalent only when the source explicitly names a path.
    if name in {"root","root path","root directory"}:
        return bool(re.search(r"\b(?:root|top-level)\s+(?:path|directory)\b",normalized(text)))
    label_words=re.findall(r"[a-z0-9-]+",name)
    body=normalized(text).replace("/"," ").replace("."," ")
    return bool(label_words and all(literal_present(w,body) for w in label_words))

def _conditional_priority(req,part,workspace_id):
    match=_PRIORITY_QUESTION.fullmatch(req.text.strip())
    if not match:
        return None
    subject,one,two=match.groups()
    spans=_sentence_spans(part.text)
    pattern=re.compile(r'^if (?:a |an |the )?["“]?'+re.escape(subject.strip('"“”'))+
        r'["”]?(?: file)? is present in both (?:locations|paths),\s+the one (?:in|at) (.+?) must be used\.?$',re.I)
    for i,(a,b,sentence) in enumerate(spans):
        if i==0:
            continue
        selected=pattern.fullmatch(" ".join(sentence.split()))
        if selected is None:
            continue
        prior=spans[i-1]
        if not literal_present(subject.strip('"“”'),prior[2]) or not _location_present(one,prior[2]) or not _location_present(two,prior[2]):
            continue
        if _location_present(one,selected[1]) == _location_present(two,selected[1]):
            continue
        return _subspan_passage(part,prior[0],b,"primary",workspace_id)
    return None
