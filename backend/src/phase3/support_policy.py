"""Explicit cardinality, anaphoric policies, encodings and precedence."""

from __future__ import annotations

import re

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

def _cardinality_passage(req, part, workspace_id):
    question=_COUNT_QUESTION.fullmatch(req.text.strip())
    if question is None:
        return None
    item,subject=map(_noun_phrase,question.groups())
    if not item or not subject:
        return None
    for start,end,sentence in _sentence_spans(part.text):
        match=_COUNT_DECL.fullmatch(sentence.rstrip("."))
        if match is None or _noun_phrase(match[1])!=subject:
            continue
        # Only explicit exact cardinality, not a count of incomplete examples.
        # A coordinated list can enumerate different quantities without sharing them.
        matches=[]
        for field in re.split(r",\s*|\s+and\s+",match[2]):
            field=field.strip()
            count=re.fullmatch(rf"({_CARDINAL})\s+(.+)",field,re.I)
            if count and _noun_phrase(count[2])==item:
                matches.append(count[1])
        if len(matches)==1:
            return _subspan_passage(part,start,end,"primary",workspace_id)
    return None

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
