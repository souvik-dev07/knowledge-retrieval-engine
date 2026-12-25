"""Conservative conceptual, procedural, and causal source support."""

from __future__ import annotations

import re

from .support_text import (
    _BACKWARD_CAUSAL_RE,
    _CAUSAL_FILLER,
    _CROSS_REF_RE,
    _FORWARD_CAUSAL_RE,
    _META_DISCUSSION_RE,
    _NEG_EXISTENTIAL_RE,
    _NL_STOP,
    _noun_phrase,
    _sentence_spans,
    _stem_match,
    _subspan_passage,
    literal_present,
    normalized,
)

def _non_circular_causal_explanation(
    sent: str,
    req_terms: tuple[str, ...],
    *,
    effect_terms: tuple[str, ...] = (),
) -> bool:
    """Verify causal direction (cause vs consequence), effect-predicate match, and reject circular restatements."""
    if re.match(r"^\s*(?:when|if|whenever|after|before|while|during)\b[^,]+,", sent, re.I):
        if not re.search(r"\b(?:because(?:\s+of)?|due\s+to|caused\s+by|results?\s+from|triggered\s+by|arises?\s+from)\b", sent, re.I):
            return False
    m_back = _BACKWARD_CAUSAL_RE.search(sent)
    m_fwd = _FORWARD_CAUSAL_RE.search(sent)
    if m_back:
        effect_part = sent[:m_back.start()]
        cause_part = sent[m_back.end():]
    elif m_fwd:
        cause_part = sent[:m_fwd.start()]
        effect_part = sent[m_fwd.end():]
    else:
        return False

    effect_low = normalized(effect_part)
    if effect_terms and not all(_stem_match(t, effect_low) for t in effect_terms):
        return False
    effect_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", effect_low)}
    cause_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", normalized(cause_part))}
    novel_cause = cause_tokens - effect_tokens - set(req_terms) - _NL_STOP - _CAUSAL_FILLER
    return len(novel_cause) >= 2

_PROCESS_VERBS = {
    "generated":"generat", "produced":"produc", "derived":"deriv", "computed":"comput",
    "calculated":"calculat", "created":"creat", "constructed":"construct",
    "determined":"determin", "obtained":"obtain", "assembled":"assembl",
}

_PROCESS_QUESTION = re.compile(r"^how (?:is|are) (.+?) ("+"|".join(_PROCESS_VERBS)+r")(?: in (.+?))?\??$",re.I)

def _explicit_process_passage(req,part,candidate,workspace_id):
    question=_PROCESS_QUESTION.fullmatch(req.text.strip())
    if not question:
        return None
    subject=_noun_phrase(question[1])
    stem=_PROCESS_VERBS[question[2].casefold()]
    qualifier=_noun_phrase(question[3]) if question[3] else None
    heading=" ".join(candidate.section_path)+" "+" ".join(p.text for p in candidate.passages if p.role=="parent_section")
    subject_pat=rf"(?:the |a |an )?{re.escape(subject)}"
    for a,b,sentence in _sentence_spans(part.text):
        low=normalized(sentence).rstrip(".")
        if qualifier and not (literal_present(qualifier,low) or literal_present(qualifier,heading)):
            continue
        if _META_DISCUSSION_RE.search(low) or _NEG_EXISTENTIAL_RE.search(low):
            continue
        # Passive source assertion, or active input-to-output mechanism.
        passive=re.fullmatch(rf"{subject_pat}\s+(?:is|are)\s+{stem}[a-z]*\s+(?:by|using|from)\s+(.+)",low)
        active=re.fullmatch(rf"(.+?)\s+{stem}[a-z]*\s+{subject_pat}\s+as output(?:,.*)?",low)
        mechanism=(passive[1] if passive else active[1] if active else "")
        novel=set(re.findall(r"[a-z0-9]{3,}",mechanism))-set(req.terms)-_NL_STOP
        if len(novel)>=2 and not _CROSS_REF_RE.search(mechanism):
            return _subspan_passage(part,a,b,"primary",workspace_id)
    return None

_PURPOSE_QUESTION=re.compile(r"^what(?: does (?P<authority>.+?) say)? is (?:the )?purpose of (?:the )?(?P<focus>.+?)(?: in (?P<domain>.+?))?\??$",re.I)

_CONCEPT_HOW=re.compile(r"^how does (?:the )?(?P<focus>.+?) (?P<verb>allow|enable|help|support|ensure) (?P<effect>.+?)\??$",re.I)

def definition_focus(req):
    match=_PURPOSE_QUESTION.fullmatch(req.text.strip()) or _CONCEPT_HOW.fullmatch(req.text.strip())
    return _noun_phrase(match["focus"]) if match else None

def _labelled_definition(req,text,candidate):
    focus=definition_focus(req)
    if not focus or not re.match(rf"^\s*{re.escape(focus)}\s*[.:]\s+",text,re.I):
        return False
    context=" ".join(candidate.section_path)+" "+" ".join(p.text for p in candidate.passages if p.role=="parent_section")
    match=_PURPOSE_QUESTION.fullmatch(req.text.strip())
    if match:
        if any(value and not (literal_present(value,text) or literal_present(value,context))
               for value in (match["authority"],match["domain"])):
            return False
    body=re.sub(rf"^\s*{re.escape(focus)}\s*[.:]\s+","",text,count=1,flags=re.I)
    novel=set(re.findall(r"[a-z0-9]{3,}",normalized(body)))-set(req.terms)-_NL_STOP
    if len(novel)<4 or _META_DISCUSSION_RE.search(body):
        return False
    if match:
        return bool(re.search(r"\b(?:by|to|providing|enables?|allows?|helps?)\s+\w+",body,re.I))
    # The source must explicitly name an action and purpose. This guard is
    # necessary but not sufficient for a paraphrase: the semantic verdict
    # must independently support the requested direction.
    effect=_CONCEPT_HOW.fullmatch(req.text.strip())["effect"]
    target_terms=[w for w in re.findall(r"[a-z]{3,}",effect.casefold()) if w not in _NL_STOP]
    relation=re.search(r"\b(?:can be|may be|is|are|uses?|employs?)\s+(.+?)\s+to\s+([^.;]+)",body,re.I|re.S)
    if not relation or not target_terms or not _stem_match(target_terms[-1],normalized(relation[2])):
        return False
    for positive,negative in (("increase","decrease"),("reduce","increase"),("prevent","enable")):
        if _stem_match(positive,normalized(effect)) and _stem_match(negative,normalized(relation[2])):
            return False
    return len(set(re.findall(r"[a-z]{3,}",normalized(relation[1])))-set(req.terms)-_NL_STOP)>=2

def _instrumental_explanation(req,text,entity):
    """Bind each explicitly requested effect to a noncircular mechanism."""
    if not entity or not re.match(r"^how (?:does|do|can)\b",req.text.strip(),re.I) or not literal_present(entity,req.text):
        return False
    from .planner import extract_terms
    rest=re.sub(rf"^how (?:does|do|can)\s+{re.escape(entity)}\s+","",req.text.strip(),count=1,flags=re.I)
    if rest==req.text.strip():
        return False
    wanted=[]
    for clause in re.split(r"\s+and\s+",rest,flags=re.I):
        terms={t for t in extract_terms(clause) if len(t)>=3 and t not in _NL_STOP
               and t not in {"achieve","achieves","accomplish"}}
        if len(terms)<2:
            return False
        wanted.append(terms)
    introductions=[]
    for _,_,sentence in _sentence_spans(text):
        if introduction:=re.match(r"^\s*we\s+(?:introduce|present|propose|develop)\s+(.+)",sentence,re.I):
            introductions.append(introduction[1])
        action=re.match(r"^\s*(.+?)\s+(?:uses?|utilizes?|leverages?|employs?|applies?|adopts?|relies on)\s+(.+)$",sentence,re.I)
        if not action:
            continue
        subject,body=action.groups()
        explicit=literal_present(entity,subject) or (
            re.fullmatch(r"our (?:model|system|algorithm|method|approach|framework)",subject,re.I)
            and len(introductions)==1 and re.match(rf"^{re.escape(entity)}(?=\W|$)",introductions[0],re.I))
        if not explicit:
            continue
        pairs=[]
        # Split explicit coordinated mechanisms only where both parts
        # introduce their own purpose, not a bare conjunction within a label.
        segments=re.split(r",\s*(?:coupled with|along with|and)\s+|\s+and\s+(?=[^,;]+?\s+(?:to|for)\s+)",body,flags=re.I)
        for segment in segments:
            pair=re.fullmatch(r"(.+?)\s+(?:to|for)\s+(.+)",segment,re.S|re.I)
            if pair is None:
                pairs=[];break
            means,effect=pair.groups()
            novel=set(re.findall(r"[a-z0-9]{3,}",normalized(means)))-set(req.terms)-_NL_STOP
            if len(novel)<2:
                pairs=[];break
            pairs.append(normalized(effect))
        if pairs and all(any(all(_stem_match(t,effect) for t in terms) for effect in pairs) for terms in wanted):
            return True
    return False

def _instrumental_subject(req):
    match=re.match(r"^how (?:does|do|can) (.+?) (?:achieve|allow|enable|handle|bound|limit|prevent|avoid|reduce|increase|improve|support|ensure|help)\b",
                   req.text.strip(),re.I)
    return match[1] if match else None

_DIRECT_DEFINITION=re.compile(r"^what is (?:the |a |an )?(.+?)(?: according to (.+?))?\??$",re.I)

def _direct_label_definition(req,part,candidate):
    query=_DIRECT_DEFINITION.fullmatch(req.text.strip())
    if not query or req.intent!="definition":
        return False
    subject,authority=query.groups()
    # A source attribution is proved against committed section metadata or
    # the same span, not inferred from a model's response.
    if authority and not any(literal_present(authority,t) for t in [part.text,*candidate.section_path]
                             +[p.text for p in candidate.passages if p.role=="parent_section"]):
        return False
    label=_noun_phrase(subject)
    match=re.match(rf"^\s*{re.escape(label)}\s*[.:]\s+(.+)",part.text,re.I|re.S)
    if not match:
        return False
    body=match[1]
    if _META_DISCUSSION_RE.search(body) or _CROSS_REF_RE.fullmatch(body.strip().rstrip(".")):
        return False
    # An explicit definitional relation must provide new substantive text.
    return bool(re.search(r"\b(?:is|are|refers? to|consists? of|comprises?|represents?)\b",body,re.I)
                and len(set(re.findall(r"[a-z]{3,}",normalized(body)))-set(req.terms)-_NL_STOP)>=4)

def _explicit_gerund_mechanism(req,sentence: str) -> bool:
    """Bind a described action to the exact queried causal effect.

    A gerund action phrase introduces the mechanism; a bare restatement
    with a time/location qualifier does not. This is intentionally narrow.
    """
    verbs={"prevent":"prevents?","reduce":"reduces?","limit":"limits?","avoid":"avoids?",
           "enable":"enables?","improve":"improves?","increase":"increases?","decrease":"decreases?"}
    m=re.fullmatch(r"how (?:does|do) (.+?) ("+"|".join(verbs)+r") (.+?)\??",req.text.strip(),re.I)
    if not m:return False
    subject,verb,effect=m.groups()
    subject=_noun_phrase(subject)
    relation=re.fullmatch(r"\s*([A-Za-z]+ing\s+.+?)\s+"+verbs[verb.casefold()]+r"\s+(.+?)\.?",sentence,re.I|re.S)
    if not relation:return False
    means,actual_effect=relation.groups()
    if not literal_present(subject,means) or normalized(effect.rstrip("?"))!=normalized(actual_effect.rstrip(".")):
        return False
    if _NEG_EXISTENTIAL_RE.search(means) or _CROSS_REF_RE.search(means) or _META_DISCUSSION_RE.search(means):
        return False
    novel=set(re.findall(r"[a-z0-9]{3,}",normalized(means)))-set(req.terms)-_NL_STOP
    return len(novel)>=2
