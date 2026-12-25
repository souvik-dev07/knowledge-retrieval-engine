"""Conservative source relation checks for explicit factual questions.

The model's proposed entity may identify the question subject, but never
constitutes evidence. Verify literal argument order and a bound answer value
in a source statement. Ambiguous forms remain unsupported, not guessed.
"""
from __future__ import annotations

import re

from .contracts import Requirement
from .support_facts import _requested_metric
from .support_text import (
    _NL_STOP, _entity_present, _qualifier_present, _sentence_spans, _stem_match,
    literal_present, normalized,
)


_QUESTION = re.compile(
    r"^(?P<ask>when|where|(?:in\s+)?what\s+(?:year|date|time)|"
    r"what(?:\s+[\w-]+){0,5}?|who|which(?:\s+[\w-]+){1,5}?)\s+"
    r"(?P<aux>did|does|do|is|are|was|were|has|have|had)\s+(?P<body>.+)$",
    re.I,
)
_WHO_SUBJECT = re.compile(r"^who\s+(?P<verb>[a-z]+)\s+(?P<object>.+)$", re.I)
_BE = {"is", "are", "was", "were"}
_AUX = re.compile(r"^(?:(?:is|are|was|were|has|have|had|been|being|be|did|does|do)\s+)+", re.I)
_UNPROVEN = re.compile(r"\b(?:not|never|cannot|might|could|would|planned|proposed|expected|scheduled)\b"
                       r"|(?<!in )(?<!on )(?<!during )\bmay\s+(?!\d)|n't\b", re.I)
_RELATIVE = re.compile(r"^(?:it|they)\s+", re.I)
_LOC = re.compile(r"^(?:in|at|on|inside|outside|above|below|under|beside|near|behind|between|next to|across from)\s+(?P<value>[^.;]+)", re.I)
_DATE = re.compile(
    r"(?:\b(?:1\d{3}|2\d{3})\b|\b(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december|monday|tuesday|wednesday|thursday|friday|saturday|"
    r"sunday|noon|midnight)\b|\b\d{1,2}[:/]\d{1,2}\b|\b\d{1,2}\s*(?:am|pm)\b)", re.I,
)
_DURATION = re.compile(r"^(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days?|weeks?|months?|years?|hours?|minutes?)\s+(?:later|after|before)\b", re.I)
_TIME = re.compile(r"^(?:in|on|at|since|during|by|from|between)\s+(?P<value>[^.;]+)", re.I)
_NUMBER = r"(?:[-+]?\d+(?:[.,]\d+)*|zero|one|two|three|four|five|six|seven|eight|nine|ten)"
_METRIC_LABEL = re.compile(r"\b(?:score|percentage|percent|median|average|count|total)\b", re.I)


def _strip_article(text: str) -> str:
    return re.sub(r"^(?:the|an|a)\s+", "", text.strip())


def _literal_start(text: str, phrase: str) -> str | None:
    """A whole phrase at the beginning, never a substring or object match."""
    match = re.match(re.escape(phrase) + r"(?![\w-])", text)
    if match is None:
        return None
    return text[match.end():].lstrip()


def _verb_matches(requested: str, observed: str) -> bool:
    """Regular English inflection, not a topic match or synonym table."""
    if observed == requested:
        return True
    forms = {requested + s for s in ("s", "es", "ed", "ing")}
    if requested.endswith("e"):
        forms.update({requested + "d", requested[:-1] + "ing"})
    if requested.endswith("y"):
        forms.update({requested[:-1] + "ies", requested[:-1] + "ied"})
    if len(requested) > 2 and requested[-1] not in "aeiou" and requested[-2] in "aeiou":
        forms.update({requested + requested[-1] + s for s in ("ed", "ing")})
    return observed in forms


def _predicate_tail(text: str, verb: str) -> str | None:
    rest = _AUX.sub("", text, count=1)
    # One ordinary adverb may qualify the verb; it cannot be a different action.
    rest = re.sub(r"^[a-z]+ly\s+", "", rest, count=1)
    matched = re.match(r"(?P<word>[a-z]+)(?![\w-])", rest)
    if not matched or not _verb_matches(verb, matched["word"]):
        return None
    return rest[matched.end():].lstrip()


def _time_value(tail: str) -> bool:
    if _DURATION.match(tail):
        return True
    if not (match := _TIME.match(tail)):
        return False
    # The date must start the temporal modifier, not be an incidental date
    # of an unrelated nested event farther down the paragraph.
    value = match["value"].lstrip()
    return bool(_DATE.match(value) or re.match(r"^(?:the )?(?:spring|summer|autumn|fall|winter) of\s+[12]\d{3}\b", value))


def _location_value(tail: str) -> bool:
    match = _LOC.match(tail)
    if not match:
        return False
    value = match["value"].strip()
    return bool(value and not _DATE.match(value)
                and re.search(r"[a-z]{2,}", value)
                and not re.match(r"^(?:this|that|the)\s+(?:section|chapter|document|table|figure)\b", value))


def _subject_statement(sentence: str, subject: str) -> str | None:
    return _literal_start(_strip_article(sentence), subject)


def _unambiguous_antecedent(sentence: str, subject: str) -> bool:
    rest = _subject_statement(sentence, subject)
    return bool(rest and not re.search(r"\b(?:and|or|another|the|a|an|he|she|it|they)\b", rest))


def _explicit_wh(req: Requirement, evidence: str, claimed_entity: str) -> bool | None:
    q = normalized(req.text).rstrip("?. ")
    match = _QUESTION.fullmatch(q)
    if match is None:
        # Active subject question: require a source actor on the correct side
        # of the requested verb and an exact object (no reversed relation).
        who = _WHO_SUBJECT.fullmatch(q)
        if not who or who["verb"] in _BE | {"did", "does", "do", "has", "have", "had"}:
            return None
        target = _strip_article(who["object"])
        for _, _, raw in _sentence_spans(evidence):
            sentence = normalized(raw).rstrip(".!? ")
            if _UNPROVEN.search(sentence):
                continue
            if (passive := _subject_statement(sentence, target)) is not None and _AUX.match(passive):
                rest = _predicate_tail(passive, who["verb"])
                if rest is not None and re.match(r"^by\s+\S", rest):
                    actor = _strip_article(rest[3:].strip())
                    if actor and not re.match(r"^(?:it|they|he|she|who)\b", actor):
                        return True
            for verb in re.finditer(r"\b[a-z]+\b", sentence):
                if not _verb_matches(who["verb"], verb[0]):
                    continue
                actor = _strip_article(sentence[:verb.start()].strip())
                obj = _strip_article(sentence[verb.end():].strip())
                if (actor and len(actor.split()) <= 6 and not _AUX.search(actor)
                        and not re.search(r"\b(?:it|they|he|she|who)\b", actor)
                        and _literal_start(obj, target) is not None):
                    return True
        return False

    ask, aux = match["ask"], match["aux"]
    temporal = ask.startswith("when") or ask.startswith(("what year", "what date", "what time", "in what"))
    spatial = ask == "where"
    active_object = aux in {"did", "does", "do"} and not temporal and not spatial
    if not (temporal or spatial or active_object):
        return None
    subject = _strip_article(normalized(claimed_entity))
    question_body = _strip_article(match["body"])
    # A provider-proposed argument is only eligible if literally attached
    # to the query's subject slot; it cannot substitute a different subject.
    if not subject:
        return False
    requested = _literal_start(question_body, subject)
    if requested is None or (not requested and not (spatial and aux in _BE)):
        return False
    req_verb, _, req_object = requested.partition(" ")
    if (temporal or active_object) and not req_verb:
        return False
    sentences = [normalized(raw).rstrip(".!? ") for _, _, raw in _sentence_spans(evidence)]
    successes = []
    for idx, sentence in enumerate(sentences):
        if _UNPROVEN.search(sentence):
            continue
        rest = _subject_statement(sentence, subject)
        # Allow an immediately adjacent explicit referent in the same selected
        # source packet, not a subject borrowed from a heading or another document.
        if rest is None and idx > 0 and _unambiguous_antecedent(sentences[idx - 1], subject):
            if pronoun := _RELATIVE.match(sentence):
                rest = sentence[pronoun.end():]
        if rest is None:
            continue
        if req_verb:
            tail = _predicate_tail(rest, req_verb)
            if tail is None:
                continue
        else:
            if not _AUX.match(rest):
                continue
            tail = _AUX.sub("", rest, count=1)
            tail = re.sub(r"^(?:located|situated|based)\s+", "", tail, count=1)
        if req_object:
            # Preserve the independently specified object/qualifier.
            # A location/date elsewhere in the source cannot satisfy it.
            tail = _literal_start(_strip_article(tail), _strip_article(req_object))
            if tail is None:
                continue
        if temporal:
            ok = _time_value(tail)
        elif spatial:
            ok = _location_value(tail)
        else:
            ok = bool(tail and re.search(r"[\w]", tail)
                      and not re.match(r"^(?:in|on|at|after|before|during|because|when|if|to)\b", tail))
            answer_type = ask.partition(" ")[2]
            if answer_type and not literal_present(answer_type, tail):
                ok = False
        if ok:
            successes.append(sentence)
    return len(set(successes)) == 1


def _numeric_binding(req: Requirement, evidence: str) -> bool | None:
    if req.intent != "numeric":
        return None
    metric = _requested_metric(req)
    if metric is None and (match := _METRIC_LABEL.search(req.text)):
        metric = match[0].casefold()
    quantity = re.match(r"^how many\s+(.+?)(?:\s+(?:do|does|did|is|are|was|were|can|must|should|have|has)\b|\?|$)",
                        normalized(req.text), re.I)
    if not metric and not quantity:
        return None
    # Preserve the full requested possessive/attribute label when explicit.
    # "Valve pressure level" cannot bind a different subject's numeric level
    # merely because both subjects occur in the same sentence.
    metric_labels = [metric] if metric else []
    if metric:
        label = re.sub(r"^what\s+(?:is|are|was|were)\s+(?:the\s+)?", "", normalized(req.text)).rstrip("?. ")
        if label.endswith(" " + metric):
            metric_labels = [label]
        elif (of := re.fullmatch(r"(.+?)\s+of\s+(?:the\s+)?(.+)", label)) and of[1].endswith(metric):
            metric_labels = [label, of[2] + " " + of[1]]
    requested = [t for t in req.terms if len(t) >= 3 and t not in _NL_STOP
                 and t not in {"many", "much", "number", "allowed", "permitted"}]
    for _, _, sentence in _sentence_spans(evidence):
        low = normalized(sentence)
        if _UNPROVEN.search(low) or any(not _stem_match(t, low) for t in requested):
            continue
        if not all(_entity_present(e.casefold(), low) for e in req.entity_constraints):
            continue
        if not all(_qualifier_present(q, low) for q in req.qualifiers):
            continue
        if metric:
            # Bind the value to the metric's assignment, not to another noun
            # or arbitrary number in the sentence.
            if any(re.search(r"(?<!\w)" + re.escape(label) +
                             r"\s*(?:(?:is|are|was|were|equals|of|at)\s+|[:=]\s*)"
                             r"(?:(?:approximately|about|roughly)\s+)?" + _NUMBER + r"(?!\w)", low)
                   for label in metric_labels):
                return True
        if quantity:
            noun = _strip_article(quantity[1]).strip()
            if re.search(r"(?<!\w)" + _NUMBER + r"\s+" + re.escape(noun) + r"(?!\w)", low):
                return True
    return False


def explicit_source_relation_matches(req: Requirement, evidence: str, claimed_entity: str) -> bool:
    """Guard only explicit relation families; other already-proved contracts stay intact."""
    from .support_policy import cardinality_request, cardinality_text_values
    if cardinality_request(req) is not None:
        return len(cardinality_text_values(req,evidence))==1
    check = _explicit_wh(req, evidence, claimed_entity)
    if check is not None:
        return check
    numeric = _numeric_binding(req, evidence)
    return numeric is not False
