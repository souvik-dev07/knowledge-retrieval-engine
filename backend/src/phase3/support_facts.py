"""Bound deterministic numeric, code, policy, and licensing facts."""

from __future__ import annotations

from .contracts import EvidencePassage, HydratedEvidence, Requirement

from dataclasses import dataclass

from decimal import Decimal

import re

from .support_text import (
    _CLAUSE_SPLIT,
    _NEG_EXISTENTIAL_RE,
    _NEG_WORDS,
    _NL_PREFIX,
    _SENTENCE_SPLIT,
    _STRICT_CODE_RE,
    _entity_present,
    _qualifier_present,
    _stem_match,
    normalized,
)

_MEASUREMENT = re.compile(
    r"(?P<subject>[^:\n]+):\s*(?P<metric>[^=\n]+?)\s*=\s*"
    r"(?P<value>[-+]?\d+(?:\.\d+)?)\s*(?P<unit>[^\s]+(?:\s+points)?)\s+in\s+(?P<period>\d{4})[.]?",
    re.I,
)

_CODE_ENTRY_RE = re.compile(r"^(?P<entity>[a-z]{2,}[_-][a-z0-9_-]+|[a-z]{2,}\d+[a-z0-9_-]*)\s*:\s*(?P<body>.+)$", re.I)

_ACTION_VERB_RE = re.compile(
    r"\b(?:do not|don't|never|refresh|retry|drain|rotate|restart|check|verify|use|avoid|"
    r"should|must|recommend|recommends|recommended|need to|required|fix|reduce|mitigate|retest)\b",
    re.I,
)

_ENTITY_NUMERIC_RE = re.compile(
    r"^(?:the\s+)?(?:average\s+)?(?P<entity>[a-z0-9_.-]+(?:\s+[a-z0-9_.-]+){0,3}?)\s+"
    r"(?P<metric>timeout|latency|duration|delay|interval|ttl|rate|level|concentration|budget|window|size)"
    r"\s+(?:is|are|equals|=)\s+(?:estimated\s+to\s+be\s+(?:about\s+)?)?"
    r"(?P<rhs>[^.;]+)$",
    re.I,
)

_ENTITY_POLICY_RE = re.compile(
    r"^(?P<entity>[a-z]{2,}[_-][a-z0-9_-]+|[a-z]{2,}\d+[a-z0-9_-]*)\s+"
    r"(?:(?P<neg>never|does\s+not|do\s+not|cannot)\s+)?(?P<verb>[a-z]+)\s+(?P<obj>.+)$",
    re.I,
)

_RELEASE_LICENSE_RE = re.compile(
    r"^(?P<entity>.+?)\s+is\s+released\s+under\s+(?:the\s+)?(?P<value>.+?)\s+license\b",
    re.I,
)

_NUMERIC_VAL_RE = re.compile(r"(?P<val>[-+]?\d+(?:\.\d+)?)\s*(?P<unit>ms|s|sec|seconds|min|minutes|pCi/L|%|percent|tokens)?", re.I)

@dataclass(frozen=True, slots=True)
class Measurement:
    subject: str
    metric: str
    period: str
    value: Decimal
    unit: str

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.subject, self.metric, self.period

@dataclass(frozen=True, slots=True)
class BoundFact:
    kind: str  # "event_cause" | "action" | "numeric" | "policy" | "license"
    entity: str
    predicate: str
    value: str
    unit: str | None
    qualifiers: tuple[str, ...]
    polarity: str  # "affirmative" | "negative"
    start: int
    end: int
    context_span: tuple[int, int] | None = None

def measurement(text: str) -> Measurement | None:
    match = _MEASUREMENT.fullmatch(normalized(text))
    if match is None:
        return None
    unit = match["unit"]
    return Measurement(match["subject"], match["metric"], match["period"], Decimal(match["value"]),
                       "%" if unit == "percent" else unit)

def _clause_spans(text: str) -> list[tuple[int, int, str, bool]]:
    """Split text into (start, end, clause_text, is_new_sentence) preserving exact offsets."""
    clauses: list[tuple[int, int, str, bool]] = []
    s_pos = 0
    for sm in _SENTENCE_SPLIT.finditer(text):
        s_end = sm.start()
        _split_subclauses(text, s_pos, s_end, clauses)
        s_pos = sm.end()
    _split_subclauses(text, s_pos, len(text), clauses)
    return clauses or [(0, len(text), text, True)]

def _split_subclauses(text: str, start: int, end: int, out: list[tuple[int, int, str, bool]]) -> None:
    c_pos = start
    first = True
    for cm in _CLAUSE_SPLIT.finditer(text, start, end):
        chunk = text[c_pos:cm.start()].strip()
        if chunk:
            rel = text.index(chunk, c_pos)
            out.append((rel, rel + len(chunk), chunk, first))
            first = False
        c_pos = cm.end()
    tail = text[c_pos:end].strip()
    if tail:
        rel = text.index(tail, c_pos)
        out.append((rel, rel + len(tail), tail, first))

def _extract_facts(part_text: str) -> list[BoundFact]:
    """Parse canonical text into bounded, clause-level typed facts."""
    facts: list[BoundFact] = []
    active_entity: str | None = None
    active_span: tuple[int, int] | None = None

    for c_start, c_end, clause, is_new_sentence in _clause_spans(part_text):
        clause_low = normalized(clause)
        codes = [m.group(1).casefold() for m in _STRICT_CODE_RE.finditer(clause)]

        if m_code := _CODE_ENTRY_RE.match(clause):
            ent = m_code.group("entity").casefold()
            body = m_code.group("body").strip()
            # A labelled code may be documented but its causal explanation
            # must not be unknown, pending, or merely a reference.
            if re.search(r"\b(?:TBD|unknown|not determined|pending investigation|unavailable|reference to|see (?:the )?(?:manual|documentation|appendix))\b",body,re.I):
                active_entity=None
                active_span=None
                continue
            active_entity = ent
            active_span = (c_start, c_end)
            kind = "action" if _ACTION_VERB_RE.search(body) and len(body.split()) <= 8 else "event_cause"
            facts.append(BoundFact(kind, ent, "event_cause" if kind == "event_cause" else "action",
                                   body, None, (), "affirmative", c_start, c_end))
            continue

        if codes:
            active_entity = codes[0] if len(set(codes)) == 1 else None
            active_span = (c_start, c_end) if active_entity else None
        elif not is_new_sentence:
            # A sub-clause in the same sentence without an explicit code does not inherit across ';' or ', whereas'
            active_entity = None
            active_span = None

        if m_num := _ENTITY_NUMERIC_RE.match(clause.rstrip(".")):
            ent_raw = m_num.group("entity").strip().casefold()
            metric = m_num.group("metric").strip().casefold()
            rhs = m_num.group("rhs").strip()
            # Separate qualifier tokens inside entity prefix (e.g. "default", "indoor")
            quals = tuple(q for q in ("default", "production", "indoor", "inside", "outdoor", "outside")
                          if _entity_present(q, clause_low))
            ent = re.sub(r"^(?:default|production|indoor|inside|outdoor|outside)\s+", "", ent_raw).strip()
            if _NEG_EXISTENTIAL_RE.search(rhs):
                facts.append(BoundFact("numeric", ent, metric, "", None, quals, "negative", c_start, c_end))
            elif nv := _NUMERIC_VAL_RE.search(rhs):
                unit = nv.group("unit").casefold() if nv.group("unit") else None
                facts.append(BoundFact("numeric", ent, metric, nv.group("val"), unit, quals, "affirmative", c_start, c_end))
            continue

        if m_lic := _RELEASE_LICENSE_RE.match(clause.rstrip(".")):
            ent = m_lic.group("entity").strip().casefold()
            val = m_lic.group("value").strip()
            facts.append(BoundFact("license", ent, "license", val, None, (), "affirmative", c_start, c_end))
            continue

        if m_pol := _ENTITY_POLICY_RE.match(clause.rstrip(".")):
            ent = m_pol.group("entity").casefold()
            pol = "negative" if m_pol.group("neg") else "affirmative"
            pred = f"{m_pol.group('verb').casefold()} {m_pol.group('obj').casefold()}"
            if _NEG_EXISTENTIAL_RE.search(m_pol.group("obj")) and m_pol.group("verb").casefold() in {"has", "have"}:
                pol = "negative"
                facts.append(BoundFact("numeric", ent, m_pol.group("obj").casefold(), "", None, (), pol, c_start, c_end))
            else:
                facts.append(BoundFact("policy", ent, pred, clause, None, (), pol, c_start, c_end))
            continue

        if is_new_sentence and active_entity and (not codes or set(codes) == {active_entity}) and _ACTION_VERB_RE.search(clause_low):
            facts.append(BoundFact("action", active_entity, "action", clause, None, (),
                                   "affirmative", c_start, c_end,
                                   context_span=None if codes else active_span))

    return facts

def _requested_metric(req: Requirement) -> str | None:
    m = re.search(r"\b(timeout|latency|duration|delay|interval|ttl|rate|level|concentration|budget|window|size)\b",
                  req.text, re.I)
    return m.group(1).casefold() if m else None

def _match_fact(req: Requirement, fact: BoundFact) -> bool:
    entities = tuple(e.casefold() for e in req.entity_constraints)
    if entities and not all(_entity_present(e, fact.entity) for e in entities):
        return False
    if not all(_qualifier_present(q, " ".join((fact.entity, fact.predicate, *fact.qualifiers))) for q in req.qualifiers):
        return False

    req_is_question = bool(_NL_PREFIX.match(req.text.strip()))
    if not req_is_question:
        req_pol = "negative" if any(t in _NEG_WORDS for t in req.terms) else "affirmative"
        if req_pol != fact.polarity:
            return False

    if req.intent == "action":
        return fact.kind == "action" and bool(entities)
    if req.intent == "cause":
        return fact.kind == "event_cause" and bool(entities)
    if req.intent == "numeric":
        if fact.kind != "numeric" or fact.polarity != "affirmative":
            return False
        metric = _requested_metric(req)
        if metric and metric != fact.predicate:
            return False
        if not entities:
            entity_terms = [t for t in req.terms if t not in req.qualifiers and t not in {metric, "average"} and len(t) >= 3]
            if not entity_terms or not all(_entity_present(t, fact.entity) for t in entity_terms):
                return False
        return True
    if req.intent in {"definition", "lookup", "list"}:
        if fact.kind == "license" and "license" in req.terms:
            return True
        if fact.kind == "policy" and entities:
            entity_tokens = {tok for e in entities for tok in e.split()}
            substantive = [t for t in req.terms if t not in entity_tokens and t not in {"specification", "say", "about"} and len(t) >= 3]
            return bool(substantive) and all(_stem_match(t, fact.predicate) for t in substantive)
    return False
