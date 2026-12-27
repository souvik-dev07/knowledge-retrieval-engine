"""Evidence checks and bounded typed fact binding for deterministic statement forms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import json
import re
from unicodedata import normalize

from phase2.contracts import EvidenceType

from .contracts import EvidencePassage, HydratedEvidence, Requirement
from .exact_evidence import CitationRef

_REFERENCE = re.compile(r"^(table|figure|chart)\s+(\d+[a-z]?(?:\.\d+)*)\b", re.I)
_QUOTE = re.compile(r"^(?:find|show|quote)(?:\s+the\s+(?:passage|text))?\s+", re.I)
_MEASUREMENT = re.compile(
    r"(?P<subject>[^:\n]+):\s*(?P<metric>[^=\n]+?)\s*=\s*"
    r"(?P<value>[-+]?\d+(?:\.\d+)?)\s*(?P<unit>[^\s]+(?:\s+points)?)\s+in\s+(?P<period>\d{4})[.]?",
    re.I,
)
_NL_PREFIX = re.compile(
    r"^(?:why|how|what|when|where|who|does|did|do|is|are|was|were|which|can|could|describe|explain|under\s+what)\b",
    re.I,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Za-z0-9“\"\[])")
_CLAUSE_SPLIT = re.compile(r"\s*;\s*|,\s+(?:whereas|while|but)\s+|,\s+and\s+(?=[A-Za-z0-9_-]+[:\s])", re.I)
_STRICT_CODE_RE = re.compile(r"\b([a-z]{2,}[_-][a-z0-9_-]*\d+[a-z0-9_-]*|[a-z]{2,}\d+[a-z0-9_-]*)\b", re.I)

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
_NEG_EXISTENTIAL_RE = re.compile(r"\b(?:no|not|never|none|unset|disabled|unknown|without|lacks?)\b", re.I)
_QUALIFIER_SYNONYMS = {"outdoor": ("outdoor", "outside"), "indoor": ("indoor", "inside")}
_NEG_WORDS = frozenset({"not", "never", "no", "without", "cannot", "can't", "don't", "doesn't", "isn't"})


def normalized(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def literal_present(phrase: str, text: str) -> bool:
    needle = normalized(phrase)
    return bool(needle and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", normalized(text)))


def requested_phrase(req: Requirement) -> str:
    return _QUOTE.sub("", req.text).strip().strip('“”"').rstrip("?.;").strip()


def requested_reference(text: str) -> tuple[str, str] | None:
    match = _REFERENCE.match(text)
    if match:
        kind, label = match.groups()
        return ("figure" if kind.casefold() == "chart" else kind.casefold(), label.casefold())
    return None


def reference_description(text: str) -> str:
    """Read the literal description after a verified object label."""
    match = _REFERENCE.match(text)
    return text[match.end():].lstrip(" :.-") if match else ""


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


def _entity_present(entity: str, text_low: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9_-]){re.escape(entity)}(?![a-z0-9_-])", text_low))


def _qualifier_present(qualifier: str, text_low: str) -> bool:
    if qualifier in _NEG_WORDS:
        return True
    synonyms = _QUALIFIER_SYNONYMS.get(qualifier, (qualifier,))
    return any(_entity_present(syn, text_low) for syn in synonyms)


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


def _stem_match(token: str, text_low: str) -> bool:
    if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text_low):
        return True
    if len(token) >= 3 and re.search(rf"(?<!\w){re.escape(token)}(?:s|es|ed|ing|d)?(?!\w)", text_low):
        return True
    if token.endswith("y") and len(token) >= 4:
        if re.search(rf"(?<!\w){re.escape(token[:-1])}ie[sd](?!\w)", text_low):
            return True
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            if re.search(rf"(?<!\w){re.escape(stem)}[a-z]*(?!\w)", text_low):
                return True
    return False


def _match_fact(req: Requirement, fact: BoundFact) -> bool:
    entities = tuple(e.casefold() for e in req.entity_constraints)
    if entities and not any(_entity_present(e, fact.entity) for e in entities):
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
            if not entity_terms or not any(_entity_present(t, fact.entity) for t in entity_terms):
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


def _subspan_passage(part: EvidencePassage, rel_start: int, rel_end: int, role: str, workspace_id: str | None) -> EvidencePassage:
    if (rel_start == 0 and rel_end == len(part.text) and role == part.role) or workspace_id is None:
        return part
    c = part.citation
    if c.start is None or c.end is None:
        return part
    span_text = part.text[rel_start:rel_end]
    loc = {
        "document_id": c.document_id, "publication_id": c.publication_id,
        "source_version": c.source_version, "published_version": c.published_version,
        "artifact_sha256": c.artifact_sha256, "page": c.page, "block_id": c.block_id,
        "start": c.start + rel_start, "end": c.start + rel_end,
        "line_start": c.line_start, "line_end": c.line_end,
        "offset_start": c.offset_start, "offset_end": c.offset_end,
        "row_index": c.row_index, "col_index": c.col_index,
        "cell_coordinates": c.cell_coordinates,
        "passage_sha256": sha256(span_text.encode()).hexdigest(),
    }
    cit_id = sha256(json.dumps([workspace_id, loc], sort_keys=True).encode()).hexdigest()
    return EvidencePassage(text=span_text, role=role, grid_verified=part.grid_verified,
                           citation=CitationRef(citation_id=cit_id, **loc))


_NL_STOP = frozenset({
    "what", "how", "why", "when", "where", "which", "who", "does", "did", "can", "could",
    "would", "should", "represent", "represents", "describe", "explain", "mean", "means",
    "example", "given", "say", "about", "there", "that", "this", "into", "very", "used",
    "using", "have", "has", "been", "being", "their", "them", "they", "with", "from",
})


def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for sm in _SENTENCE_SPLIT.finditer(text):
        chunk = text[pos:sm.start()].strip()
        if chunk:
            rel = text.index(chunk, pos)
            spans.append((rel, rel + len(chunk), chunk))
        pos = sm.end()
    tail = text[pos:].strip()
    if tail:
        rel = text.index(tail, pos)
        spans.append((rel, rel + len(tail), tail))
    return spans


_CROSS_REF_RE = re.compile(
    r"\b(?:see|refer\s+to|consult|check|described\s+in|detailed\s+in|listed\s+in|found\s+in|documented\s+in|turn\s+to)\s+"
    r"(?:the\s+|an\s+|a\s+)?(?:[a-z0-9_-]+\s+){0,2}"
    r"(?:appendix|manual|guide|handbook|section|chapter|table|figure|documentation|docs|playbook|runbook)\b",
    re.I,
)
_META_DISCUSSION_RE = re.compile(
    r"\b(?:is|are|remains?)\s+(?:discussed|described|covered|documented|detailed|listed|mentioned|outlined|noted|addressed|"
    r"(?:a|the)\s+(?:topic|subject|matter)\s+of|under\s+(?:discussion|review|investigation))\b",
    re.I,
)
_BACKWARD_CAUSAL_RE = re.compile(
    r"\b(?:because(?:\s+of)?|due\s+to|caused\s+by|results?\s+from|triggered\s+by|arises?\s+from|when)\b",
    re.I,
)
_FORWARD_CAUSAL_RE = re.compile(
    r"\b(?:causes?|triggers?|leads?\s+to)\b",
    re.I,
)
_MODAL_OCCUR_RE = re.compile(
    r"\b(?:may|might|can|could)\s+(?:occur|happen|appear|arise|fail|be\s+triggered)\b",
    re.I,
)
_CAUSAL_FILLER = frozenset({
    "failure", "failures", "fail", "fails", "failed", "error", "errors", "issue", "issues",
    "problem", "problems", "encounter", "encounters", "encountered", "experience", "experiences",
    "occur", "occurs", "occurred", "happen", "happens", "happened", "event", "events",
    "the", "and", "for", "with", "that", "this", "its", "their", "into", "from", "been",
    "being", "have", "has", "had", "become", "becomes", "became",
})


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


def _sentence_level_support(
    req: Requirement,
    part: EvidencePassage,
    candidate: HydratedEvidence,
    workspace_id: str | None,
) -> EvidencePassage | None:
    """Bounded single-sentence semantic alignment for explanatory/definition/lookup NL questions."""
    if req.intent not in {"definition", "lookup", "cause", "narrative", "list"}:
        return None
    if candidate.evidence_type not in {EvidenceType.NARRATIVE, EvidenceType.CAPTION}:
        return None
    content_terms = [t for t in req.terms if len(t) >= 3 and t not in _NL_STOP]
    if len(content_terms) < 2:
        return None

    req_entities = tuple(e.casefold() for e in req.entity_constraints)
    req_strict_codes = {m.group(1).casefold() for e in req.entity_constraints for m in _STRICT_CODE_RE.finditer(e)}
    req_neg = any(t in _NEG_WORDS for t in req.terms)
    heading_ctx = " ".join(p.text for p in candidate.passages if p.role == "parent_section").casefold()
    needed = len(content_terms) if len(content_terms) <= 4 else max(4, (len(content_terms) * 4 + 4) // 5)
    compound_terms = [m.group(0).casefold() for m in re.finditer(r"\b[a-z]+-[a-z]+\b", req.text, re.I)]

    for s_start, s_end, sent in _sentence_spans(part.text):
        words = sent.split()
        if len(words) < 6:
            continue
        if _CROSS_REF_RE.search(sent) or _META_DISCUSSION_RE.search(sent):
            continue
        if req.intent == "cause":
            asks_causal = bool(re.search(r"\b(?:why|causes?|caused|reason\s+for)\b", req.text, re.I))
            if asks_causal:
                has_log_event = bool(req_strict_codes and re.search(r"\b[A-Z]{2,}-\d+(?:-\d+)?\s*:\s*\S+", sent))
                effect_terms = tuple(
                    t for t in content_terms
                    if t not in {"cause", "causes", "caused", "reason"}
                )
                if not has_log_event and not _non_circular_causal_explanation(sent, req.terms, effect_terms=effect_terms):
                    continue
                if _MODAL_OCCUR_RE.search(sent) and not _BACKWARD_CAUSAL_RE.search(sent):
                    continue
            elif _MODAL_OCCUR_RE.search(sent) and not _BACKWARD_CAUSAL_RE.search(sent):
                continue
        sent_low = normalized(sent)
        if compound_terms and not all(ct in sent_low for ct in compound_terms):
            continue
        if req_entities and not all(_entity_present(e, sent_low) for e in req_entities):
            continue
        if req_strict_codes:
            sent_codes = {m.group(1).casefold() for m in _STRICT_CODE_RE.finditer(sent)}
            if sent_codes and not sent_codes <= req_strict_codes:
                continue
        if not all(_qualifier_present(q, sent_low) or (heading_ctx and _qualifier_present(q, heading_ctx)) for q in req.qualifiers):
            continue
        if not req_neg and (_NEG_EXISTENTIAL_RE.search(sent_low) or re.search(r"\b(?:cannot|can't|does not|doesn't|do not|don't|is not|are not|never)\b", sent_low)):
            continue
        matched = sum(1 for t in content_terms if _stem_match(t, sent_low))
        if req.intent == "cause" and matched < needed:
            non_causal_terms = [t for t in content_terms if t not in {"cause", "causes", "caused", "reason"}]
            if non_causal_terms and all(_stem_match(t, sent_low) for t in non_causal_terms):
                matched = needed
        if matched >= needed:
            # Ensure the sentence provides new answer-bearing content beyond echoing the question
            sent_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", sent_low)}
            req_tokens = set(req.terms) | _NL_STOP
            if len(sent_tokens - req_tokens) >= 2:
                return _subspan_passage(part, s_start, s_end, "primary", workspace_id)
    return None


from collections import Counter

_SIGNED_NUM_RE = re.compile(r"(?<![A-Za-z0-9.,])[-+]?\d[\d,]*(?:\.\d+)?%?(?!\d|\.\d|,\d)")
_NUM_WITH_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9.,])([-+]?\d[\d,]*(?:\.\d+)?%?)(?:\s*(bar|psi|pa|kpa|mpa|ms|sec|seconds|min|minutes|hr|hrs|hours|kg|mg|kw|mw|hz|khz|mhz|ghz|cm|mm|km|ml|kb|mb|gb|tb|s|g|w|v|a|m|l|k))?(?![A-Za-z0-9.])",
    re.IGNORECASE,
)
_OP_EXPR_RE = re.compile(
    r"(?<![\w.])(?:[-+]?\d[\d,]*(?:\.\d+)?%?|[A-Za-z][A-Za-z0-9_.]*)\s*(?:[-+−/*=]|\bmod\b)\s*(?:[-+]?\d[\d,]*(?:\.\d+)?%?|[A-Za-z][A-Za-z0-9_.]*)",
    re.IGNORECASE,
)
_LOOKUP_IGNORE_TOKENS = frozenset({"table", "figure", "chart", "section", "appendix", "vs", "versus", "plus", "minus", "or", "and", "of", "the", "in", "for", "with"})


def _ordered_subseq(need: list[tuple[str, str]], have: list[tuple[str, str]]) -> bool:
    """Return True iff every (signed_number, unit) pair appears in exact order in have."""
    it = iter(have)
    return all(item in it for item in need)


def _row_has_signed_nums(raw_nums: list[str], target_text: str) -> bool:
    """Verify exact signed+unit multiset containment (never strips '-', '+', or '%')."""
    target_nums = _SIGNED_NUM_RE.findall(target_text)
    if not target_nums:
        return False
    need = Counter(raw_nums)
    have = Counter(target_nums)
    return all(have[k] >= v for k, v in need.items())


def _extract_num_unit_pairs(text: str) -> list[tuple[str, str]]:
    return [(m.group(1), (m.group(2) or "").casefold()) for m in _NUM_WITH_UNIT_RE.finditer(text)]


_CANONICAL_ROW_PREFIX_RE = re.compile(r"^Row\s+\d+:\s*")


def _cell_text_and_spans(cell: object) -> tuple[str, int, int]:
    """Extract (text, colspan, rowspan) from a canonical serialized cell string or dict."""
    if isinstance(cell, dict):
        text = str(cell.get("text", "") if cell.get("text") is not None else "")
        cs = cell.get("colspan", 1)
        rs = cell.get("rowspan", 1)
        colspan = cs if type(cs) is int and cs > 0 else 1
        rowspan = rs if type(rs) is int and rs > 0 else 1
        return text, colspan, rowspan
    return ("" if cell is None else str(cell)), 1, 1


def _expand_canonical_headers(header_line: str) -> list[str] | None:
    """Parse canonical 'Headers: <json>' into per-column header paths, resolving rowspan & colspan."""
    if not header_line.startswith("Headers:"):
        return None
    raw = header_line[len("Headers:"):].strip()
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, list) or not parsed:
        return None
    rows = parsed if all(isinstance(r, list) for r in parsed) else [parsed]
    grid: dict[int, dict[int, str]] = {}
    max_row = len(rows) - 1
    max_cols = 0
    for r_idx, row in enumerate(rows):
        row_map = grid.setdefault(r_idx, {})
        col = 0
        for cell in row:
            while col in row_map:
                col += 1
            text, colspan, rowspan = _cell_text_and_spans(cell)
            label = text.strip()
            for dr in range(rowspan):
                target_r = grid.setdefault(r_idx + dr, {})
                max_row = max(max_row, r_idx + dr)
                for dc in range(colspan):
                    target_r[col + dc] = label
            col += colspan
            max_cols = max(max_cols, col)
    if max_cols == 0:
        return None
    paths: list[str] = []
    for c_idx in range(max_cols):
        parts: list[str] = []
        for r_idx in range(max_row + 1):
            val = grid.get(r_idx, {}).get(c_idx, "")
            if val and (not parts or parts[-1] != val):
                parts.append(val)
        paths.append(" ".join(parts))
    return paths


def _expand_canonical_row(row_line: str) -> list[tuple[int, int, str]] | None:
    """Parse canonical 'Row N: <json>' into (col_start, col_end_excl, text), ignoring 'Row N:' metadata."""
    m = _CANONICAL_ROW_PREFIX_RE.match(row_line)
    if not m:
        return None
    raw = row_line[m.end():].strip()
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, list):
        return None
    out: list[tuple[int, int, str]] = []
    col = 0
    for cell in parsed:
        text, colspan, _ = _cell_text_and_spans(cell)
        out.append((col, col + colspan, text.strip()))
        col += colspan
    return out


def _is_pure_number(token: str) -> bool:
    return bool(re.fullmatch(r"[+−-]?\d+(?:\.\d+)?%?", token))


def _header_to_cell_match(
    raw_query: str,
    num_tokens: list[str],
    num_unit_need: list[tuple[str, str]],
    all_req_terms: Sequence[str],
    header_paths: list[str],
    row_cells: list[tuple[int, int, str]],
    heading_ctx: str,
) -> bool:
    """Verify exact header-to-cell coordinate binding for one canonical table row.

    - Preserves alphanumeric row identifiers (e.g. Q3 vs Q4, T-7) — never drops digit-bearing tokens.
    - Supports numeric year headers (e.g. 2024, 2025) without treating them as cell values.
    - Rejects swapped header-value associations whether value appears BEFORE or AFTER the label.
    - Allows multiple distinct numbers from the same cell (e.g. '12.4 ± 0.3 ms') without cell reuse.
    - Fails closed on ragged/misaligned header-to-cell grids when headers are queried.
    - Never matches serialization metadata such as 'Row 2:'.
    """
    if not row_cells:
        return False
    row_end_col = row_cells[-1][1]
    headers_norm = [normalized(h) for h in header_paths]
    header_all_low = " ".join(headers_norm)
    header_num_tokens = {tok.replace("−", "-") for h in headers_norm for tok in _SIGNED_NUM_RE.findall(h)}

    cell_texts = [t for _, _, t in row_cells]
    cell_norms = [normalized(t) for t in cell_texts]
    joined_cells_low = " ".join(cn for cn in cell_norms if cn)
    joined_cells_raw = " | ".join(cell_texts)

    # All non-pure-number query terms (including Q3, Q4, FY24, Tier1) are checked.
    non_num_terms = list(dict.fromkeys(
        t for t in all_req_terms
        if len(t) >= 2
        and t not in _LOOKUP_IGNORE_TOKENS
        and t not in _NL_STOP
        and not _is_pure_number(t)
    ))

    # Row-only terms (including alphanumeric identifiers like 'q3') MUST exist in real cell text.
    row_only_terms = [
        t for t in non_num_terms
        if not (header_all_low and _stem_match(t, header_all_low))
        and not (heading_ctx and _stem_match(t, heading_ctx))
    ]
    if not all(_stem_match(t, joined_cells_low) for t in row_only_terms):
        return False

    # Separate numeric year/column headers from required cell values.
    cell_num_tokens: list[str] = []
    cell_num_units: list[tuple[str, str]] = []
    raw_unit_pairs = _extract_num_unit_pairs(raw_query)
    # Only treat a numeric token as a header selector if it appears in headers_norm AND
    # is NOT itself needed to satisfy cell values in joined_cells_raw.
    row_num_avail = Counter(tok.replace("−", "-") for tok in _SIGNED_NUM_RE.findall(joined_cells_raw))
    hdr_num_hits: list[str] = []
    for idx_n, tok in enumerate(num_tokens):
        norm_tok = tok.replace("−", "-")
        if norm_tok in header_num_tokens and row_num_avail[norm_tok] == 0:
            hdr_num_hits.append(norm_tok)
        else:
            cell_num_tokens.append(tok)
            if idx_n < len(raw_unit_pairs):
                cell_num_units.append(raw_unit_pairs[idx_n])

    if not cell_num_tokens:
        return False
    if not _row_has_signed_nums(cell_num_tokens, joined_cells_raw):
        return False
    if not _ordered_subseq(cell_num_units, _extract_num_unit_pairs(joined_cells_raw)):
        return False

    # Collect all queried header labels (text, alphanumeric, and numeric year headers).
    q_low = normalized(raw_query)
    q_hdr_positions: list[tuple[int, int, str]] = []
    text_hdr_terms = [t for t in non_num_terms if header_all_low and _stem_match(t, header_all_low)]
    for ht in [*text_hdr_terms, *dict.fromkeys(hdr_num_hits)]:
        for m_ht in re.finditer(rf"\b{re.escape(ht)}\b", q_low):
            q_hdr_positions.append((m_ht.start(), m_ht.end(), ht))
    q_hdr_positions.sort()

    if q_hdr_positions:
        if len(header_paths) != row_end_col:
            return False
        # Build per-cell remaining numeric token counters so multi-number cells like
        # '12.4 ± 0.3 ms' work while preventing duplicate reuse of a single cell value.
        cell_avail: dict[int, Counter[str]] = {
            c_start: Counter(tok.replace("−", "-") for tok in _SIGNED_NUM_RE.findall(c_txt))
            for c_start, _, c_txt in row_cells
        }
        cell_num_spans: list[tuple[int, int, str]] = [
            (m.start(), m.end(), m.group(0).replace("−", "-"))
            for m in _SIGNED_NUM_RE.finditer(q_low)
            if m.group(0).replace("−", "-") not in set(hdr_num_hits)
        ]
        if cell_num_spans:
            # Direction-agnostic binding: determine whether the query is value-first
            # (e.g. '100 FY24 140 FY25') or label-first (e.g. 'FY24 100 FY25 140').
            first_hdr_start = q_hdr_positions[0][0]
            value_first = any(ns < first_hdr_start for ns, _, _ in cell_num_spans)
            for idx_h, (h_start, h_end, ht) in enumerate(q_hdr_positions):
                if value_first:
                    prev_end = q_hdr_positions[idx_h - 1][1] if idx_h > 0 else 0
                    seg_nums = [tok for ns, ne, tok in cell_num_spans if prev_end <= ns and ne <= h_start]
                else:
                    next_start = q_hdr_positions[idx_h + 1][0] if idx_h + 1 < len(q_hdr_positions) else len(q_low)
                    seg_nums = [tok for ns, ne, tok in cell_num_spans if h_end <= ns and ne <= next_start]
                if not seg_nums:
                    if not any(_stem_match(ht, hn) for hn in headers_norm):
                        return False
                    continue
                for snum in seg_nums:
                    matched_cell = False
                    for c_start, c_end, _ in row_cells:
                        if cell_avail[c_start][snum] > 0:
                            col_hdrs = headers_norm[c_start:c_end]
                            if any(_stem_match(ht, ch) for ch in col_hdrs):
                                cell_avail[c_start][snum] -= 1
                                matched_cell = True
                                break
                    if not matched_cell:
                        return False

    return True


def _exact_numeric_lookup_supported(
    req: Requirement,
    part: EvidencePassage,
    candidate: HydratedEvidence,
) -> bool:
    """Strictly verify bare non-question multi-numeric lookups with typed row/sign/unit/order checks.

    Never accepts bag-of-numbers co-occurrence across table rows, swapped columns,
    swapped narrative numeric associations, sign changes, unit/percentage mismatches,
    operator reversals, missing uncertainty symbols, or reused duplicate numeric values.
    """
    raw = req.text.strip()
    if req.kind != "lookup" or raw.endswith("?") or _NL_PREFIX.match(raw):
        return False
    if any(t in _NEG_WORDS for t in req.terms) or any(t in _NEG_WORDS for t in req.qualifiers):
        return False
    num_tokens = _SIGNED_NUM_RE.findall(raw)
    if len(num_tokens) < 2:
        return False
    num_unit_need = _extract_num_unit_pairs(raw)
    text = part.text
    text_low = normalized(text)
    if re.search(r"\b(?:never|not|cannot|can't|does\s+not|doesn't|do\s+not|don't|is\s+not|are\s+not|without)\b", text_low):
        return False
    low_raw = raw.casefold()
    if ("±" in raw or "+/-" in raw or "plus minus" in low_raw or "plus or minus" in low_raw) and not re.search(
        r"(?:±|\+/-|plus\s+(?:or\s+)?minus)", text_low
    ):
        return False

    # Exact ordered operator expression check (numeric & variable: '20 - 50', 'W mod i', 'y - x').
    norm_target_ops = re.sub(r"\s+", " ", text.replace("−", "-"))
    for op_m in _OP_EXPR_RE.finditer(raw):
        norm_expr = re.sub(r"\s+", " ", op_m.group(0).replace("−", "-")).strip()
        if norm_expr not in norm_target_ops:
            return False

    heading_ctx = " ".join(
        normalized(p.text)
        for p in candidate.passages
        if p.role == "parent_section" and (part.citation.page is None or p.citation.page == part.citation.page)
    )

    # Canonical serialized 'Headers: [...] / Row N: [...]' tables run coordinate-bound
    # verification directly so numeric year headers (e.g. 2024, 2025) are never mistaken
    # for missing cell values by the generic flat-text multiset pre-check.
    canonical_rows = [ln.strip() for ln in text.splitlines() if _CANONICAL_ROW_PREFIX_RE.match(ln.strip())]
    if canonical_rows:
        header_line = ""
        for p in candidate.passages:
            if p.role != "primary":
                continue
            for ln in p.text.splitlines():
                s = ln.strip()
                if s.startswith("Headers:"):
                    header_line = s
                    break
            if header_line:
                break
        header_paths = _expand_canonical_headers(header_line)
        if header_paths is None:
            return False
        for row in canonical_rows:
            row_cells = _expand_canonical_row(row)
            if row_cells is None:
                continue
            if _header_to_cell_match(
                raw, num_tokens, num_unit_need, req.terms, header_paths, row_cells, heading_ctx
            ):
                return True
        return False

    # 1. Exact multiset + ordered (signed_number, unit) subsequence check for non-canonical inputs.
    if not _row_has_signed_nums(num_tokens, text):
        return False
    if not _ordered_subseq(num_unit_need, _extract_num_unit_pairs(text)):
        return False

    substantive = [
        t for t in req.terms
        if not any(ch.isdigit() for ch in t)
        and len(t) >= 2
        and t not in _LOOKUP_IGNORE_TOKENS
        and t not in _NL_STOP
    ]

    # 2. Markdown table row locality & column order: every queried signed (num, unit)
    # and row-specific label must appear in exact order within ONE single data row.
    table_lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|")]
    data_rows = [ln for ln in table_lines if not re.fullmatch(r"[\|\s:-]+", ln)]
    if data_rows:
        header_low = normalized(data_rows[0])
        body_rows = data_rows[1:] or data_rows
        row_only_terms = [t for t in substantive if not _stem_match(t, header_low) and not (heading_ctx and _stem_match(t, heading_ctx))]
        for row in body_rows:
            row_low = normalized(row)
            if (
                _row_has_signed_nums(num_tokens, row)
                and _ordered_subseq(num_unit_need, _extract_num_unit_pairs(row))
                and all(_stem_match(t, row_low) for t in row_only_terms)
            ):
                return True
        return False

    match_ctx = f"{text_low} {heading_ctx}" if heading_ctx else text_low
    return all(_stem_match(term, match_ctx) for term in substantive)


def verify_claim(req: Requirement, candidate: HydratedEvidence, workspace_id: str | None = None) -> HydratedEvidence | None:
    """Accept only an exact or bounded typed fact form. Related context is never a free standing claim."""
    if req.planning_reason:
        return None
    phrase = requested_phrase(req)
    target = requested_reference(phrase)
    operand = measurement(phrase)
    for part in candidate.passages:
        if part.role != "primary":
            continue
        related: tuple[EvidencePassage, ...] = ()
        selected_part = part
        if operand:
            value = measurement(part.text)
            supports = (candidate.evidence_type == EvidenceType.NARRATIVE
                        and value is not None and value.identity == operand.identity)
        elif target:
            description = reference_description(phrase)
            supports = (
                (
                    candidate.evidence_type == target[0]
                    or (target[0] == "figure" and candidate.evidence_type == EvidenceType.CAPTION)
                )
                and requested_reference(normalized(part.text)) == target
                and (target[0] != "table" or part.grid_verified)
                and (not description or literal_present(description, reference_description(part.text)))
            )
        else:
            supports = literal_present(phrase, part.text)
            if not supports:
                for context in candidate.passages:
                    heading = normalized(context.text)
                    sought = normalized(phrase)
                    if (context.role == "parent_section" and context.citation.page == part.citation.page
                            and sought.startswith(heading + " ")
                            and literal_present(sought[len(heading):], part.text)):
                        related = (context,)
                        supports = True
                        break
            if not supports and (_NL_PREFIX.match(req.text.strip()) or req.shared_entity is not None):
                for fact in _extract_facts(part.text):
                    if _match_fact(req, fact):
                        supports = True
                        selected_part = _subspan_passage(part, fact.start, fact.end, "primary", workspace_id)
                        if fact.context_span is not None and workspace_id is not None:
                            ctx = _subspan_passage(part, fact.context_span[0], fact.context_span[1], "parent_section", workspace_id)
                            related = (ctx,)
                        break
            if not supports and (_NL_PREFIX.match(req.text.strip()) or req.shared_entity is not None):
                if (sent_part := _sentence_level_support(req, part, candidate, workspace_id)) is not None:
                    supports = True
                    selected_part = sent_part
            if not supports and _exact_numeric_lookup_supported(req, part, candidate):
                supports = True
        if supports:
            passages = (*related, selected_part)
            return candidate.model_copy(update={
                "pages": (selected_part.citation.page,) if selected_part.citation.page is not None else (),
                "text": "\n".join(p.text for p in passages),
                "citations": tuple(p.citation for p in passages),
                "hydrated_from": ("canonical_hit", "parent_section") if related else ("canonical_hit",),
                "passages": passages,
            })
    return None
