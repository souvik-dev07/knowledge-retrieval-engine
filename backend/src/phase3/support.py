"""Evidence checks for the deterministic statement forms supported in Slice 2."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import json
import re
from unicodedata import normalize

from phase2.contracts import EvidenceType

from .contracts import HydratedEvidence, Requirement
from .exact_evidence import CitationRef

_REFERENCE = re.compile(r"^(table|figure|chart)\s+(\d+[a-z]?(?:\.\d+)*)\b", re.I)
_QUOTE = re.compile(r"^(?:find|show|quote)(?:\s+the\s+(?:passage|text))?\s+", re.I)
_MEASUREMENT = re.compile(
    r"(?P<subject>[^:\n]+):\s*(?P<metric>[^=\n]+?)\s*=\s*"
    r"(?P<value>[-+]?\d+(?:\.\d+)?)\s*(?P<unit>[^\s]+(?:\s+points)?)\s+in\s+(?P<period>\d{4})[.]?",
    re.I,
)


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


def measurement(text: str) -> Measurement | None:
    match = _MEASUREMENT.fullmatch(normalized(text))
    if match is None:
        return None
    unit = match["unit"]
    return Measurement(match["subject"], match["metric"], match["period"], Decimal(match["value"]),
                       "%" if unit == "percent" else unit)


_NL_PREFIX = re.compile(
    r"^(?:why|how|what|when|where|who|does|did|do|is|are|was|were|which|can|could|describe|explain)\b",
    re.I,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"\[])")
_CAUSAL_MARKERS = re.compile(
    r"(?::|\bbecause\b|\bdue to\b|\bcaused by\b|\bvia\b|\busing\b|\bleverages\b|\bcoupled with\b|"
    r"\bexploits\b|\bwhen\b|\bif\b|\bfor\b|\bto\s+[a-z]+\b|\btimeout\b|\bexpired\b|\blimits\b|"
    r"\breduces\b|\bimproves\b|\boutperforms\b|\boverwritten\b)",
    re.I,
)
_ACTION_MARKERS = re.compile(
    r"\b(?:do not|don't|never|refresh|retry|drain|rotate|restart|check|verify|use|avoid|"
    r"should|must|recommend|recommends|recommended|need to|required|fix|reduce|mitigate|retest)\b",
    re.I,
)
_DEF_MARKERS = re.compile(
    r"(?::|\bis\b|\bare\b|\bwas\b|\bwere\b|\bmeans\b|\brefers\b|\buses\b|\bleverages\b|"
    r"\bbased on\b|\breleased\b|\bdesigned\b|\bintended\b|\bfor\b)",
    re.I,
)
_NEG_WORDS = re.compile(r"\b(?:not|never|no|without|neither|nor|cannot|can't|don't|doesn't|isn't)\b", re.I)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?(?:\s*(?:ms|s|%|pCi/L|tokens|k|M|B))?\b", re.I)
_QUALIFIER_SYNONYMS = {
    "outdoor": ("outdoor", "outside"),
    "indoor": ("indoor", "inside"),
}


_GENERIC_NL_TERMS = frozenset({"important", "happen", "happened", "about", "mean", "means", "purpose", "role"})
_TIME_METRIC_RE = re.compile(r"\b(?:timeout|latency|duration|delay|interval|ttl)\b", re.I)
_TIME_VALUE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds|min|minutes|hr|hours)\b", re.I)
_RATE_METRIC_RE = re.compile(r"\b(?:rate|percent|percentage|ratio)\b", re.I)
_RATE_VALUE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|percent)\b", re.I)


def _entity_present(entity: str, text_low: str) -> bool:
    return bool(re.search(rf"(?<![A-Za-z0-9_-]){re.escape(entity)}(?![A-Za-z0-9_-])", text_low))


def _qualifier_present(qualifier: str, text_low: str) -> bool:
    if qualifier in {"not", "never", "no", "without", "cannot", "can't", "don't", "doesn't", "isn't"}:
        return True
    synonyms = _QUALIFIER_SYNONYMS.get(qualifier, (qualifier,))
    return any(_entity_present(syn, text_low) for syn in synonyms)


def _token_present(token: str, text_low: str) -> bool:
    if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text_low):
        return True
    stem = token
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            stem = token[: -len(suffix)]
            break
    if len(stem) >= 4 and re.search(rf"(?<!\w){re.escape(stem)}[a-z]*(?!\w)", text_low):
        return True
    return False


def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for m in _SENTENCE_SPLIT.finditer(text):
        end = m.start()
        chunk = text[pos:end].strip()
        if chunk:
            rel = text.index(chunk, pos)
            spans.append((rel, rel + len(chunk), chunk))
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        rel = text.index(tail, pos)
        spans.append((rel, rel + len(tail), tail))
    return spans or [(0, len(text), text)]


def _extract_strict_ids(text: str) -> list[str]:
    return [
        m.group(0).strip(".,;:").casefold()
        for m in re.finditer(r"\b(?:[A-Z]{2,}[_-][A-Z0-9_-]+|[A-Z]{2,}[0-9]+[A-Za-z0-9-]*)\b", text)
    ]


def _negates_requested_predicate(sent_low: str, terms: Sequence[str]) -> bool:
    for term in terms:
        if re.search(rf"\b(?:no|not|never|without|lacks?|absent)\s+(?:[a-z0-9_-]+\s+){{0,2}}{re.escape(term)}\b", sent_low):
            return True
    return False


def _numeric_value_compatible(req: Requirement, sent_low: str, qualifiers: tuple[str, ...]) -> bool:
    non_qual = [
        m.group(0).strip() for m in _NUMBER_RE.finditer(sent_low)
        if m.group(0).strip() not in qualifiers
    ]
    if not non_qual:
        return False
    if _TIME_METRIC_RE.search(req.text):
        return bool(_TIME_VALUE_RE.search(sent_low))
    if _RATE_METRIC_RE.search(req.text):
        return bool(_RATE_VALUE_RE.search(sent_low))
    return True


def _select_supporting_span(req: Requirement, part_text: str) -> tuple[int, int] | None:
    """Return the exact supporting character span within part_text, or None if unsupported."""
    if not _NL_PREFIX.match(req.text.strip()) and req.shared_entity is None:
        return None
    spans = _sentence_spans(part_text)
    part_low = normalized(part_text)
    entities = tuple(e.casefold() for e in req.entity_constraints)

    if any(not _entity_present(ent, part_low) for ent in entities):
        return None

    req_is_question = bool(_NL_PREFIX.match(req.text.strip()))
    if not req_is_question:
        req_neg = bool(_NEG_WORDS.search(req.text))
        part_neg = bool(_NEG_WORDS.search(part_text))
        if req_neg != part_neg:
            return None

    entity_tokens = {tok for ent in entities for tok in ent.split()}
    substantive = [
        t for t in req.terms
        if t not in entity_tokens and t not in _GENERIC_NL_TERMS and t not in req.qualifiers and len(t) >= 3
    ]

    active_entity: str | None = None
    active_span_start: int | None = None
    for s_start, s_end, sent in spans:
        sent_low = normalized(sent)
        sent_ids = _extract_strict_ids(sent)
        if sent_ids:
            matching_req = [ent for ent in entities if any(sid == ent for sid in sent_ids)]
            if matching_req:
                active_entity = matching_req[0]
                active_span_start = s_start
            else:
                # Sentence introduces a different strict identifier -> does not belong to requested entity
                active_entity = None
                active_span_start = None
        if not all(_qualifier_present(q, sent_low) for q in req.qualifiers):
            continue
        if entities:
            direct_match = all(_entity_present(ent, sent_low) for ent in entities)
            inherited_match = (req.intent == "action" and not sent_ids and active_entity in entities)
            if not (direct_match or inherited_match):
                continue
        if req.intent == "numeric" and _negates_requested_predicate(sent_low, (*substantive, *req.qualifiers)):
            continue
        matched_terms = sum(1 for t in substantive if _token_present(t, sent_low))
        if req.intent == "action":
            if _ACTION_MARKERS.search(sent_low) and (entities or matched_terms >= 1):
                return (s_start, s_end)
        elif req.intent == "cause":
            is_code_entry = any(sent_low.startswith(f"{ent}:") for ent in entities)
            min_terms = 0 if is_code_entry else (
                max(1, len(substantive) // 2) if entities else (
                    len(substantive) if len(substantive) <= 3 else max(2, (len(substantive) * 2 + 2) // 3)
                )
            )
            if matched_terms >= min_terms and _CAUSAL_MARKERS.search(sent_low):
                return (s_start, s_end)
        elif req.intent == "numeric":
            min_terms = (
                max(1, len(substantive) // 2) if entities
                else (len(substantive) if len(substantive) <= 3 else max(2, (len(substantive) * 2 + 2) // 3))
            )
            if _numeric_value_compatible(req, sent_low, req.qualifiers) and matched_terms >= min_terms:
                return (s_start, s_end)
        elif req.intent in {"definition", "list", "lookup"}:
            min_terms = (
                max(1, len(substantive) // 2) if entities
                else (len(substantive) if len(substantive) <= 3 else max(2, (len(substantive) * 2 + 2) // 3))
            )
            if matched_terms >= min_terms and (req.intent != "definition" or _DEF_MARKERS.search(sent_low)):
                return (s_start, s_end)
    return None


def _subspan_passage(part, rel_start: int, rel_end: int, workspace_id: str | None):
    if (rel_start == 0 and rel_end == len(part.text)) or workspace_id is None:
        return part
    c = part.citation
    if c.start is None or c.end is None:
        return part
    span_text = part.text[rel_start:rel_end]
    new_start = c.start + rel_start
    new_end = c.start + rel_end
    loc = {
        "document_id": c.document_id,
        "publication_id": c.publication_id,
        "source_version": c.source_version,
        "published_version": c.published_version,
        "artifact_sha256": c.artifact_sha256,
        "page": c.page,
        "block_id": c.block_id,
        "start": new_start,
        "end": new_end,
        "row_index": c.row_index,
        "col_index": c.col_index,
        "cell_coordinates": c.cell_coordinates,
        "passage_sha256": sha256(span_text.encode()).hexdigest(),
    }
    cit_id = sha256(json.dumps([workspace_id, loc], sort_keys=True).encode()).hexdigest()
    return part.model_copy(update={"text": span_text, "citation": CitationRef(citation_id=cit_id, **loc)})


def verify_claim(req: Requirement, candidate: HydratedEvidence, workspace_id: str | None = None) -> HydratedEvidence | None:
    """Accept only an exact supported form. Related context is never a free standing claim."""
    if req.planning_reason:
        return None
    phrase = requested_phrase(req)
    target = requested_reference(phrase)
    operand = measurement(phrase)
    for part in candidate.passages:
        if part.role != "primary":
            continue
        related = ()
        selected_part = part
        if operand:
            value = measurement(part.text)
            supports = (candidate.evidence_type == EvidenceType.NARRATIVE
                        and value is not None and value.identity == operand.identity)
        elif target:
            description = reference_description(phrase)
            supports = (
                candidate.evidence_type == target[0]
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
            if not supports:
                span = _select_supporting_span(req, part.text)
                if span is not None:
                    supports = True
                    selected_part = _subspan_passage(part, span[0], span[1], workspace_id)
        if supports:
            passages = (*related, selected_part)
            return candidate.model_copy(update={
                "pages": (selected_part.citation.page,),
                "text": "\n".join(p.text for p in passages),
                "citations": tuple(p.citation for p in passages),
                "hydrated_from": ("canonical_hit", "parent_section") if related else ("canonical_hit",),
                "passages": passages,
            })
    return None
