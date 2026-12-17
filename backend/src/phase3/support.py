"""Evidence checks for the deterministic statement forms supported in Slice 2."""

import re
from dataclasses import dataclass
from decimal import Decimal
from unicodedata import normalize

from phase2.contracts import EvidenceType

from .contracts import HydratedEvidence, Requirement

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


def _qualifier_present(qualifier: str, text_low: str) -> bool:
    if qualifier in {"not", "never", "no", "without", "cannot", "can't", "don't", "doesn't", "isn't"}:
        return True
    synonyms = _QUALIFIER_SYNONYMS.get(qualifier, (qualifier,))
    return any(re.search(rf"(?<!\w){re.escape(syn)}(?!\w)", text_low) for syn in synonyms)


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


_GENERIC_NL_TERMS = frozenset({"important", "happen", "happened", "about", "mean", "means", "purpose", "role"})


def _verify_natural_language(req: Requirement, part_text: str) -> bool:
    """Verify that a canonical passage establishes a natural-language requirement."""
    if not _NL_PREFIX.match(req.text.strip()) and req.shared_entity is None:
        return False
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(part_text.strip()) if s.strip()] or [part_text.strip()]
    part_low = normalized(part_text)
    entities = tuple(e.casefold() for e in req.entity_constraints)

    # Reject if any required strict entity is absent from the passage
    if any(not re.search(rf"(?<!\w){re.escape(ent)}(?!\w)", part_low) for ent in entities):
        return False

    # Reject opposite polarity when the requirement is a declarative statement
    req_is_question = bool(_NL_PREFIX.match(req.text.strip()))
    if not req_is_question:
        req_neg = bool(_NEG_WORDS.search(req.text))
        part_neg = bool(_NEG_WORDS.search(part_text))
        if req_neg != part_neg:
            return False

    entity_tokens = {tok for ent in entities for tok in ent.split()}
    substantive = [
        t for t in req.terms
        if t not in entity_tokens and t not in _GENERIC_NL_TERMS and t not in req.qualifiers and len(t) >= 3
    ]

    for sent in sentences:
        sent_low = normalized(sent)
        if not all(_qualifier_present(q, sent_low) for q in req.qualifiers):
            continue
        # For non-action intents, entities must co-occur in the same sentence
        if req.intent != "action" and any(not re.search(rf"(?<!\w){re.escape(ent)}(?!\w)", sent_low) for ent in entities):
            continue
        matched_terms = sum(1 for t in substantive if _token_present(t, sent_low))
        non_qual_numbers = [
            m.group(0) for m in _NUMBER_RE.finditer(sent_low)
            if m.group(0).strip() not in req.qualifiers
        ]
        if req.intent == "action":
            if _ACTION_MARKERS.search(sent_low) and (entities or matched_terms >= 1):
                return True
        elif req.intent == "cause":
            is_code_entry = any(sent_low.startswith(f"{ent}:") for ent in entities)
            min_terms = 0 if is_code_entry else (
                max(1, len(substantive) // 2) if entities else (
                    len(substantive) if len(substantive) <= 3 else max(2, (len(substantive) * 2 + 2) // 3)
                )
            )
            if matched_terms >= min_terms and _CAUSAL_MARKERS.search(sent_low):
                return True
        elif req.intent == "numeric":
            min_terms = (
                max(1, len(substantive) // 2) if entities
                else (len(substantive) if len(substantive) <= 3 else max(2, (len(substantive) * 2 + 2) // 3))
            )
            if non_qual_numbers and matched_terms >= min_terms:
                return True
        elif req.intent in {"definition", "list", "lookup"}:
            min_terms = (
                max(1, len(substantive) // 2) if entities
                else (len(substantive) if len(substantive) <= 3 else max(2, (len(substantive) * 2 + 2) // 3))
            )
            if matched_terms >= min_terms and (req.intent != "definition" or _DEF_MARKERS.search(sent_low)):
                return True
    return False


def verify_claim(req: Requirement, candidate: HydratedEvidence) -> HydratedEvidence | None:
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
                supports = _verify_natural_language(req, part.text)
        if supports:
            passages = (*related, part)
            return candidate.model_copy(update={
                "pages": (part.citation.page,),
                "text": "\n".join(p.text for p in passages),
                "citations": tuple(p.citation for p in passages),
                "hydrated_from": ("canonical_hit", "parent_section") if related else ("canonical_hit",),
                "passages": passages,
            })
    return None
