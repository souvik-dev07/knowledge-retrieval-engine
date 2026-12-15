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
