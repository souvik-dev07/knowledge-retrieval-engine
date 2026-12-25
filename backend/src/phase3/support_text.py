"""Shared source-span, text normalization, and literal matching primitives."""

from __future__ import annotations

from .contracts import EvidencePassage, HydratedEvidence, Requirement

from .exact_evidence import CitationRef

from hashlib import sha256

from unicodedata import normalize

import json

import re

_REFERENCE = re.compile(r"^(table|figure|chart)\s+(\d+[a-z]?(?:\.\d+)*)\b", re.I)

_QUOTE = re.compile(r"^(?:find|show|quote)(?:\s+the\s+(?:passage|text))?\s+", re.I)

_NL_PREFIX = re.compile(
    r"^(?:(?:at|in|on|under|from|by|for|with)\s+)?(?:why|how|what|when|where|who|does|did|do|is|are|was|were|which|can|could|describe|explain)\b",
    re.I,
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Za-z0-9“\"\[])")

_CLAUSE_SPLIT = re.compile(r"\s*;\s*|,\s+(?:whereas|while|but)\s+|,\s+and\s+(?=[A-Za-z0-9_-]+[:\s])", re.I)

_STRICT_CODE_RE = re.compile(r"\b([a-z]{2,}[_-][a-z0-9_-]*\d+[a-z0-9_-]*|[a-z]{2,}\d+[a-z0-9_-]*)\b", re.I)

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

def literal_excerpt_request(req: Requirement) -> bool:
    """A source-only fragment is not a fact or a comparison operand."""
    return (not req.planning_reason and not req.dependencies and req.shared_entity is None
            and req.kind in {"lookup", "narrative"}
            and bool(_QUOTE.match(req.text.strip()))
            and not _NL_PREFIX.match(requested_phrase(req)))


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

def _entity_present(entity: str, text_low: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9_-]){re.escape(entity)}(?![a-z0-9_-])", text_low))

def _qualifier_present(qualifier: str, text_low: str) -> bool:
    if qualifier in _NEG_WORDS:
        return True
    synonyms = _QUALIFIER_SYNONYMS.get(qualifier, (qualifier,))
    return any(_entity_present(syn, text_low) for syn in synonyms)

def _noun_phrase(text):
    return re.sub(r"^(?:the|a|an|this|these)\s+","",normalized(text)).strip(" .")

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
    ranges = (None if part.source_sentence_ranges is None else tuple(
        (a-rel_start,b-rel_start) for a,b in part.source_sentence_ranges if rel_start <= a < b <= rel_end))
    return EvidencePassage(text=span_text, role=role, grid_verified=part.grid_verified,
                           proof_scope=part.proof_scope, source_sentence_ranges=ranges,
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
