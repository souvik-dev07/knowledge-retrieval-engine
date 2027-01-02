"""Deterministic Slice 1 query normalization and exact-reference parsing."""

from __future__ import annotations

import re
from typing import Any, Sequence

from .contracts import ExactReference

__all__ = [
    "normalize_query_text",
    "parse_exact_references",
]

_WS_RE = re.compile(r"\s+")
_EVIDENCE_ID_RE = re.compile(r"\b(ev_[0-9a-f]{16})\b")
_CHUNK_ID_RE = re.compile(r"\b(ck_[0-9a-f]{16})\b")
_EQ_REF_RE = re.compile(r"\b(?:eq(?:uation)?\.?\s*:?\s*\(?(\d+[a-z]?)\)?)\b", re.IGNORECASE)
_TABLE_REF_RE = re.compile(r"\btable\s+(\d+)\b", re.IGNORECASE)
_FIGURE_REF_RE = re.compile(r"\b(?:figure|fig\.?)\s+(\d+)\b", re.IGNORECASE)
_SECTION_REF_RE = re.compile(r"\b(?:section|sec\.?)\s+(\d+(?:\.\d+)*)\b", re.IGNORECASE)
_APPENDIX_REF_RE = re.compile(r"\bappendix\s+([A-Z](?:\.\d+)*)\b", re.IGNORECASE)
_SLIDE_MULTI_RE = re.compile(r"\bslides?\s+(\d+(?:\s*(?:,|and|&|to|-|–)\s*\d+)*)\b", re.IGNORECASE)
_PAGE_MULTI_RE = re.compile(r"\bpages?\s+(\d+(?:\s*(?:,|and|&|to|-|–)\s*\d+)*)\b", re.IGNORECASE)
_QUOTED_RE = re.compile(r'"([^"]{3,240})"')


def _expand_num_list(spec: str, *, max_items: int = 8) -> list[str]:
    nums: list[str] = []
    # Expand small ranges like "7-9" or "7 to 9" safely.
    for rm in re.finditer(r"(\d+)\s*(?:to|-|–)\s*(\d+)", spec, re.IGNORECASE):
        a, b = int(rm.group(1)), int(rm.group(2))
        if 0 < a <= b and (b - a) < max_items:
            nums.extend(str(x) for x in range(a, b + 1))
    scrub = re.sub(r"\d+\s*(?:to|-|–)\s*\d+", " ", spec, flags=re.IGNORECASE)
    nums.extend(re.findall(r"\d+", scrub))
    seen: list[str] = []
    for n in nums:
        if n not in seen:
            seen.append(n)
        if len(seen) >= max_items:
            break
    return seen


def normalize_query_text(query: str) -> str:
    """Collapse redundant whitespace while preserving symbols, signs, numbers, and quotes."""
    return _WS_RE.sub(" ", query.strip())


def _detect_unique_source_hint(
    query: str,
    available_sources: Sequence[dict[str, Any]],
) -> str | None:
    """Return a source_id only when the query unambiguously names a single source ID."""
    q_low = query.lower()
    matched_ids: list[str] = []
    for src in available_sources:
        sid = str(src.get("source_id", ""))
        if sid and sid.lower() in q_low:
            matched_ids.append(sid)
    if len(matched_ids) == 1:
        return matched_ids[0]
    return None


def parse_exact_references(
    query: str,
    available_sources: Sequence[dict[str, Any]] = (),
) -> tuple[ExactReference, ...]:
    """Extract deterministic exact references without guessing or dropping qualifiers."""
    refs: list[ExactReference] = []
    seen: set[tuple[str, str]] = set()
    source_hint = _detect_unique_source_hint(query, available_sources)

    def _add(kind: str, raw: str, norm: str, hint: str | None = source_hint) -> None:
        key = (kind, norm)
        if key in seen:
            return
        seen.add(key)
        refs.append(
            ExactReference(
                ref_kind=kind,  # type: ignore[arg-type]
                raw_value=raw,
                normalized_value=norm,
                source_hint=hint,
            )
        )

    for m in _EVIDENCE_ID_RE.finditer(query):
        _add("evidence_id", m.group(1), m.group(1), source_hint)

    for m in _CHUNK_ID_RE.finditer(query):
        _add("chunk_id", m.group(1), m.group(1), source_hint)

    for m in _QUOTED_RE.finditer(query):
        span = m.group(1).strip()
        if len(span) >= 3:
            _add("quoted_passage", m.group(0), span, source_hint)

    for m in _EQ_REF_RE.finditer(query):
        _add("equation_tag", m.group(0), m.group(1).lower(), source_hint)

    for m in _TABLE_REF_RE.finditer(query):
        _add("table_number", m.group(0), m.group(1), source_hint)

    for m in _FIGURE_REF_RE.finditer(query):
        _add("figure_number", m.group(0), m.group(1), source_hint)

    for m in _SECTION_REF_RE.finditer(query):
        _add("section_number", m.group(0), m.group(1), source_hint)

    for m in _APPENDIX_REF_RE.finditer(query):
        _add("section_number", m.group(0), f"appendix {m.group(1).lower()}", source_hint)

    for m in _SLIDE_MULTI_RE.finditer(query):
        for n in _expand_num_list(m.group(1)):
            _add("slide_number", m.group(0), n, source_hint)

    for m in _PAGE_MULTI_RE.finditer(query):
        for n in _expand_num_list(m.group(1)):
            _add("page_number", m.group(0), n, source_hint)

    if source_hint is not None and not refs:
        _add("source_id", source_hint, source_hint, source_hint)

    return tuple(refs)
