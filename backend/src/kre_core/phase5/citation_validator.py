"""Fail-closed post-generation citation and numeric grounding checks for Phase 5."""

from __future__ import annotations

import re

from src.kre_core.phase4 import EvidencePacket

from .contracts import AnswerCitation

__all__ = [
    "check_authoritative_values_preserved",
    "check_magnitude_unit_consistency",
    "extract_inline_citation_ids",
    "format_deterministic_structured_answer",
    "validate_answer_citations",
]

_CITE_TAG_RE = re.compile(r"\[cite:([^\]]+)\]")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d{2,})(?![A-Za-z0-9_])")
_ANY_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d+)(?![A-Za-z0-9_])")
_SIGNED_NUM_RE = re.compile(r"(?:(\()|([−-]))?\s*[$€£₹]?\s*(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d+)\s*(?(1)\)|)")
_MAG_PAIR_RE = re.compile(
    r"(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d+)\s+(thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)
_PCT_PT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(percentage\s+points?|bps|basis\s+points?)\b", re.IGNORECASE)


def extract_inline_citation_ids(answer_text: str) -> tuple[str, ...]:
    """Return deduplicated citation IDs extracted from `[cite:<id>]` tags in order."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _CITE_TAG_RE.finditer(answer_text or ""):
        for part in m.group(1).split(","):
            cid = re.sub(r"^(?:cite:)+", "", part.strip(), flags=re.IGNORECASE).strip()
            if cid and cid not in seen:
                seen.add(cid)
                out.append(cid)
    return tuple(out)


def _structured_citation_locator(sr) -> dict:
    """Retain physical page provenance of verified structured PDF rows."""
    loc = {"kind": sr.locator_kind, "record_count": len(sr.record_locators)}
    if sr.locator_kind == "pdf_table_row" and sr.record_locators:
        pages = [r.get("pdf_page_number") for r in sr.record_locators]
        if all(isinstance(p, int) and not isinstance(p, bool) and p > 0 for p in pages):
            unique = sorted(set(pages))
            loc["pdf_page_numbers"] = unique
            if len(unique) == 1:
                loc["pdf_page_number"] = unique[0]
    return loc


def _allowed_citation_map(packet: EvidencePacket) -> dict[str, AnswerCitation]:
    allowed: dict[str, AnswerCitation] = {}
    for item in packet.verified_evidence:
        if item.trust_level == "verified" and item.citation_status.value == "valid":
            allowed[item.evidence_id] = AnswerCitation(
                citation_id=item.citation_id,
                evidence_id=item.evidence_id,
                source_id=item.source_id,
                source_version=item.source_version,
                kind=item.kind,
                locator=dict(item.locator),
                trust_level=item.trust_level,
            )
    for sr in packet.structured_results:
        if sr.verified and sr.direct_answer_eligible:
            key = f"{sr.dataset_id}:{sr.sheet_id}"
            allowed[key] = AnswerCitation(
                citation_id=f"struct_{sr.selection_digest[:12] or sr.requirement_id}",
                evidence_id=key,
                source_id=sr.source_id,
                source_version=sr.source_version,
                kind="structured_execution",
                locator=_structured_citation_locator(sr),
                trust_level="verified",
            )
    return allowed


def _norm_num(s: str) -> str:
    return s.replace(",", "").rstrip("0").rstrip(".") if "." in s else s.replace(",", "")


def validate_answer_citations(
    answer_text: str,
    packet: EvidencePacket,
) -> tuple[tuple[AnswerCitation, ...], tuple[str, ...], tuple[str, ...]]:
    """Validate inline citations and multi-digit numeric tokens strictly against verified packet items."""
    allowed = _allowed_citation_map(packet)
    cited_ids = extract_inline_citation_ids(answer_text)
    valid: list[AnswerCitation] = []
    invalid: list[str] = []
    for cid in cited_ids:
        if cid in allowed:
            valid.append(allowed[cid])
        else:
            invalid.append(cid)

    # Numeric grounding check strictly against text from verified_evidence + verified structured_results.
    corpus_parts: list[str] = [item.text for item in packet.verified_evidence if item.evidence_id in allowed]
    for sr in packet.structured_results:
        if sr.verified:
            corpus_parts.append(str(sr.computed_values))
            corpus_parts.append(str(sr.rows[:15]))
    corpus = " ".join(corpus_parts)
    corpus_nums = {_norm_num(m.group(1)) for m in _NUM_RE.finditer(corpus)}

    # Strip `[cite:...]` tags before scanning answer numbers so evidence IDs are not flagged.
    answer_prose = _CITE_TAG_RE.sub("", answer_text or "")
    ungrounded: list[str] = []
    seen_num: set[str] = set()
    for m in _NUM_RE.finditer(answer_prose):
        raw_n = m.group(1)
        nn = _norm_num(raw_n)
        if nn in corpus_nums or raw_n in seen_num:
            continue
        # Ignore small list indices like 10? No, keep >=2 digits strict except round 10/100 only if not in corpus.
        seen_num.add(raw_n)
        ungrounded.append(raw_n)

    return tuple(valid), tuple(invalid), tuple(ungrounded)


def check_authoritative_values_preserved(
    answer_text: str,
    packet: EvidencePacket,
) -> tuple[str, ...]:
    """Detect when a mixed narrative LLM answer omits or alters signed verified computed values."""
    prose = _CITE_TAG_RE.sub("", answer_text or "")
    prose_nums = {_norm_num(m.group(1)) for m in _ANY_NUM_RE.finditer(prose)}
    neg_prose_nums = {
        _norm_num(m.group(3))
        for m in _SIGNED_NUM_RE.finditer(prose)
        if m.group(1) or m.group(2)
    }
    mismatches: list[str] = []
    for sr in packet.structured_results:
        if not (sr.verified and sr.direct_answer_eligible and sr.computed_values):
            continue
        for alias, raw_val in sr.computed_values.items():
            if raw_val is None or isinstance(raw_val, bool):
                continue
            s_val = str(raw_val).strip()
            if not s_val or not re.match(r"^-?\d+(?:\.\d+)?$", s_val):
                continue
            is_neg = s_val.startswith("-") and float(s_val) != 0.0
            abs_val = s_val.lstrip("-")
            norm_expected = _norm_num(abs_val)
            if is_neg:
                if norm_expected in neg_prose_nums:
                    continue
                mismatches.append(f"{alias}:{s_val}")
                continue
            if norm_expected in prose_nums:
                continue
            mismatches.append(f"{alias}:{s_val}")
    return tuple(mismatches)


def check_magnitude_unit_consistency(
    answer_text: str,
    packet: EvidencePacket,
) -> tuple[str, ...]:
    """Flag ungrounded thousand/million/billion or percentage-point shifts against verified evidence."""
    prose = _CITE_TAG_RE.sub("", answer_text or "")
    allowed = _allowed_citation_map(packet)
    corpus = " ".join(item.text for item in packet.verified_evidence if item.evidence_id in allowed)
    # Build (normalized_number -> set of observed magnitude words) in verified evidence.
    ev_mags: dict[str, set[str]] = {}
    for m in _MAG_PAIR_RE.finditer(corpus):
        ev_mags.setdefault(_norm_num(m.group(1)), set()).add(m.group(2).lower())
    issues: list[str] = []
    for m in _MAG_PAIR_RE.finditer(prose):
        num = _norm_num(m.group(1))
        mag = m.group(2).lower()
        if num in ev_mags and mag not in ev_mags[num]:
            tag = f"magnitude_mismatch:{num}:{mag}"
            if tag not in issues:
                issues.append(tag)
    # Flag 'percentage points' / 'bps' claims if absent from verified evidence prose.
    corpus_low = corpus.lower()
    for m in _PCT_PT_RE.finditer(prose):
        unit_kind = m.group(2).lower()
        if "percentage point" in unit_kind and "percentage point" not in corpus_low:
            tag = f"unit_mismatch:{_norm_num(m.group(1))}:percentage_points"
            if tag not in issues:
                issues.append(tag)
        elif ("bps" in unit_kind or "basis point" in unit_kind) and ("bps" not in corpus_low and "basis point" not in corpus_low):
            tag = f"unit_mismatch:{_norm_num(m.group(1))}:bps"
            if tag not in issues:
                issues.append(tag)
    return tuple(issues)


def format_deterministic_structured_answer(packet: EvidencePacket) -> tuple[str, tuple[AnswerCitation, ...]]:
    """Format an exact, zero-generative-LLM answer directly from verified structured results."""
    parts: list[str] = []
    cits: list[AnswerCitation] = []
    for sr in packet.structured_results:
        if not (sr.verified and sr.direct_answer_eligible):
            continue
        ev_key = f"{sr.dataset_id}:{sr.sheet_id}"
        if sr.computed_values:
            ext_map = getattr(sr, "extrema_labels", {}) or {}
            kv_parts: list[str] = []
            for k, v in sr.computed_values.items():
                unit_sfx = f" {sr.units[k]}" if sr.units.get(k) else ""
                labels = ext_map.get(k) or ()
                if labels:
                    shown = ", ".join(str(x) for x in labels[:10])
                    if len(labels) > 1:
                        tie_note = f", tied: {len(labels)}" if len(labels) <= 10 else f", +{len(labels) - 10} more"
                        kv_parts.append(f"{shown} ({k}={v}{unit_sfx}{tie_note})")
                    else:
                        kv_parts.append(f"{shown} ({k}={v}{unit_sfx})")
                else:
                    kv_parts.append(f"{k}={v}{unit_sfx}")
            parts.append(f"{', '.join(kv_parts)} [cite:{ev_key}]")
        elif sr.rows:
            preview = "; ".join(
                ", ".join(f"{k}={v}" for k, v in row.items())
                for row in sr.rows[:5]
            )
            parts.append(f"{preview} [cite:{ev_key}]")
        cits.append(
            AnswerCitation(
                citation_id=f"struct_{sr.selection_digest[:12] or sr.requirement_id}",
                evidence_id=ev_key,
                source_id=sr.source_id,
                source_version=sr.source_version,
                kind="structured_execution",
                locator=_structured_citation_locator(sr),
                trust_level="verified",
            )
        )
    return "\n".join(parts), tuple(cits)
