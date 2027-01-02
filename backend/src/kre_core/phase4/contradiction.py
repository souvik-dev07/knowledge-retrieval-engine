"""Proposition-level deterministic contradiction checks for Phase 4 evidence verification.

Confirms numeric or polarity contradictions only when two statements share the same
proposition identity (entity, metric, period, units, and qualifier tokens) with no
unmatched substantive condition/variant modifiers. Uses structural token symmetric
difference rather than a domain-specific condition vocabulary list.
"""

from __future__ import annotations

import math
import re
from typing import Sequence

from src.kre_core.phase2 import normalize_morphological_stem
from src.kre_core.phase3 import ConflictingEvidencePair

from .contracts import ContradictionAssessment, ContradictionVerdict, VerifiedEvidenceItem

__all__ = ["assess_contradictions"]

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where", "which", "who",
    "are", "was", "were", "been", "being", "have", "has", "had", "does", "did", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "into", "onto", "about", "above",
    "below", "between", "under", "over", "after", "before", "during", "through", "across", "within",
    "without", "among", "against", "there", "their", "they", "them", "these", "those", "only",
    "also", "more", "most", "some", "such", "than", "then", "very", "just", "its", "not", "yes",
    "in", "on", "at", "of", "to", "by", "as", "or", "an", "be", "is",
})
_DECL_VERB_STRIP = frozenset({
    "is", "are", "was", "were", "be", "been", "being",
    "equal", "equals", "total", "totals", "totaled", "reach", "reached",
    "report", "reports", "reported", "achieve", "achieved", "measure", "measured",
    "record", "recorded", "contain", "contains", "require", "requires", "stood", "remained",
})
_POLARITY_STRIP_WORDS = frozenset({
    "not", "never", "cannot", "without", "does", "did", "done", "no", "longer",
    "is", "are", "was", "were", "can", "will", "should", "would", "could", "fails", "fail", "do",
})
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._/\-]*", re.IGNORECASE)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(%|million|billion|thousand|usd|inr|eur|gbp|ns|us|µs|μs|ms|seconds?|secs?|s|min|hrs?|mm|cm|km|m|mg|kg|g|ml|l|ghz|mhz|khz|hz|gw|mw|kw|w|mwh|kwh|wh|tflops|gflops|flops|tb|gb|mb|kb|b|mpa|kpa|pa|bar|db|bleu|f1))?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_PERIOD_RE = re.compile(
    r"\b(20\d{2}|19\d{2}|q[1-4]|fy\s?\d{2,4}|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|h[12]|ytd)\b",
    re.IGNORECASE,
)
_NEG_RE = re.compile(
    r"\b(?:does\s+not|do\s+not|did\s+not|is\s+not|are\s+not|was\s+not|were\s+not|cannot|can\s+not|never|no\s+longer|without|fails?\s+to|disabled|false|denied|prohibited|forbidden|rejected)\b",
    re.IGNORECASE,
)
_POS_OP_RE = re.compile(
    r"\b(?:supports?|requires?|enables?|allows?|permits?|enabled|true|approved|mandatory|accepted|present|available)\b",
    re.IGNORECASE,
)
_DECL_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|equals?|total(?:s|ed)?|reached|reported|achieved|measured|recorded|contains?|requires?)\b",
    re.IGNORECASE,
)

# Physical SI unit conversion table -> (dimension, factor_to_base_unit).
# Scale words (thousand/million/billion) intentionally stay separate tokens so distinct
# scale labels are never conflated into a false same-unit conversion without explicit context.
_UNIT_DIM_FACTOR: dict[str, tuple[str, float]] = {
    "ns": ("time", 1e-9), "us": ("time", 1e-6), "µs": ("time", 1e-6), "μs": ("time", 1e-6),
    "ms": ("time", 1e-3), "s": ("time", 1.0), "sec": ("time", 1.0), "secs": ("time", 1.0),
    "second": ("time", 1.0), "seconds": ("time", 1.0), "min": ("time", 60.0),
    "hr": ("time", 3600.0), "hrs": ("time", 3600.0),
    "mm": ("length", 1e-3), "cm": ("length", 1e-2), "m": ("length", 1.0), "km": ("length", 1e3),
    "mg": ("mass", 1e-6), "g": ("mass", 1e-3), "kg": ("mass", 1.0),
    "ml": ("volume", 1e-3), "l": ("volume", 1.0),
    "w": ("power", 1.0), "kw": ("power", 1e3), "mw": ("power", 1e6), "gw": ("power", 1e9),
    "wh": ("energy", 1.0), "kwh": ("energy", 1e3), "mwh": ("energy", 1e6),
    "hz": ("freq", 1.0), "khz": ("freq", 1e3), "mhz": ("freq", 1e6), "ghz": ("freq", 1e9),
    "pa": ("pressure", 1.0), "kpa": ("pressure", 1e3), "mpa": ("pressure", 1e6), "bar": ("pressure", 1e5),
    "flops": ("flops", 1.0), "gflops": ("flops", 1e9), "tflops": ("flops", 1e12),
}


def _clean_tok(raw: str) -> str:
    return raw.lower().strip(".,;:!?()[]{}\"'")


def _extract_periods(text: str) -> set[str]:
    return {re.sub(r"\s+", "", m.group(1).lower()) for m in _PERIOD_RE.finditer(text)}


def _extract_measurements(text: str) -> list[tuple[str, str, tuple[int, int]]]:
    """Return (numeric_str, canonical_unit_or_empty, span) for non-year numeric measurements."""
    out: list[tuple[str, str, tuple[int, int]]] = []
    for m in _NUMBER_RE.finditer(text):
        val = m.group(1).replace(",", "")
        unit = (m.group(2) or "").lower().strip()
        if len(val) == 4 and val.isdigit() and 1900 <= int(val) <= 2100 and not unit:
            continue
        out.append((val, unit, m.span()))
    return out


def _numbers_match(a: str, b: str) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-4, abs_tol=1e-4)
    except ValueError:
        return a == b


def _compare_measurements(va: str, ua: str, vb: str, ub: str) -> tuple[bool, bool, str]:
    """Compare two measurements -> (comparable, values_equal, display_label)."""
    if ua == ub and ua != "":
        return True, _numbers_match(va, vb), ua
    da = _UNIT_DIM_FACTOR.get(ua)
    db = _UNIT_DIM_FACTOR.get(ub)
    if da is not None and db is not None and da[0] == db[0]:
        try:
            ba = float(va) * da[1]
            bb = float(vb) * db[1]
            return True, math.isclose(ba, bb, rel_tol=1e-4, abs_tol=1e-6), f"{ua}~{ub}"
        except ValueError:
            return False, False, ""
    return False, False, ""


_PREP_CONDITION_RE = re.compile(
    r"\b(?:on|under|during|for|via|across)\s+(?:the\s+)?([A-Za-z0-9][A-Za-z0-9\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9\-]*){0,2})(?=[.,;!?]|$|\s+(?:in|at|by|of|to|with|when|while|where|and|or)\b)",
    re.IGNORECASE,
)
# Explicit identifier tags: capitalized label value ("Config A", "Variant Alpha"), digit ("Stage 1"), or mixed alnum ("EncoderV3").
_EXPLICIT_VARIANT_RE = re.compile(
    r"(?<=[A-Za-z]\s)([A-Z][A-Za-z0-9]*|\d+)\b|\b([A-Za-z]+\d+[A-Za-z0-9]*)\b|\b([A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b"
)
_REPORTING_SYNONYM_TOKS = frozenset({
    "approx", "approximately", "around", "about", "roughly", "nearly",
    "value", "amount", "figure", "level", "result",
})


def _extract_condition_phrases(text: str) -> set[str]:
    """Extract structural prepositional condition phrases (no hardcoded domain vocabulary)."""
    out: set[str] = set()
    for m in _PREP_CONDITION_RE.finditer(text):
        phrase = " ".join(
            normalize_morphological_stem(tok)
            for tok in re.findall(r"[a-z0-9]+", m.group(1).lower())
            if tok not in _STOPWORDS and tok not in _DECL_VERB_STRIP
        )
        if phrase:
            out.add(phrase)
    return out


def _extract_variant_tags(text: str, *, mask_spans: Sequence[tuple[int, int]] = ()) -> set[str]:
    """Extract structural variant/config/entity identifiers outside measurement spans."""
    chars = list(text)
    for s, e in mask_spans:
        for idx in range(max(0, s), min(len(chars), e)):
            chars[idx] = " "
    cleaned = "".join(chars)
    tags: set[str] = set()
    for m in _EXPLICIT_VARIANT_RE.finditer(cleaned):
        raw = next((g for g in m.groups() if g), "").strip()
        low = raw.lower()
        if not raw or low in _STOPWORDS:
            continue
        if len(raw) == 4 and raw.isdigit() and 1900 <= int(raw) <= 2100:
            continue
        tags.add(low)
    return tags


def _has_positive_condition_contrast(
    text_a: str,
    text_b: str,
    diff_a: set[str],
    diff_b: set[str],
    mask_a: Sequence[tuple[int, int]] = (),
    mask_b: Sequence[tuple[int, int]] = (),
) -> str:
    """Return a reason string ONLY when structural evidence shows genuinely distinct conditions/variants.

    Ordinary lexical paraphrasing (e.g. 'average delay' vs 'mean latency') returns '' so it is
    routed honestly to UNRESOLVED_HINT for semantic verification instead of claiming non-conflict.
    """
    va = _extract_variant_tags(text_a, mask_spans=mask_a)
    vb = _extract_variant_tags(text_b, mask_spans=mask_b)
    if (va - vb) and (vb - va):
        return f"distinct_variant_identifiers:{','.join(sorted(va - vb)[:2])}_vs_{','.join(sorted(vb - va)[:2])}"
    ca = _extract_condition_phrases(text_a)
    cb = _extract_condition_phrases(text_b)
    da_c = ca - cb
    db_c = cb - ca
    # Require both sides to carry distinct prepositional condition phrases whose differing tokens
    # actually correspond to the unmatched proposition tokens (not bare reporting wording).
    if da_c and db_c:
        ca_toks = {t for p in da_c for t in p.split()}
        cb_toks = {t for p in db_c for t in p.split()}
        if (diff_a & ca_toks) and (diff_b & cb_toks):
            return f"distinct_condition_phrases:{','.join(sorted(diff_a & ca_toks)[:2])}_vs_{','.join(sorted(diff_b & cb_toks)[:2])}"
    return ""


def _proposition_tokens(
    text: str,
    *,
    mask_spans: Sequence[tuple[int, int]] = (),
    strip_verbs: bool = True,
    strip_polarity: bool = False,
) -> set[str]:
    """Extract morphologically normalized tokens preserving single-char/digit variant tags."""
    if mask_spans:
        chars = list(text)
        for s, e in mask_spans:
            for idx in range(max(0, s), min(len(chars), e)):
                chars[idx] = " "
        cleaned = "".join(chars)
    else:
        cleaned = text
    out: set[str] = set()
    for raw in _TOKEN_RE.findall(cleaned):
        raw_clean = raw.strip(".,;:!?()[]{}\"'")
        tok = raw_clean.lower()
        if not tok or tok in _STOPWORDS:
            continue
        # Preserve standalone digits and uppercase/non-article single letters (e.g. "Config A" vs "Config B",
        # "Stage 1" vs "Stage 2"); drop only lowercase indefinite article "a".
        if raw_clean == "a":
            continue
        if strip_verbs and (tok in _DECL_VERB_STRIP or tok in _REPORTING_SYNONYM_TOKS):
            continue
        if strip_polarity and tok in _POLARITY_STRIP_WORDS:
            continue
        stem = tok if (len(raw_clean) == 1 or tok.isdigit()) else normalize_morphological_stem(tok)
        if strip_verbs and (stem in _DECL_VERB_STRIP or stem in _REPORTING_SYNONYM_TOKS):
            continue
        out.add(stem)
    return out


def _shared_content_tokens(text_a: str, text_b: str) -> tuple[str, ...]:
    ta = {t for t in (_clean_tok(x) for x in _TOKEN_RE.findall(text_a.lower())) if t not in _STOPWORDS and len(t) >= 3}
    tb = {t for t in (_clean_tok(x) for x in _TOKEN_RE.findall(text_b.lower())) if t not in _STOPWORDS and len(t) >= 3}
    return tuple(sorted(ta & tb))


def _check_text_pair(
    req_id: str, ev_a: str, ev_b: str, src_a: str, src_b: str,
    text_a: str, text_b: str, shared_terms: tuple[str, ...],
) -> ContradictionAssessment:
    pa, pb = _extract_periods(text_a), _extract_periods(text_b)
    if pa and pb and pa.isdisjoint(pb):
        return ContradictionAssessment(
            req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.NON_CONFLICT_SCOPE_OR_PERIOD,
            shared_terms=shared_terms, reason="distinct_period_qualifiers",
        )

    neg_a, neg_b = bool(_NEG_RE.search(text_a)), bool(_NEG_RE.search(text_b))
    na = _extract_measurements(text_a)
    nb = _extract_measurements(text_b)
    if na and nb:
        # When both statements carry unit-bearing measurements (e.g. "85 ms", "1.5 s"),
        # mask only those measurement spans so bare variant digits ("Stage 1" vs "Stage 2") remain visible.
        unit_na = [m for m in na if m[1]]
        unit_nb = [m for m in nb if m[1]]
        cmp_na = unit_na if (unit_na and unit_nb) else na
        cmp_nb = unit_nb if (unit_na and unit_nb) else nb
        spans_a = [sp for _, _, sp in cmp_na]
        spans_b = [sp for _, _, sp in cmp_nb]
        sk_a = _proposition_tokens(text_a, mask_spans=spans_a, strip_verbs=True)
        sk_b = _proposition_tokens(text_b, mask_spans=spans_b, strip_verbs=True)
        common = sk_a & sk_b
        diff_a = sk_a - sk_b
        diff_b = sk_b - sk_a

        if len(common) >= 3 and neg_a == neg_b:
            # Require positive structural evidence (variant IDs or prepositional condition phrases)
            # before classifying differing tokens as distinct conditions. Ordinary paraphrasing
            # falls through to UNRESOLVED_HINT for semantic verification.
            if diff_a and diff_b:
                cond_reason = _has_positive_condition_contrast(text_a, text_b, diff_a, diff_b, spans_a, spans_b)
                if cond_reason:
                    return ContradictionAssessment(
                        req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.NON_CONFLICT_SCOPE_OR_PERIOD,
                        shared_terms=tuple(sorted(common))[:6],
                        reason=cond_reason,
                    )
                return ContradictionAssessment(
                    req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.UNRESOLVED_HINT,
                    shared_terms=tuple(sorted(common))[:6],
                    reason="lexical_difference_requires_semantic_review",
                    requires_semantic_review=True,
                )
            # One-sided qualifier token means missing/ambiguous scope on the shorter statement:
            # never confirm a contradiction deterministically without semantic verification.
            if bool(diff_a) != bool(diff_b):
                return ContradictionAssessment(
                    req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.UNRESOLVED_HINT,
                    shared_terms=tuple(sorted(common))[:6],
                    reason="ambiguous_or_missing_scope_qualifier",
                    requires_semantic_review=True,
                )
            # Exact proposition identity (diff_a == diff_b == empty): compare compatible units.
            comparable_pairs = []
            for va, ua, _ in cmp_na:
                for vb, ub, _ in cmp_nb:
                    comp, eq, label = _compare_measurements(va, ua, vb, ub)
                    if comp:
                        comparable_pairs.append((va, ua, vb, ub, eq, label))
            if comparable_pairs:
                if any(eq for _, _, _, _, eq, _ in comparable_pairs):
                    return ContradictionAssessment(
                        req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.NON_CONFLICT_SCOPE_OR_PERIOD,
                        shared_terms=tuple(sorted(common))[:6],
                        reason="equivalent_values_compatible_units",
                    )
                if len(common) >= 4:
                    va, ua, vb, ub, _, label = comparable_pairs[0]
                    return ContradictionAssessment(
                        req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.CONFIRMED_NUMERIC,
                        shared_terms=tuple(sorted(common))[:6],
                        numeric_pair=(f"{va}{(' ' + ua) if ua else ''}", f"{vb}{(' ' + ub) if ub else ''}"),
                        reason=f"disagreeing_numeric_values_same_proposition_unit:{label}",
                    )

    pos_a, pos_b = bool(_POS_OP_RE.search(text_a)), bool(_POS_OP_RE.search(text_b))
    if neg_a != neg_b and ((neg_a and pos_b) or (neg_b and pos_a)):
        pk_a = _proposition_tokens(text_a, strip_verbs=True, strip_polarity=True)
        pk_b = _proposition_tokens(text_b, strip_verbs=True, strip_polarity=True)
        p_common = pk_a & pk_b
        p_diff_a = pk_a - pk_b
        p_diff_b = pk_b - pk_a
        if len(p_common) >= 4 and not p_diff_a and not p_diff_b:
            return ContradictionAssessment(
                req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.CONFIRMED_POLARITY,
                shared_terms=tuple(sorted(p_common))[:6],
                reason="opposing_assertion_polarity_same_proposition",
            )
        if len(p_common) >= 4 and p_diff_a and p_diff_b:
            cond_reason = _has_positive_condition_contrast(text_a, text_b, p_diff_a, p_diff_b)
            if cond_reason:
                return ContradictionAssessment(
                    req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.NON_CONFLICT_SCOPE_OR_PERIOD,
                    shared_terms=tuple(sorted(p_common))[:6],
                    reason=cond_reason,
                )
            return ContradictionAssessment(
                req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.UNRESOLVED_HINT,
                shared_terms=tuple(sorted(p_common))[:6],
                reason="lexical_difference_requires_semantic_review",
                requires_semantic_review=True,
            )

    return ContradictionAssessment(
        req_id, ev_a, ev_b, src_a, src_b, ContradictionVerdict.UNRESOLVED_HINT,
        shared_terms=shared_terms, reason="lexical_hint_insufficient_for_deterministic_confirmation",
        requires_semantic_review=True,
    )


def assess_contradictions(
    hint_pairs: Sequence[ConflictingEvidencePair],
    verified_items: Sequence[VerifiedEvidenceItem],
    *,
    max_pairs: int = 8,
) -> tuple[ContradictionAssessment, ...]:
    """Turn Phase 3 polarity hints, cross item pairs, and intra chunk statements into typed verdicts."""
    by_eid = {item.evidence_id: item for item in verified_items if item.support_role == "primary_verified"}
    results: list[ContradictionAssessment] = []
    seen: set[tuple[str, str]] = set()

    for hp in hint_pairs:
        a, b = by_eid.get(hp.evidence_id_a), by_eid.get(hp.evidence_id_b)
        if a is None or b is None:
            continue
        key = (min(a.evidence_id, b.evidence_id), max(a.evidence_id, b.evidence_id))
        if key in seen:
            continue
        seen.add(key)
        results.append(_check_text_pair(hp.requirement_id, a.evidence_id, b.evidence_id, a.source_id, b.source_id, a.text, b.text, hp.shared_terms))
        if len(results) >= max_pairs:
            return tuple(results)

    prim = list(by_eid.values())[:10]
    for i in range(len(prim)):
        for j in range(i + 1, len(prim)):
            a, b = prim[i], prim[j]
            if a.evidence_id == b.evidence_id:
                continue
            key = (min(a.evidence_id, b.evidence_id), max(a.evidence_id, b.evidence_id))
            if key in seen:
                continue
            shared = _shared_content_tokens(a.text, b.text)
            if len(shared) >= 4:
                assessment = _check_text_pair(
                    (a.requirement_ids[0] if a.requirement_ids else "R1"),
                    a.evidence_id, b.evidence_id, a.source_id, b.source_id, a.text, b.text, shared[:6],
                )
                if assessment.verdict in {ContradictionVerdict.CONFIRMED_NUMERIC, ContradictionVerdict.CONFIRMED_POLARITY}:
                    seen.add(key)
                    results.append(assessment)
                    if len(results) >= max_pairs:
                        return tuple(results)

    for item in prim:
        if item.kind in {"table", "table_row", "dataset_schema", "list"}:
            continue
        sents = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", item.text)
            if len(s.strip()) >= 20 and len(s.split()) >= 7 and _DECL_VERB_RE.search(s)
        ][:12]
        for i in range(len(sents)):
            for j in range(i + 1, len(sents)):
                shared = _shared_content_tokens(sents[i], sents[j])
                if len(shared) < 4:
                    continue
                assessment = _check_text_pair(
                    (item.requirement_ids[0] if item.requirement_ids else "R1"),
                    item.evidence_id, item.evidence_id, item.source_id, item.source_id, sents[i], sents[j], shared[:6],
                )
                if assessment.verdict in {ContradictionVerdict.CONFIRMED_NUMERIC, ContradictionVerdict.CONFIRMED_POLARITY}:
                    results.append(assessment)
                    if len(results) >= max_pairs:
                        return tuple(results)
    return tuple(results)
