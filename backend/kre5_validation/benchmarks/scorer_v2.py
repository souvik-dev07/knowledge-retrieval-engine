"""Separately versioned v2 benchmark scorer (preserves original frozen reports untouched).

Fixes proven v1 scorer defects:
- Short symbolic answers (e.g. "N by N.", "D by N.") including "N x N" / "N × N" equivalents.
- Leading numeric/percentage targets with parenthetical formulas (e.g. "28.09% (30,739 / 109,417 × 100).")
  without falsely accepting answers that only echo denominator digits.
- Valid non-PDF locators (DOCX without pdf_page_number, PPTX slide/page normalization).
- Consistent PARTIAL support semantics between strict_full_key_ok and grounded_ok.
- Strict separation of operational errors (never credited as abstention or correct answers).
"""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Any

__all__ = ["SCORER_VERSION", "score_answer_v2"]

SCORER_VERSION = "kre-scorer-v2"

_CITE_TAG_RE = re.compile(r"\[cite:[^\]]+\]")
_LEADING_NUM_RE = re.compile(r"^\s*(?:about|approx(?:imately)?|~)?\s*[₹$€£]?\s*([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(%|usd|inr|eur|gbp|million|billion)?(?:\s*\(|[\s.,;]|$)", re.IGNORECASE)
_ANY_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_SYM_DIM_RE = re.compile(r"^\s*([A-Za-z])\s+(?:by|x|×)\s+([A-Za-z])\s*\.?\s*$", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_STOP = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has", "had",
    "not", "but", "can", "into", "over", "than", "then", "also", "such", "all", "its", "their", "they",
    "what", "when", "where", "which", "who", "how", "why", "yes", "cite", "by", "of", "in", "on", "to",
    "is", "it", "an", "as", "at", "or",
})


def _is_operational_error(status: str, reason: str, error: str) -> bool:
    blob = f"{reason} {error}".lower()
    return (
        status == "error"
        or "budget_exhausted" in blob
        or "throttlingexception" in blob
        or "semantic_verifier_error:" in blob
        or "answer_generation_error:" in blob
    )


def _norm_nums(text: str) -> list[Decimal]:
    out: list[Decimal] = []
    for m in _ANY_NUM_RE.finditer(text or ""):
        try:
            out.append(Decimal(m.group(1).replace(",", "")))
        except Exception:
            pass
    return out


def _tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall((text or "").lower()) if t not in _STOP}


def _extract_expected_locators(gt_row: dict[str, Any]) -> tuple[set[str], list[tuple[str, int | None, int | None]]]:
    stems: set[str] = set()
    specs: list[tuple[str, int | None, int | None]] = []
    for es in (gt_row.get("expected_sources") or []):
        if isinstance(es, dict):
            stem = Path(str(es.get("document", ""))).stem.lower()
            loc = es.get("locator") or {}
            pdf_p = loc.get("page") if isinstance(loc, dict) and isinstance(loc.get("page"), int) else None
            slide_p = loc.get("slide") if isinstance(loc, dict) and isinstance(loc.get("slide"), int) else None
        else:
            stem, pdf_p, slide_p = Path(str(es)).stem.lower(), None, None
        if stem:
            stems.add(stem)
            specs.append((stem, pdf_p, slide_p))
    return stems, specs


def _source_matches(expected_stem: str, got_sid: str) -> bool:
    es = expected_stem.lower().replace(" ", "_")
    gs = got_sid.lower().replace(" ", "_")
    return es == gs or gs.startswith(es) or es in gs


def _gold_delivered(specs: list[tuple[str, int | None, int | None]], delivered_items: list[dict[str, Any]]) -> bool:
    if not specs:
        return True
    for es, epdf, eslide in specs:
        found = False
        for it in delivered_items:
            gs = str(it.get("sid", ""))
            if not _source_matches(es, gs):
                continue
            loc = it.get("loc") or {}
            # DOCX/CSV/XLSX without physical pdf_page_number match on authorized source_id.
            if epdf is None and eslide is None:
                found = True
                break
            got_p = loc.get("pdf_page_number")
            got_s = loc.get("slide_number") or loc.get("slide")
            if epdf is not None and got_p == epdf:
                found = True
                break
            if eslide is not None and (got_s == eslide or got_p == eslide):
                found = True
                break
        if not found:
            return False
    return True


def score_answer_v2(
    *,
    ans_text: str,
    status: str,
    reason: str,
    error: str,
    cited_items: list[dict[str, Any]],
    delivered_items: list[dict[str, Any]],
    gt_row: dict[str, Any],
) -> dict[str, Any]:
    """Score one answer independently against ground truth with consistent v2 definitions."""
    exp_state = str(gt_row.get("expected_state", "COMPLETE"))
    pref = str(gt_row.get("preferred_answer") or "")
    cat = str(gt_row.get("category", ""))
    exp_stems, exp_specs = _extract_expected_locators(gt_row)
    op_err = _is_operational_error(status, reason, error)
    gold_ok = _gold_delivered(exp_specs, delivered_items)
    cited_sids = [str(it.get("sid", "")) for it in cited_items]
    doc_hit = all(any(_source_matches(es, cs) for cs in cited_sids) for es in exp_stems) if exp_stems else True

    if op_err:
        return {
            "scorer_version": SCORER_VERSION, "expected_state": exp_state, "operational_error": True,
            "gold_evidence_delivered": gold_ok, "doc_hit": doc_hit,
            "asked_intent_ok": False, "strict_full_key_ok": False, "grounded_ok": False,
            "score_basis": "operational_error",
        }

    prose = _CITE_TAG_RE.sub("", ans_text or "")
    low_ans = prose.lower()
    is_abstain = (
        status in {"abstained", "clarification_required", "contradictory", "unsupported"}
        or "insufficient_evidence" in low_ans
        or "cannot answer reliably" in low_ans
    )

    if exp_state in {"CLARIFICATION_REQUIRED", "NO_SUPPORT"}:
        return {
            "scorer_version": SCORER_VERSION, "expected_state": exp_state, "operational_error": False,
            "gold_evidence_delivered": True, "doc_hit": True,
            "asked_intent_ok": is_abstain, "strict_full_key_ok": is_abstain, "grounded_ok": is_abstain,
            "score_basis": "abstention_state",
        }
    if exp_state == "PARTIAL":
        # Consistent v2 rule: partial or explicit safe abstention on missing operand passes asked/grounded/strict equally.
        ok_partial = status == "partial_answer" or (is_abstain and "R2" in (reason or ""))
        return {
            "scorer_version": SCORER_VERSION, "expected_state": exp_state, "operational_error": False,
            "gold_evidence_delivered": gold_ok, "doc_hit": doc_hit,
            "asked_intent_ok": is_abstain or status == "partial_answer",
            "strict_full_key_ok": ok_partial,
            "grounded_ok": ok_partial,
            "score_basis": "partial_state_consistent",
        }
    if is_abstain or not prose.strip():
        return {
            "scorer_version": SCORER_VERSION, "expected_state": exp_state, "operational_error": False,
            "gold_evidence_delivered": gold_ok, "doc_hit": doc_hit,
            "asked_intent_ok": False, "strict_full_key_ok": False, "grounded_ok": False,
            "score_basis": "unexpected_abstain",
        }

    # 1. Short symbolic dimension answers ("N by N.", "D by N.").
    m_sym = _SYM_DIM_RE.match(pref)
    if m_sym:
        a, b = m_sym.group(1), m_sym.group(2)
        sym_pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(a)}\s*(?:by|x|×)\s*{re.escape(b)}(?![A-Za-z0-9])", re.IGNORECASE)
        hit = bool(sym_pat.search(prose))
        return {
            "scorer_version": SCORER_VERSION, "expected_state": exp_state, "operational_error": False,
            "gold_evidence_delivered": gold_ok, "doc_hit": doc_hit,
            "asked_intent_ok": hit, "strict_full_key_ok": hit and doc_hit,
            "grounded_ok": hit and doc_hit and bool(cited_items),
            "score_basis": "symbolic_dimension",
        }

    # 2. Leading numeric / percentage target (handles "28.09% (30,739 / 109,417 × 100)." cleanly).
    m_lead = _LEADING_NUM_RE.match(pref)
    if m_lead:
        try:
            target = Decimal(m_lead.group(1).replace(",", ""))
            ans_nums = _norm_nums(prose)
            num_hit = any(abs(n - target) <= Decimal("0.02") for n in ans_nums)
            return {
                "scorer_version": SCORER_VERSION, "expected_state": exp_state, "operational_error": False,
                "gold_evidence_delivered": gold_ok, "doc_hit": doc_hit,
                "asked_intent_ok": num_hit, "strict_full_key_ok": num_hit and doc_hit,
                "grounded_ok": num_hit and doc_hit and bool(cited_items),
                "score_basis": "leading_numeric_exact",
            }
        except Exception:
            pass

    # 3. Lexical fallback for narrative answers (clearly labeled as lexical proxy).
    gt_toks = _tokens(pref)
    ans_toks = _tokens(prose)
    cov = (len(gt_toks & ans_toks) / len(gt_toks)) if gt_toks else 0.0
    asked_ok = cov >= 0.40
    strict_ok = (cov >= 0.60) and doc_hit
    return {
        "scorer_version": SCORER_VERSION, "expected_state": exp_state, "operational_error": False,
        "gold_evidence_delivered": gold_ok, "doc_hit": doc_hit,
        "asked_intent_ok": asked_ok, "strict_full_key_ok": strict_ok,
        "grounded_ok": strict_ok and bool(cited_items),
        "term_coverage": round(cov, 3), "score_basis": f"lexical_proxy_{cat}",
    }
