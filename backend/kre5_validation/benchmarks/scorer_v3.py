"""Separately versioned v3 benchmark scorer (preserves scorer_v2 and all historical reports untouched).

Fixes substring numeric matching defects caught in Suite C:
- Strict signed Decimal comparison: -855 CANNOT match +855.
- Accounting parentheses parsed as negative: (240) -> -240.
- Explicit unit/currency/percentage-scale validation: USD != INR, 28.09% != 0.2809.
- Reports exact_match separately from within_tolerance (no universal loose tolerances).
- Multi-field required answer checking via score_signed_scalar_answer().
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from benchmarks.scorer_v2 import score_answer_v2

__all__ = [
    "SCORER_VERSION",
    "parse_signed_quantities",
    "score_answer_v3",
    "score_signed_scalar_answer",
]

SCORER_VERSION = "kre-scorer-v3"

_QTY_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<open>\()?(?P<sign>[+\-−])?\s*(?P<prefix>[$₹€£])?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?P<suffix>%|percent(?:_change|_points)?|pp|usd|inr|eur|gbp|kwh|kg|mwh|rows)?(?P<close>\))?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_UNIT_NORM = {
    "$": "USD", "usd": "USD",
    "₹": "INR", "inr": "INR",
    "€": "EUR", "eur": "EUR",
    "£": "GBP", "gbp": "GBP",
    "%": "percent", "percent": "percent", "percent_change": "percent",
    "pp": "percentage_points", "percentage_points": "percentage_points",
    "kwh": "kWh", "kg": "kg", "mwh": "MWh", "rows": "rows",
}


def _norm_unit(raw: str | None) -> str | None:
    if not raw:
        return None
    return _UNIT_NORM.get(raw.strip().lower(), raw.strip())


def parse_signed_quantities(text: str) -> list[tuple[Decimal, str | None]]:
    """Extract signed Decimal values and canonical units (never drops minus signs or parens)."""
    out: list[tuple[Decimal, str | None]] = []
    # Strip inline citation tags so IDs are never parsed as numeric answers.
    clean = re.sub(r"\[cite:[^\]]+\]", "", text or "")
    for m in _QTY_RE.finditer(clean):
        op, cl = bool(m.group("open")), bool(m.group("close"))
        if op != cl:
            continue
        raw_num = m.group("num").replace(",", "")
        try:
            val = Decimal(raw_num)
        except InvalidOperation:
            continue
        if (op and cl) or m.group("sign") in {"-", "−"}:
            val = -abs(val)
        unit = _norm_unit(m.group("suffix") or m.group("prefix"))
        out.append((val, unit))
    return out


def score_signed_scalar_answer(
    ans_text: str,
    expected_value: Decimal | str,
    *,
    expected_unit: str | None = None,
    tolerance: Decimal = Decimal("0"),
) -> dict[str, Any]:
    """Compare answer strictly using signed Decimal value and compatible canonical unit."""
    target = Decimal(str(expected_value))
    exp_u = _norm_unit(expected_unit)
    found = parse_signed_quantities(ans_text)
    exact_hit = False
    tol_hit = False
    matched_val: str | None = None
    matched_unit: str | None = None
    for val, unit in found:
        if exp_u is not None and unit is not None and unit != exp_u:
            continue
        if exp_u == "percent" and unit is None and abs(val) < Decimal("1") and abs(target) >= Decimal("1"):
            # Do not equate fractional 0.2809 with percentage 28.09%.
            continue
        diff = abs(val - target)
        # Strict sign agreement: opposite signs can never match even if near zero unless both are zero.
        if target != 0 and val != 0 and (target > 0) != (val > 0):
            continue
        if diff == 0:
            exact_hit = True
            tol_hit = True
            matched_val, matched_unit = str(val), unit
            break
        if diff <= tolerance:
            tol_hit = True
            matched_val, matched_unit = str(val), unit
    return {
        "scorer_version": SCORER_VERSION,
        "expected_value": str(target),
        "expected_unit": exp_u,
        "tolerance": str(tolerance),
        "exact_match": exact_hit,
        "within_tolerance": tol_hit,
        "matched_value": matched_val,
        "matched_unit": matched_unit,
    }


def score_answer_v3(
    *,
    ans_text: str,
    status: str,
    reason: str,
    error: str,
    cited_items: list[dict[str, Any]],
    delivered_items: list[dict[str, Any]],
    gt_row: dict[str, Any],
) -> dict[str, Any]:
    """Score one answer with v3 strict signed Decimal matching (preserves scorer_v2 separately)."""
    base = dict(score_answer_v2(
        ans_text=ans_text, status=status, reason=reason, error=error,
        cited_items=cited_items, delivered_items=delivered_items, gt_row=gt_row,
    ))
    base["scorer_version"] = SCORER_VERSION
    if base["operational_error"] or base["score_basis"] in {"abstention_state", "partial_state_consistent", "unexpected_abstain", "symbolic_dimension"}:
        return base
    if base["score_basis"] == "leading_numeric_exact":
        pref = str(gt_row.get("preferred_answer") or "")
        p_qtys = parse_signed_quantities(pref)
        if p_qtys:
            exp_val, exp_unit = p_qtys[0]
            # Infer unit words like "million USD" / "percent" cleanly from leading answer text.
            if exp_unit is None and "percent" in pref[:40].lower():
                exp_unit = "percent"
            elif exp_unit is None and "usd" in pref[:40].lower():
                exp_unit = "USD"
            elif exp_unit is None and "inr" in pref[:40].lower():
                exp_unit = "INR"
            tol = Decimal("0.01") if ("." in str(exp_val)) else Decimal("0")
            sc = score_signed_scalar_answer(ans_text, exp_val, expected_unit=exp_unit, tolerance=tol)
            base["exact_numeric_match"] = sc["exact_match"]
            base["within_tolerance"] = sc["within_tolerance"]
            base["asked_intent_ok"] = sc["within_tolerance"]
            base["strict_full_key_ok"] = sc["within_tolerance"] and base["doc_hit"]
            base["grounded_ok"] = sc["within_tolerance"] and base["doc_hit"] and bool(cited_items)
            base["score_basis"] = "signed_decimal_exact" if sc["exact_match"] else ("signed_decimal_tolerance" if sc["within_tolerance"] else "signed_decimal_mismatch")
    return base
