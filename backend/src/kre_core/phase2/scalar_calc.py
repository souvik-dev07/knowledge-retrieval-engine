"""Verified scalar operand binding and pure Decimal calculator over trusted evidence (zero eval)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP
from typing import Any, Literal, Sequence

__all__ = [
    "ALLOWED_SCALAR_OPS",
    "OperandRole",
    "ROLE_PAIRS_BY_OP",
    "ROUNDING_POLICIES",
    "ScalarCalculationPlan",
    "ScalarCalculationResult",
    "ScalarOperandBinding",
    "bind_scalar_operand",
    "execute_scalar_calculation",
]

ScalarOp = Literal[
    "add",
    "subtract",
    "multiply",
    "divide",
    "delta",
    "abs_delta",
    "ratio",
    "percent",
    "percentage_change",
    "percentage_point_diff",
]
OperandRole = Literal[
    "initial_value",
    "final_value",
    "numerator",
    "denominator",
    "minuend",
    "subtrahend",
    "addend_a",
    "addend_b",
    "factor_a",
    "factor_b",
    "left",
    "right",
]
RoundingPolicy = Literal["ROUND_HALF_UP", "ROUND_HALF_EVEN"]

ALLOWED_SCALAR_OPS = frozenset({
    "add",
    "subtract",
    "multiply",
    "divide",
    "delta",
    "abs_delta",
    "ratio",
    "percent",
    "percentage_change",
    "percentage_point_diff",
})
# Canonical (left_role, right_role) semantics for every restricted operation.
# delta / percentage_change / percentage_point_diff compute final_value - initial_value (B - A for "from A to B").
ROLE_PAIRS_BY_OP: dict[str, tuple[OperandRole, OperandRole]] = {
    "add": ("addend_a", "addend_b"),
    "multiply": ("factor_a", "factor_b"),
    "subtract": ("minuend", "subtrahend"),
    "delta": ("final_value", "initial_value"),
    "abs_delta": ("final_value", "initial_value"),
    "percentage_change": ("final_value", "initial_value"),
    "percentage_point_diff": ("final_value", "initial_value"),
    "divide": ("numerator", "denominator"),
    "ratio": ("numerator", "denominator"),
    "percent": ("numerator", "denominator"),
}
_DIRECTIONAL_OPS = frozenset({"subtract", "delta", "percentage_change", "percentage_point_diff", "divide", "ratio", "percent"})
ROUNDING_POLICIES = {"ROUND_HALF_UP": ROUND_HALF_UP, "ROUND_HALF_EVEN": ROUND_HALF_EVEN}

_CURRENCY_PREFIX_MAP = {"$": "USD", "₹": "INR", "€": "EUR", "£": "GBP"}
_CURRENCY_CODE_MAP = {
    "$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD",
    "₹": "INR", "inr": "INR", "rs": "INR", "rs.": "INR", "rupee": "INR", "rupees": "INR",
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "£": "GBP", "gbp": "GBP", "pound": "GBP", "pounds": "GBP",
}
_PHYSICAL_UNIT_ALIASES = {
    "%": "percent", "percent": "percent", "pct": "percent",
    "pp": "percentage_points", "percentage point": "percentage_points", "percentage points": "percentage_points",
    "percentage_point": "percentage_points", "percentage_points": "percentage_points",
    "nm": "nm", "um": "um", "µm": "um", "μm": "um", "mm": "mm", "cm": "cm", "m": "m", "km": "km",
    "ms": "ms", "s": "s", "sec": "s", "secs": "s", "min": "min", "hr": "hr", "hrs": "hr", "h": "h",
    "bar": "bar", "mbar": "mbar", "pa": "Pa", "kpa": "kPa", "mpa": "MPa", "psi": "psi", "atm": "atm",
    "mg": "mg", "g": "g", "kg": "kg", "t": "t", "lb": "lb", "lbs": "lb",
    "ml": "mL", "l": "L",
    "hz": "Hz", "khz": "kHz", "mhz": "MHz", "ghz": "GHz", "db": "dB",
    "kb": "KB", "mb": "MB", "gb": "GB", "tb": "TB", "b": "B",
    "w": "W", "kw": "kW", "mw": "MW", "gw": "GW", "kwh": "kWh", "mwh": "MWh",
    "v": "V", "mv": "mV", "kv": "kV", "a": "A", "ma": "mA",
    "k": "K", "°c": "C", "°f": "F",
    "ppm": "ppm", "ppb": "ppb", "bps": "bps", "mbps": "Mbps", "gbps": "Gbps",
    "flops": "FLOPs", "gflops": "GFLOPs", "tflops": "TFLOPs",
}
_SPACE_NORM_RE = re.compile(r"[\u00a0\u2007\u2009\u202f\u200b]+")
_THOUSANDS_SPACE_RE = re.compile(r"(?<=\d) (?=\d{3}(?!\d))")
_NUM_CLEAN_RE = re.compile(
    r"^\s*"
    r"(?P<pre_cur>USD|INR|EUR|GBP|[$₹€£])?\s*"
    r"(?P<open_p>\()?\s*"
    r"(?P<sign>[+\-−])?\s*"
    r"(?P<inner_cur>USD|INR|EUR|GBP|[$₹€£])?\s*"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+\-]?\d+)?)"
    r"(?:\s*(?P<inner_unit>%|percentage[ _]points?|pp|pct|percent))?"
    r"\s*(?P<close_p>\))?\s*"
    r"(?P<trail>[A-Za-zµμ°%$₹€£][A-Za-z0-9µμ°%_. /]{0,20})?"
    r"\s*$",
    re.IGNORECASE,
)
_PERCENT_UNITS = frozenset({"%", "percent", "percentage_points"})


@dataclass(frozen=True)
class ScalarOperandBinding:
    """Numeric operand bound strictly to verified authorized evidence text and locator."""

    alias: str
    evidence_id: str
    source_id: str
    source_version: str
    locator: dict[str, Any]
    raw_text_span: str
    value: Decimal
    unit: str | None = None
    trust_level: str = "verified"
    role: OperandRole | None = None
    currency: str | None = None


@dataclass(frozen=True)
class ScalarCalculationPlan:
    """Restricted declarative calculation over bound scalar operands."""

    operation: ScalarOp
    left_alias: str
    right_alias: str
    scale: int = 6
    rounding: RoundingPolicy = "ROUND_HALF_UP"
    zero_denominator_policy: Literal["undefined", "error"] = "undefined"
    output_unit: str | None = None


@dataclass(frozen=True)
class ScalarCalculationResult:
    """Pure Decimal calculation output separating exact value from final formatted rounding."""

    status: Literal["COMPLETE", "EMPTY", "REJECTED_PLAN"]
    operation: str
    exact_value: str | None = None
    formatted_value: str | None = None
    is_rounded: bool = False
    rounding_policy: str = "ROUND_HALF_UP"
    scale: int = 6
    unit: str | None = None
    operand_bindings: tuple[ScalarOperandBinding, ...] = ()
    warnings: tuple[str, ...] = ()
    error: str = ""


def _parse_bound_decimal_parts(raw_span: str) -> tuple[Decimal | None, str | None, str | None, str]:
    """Parse a verified numeric span into (value, unit, currency, error).

    Handles currency prefixes/suffixes, accounting negatives, Unicode whitespace/minus,
    strict thousands grouping, decimals, percentages, scientific notation, and known physical units.
    Rejects conflicting currencies/units, unbalanced parentheses, expressions, and multiple numbers.
    """
    normalized = _SPACE_NORM_RE.sub(" ", raw_span).strip()
    # Collapse single-space thousands grouping only when unambiguous (e.g. "1 234.56").
    normalized = _THOUSANDS_SPACE_RE.sub(",", normalized)
    if re.search(r"\d\s*[+\-−*/=^]\s*\d", re.sub(r"[eE][+\-]\d+", "", normalized)):
        return None, None, None, f"unsupported_numeric_expression:{raw_span!r}"
    m = _NUM_CLEAN_RE.match(normalized)
    if not m:
        return None, None, None, f"unparseable_numeric_span:{raw_span!r}"
    open_p = m.group("open_p") or ""
    close_p = m.group("close_p") or ""
    if bool(open_p) != bool(close_p):
        return None, None, None, f"unbalanced_accounting_parentheses:{raw_span!r}"
    pre_cur_raw = (m.group("pre_cur") or "").strip()
    inner_cur_raw = (m.group("inner_cur") or "").strip()
    inner_unit_raw = (m.group("inner_unit") or "").strip()
    trail_raw = (m.group("trail") or "").strip()
    # Reject trailing prose/digits/slashes that signal multi-quantity or ambiguous spans.
    if trail_raw and re.search(r"[\d/]", trail_raw):
        return None, None, None, f"ambiguous_numeric_span:{raw_span!r}"

    currencies: list[str] = []
    units: list[str] = []
    for raw_tok in (pre_cur_raw, inner_cur_raw):
        if raw_tok:
            code = _CURRENCY_CODE_MAP.get(raw_tok.lower())
            if code:
                currencies.append(code)
    if inner_unit_raw:
        u_key = re.sub(r"\s+", " ", inner_unit_raw.lower())
        u_val = _PHYSICAL_UNIT_ALIASES.get(u_key)
        if u_val:
            units.append(u_val)
        else:
            return None, None, None, f"unrecognized_unit_in_span:{raw_span!r}"
    if trail_raw:
        t_key = re.sub(r"\s+", " ", trail_raw.lower()).rstrip(".")
        if t_key in _CURRENCY_CODE_MAP:
            currencies.append(_CURRENCY_CODE_MAP[t_key])
        elif t_key in _PHYSICAL_UNIT_ALIASES:
            units.append(_PHYSICAL_UNIT_ALIASES[t_key])
        elif t_key + "." in _CURRENCY_CODE_MAP:
            currencies.append(_CURRENCY_CODE_MAP[t_key + "."])
        else:
            return None, None, None, f"unrecognized_trailing_unit:{raw_span!r}"

    if len(set(currencies)) > 1:
        return None, None, None, f"conflicting_currency_indicators:{raw_span!r}"
    if len(set(units)) > 1:
        return None, None, None, f"conflicting_unit_indicators:{raw_span!r}"
    if currencies and units:
        return None, None, None, f"conflicting_currency_and_unit:{raw_span!r}"

    cleaned = m.group("num").replace(",", "")
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None, None, None, f"invalid_decimal:{raw_span!r}"
    sign = m.group("sign") or ""
    if open_p and close_p:
        dec = -abs(dec)
    elif sign in {"-", "−"}:
        dec = -abs(dec)

    currency = currencies[0] if currencies else None
    unit = units[0] if units else currency
    return dec, unit, currency, ""


def _canonical_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    u = _SPACE_NORM_RE.sub(" ", unit).strip()
    if not u:
        return None
    low = re.sub(r"\s+", " ", u.lower())
    if low in _CURRENCY_CODE_MAP:
        return _CURRENCY_CODE_MAP[low]
    if low in _PHYSICAL_UNIT_ALIASES:
        return _PHYSICAL_UNIT_ALIASES[low]
    return u


def _format_decimal_plain(val: Decimal) -> str:
    txt = format(val, "f")
    return txt.rstrip("0").rstrip(".") if "." in txt else txt


def bind_scalar_operand(
    *,
    alias: str,
    raw_text_span: str,
    evidence_id: str,
    source_id: str,
    source_version: str,
    evidence_text: str,
    locator: dict[str, Any],
    trust_level: str,
    explicit_unit: str | None = None,
    role: OperandRole | None = None,
) -> tuple[ScalarOperandBinding | None, str]:
    """Bind a numeric operand ONLY if its raw text span appears verbatim in verified evidence."""
    if not alias.strip():
        return None, "empty_operand_alias"
    if trust_level != "verified":
        return None, f"operand_evidence_not_verified:{evidence_id}:{trust_level}"
    if not evidence_id.strip() or not source_id.strip():
        return None, "operand_missing_source_identity"
    span = raw_text_span.strip()
    if not span or span not in evidence_text:
        return None, f"operand_span_not_found_in_evidence:{alias}:{evidence_id}"
    dec, span_unit, span_currency, err = _parse_bound_decimal_parts(span)
    if dec is None:
        return None, err
    if explicit_unit is not None and span_unit is not None:
        if _canonical_unit(explicit_unit) != _canonical_unit(span_unit):
            return None, f"operand_unit_conflict:{alias}:{span_unit}!={explicit_unit}"
    unit = _canonical_unit(explicit_unit if explicit_unit is not None else span_unit)
    currency = span_currency
    if currency is None and unit in {"USD", "INR", "EUR", "GBP"}:
        currency = unit
    return (
        ScalarOperandBinding(
            alias=alias.strip(),
            evidence_id=evidence_id.strip(),
            source_id=source_id.strip(),
            source_version=source_version.strip(),
            locator=dict(locator),
            raw_text_span=span,
            value=dec,
            unit=unit,
            trust_level=trust_level,
            role=role,
            currency=currency,
        ),
        "",
    )


def execute_scalar_calculation(
    plan: ScalarCalculationPlan,
    bindings: Sequence[ScalarOperandBinding],
) -> ScalarCalculationResult:
    """Execute a restricted pure-Decimal operation preserving full precision until final formatting."""
    if plan.operation not in ALLOWED_SCALAR_OPS:
        return ScalarCalculationResult(
            status="REJECTED_PLAN", operation=plan.operation,
            rounding_policy=plan.rounding, scale=plan.scale,
            error=f"unsupported_scalar_operation:{plan.operation}",
        )
    if plan.rounding not in ROUNDING_POLICIES:
        return ScalarCalculationResult(
            status="REJECTED_PLAN", operation=plan.operation,
            rounding_policy=str(plan.rounding), scale=plan.scale,
            error=f"unsupported_rounding_policy:{plan.rounding}",
        )
    if not isinstance(plan.scale, int) or isinstance(plan.scale, bool) or not (0 <= plan.scale <= 12):
        return ScalarCalculationResult(
            status="REJECTED_PLAN", operation=plan.operation,
            rounding_policy=plan.rounding, scale=int(plan.scale) if isinstance(plan.scale, int) else 6,
            error=f"invalid_rounding_scale:{plan.scale}",
        )

    by_alias = {b.alias: b for b in bindings}
    if plan.left_alias not in by_alias or plan.right_alias not in by_alias:
        missing = [a for a in (plan.left_alias, plan.right_alias) if a not in by_alias]
        return ScalarCalculationResult(
            status="REJECTED_PLAN", operation=plan.operation,
            rounding_policy=plan.rounding, scale=plan.scale,
            error=f"missing_bound_operand:{','.join(missing)}",
        )
    lb, rb = by_alias[plan.left_alias], by_alias[plan.right_alias]
    if lb.trust_level != "verified" or rb.trust_level != "verified":
        return ScalarCalculationResult(
            status="REJECTED_PLAN", operation=plan.operation,
            rounding_policy=plan.rounding, scale=plan.scale,
            operand_bindings=(lb, rb),
            error="unverified_operand_binding",
        )

    lu, ru = _canonical_unit(lb.unit), _canonical_unit(rb.unit)
    op = plan.operation
    lv, rv = lb.value, rb.value
    out_unit: str | None = plan.output_unit

    # Reject explicitly inverted directional operand roles (never auto-flip signs).
    if op in _DIRECTIONAL_OPS and (lb.role is not None or rb.role is not None):
        exp_l, exp_r = ROLE_PAIRS_BY_OP[op]
        if lb.role == exp_r or rb.role == exp_l:
            return ScalarCalculationResult(
                status="REJECTED_PLAN", operation=op,
                rounding_policy=plan.rounding, scale=plan.scale,
                operand_bindings=(lb, rb),
                error=f"operand_role_direction_mismatch:{op}:got=({lb.role},{rb.role}):expected=({exp_l},{exp_r})",
            )

    if op in {"add", "subtract", "delta", "abs_delta"}:
        if lu != ru and None not in (lu, ru):
            return ScalarCalculationResult(
                status="REJECTED_PLAN", operation=op,
                rounding_policy=plan.rounding, scale=plan.scale,
                operand_bindings=(lb, rb),
                error=f"incompatible_units:{lu}!={ru}",
            )
        if op == "add":
            exact = lv + rv
        elif op == "abs_delta":
            exact = abs(lv - rv)
        else:
            exact = lv - rv
        out_unit = out_unit or lu or ru
    elif op == "multiply":
        exact = lv * rv
        if out_unit is None:
            out_unit = lu if ru is None else (ru if lu is None else f"{lu}*{ru}")
    elif op == "percentage_point_diff":
        if lu not in _PERCENT_UNITS or ru not in _PERCENT_UNITS:
            return ScalarCalculationResult(
                status="REJECTED_PLAN", operation=op,
                rounding_policy=plan.rounding, scale=plan.scale,
                operand_bindings=(lb, rb),
                error=f"incompatible_units_for_percentage_point_diff:{lu}!={ru}",
            )
        exact = lv - rv
        out_unit = out_unit or "percentage_points"
    else:
        # Division-family ops: divide, ratio, percent, percentage_change
        if op in {"percent", "percentage_change", "ratio"} and lu != ru and None not in (lu, ru):
            return ScalarCalculationResult(
                status="REJECTED_PLAN", operation=op,
                rounding_policy=plan.rounding, scale=plan.scale,
                operand_bindings=(lb, rb),
                error=f"incompatible_units:{lu}!={ru}",
            )
        if rv == 0:
            if plan.zero_denominator_policy == "error":
                return ScalarCalculationResult(
                    status="REJECTED_PLAN", operation=op,
                    rounding_policy=plan.rounding, scale=plan.scale,
                    operand_bindings=(lb, rb),
                    error=f"zero_denominator:{op}",
                )
            return ScalarCalculationResult(
                status="EMPTY", operation=op,
                rounding_policy=plan.rounding, scale=plan.scale,
                operand_bindings=(lb, rb),
                warnings=(f"zero_denominator_undefined:{op}",),
            )
        if op == "divide":
            exact = lv / rv
            out_unit = out_unit or (lu if ru is None else None)
        elif op == "ratio":
            exact = lv / rv
            out_unit = out_unit or "ratio"
        elif op == "percent":
            exact = (lv / rv) * Decimal("100")
            out_unit = out_unit or "percent"
        else:  # percentage_change
            exact = ((lv - rv) / abs(rv)) * Decimal("100")
            out_unit = out_unit or "percent_change"

    quant = Decimal(10) ** (-plan.scale)
    formatted_dec = exact.quantize(quant, rounding=ROUNDING_POLICIES[plan.rounding])
    is_rounded = formatted_dec != exact
    exact_str = _format_decimal_plain(exact)
    formatted_str = format(formatted_dec, "f")
    return ScalarCalculationResult(
        status="COMPLETE",
        operation=op,
        exact_value=exact_str,
        formatted_value=formatted_str,
        is_rounded=is_rounded,
        rounding_policy=plan.rounding,
        scale=plan.scale,
        unit=out_unit,
        operand_bindings=(lb, rb),
    )
