"""Source-backed mathematical structure verification using pdftohtml XML glyph geometry."""

from __future__ import annotations

import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "FormulaVerificationResult",
    "PageXmlSpans",
    "SourceMathGeometry",
    "XmlTextSpan",
    "extract_page_xml_spans",
    "extract_region_math_geometry",
    "verify_latex_against_geometry",
]

_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_PUA_CHARS_RE = re.compile(r"[\ue000-\uf8ff]")
_EQ_TAG_RE = re.compile(r"\((\d+)\)\s*$")
_MATH_FUNCS = ("softmax", "sin", "cos", "tan", "min", "max", "exp", "log")
_UNICODE_MINUS = "\u2212"
_UNICODE_PRIME = "\u2032"
_ACCENT_CMDS = ("dot", "ddot", "hat", "widehat", "tilde", "widetilde", "bar", "overline", "vec")
_SOURCE_ACCENT_MAP = {
    "\u0307": "dot",
    "\u02d9": "dot",
    "\u0308": "ddot",
    "\u0302": "hat",
    "\u02c6": "hat",
    "\u0303": "tilde",
    "\u02dc": "tilde",
    "\u0304": "bar",
    "\u00af": "bar",
    "\u20d7": "vec",
}
_MATRIX_ENV_RE = re.compile(
    r"\\begin\{(pmatrix|bmatrix|matrix|vmatrix|Bmatrix|Vmatrix|array)\}(?:\{[^{}]*\})?(.*?)\\end\{\1\}",
    re.DOTALL,
)
_FRAC_EXP_ATTACH_RE = re.compile(r"\\frac\s*\{[^{}]+\}\s*\{[^{}]+\}\s*\^")
_ZERO_SUB_RE = re.compile(r"\b([A-Za-z])_?\{?0\}?(?![A-Za-z0-9])")
_ONE_SUB_RE = re.compile(r"\b([A-Za-z])_?\{?1\}?(?![A-Za-z0-9])")


@dataclass(frozen=True)
class XmlTextSpan:
    """Single positioned text span extracted from pdftohtml -xml."""

    text: str
    top: float
    left: float
    width: float
    height: float
    font: str

    @property
    def bottom(self) -> float:
        return self.top + self.height

    @property
    def right(self) -> float:
        return self.left + self.width


@dataclass(frozen=True)
class PageXmlSpans:
    """All positioned spans and coordinate dimensions for one PDF page."""

    page_number: int
    width: float
    height: float
    spans: tuple[XmlTextSpan, ...]


@dataclass(frozen=True)
class SourceMathGeometry:
    """Superscripts, subscripts, functions, and tags derived from source PDF geometry."""

    superscripts: tuple[str, ...]
    subscripts: tuple[str, ...]
    functions: tuple[str, ...]
    eq_tags: tuple[str, ...]
    baseline_height: float
    span_count: int


@dataclass(frozen=True)
class FormulaVerificationResult:
    """Outcome of verifying a LaTeX expression against source PDF geometry."""

    passed: bool
    warnings: tuple[str, ...]
    source_available: bool
    checked_superscripts: tuple[str, ...] = ()
    checked_subscripts: tuple[str, ...] = ()


def _normalize_math_text(text: str) -> str:
    cleaned = _PUA_CHARS_RE.sub("", text)
    return (
        cleaned.replace(_UNICODE_MINUS, "-")
        .replace(_UNICODE_PRIME, "'")
        .replace("\u2033", "''")
        .replace("\u00b7", "*")
        .replace("\u221e", "infty")
        .strip()
    )


def _normalize_latex_for_match(latex: str) -> str:
    compact = re.sub(r"\s+", "", latex)
    compact = compact.replace(_UNICODE_MINUS, "-").replace(_UNICODE_PRIME, "'").replace("\u2033", "''")
    compact = compact.replace(r"\prime", "'").replace(r"\times", "×").replace(r"\infty", "infty").replace("\u221e", "infty")
    compact = re.sub(r"\\(?:text|mathrm|textrm|mathit)\{([^{}]*)\}", r"\1", compact)
    compact = compact.replace(r"\_", "_")
    return compact


def _extract_script_tokens(raw: str) -> list[str]:
    """Split a grouped pdftohtml script span (e.g. 'h=1j=1' or 'x,y)∈Zt=1') into atomic tokens."""
    norm = re.sub(r"\s+", "", raw).replace(_UNICODE_MINUS, "-").replace(_UNICODE_PRIME, "'")
    norm = re.sub(r"([A-Z])([a-z])(?==)", r"\1 \2", norm)
    return [tok for tok in re.findall(r"[A-Za-z]+'*(?:_\w+)?|\d+(?:\.\d+)?", norm) if tok]


def _parse_page_xml(xml_text: str, page_number: int) -> PageXmlSpans | None:
    cleaned = _CTRL_CHARS_RE.sub("", xml_text)
    if not cleaned.strip():
        return None
    try:
        root = ET.fromstring(cleaned)
    except ET.ParseError:
        return None

    for page_el in root.findall(".//page"):
        if int(page_el.attrib.get("number", "0")) != page_number:
            continue
        pw = float(page_el.attrib.get("width", "0"))
        ph = float(page_el.attrib.get("height", "0"))
        spans: list[XmlTextSpan] = []
        for t_el in page_el.findall("text"):
            raw = _normalize_math_text("".join(t_el.itertext()))
            if not raw:
                continue
            spans.append(
                XmlTextSpan(
                    text=raw,
                    top=float(t_el.attrib.get("top", "0")),
                    left=float(t_el.attrib.get("left", "0")),
                    width=float(t_el.attrib.get("width", "0")),
                    height=float(t_el.attrib.get("height", "0")),
                    font=t_el.attrib.get("font", ""),
                )
            )
        return PageXmlSpans(page_number=page_number, width=pw, height=ph, spans=tuple(spans))
    return None


def extract_page_xml_spans(pdf_path: Path, page_number: int) -> PageXmlSpans | None:
    """Extract positioned text spans with heights for a single PDF page via pdftohtml."""
    if not pdf_path.is_file():
        return None
    try:
        proc = subprocess.run(
            ["pdftohtml", "-xml", "-f", str(page_number), "-l", str(page_number), "-stdout", str(pdf_path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    return _parse_page_xml(proc.stdout, page_number)


def _group_adjacent_spans(spans: list[XmlTextSpan], max_gap: float = 5.0) -> list[str]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (round(s.top / 6.0), s.left))
    groups: list[list[XmlTextSpan]] = [[ordered[0]]]
    for span in ordered[1:]:
        prev = groups[-1][-1]
        if abs(span.top - prev.top) <= 3.0 and (span.left - prev.right) <= max_gap:
            groups[-1].append(span)
        else:
            groups.append([span])
    return ["".join(s.text for s in g).strip() for g in groups if "".join(s.text for s in g).strip()]


def extract_region_math_geometry(
    page_xml: PageXmlSpans,
    bbox_pdf: list[float],
    pdf_page_width: float,
    pdf_page_height: float,
    *,
    pad_pts: float = 4.0,
) -> SourceMathGeometry:
    """Extract superscripts, subscripts, functions, and eq tags inside a PDF bbox."""
    if not page_xml.spans or page_xml.width <= 0 or page_xml.height <= 0:
        return SourceMathGeometry((), (), (), (), 0.0, 0)
    if pdf_page_width <= 0 or pdf_page_height <= 0 or len(bbox_pdf) != 4:
        return SourceMathGeometry((), (), (), (), 0.0, 0)

    sx = page_xml.width / pdf_page_width
    sy = page_xml.height / pdf_page_height
    x0 = (bbox_pdf[0] - pad_pts) * sx
    x1 = (bbox_pdf[2] + pad_pts) * sx
    # Convert PDF bottom-left origin to pdftohtml top-left origin.
    y0 = (pdf_page_height - bbox_pdf[3] - pad_pts) * sy
    y1 = (pdf_page_height - bbox_pdf[1] + pad_pts) * sy

    region = [
        s for s in page_xml.spans
        if s.right >= x0 and s.left <= x1 and s.bottom >= y0 and s.top <= y1
    ]
    if not region:
        return SourceMathGeometry((), (), (), (), 0.0, 0)

    heights = sorted(s.height for s in region if s.height > 0)
    base_h = heights[len(heights) * 3 // 4] if heights else 0.0
    if base_h <= 0:
        return SourceMathGeometry((), (), (), (), 0.0, len(region))

    # Group spans into horizontal equation rows using full-height baseline spans.
    base_spans = [s for s in region if s.height >= base_h * 0.85]
    small_spans = [s for s in region if s.height < base_h * 0.85]

    row_tops: list[float] = []
    for s in sorted(base_spans, key=lambda sp: sp.top):
        if not row_tops or abs(s.top - row_tops[-1]) > base_h * 0.8:
            row_tops.append(s.top)

    sup_spans: list[XmlTextSpan] = []
    sub_spans: list[XmlTextSpan] = []
    if row_tops:
        for s in small_spans:
            nearest_top = min(row_tops, key=lambda rt: abs(s.top - rt))
            delta = s.top - nearest_top
            if delta <= -1.5:
                sup_spans.append(s)
            elif delta >= base_h * 0.35:
                sub_spans.append(s)

    joined = " ".join(s.text for s in sorted(region, key=lambda sp: (round(sp.top / 8.0), sp.left)))
    functions = tuple(fn for fn in _MATH_FUNCS if re.search(rf"\b{fn}\b", joined))
    eq_tags = tuple(dict.fromkeys(m.group(1) for s in region if (m := _EQ_TAG_RE.search(s.text))))
    sups = tuple(_group_adjacent_spans(sup_spans))
    subs = tuple(dict.fromkeys(_group_adjacent_spans(sub_spans)))

    return SourceMathGeometry(
        superscripts=sups,
        subscripts=subs,
        functions=functions,
        eq_tags=eq_tags,
        baseline_height=round(base_h, 2),
        span_count=len(region),
    )


def _extract_latex_scripts(latex: str, marker: str) -> list[str]:
    """Extract normalized contents of LaTeX ^{...} / ^x or _{...} / _x expressions."""
    out: list[str] = []
    idx = 0
    length = len(latex)
    while idx < length:
        if latex[idx] != marker:
            idx += 1
            continue
        idx += 1
        while idx < length and latex[idx].isspace():
            idx += 1
        if idx >= length:
            break
        if latex[idx] == "{":
            depth = 1
            start = idx + 1
            idx += 1
            while idx < length and depth > 0:
                if latex[idx] == "{":
                    depth += 1
                elif latex[idx] == "}":
                    depth -= 1
                idx += 1
            raw = latex[start : idx - 1]
        else:
            raw = latex[idx]
            idx += 1
        norm = re.sub(r"\\(?:text|mathrm|textrm|mathit)\{([^{}]*)\}", r"\1", raw)
        norm = re.sub(r"\s+", "", norm).replace(r"\_", "_").replace(_UNICODE_MINUS, "-")
        if norm:
            out.append(norm)
    return out


def _check_operators(latex: str, source_text: str) -> list[str]:
    """Detect reversed equality/inequality operators between source text and LaTeX."""
    if not source_text:
        return []
    warnings: list[str] = []
    # Normalize LaTeX operator commands to comparable ASCII/Unicode tokens.
    lx = (
        latex.replace(r"\leq", "≤").replace(r"\le", "≤")
        .replace(r"\geq", "≥").replace(r"\ge", "≥")
        .replace(r"\neq", "≠").replace(r"\ne", "≠")
        .replace(r"\subseteq", "⊆").replace(r"\supseteq", "⊇")
        .replace(r"\subset", "⊂").replace(r"\supset", "⊃")
        .replace(r"\left", "").replace(r"\right", "")
        .replace(r"\langle", "").replace(r"\rangle", "")
    )
    src = source_text.replace("<=", "≤").replace(">=", "≥").replace("!=", "≠")
    # Remove LaTeX commands before counting bare '<' and '>'.
    lx_bare = re.sub(r"\\[A-Za-z]+", " ", lx)
    for op_a, op_b, label in (
        ("≤", "≥", "leq_vs_geq"),
        ("⊂", "⊃", "subset_vs_supset"),
        ("⊆", "⊇", "subseteq_vs_supseteq"),
    ):
        if (src.count(op_a) > 0 and lx.count(op_a) == 0 and lx.count(op_b) > 0) or (
            src.count(op_b) > 0 and lx.count(op_b) == 0 and lx.count(op_a) > 0
        ):
            warnings.append(f"reversed_operator_{label}")
    if (src.count("<") > 0 and lx_bare.count("<") == 0 and lx_bare.count(">") > 0) or (
        src.count(">") > 0 and lx_bare.count(">") == 0 and lx_bare.count("<") > 0
    ):
        warnings.append("reversed_operator_lt_vs_gt")
    if src.count("≠") > 0 and lx.count("≠") == 0 and "=" in lx:
        warnings.append("changed_operator_neq_vs_eq")
    elif src.count("≠") == 0 and "=" in src and lx.count("≠") > 0:
        warnings.append("changed_operator_eq_vs_neq")
    return warnings


def _check_matrix_structure(
    latex: str,
    *,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
) -> list[str]:
    """Detect ragged, missing-row, or missing-column LaTeX matrix environments."""
    warnings: list[str] = []
    for match in _MATRIX_ENV_RE.finditer(latex):
        body = match.group(2).strip()
        if not body:
            warnings.append("empty_matrix_body")
            continue
        raw_rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
        if not raw_rows:
            warnings.append("empty_matrix_body")
            continue
        col_counts = [len(r.split("&")) for r in raw_rows]
        if len(set(col_counts)) > 1:
            warnings.append(f"ragged_matrix_columns_{col_counts}")
        if expected_rows is not None and len(raw_rows) != expected_rows:
            warnings.append(f"matrix_row_count_{len(raw_rows)}_expected_{expected_rows}")
        if expected_cols is not None and max(col_counts) != expected_cols:
            warnings.append(f"matrix_col_count_{max(col_counts)}_expected_{expected_cols}")
    return warnings


def _check_accents(latex: str, source_text: str) -> list[str]:
    """Detect invented or missing mathematical accents (e.g. \\dot{X} with no source dot)."""
    if not source_text:
        return []
    warnings: list[str] = []
    src_accents = {name for ch, name in _SOURCE_ACCENT_MAP.items() if ch in source_text}
    found_accents: set[str] = set()
    for cmd in _ACCENT_CMDS:
        if re.search(rf"\\{cmd}\s*\{{", latex):
            found_accents.add(cmd)
    # Treat widehat/hat and widetilde/tilde and overline/bar as equivalent families.
    canon = lambda a: {"widehat": "hat", "widetilde": "tilde", "overline": "bar"}.get(a, a)
    src_canon = {canon(a) for a in src_accents}
    lx_canon = {canon(a) for a in found_accents}
    for extra in sorted(lx_canon - src_canon):
        warnings.append(f"unexpected_math_accent_{extra}")
    for missing in sorted(src_canon - lx_canon):
        warnings.append(f"missing_math_accent_{missing}")
    return warnings


def _check_variable_substitutions(latex: str, source_text: str) -> list[str]:
    """Detect digit-vs-letter substitutions (e.g. D0->Do, x1->xl) and PE->P^E splits."""
    if not source_text:
        return []
    warnings: list[str] = []
    compact_lx = re.sub(r"\s+", "", latex)
    # Zero '0' substituted with letter 'o' or 'O' (e.g., Independent-Draw(D0) -> (D_o)).
    for m in _ZERO_SUB_RE.finditer(source_text):
        var = m.group(1)
        if re.search(rf"{re.escape(var)}_?\{{?[oO]\}}?(?![A-Za-z0-9])", compact_lx):
            if not re.search(rf"{re.escape(var)}_?\{{?0\}}?(?![A-Za-z0-9])", compact_lx):
                warnings.append(f"variable_substitution_zero_vs_o_{var}0")
    # Digit '1' substituted with lowercase 'l' (e.g., x1 -> xl) when x1 disappears.
    for m in _ONE_SUB_RE.finditer(source_text):
        var = m.group(1)
        if re.search(rf"{re.escape(var)}_?\{{?l\}}?(?![A-Za-z0-9])", compact_lx):
            if not re.search(rf"{re.escape(var)}_?\{{?1\}}?(?![A-Za-z0-9])", compact_lx):
                warnings.append(f"variable_substitution_one_vs_l_{var}1")
    # Generic check: flat 2-letter uppercase function identifier split into X^{Y}(...).
    for m_id in re.finditer(r"\b([A-Z])([A-Z])\s*\(", source_text):
        a, b = m_id.group(1), m_id.group(2)
        if re.search(rf"{re.escape(a)}\^\{{?{re.escape(b)}\}}?\s*\(", source_text):
            continue
        if re.search(rf"{re.escape(a)}\^\{{?{re.escape(b)}\}}?\s*\(", compact_lx):
            w = f"incorrect_exponent_attachment_{a}{b}"
            if w not in warnings:
                warnings.append(w)
    return warnings


def _check_exponent_attachment(latex: str, source_text: str) -> list[str]:
    """Detect exponents wrongly attached to whole \\frac{a}{b}^{e} instead of denominator."""
    warnings: list[str] = []
    if _FRAC_EXP_ATTACH_RE.search(latex):
        # If source shows base/denom^exp or flattened denom+exponent (e.g. 'a/100002i/d'),
        # exponent belongs on the denominator rather than the entire fraction.
        if not source_text or re.search(r"/\s*\d+\s*(?:\^|[A-Za-z0-9])", source_text):
            warnings.append("incorrect_exponent_attachment_frac")
    return warnings


def verify_latex_against_geometry(
    latex: str,
    geometry: SourceMathGeometry | None,
    source_text: str = "",
    *,
    expected_matrix_rows: int | None = None,
    expected_matrix_cols: int | None = None,
) -> FormulaVerificationResult:
    """Verify LaTeX syntax, tags, functions, operators, accents, matrices, and scripts."""
    warnings: list[str] = []
    if latex.count("{") != latex.count("}"):
        warnings.append("unbalanced_braces")
    if latex.count(r"\left") != latex.count(r"\right"):
        warnings.append("unbalanced_left_right")
    if re.search(r"\\frac\s*\{\s*\}", latex) or re.search(r"\\frac\s*\{[^{}]*\}\s*\{\s*\}", latex):
        warnings.append("empty_frac_operand")

    warnings.extend(_check_operators(latex, source_text))
    warnings.extend(_check_matrix_structure(latex, expected_rows=expected_matrix_rows, expected_cols=expected_matrix_cols))
    warnings.extend(_check_accents(latex, source_text))
    warnings.extend(_check_variable_substitutions(latex, source_text))
    warnings.extend(_check_exponent_attachment(latex, source_text))

    tags_to_check = set(geometry.eq_tags) if geometry is not None else set()
    if source_text:
        tags_to_check.update(re.findall(r"\((\d+)\)\s*$", source_text.strip()))
    for tag in sorted(tags_to_check):
        if f"\\tag{{{tag}}}" not in latex and f"({tag})" not in latex:
            warnings.append(f"missing_eq_tag_{tag}")

    source_available = geometry is not None and geometry.span_count > 0
    checked_sups: list[str] = []
    checked_subs: list[str] = []

    if source_available and geometry is not None:
        compact_latex = _normalize_latex_for_match(latex)
        compact_latex_no_sep = re.sub(r"[_{}]", "", compact_latex)
        latex_sups = [_normalize_latex_for_match(s) for s in _extract_latex_scripts(latex, "^")]
        latex_subs = [_normalize_latex_for_match(s) for s in _extract_latex_scripts(latex, "_")]

        for fn in geometry.functions:
            if fn not in compact_latex.lower():
                warnings.append(f"missing_function_{fn}")

        # Track superscript multiplicities so dropping one duplicate exponent (e.g.
        # dropping d_model^{-0.5} while keeping step_num^{-0.5}) fails closed.
        required_sup_counts: Counter[str] = Counter()
        for sup in geometry.superscripts:
            norm_sup = _normalize_math_text(re.sub(r"\s+", "", sup))
            if not norm_sup or norm_sup.startswith(("×", "*", "·", ",", ";", ")")):
                continue
            # Ignore stray single-digit '1' / partial sign fragments from fraction numerators.
            if norm_sup in {"1", "-", "+", "'"}:
                continue
            if norm_sup.startswith("-(") and ")" not in norm_sup:
                continue
            if not re.search(r"[-+]?\d", norm_sup) and len(norm_sup) < 2:
                continue
            # Grouped multi-variable superscript spans (e.g. 'n,n'', 'd,n', 'h,ji')
            # may span multiple adjacent LaTeX superscripts; check atomic identifiers instead.
            if "," in norm_sup and not re.search(r"\d", norm_sup):
                checked_sups.append(norm_sup)
                sub_toks = _extract_script_tokens(norm_sup)
                sup_blob = "".join(latex_sups) + compact_latex_no_sep
                if sub_toks and not all(t in sup_blob for t in sub_toks):
                    warnings.append(f"missing_superscript_{norm_sup}")
                continue
            required_sup_counts[norm_sup] += 1

        for norm_sup, expected_count in required_sup_counts.items():
            checked_sups.append(norm_sup)
            actual_count = sum(1 for ls in latex_sups if ls and (norm_sup in ls or ls in norm_sup))
            if actual_count < expected_count:
                # Fallback for fraction-form equivalent e.g. 2i/d vs \frac{2i}{d}
                if "/" in norm_sup and actual_count == 0:
                    num, den = norm_sup.split("/", 1)
                    if num in "".join(latex_sups) and den in "".join(latex_sups):
                        continue
                # Fallback for bare single-digit exponents embedded directly in compact_latex
                # (e.g. superscript '6' rendered in a sibling expression).
                if re.fullmatch(r"\d", norm_sup) and f"^{norm_sup}" in compact_latex_no_sep:
                    continue
                if expected_count > 1 and actual_count > 0:
                    warnings.append(f"missing_superscript_{norm_sup}_count_{actual_count}_of_{expected_count}")
                else:
                    warnings.append(f"missing_superscript_{norm_sup}")

        for sub in geometry.subscripts:
            norm_sub = _normalize_math_text(re.sub(r"\s+", "", sub))
            if len(norm_sub) < 2 or not re.search(r"[A-Za-z]", norm_sub):
                continue
            checked_subs.append(norm_sub)
            plain_sub = norm_sub.strip("(),.")
            if not plain_sub:
                continue
            # Check exact normalized subscript first (preserves strict d_k vs dk check).
            if plain_sub in compact_latex or any(plain_sub in ls for ls in latex_subs):
                continue
            # For multi-limit sum / product / dimension subscripts (e.g. 'h=1j=1',
            # 'n''=1', '-n', 'dk×nf', 'x,y)∈Zt=1'), check atomic identifiers in compact_latex.
            if any(ch in plain_sub for ch in ("=", "'", "×", ",", ")", "∈")) or plain_sub.startswith("-"):
                sub_toks = _extract_script_tokens(plain_sub)
                if sub_toks and all(t in compact_latex_no_sep for t in sub_toks):
                    continue
            # For repeated identical matrix subscripts from stacked lines (e.g. 'XX'),
            # verify the single symbol exists in subscript context.
            if len(set(plain_sub)) == 1 and plain_sub[0] in "".join(latex_subs):
                continue
            warnings.append(f"missing_subscript_{plain_sub}")

    return FormulaVerificationResult(
        passed=len(warnings) == 0,
        warnings=tuple(warnings),
        source_available=source_available,
        checked_superscripts=tuple(checked_sups),
        checked_subscripts=tuple(checked_subs),
    )
