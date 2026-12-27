"""Independent source-only verification and deterministic table recovery."""

import re
from collections.abc import Callable

from phase1.publication.tables import markdown_tables
from phase1.repair.contracts import RepairPatch
from phase1.repair.structure.formulas import extracted_equations, proposal_equations

__all__ = [
    "verify_source_patch",
]

_NUMBER_TOKEN = re.compile(r"\b\d+(?:\.\d+)?\b")
_SIGNED_UNIT_NUMBER = re.compile(r"(?<![A-Za-z0-9])([+−-]?\$?\d+(?:\.\d+)?%?)")
_COMPARISON_OPERATOR = re.compile(r"<=|>=|!=|==|[<>≤≥≠=]")
_KV_LINE = re.compile(r"^\s*([^:\n]{1,60}):\s*(.+?)\s*$", re.M)
_NEGATION_TOKENS = frozenset({"no", "not", "never", "none", "without", "cannot", "neither", "nor"})
_FORMULA_TOKEN = re.compile(r"\\[A-Za-z]+|[^\s]")
_WORD_TOKEN = re.compile(r"[A-Za-z0-9]{2,}")
_UNIT_TOKEN = re.compile(r"[A-Za-z0-9]+")
_LINE_BREAK_HYPHEN = re.compile(r"([A-Za-z])-\s*\r?\n\s*([A-Za-z])")


def _dehyphenate(text: str) -> str:
    return _LINE_BREAK_HYPHEN.sub(r"\1\2", text)


def _table_signature(markdown: str) -> tuple | None:
    lines = markdown.strip().splitlines()
    tables = markdown_tables(lines, dict(enumerate(lines)))
    if len(tables) != 1 or tables[0].start or tables[0].end != len(lines):
        return None
    table = tables[0]

    def cell(value):
        data = value if isinstance(value, dict) else {"text": value}
        return (" ".join(data["text"].split()), data.get("colspan", 1), data.get("rowspan", 1))

    headers = table.headers
    if headers and not isinstance(headers[0], list):
        headers = [headers]
    return tuple(tuple(tuple(map(cell, row)) for row in part) for part in (headers, table.rows))


def _formula_tokens(text: str) -> list[str]:
    text = re.sub(r"^ {0,3}#{1,6}[ \t]+", "", text, flags=re.M)
    text = re.sub(r"\$\$|\\[\[\]]", "", text)
    return _FORMULA_TOKEN.findall(text)


def verify_source_patch(
    patch: RepairPatch,
    original: str,
    *,
    expected_target_id: str,
    expected_workspace_id: str,
    expected_source_version: str,
    independent_source_text: str = "",
    source_table_markdown: str | None = None,
    custom_verifier: Callable[[RepairPatch, str], bool] | None = None,
    is_figure_fragment: bool = False,
) -> tuple[bool, str | None]:
    """Verify scope, source version, format, and source-only grounding (ignoring model evidence_text)."""
    if patch.target_id != expected_target_id:
        return False, "target_id_mismatch"
    if patch.workspace_id != expected_workspace_id or patch.source_version != expected_source_version:
        return False, "scope_or_version_mismatch"
    if not patch.replacement.strip():
        return False, "empty_replacement"

    if custom_verifier is not None and not custom_verifier(patch, original):
        return False, "custom_verifier_rejected"

    # Flat page text cannot prove cell boundaries, spans, or order.
    if patch.kind == "table":
        expected = _table_signature(source_table_markdown if source_table_markdown is not None else original)
        proposed = _table_signature(patch.replacement)
        if proposed is None:
            return False, "invalid_table_format"
        if expected is None or not any(cell[0] for part in expected for row in part for cell in row):
            source_numbers = set(_NUMBER_TOKEN.findall(original))
            if source_numbers and any(num not in source_numbers for part in proposed for row in part
                                      for cell in row for num in _NUMBER_TOKEN.findall(cell[0])):
                return False, "ungrounded_numeric_value"
            return False, "insufficient_source_table_grid"
        return (True, None) if proposed == expected else (False, "table_cell_position_mismatch")

    source_pool = f"{original}\n{independent_source_text}".strip()
    if patch.kind == "ocr":
        if not source_pool:
            return False, "independent_transcription_required"
        if " ".join(patch.replacement.split()) != " ".join(source_pool.split()):
            return False, "independent_transcription_mismatch"
        return True, None
    if patch.kind == "missing_page":
        if not source_pool:
            return False, "independent_source_required"
        if " ".join(patch.replacement.split()) != " ".join(source_pool.split()):
            return False, "independent_source_mismatch"
        return True, None
    equations = extracted_equations(original) if patch.kind == "formula" else ()
    if equations and proposal_equations(patch.replacement) == equations:
        return True, None
    source_nums = set(_NUMBER_TOKEN.findall(source_pool))
    for num in _NUMBER_TOKEN.findall(patch.replacement):
        if num not in source_nums and num not in source_pool:
            return False, "ungrounded_numeric_value"
    # Preserve explicit signs (+, -, −) and attached currency/percent units ($, %).
    if patch.kind != "formula":
        source_signed = {tok.replace("−", "-") for tok in _SIGNED_UNIT_NUMBER.findall(source_pool)}
        for tok in _SIGNED_UNIT_NUMBER.findall(patch.replacement):
            norm_tok = tok.replace("−", "-")
            if any(ch in norm_tok for ch in "+-$%") and norm_tok not in source_signed:
                return False, "numeric_sign_or_unit_mismatch"

    if patch.kind == "formula":
        if equations:
            return False, "formula_structure_mismatch"
        source = _formula_tokens(original)
        if not source or _formula_tokens(patch.replacement) != source:
            return False, "formula_operator_or_operand_mismatch"
        return True, None

    # Figure-description exception MUST come strictly from trusted source-layout metadata
    # (plan.fragment_figures via review.py), never from model-generated text prefixes.
    is_fig_desc = (
        patch.kind == "key_value"
        and expected_target_id.startswith("fragment-")
        and is_figure_fragment
    )

    if patch.kind in ("paragraph", "heading", "key_value") and original.strip() and not is_fig_desc:
        # Strip leading markdown blockquote prefix ('> ') so diagram-label blockquotes
        # aren't confused with mathematical greater-than comparison operators.
        orig_cmp_text = re.sub(r"^\s*>+\s*", "", original, flags=re.M)
        rep_cmp_text = re.sub(r"^\s*>+\s*", "", patch.replacement, flags=re.M)
        if _COMPARISON_OPERATOR.findall(orig_cmp_text) != _COMPARISON_OPERATOR.findall(rep_cmp_text):
            return False, "comparison_operator_mismatch"
        orig_unit_seq = [t.lower() for t in _UNIT_TOKEN.findall(original)]
        rep_unit_seq = [t.lower() for t in _UNIT_TOKEN.findall(patch.replacement)]
        if {w for w in orig_unit_seq if w in _NEGATION_TOKENS} != {w for w in rep_unit_seq if w in _NEGATION_TOKENS}:
            return False, "unsupported_negation_change"

    if patch.kind == "paragraph" and original.strip():
        dehyph_original = _dehyphenate(original)
        orig_words = [w.lower() for w in _UNIT_TOKEN.findall(original)]
        dehyph_words = [w.lower() for w in _UNIT_TOKEN.findall(dehyph_original)]
        rep_words = [w.lower() for w in _UNIT_TOKEN.findall(patch.replacement)]
        # Allow line-break dehyphenation only when grounded in original or independent_source_text.
        indep_words = [w.lower() for w in _UNIT_TOKEN.findall(independent_source_text)] if independent_source_text else []
        valid_dehyph = (rep_words == dehyph_words and dehyph_words != orig_words and (
            not indep_words or all(w in indep_words for w in dehyph_words if w not in orig_words)
        ))
        if not valid_dehyph:
            it = iter(rep_words)
            if orig_words and not all(w in it for w in orig_words):
                return False, "paragraph_content_loss"
        orig_negs = {w for w in orig_words if w in _NEGATION_TOKENS}
        rep_negs = {w for w in rep_words if w in _NEGATION_TOKENS}
        if rep_negs != orig_negs:
            return False, "unsupported_negation_change"
        # Reject dropped signs/units (e.g. "-10%" -> "10") and appended duplicate/extra claims.
        orig_signed = [tok.replace("−", "-") for tok in _SIGNED_UNIT_NUMBER.findall(original)]
        rep_signed = [tok.replace("−", "-") for tok in _SIGNED_UNIT_NUMBER.findall(patch.replacement)]
        if orig_signed != rep_signed:
            return False, "numeric_sign_or_unit_mismatch"
        if not valid_dehyph and orig_words != rep_words:
            return False, "source_content_mismatch"

    if patch.kind == "key_value" and original.strip():
        # Compare ordered (key, value) pairs so duplicate keys cannot be silently collapsed or swapped.
        orig_pairs = [(k.strip().lower(), " ".join(v.split())) for k, v in _KV_LINE.findall(original)]
        rep_pairs = [(k.strip().lower(), " ".join(v.split())) for k, v in _KV_LINE.findall(patch.replacement)]
        if orig_pairs and rep_pairs and orig_pairs != rep_pairs:
            return False, "key_value_pair_mismatch"
        if not is_fig_desc:
            orig_seq = [t.lower().replace("−", "-") for t in _UNIT_TOKEN.findall(original)]
            rep_seq = [t.lower().replace("−", "-") for t in _UNIT_TOKEN.findall(patch.replacement)]
            orig_nums = [tok.replace("−", "-") for tok in _SIGNED_UNIT_NUMBER.findall(original)]
            rep_nums = [tok.replace("−", "-") for tok in _SIGNED_UNIT_NUMBER.findall(patch.replacement)]
            if orig_nums != rep_nums:
                return False, "numeric_sign_or_unit_mismatch"
            if orig_seq and rep_seq != orig_seq:
                return False, "source_content_mismatch"

    if patch.kind in ("heading", "key_value") and original.strip():
        orig_tokens = {t.lower() for t in _WORD_TOKEN.findall(original)}
        rep_tokens = {t.lower() for t in _WORD_TOKEN.findall(patch.replacement)}
        if orig_tokens and not (orig_tokens & rep_tokens):
            return False, "ungrounded_text_rewrite"
        if patch.kind == "heading":
            # Reject heading rewrites that introduce ungrounded words (e.g. "increased" -> "decreased").
            source_tokens = {t.lower() for t in _WORD_TOKEN.findall(source_pool)}
            if rep_tokens - source_tokens:
                return False, "ungrounded_text_rewrite"

    return True, None
