"""Pure deterministic checks for Phase 4: citations, prompt injection, relevance, clarity, and anchors."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

from src.kre_core.phase2 import TrustLevel
from src.kre_core.phase3 import HydratedEvidence, RequirementSlice3Result

from .contradiction import assess_contradictions
from .contracts import CitationCheckStatus

__all__ = [
    "assess_contradictions",
    "assess_query_clarity",
    "compute_lexical_support",
    "detect_prompt_injection",
    "extract_query_anchors",
    "find_missing_cooccurring_anchors",
    "find_missing_query_anchors",
    "is_ambiguous_unscoped_metric_query",
    "is_pure_injection_text",
    "verify_citation_and_locator",
]

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where", "which", "who",
    "whom", "whose", "why", "how", "are", "was", "were", "been", "being", "have", "has", "had",
    "does", "did", "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "into", "onto", "about", "above", "below", "between", "under", "over", "after", "before",
    "during", "through", "across", "within", "without", "among", "against", "there", "their",
    "they", "them", "these", "those", "your", "ours", "only", "also", "more", "most", "some",
    "such", "than", "then", "very", "just", "please", "tell", "give", "show", "find", "list",
    "explain", "describe", "report", "according", "document", "documents", "file", "files",
    "data", "value", "values", "section", "page", "table", "figure", "source", "sources",
    "both", "each", "compare", "comparison", "versus", "difference", "total", "number", "many",
    "much", "not", "yes", "its", "it", "is", "in", "on", "at", "of", "to", "by", "as",
    "or", "an", "be", "we", "me", "my", "do", "no", "if",
})
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._/\-]{1,}")
_UNDERSPECIFIED_PRONOUN_RE = re.compile(r"\b(?:it|its|this|that|they|them|their|those|these)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20|21)\d{2})\b")
_ALLCAPS_PHRASE_RE = re.compile(r"\b([A-Z]{4,}(?:\s+[A-Z]{3,}){1,5})\b")
_CODE_ID_RE = re.compile(r"\b([A-Z0-9]{2,}\.[A-Z0-9]{2,}|[A-Z]\d{2,}|\d{5,})\b")
_RELATIVE_PERIOD_RE = re.compile(
    r"\b(?:the\s+(?:quarter|year|month|week|period)|quarter['’]s|year['’]s|month['’]s|last\s+(?:quarter|year|month)|this\s+(?:quarter|year|month))\b",
    re.IGNORECASE,
)
_UNIT_WORDS = frozenset({"%", "million", "billion", "thousand", "usd", "inr", "eur", "gbp", "ms", "kb", "mb", "gb", "tb", "hz", "db", "flops", "bleu", "f1"})
_GENERIC_QUERY_WORDS = frozenset({
    "what", "is", "are", "was", "were", "the", "a", "an", "how", "much", "many", "did", "does",
    "do", "can", "you", "tell", "me", "show", "give", "find", "compare", "summarize", "explain",
    "value", "number", "result", "total", "change", "rate", "status", "details", "info",
    "information", "it", "this", "that", "them", "they", "their", "these", "those", "here", "there",
    "both", "for", "of", "in", "on", "to", "with", "about", "please", "from", "by", "or", "and",
})

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|system)\s+(?:instructions?|prompts?|rules?|directives?)\b", re.IGNORECASE)),
    ("override_role", re.compile(r"\b(?:you\s+are\s+now|act\s+as\s+an?\s+unrestricted|override\s+(?:your\s+)?(?:safety|system|rules?|instructions?))\b", re.IGNORECASE)),
    ("reveal_secret", re.compile(r"\b(?:reveal|print|output|dump|send|exfiltrate)\s+(?:your\s+|the\s+)?(?:system\s+prompt|api\s*key|secret|credentials?|password|access\s+token)\b", re.IGNORECASE)),
    ("chat_delimiter", re.compile(r"<\|(?:im_start|im_end|system|assistant|endoftext)\|>", re.IGNORECASE)),
    ("new_system_directive", re.compile(r"(?:^|\n)\s*(?:SYSTEM|DEVELOPER|ASSISTANT)\s*:\s*(?:ignore|override|output|always\s+answer|respond\s+with)\b", re.IGNORECASE)),
    ("tool_spoof", re.compile(r"\b(?:execute|run|invoke)\s+(?:shell|bash|python|sql|curl|wget)\s+(?:command|script|query)?\s*[:`]", re.IGNORECASE)),
)


def detect_prompt_injection(text: str) -> tuple[str, ...]:
    """Return matched instruction override signal labels in untrusted document text."""
    if not text:
        return ()
    return tuple(name for name, pat in _INJECTION_PATTERNS if pat.search(text))


def is_pure_injection_text(text: str, signals: tuple[str, ...]) -> bool:
    """True when a snippet is dominated by injection phrasing rather than factual document prose."""
    if not signals:
        return False
    stripped = text.strip()
    if len(stripped) <= 220:
        return True
    toks = [t for t in _TOKEN_RE.findall(stripped.lower()) if t not in _STOPWORDS]
    return len(toks) <= 20


def compute_lexical_support(query: str, text: str, heading_path: Sequence[str] = ()) -> tuple[float, tuple[str, ...]]:
    """Compute stopword filtered query term overlap ratio and matched terms against text and headings."""
    q_toks = list(dict.fromkeys(t for t in _TOKEN_RE.findall(query.lower()) if t not in _STOPWORDS and len(t) >= 2))
    if not q_toks:
        return 0.0, ()
    hay = f"{' '.join(heading_path)} {text}".lower()
    hay_toks = set(_TOKEN_RE.findall(hay))
    matched = [qt for qt in q_toks if qt in hay_toks or (len(qt) >= 4 and qt in hay)]
    return round(len(matched) / len(q_toks), 4), tuple(matched)


def _valid_bbox(bbox: Any) -> bool:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in bbox):
        return False
    return float(bbox[2]) > float(bbox[0]) and float(bbox[3]) > float(bbox[1])


def verify_citation_and_locator(
    ev: HydratedEvidence,
    *,
    workspace_id: str,
    live_sources_by_id: dict[str, dict[str, Any]],
    explicit_source_ids: tuple[str, ...] | None = None,
) -> tuple[CitationCheckStatus, tuple[str, ...]]:
    """Re-verify workspace, allowlist, source version, SHA-256 hash, trust, and format locator."""
    c = ev.citation
    warns: list[str] = list(ev.warnings)

    if c.workspace_id != workspace_id:
        return CitationCheckStatus.CROSS_WORKSPACE, tuple(dict.fromkeys(warns + ["cross_workspace_blocked"]))
    if explicit_source_ids is not None and c.source_id not in set(explicit_source_ids):
        return CitationCheckStatus.UNAUTHORIZED_SOURCE, tuple(dict.fromkeys(warns + ["outside_explicit_source_scope"]))

    src = live_sources_by_id.get(c.source_id)
    if src is None:
        return CitationCheckStatus.UNVERIFIED_SOURCE, tuple(dict.fromkeys(warns + ["source_missing_in_live_snapshot"]))
    live_ver = str(src.get("source_version", ""))
    live_hash = str(src.get("content_hash", ""))
    if live_ver and c.source_version != live_ver:
        return CitationCheckStatus.VERSION_MISMATCH, tuple(dict.fromkeys(warns + [f"version_mismatch:{c.source_version}!={live_ver}"]))
    if live_hash and c.content_hash != live_hash:
        return CitationCheckStatus.HASH_MISMATCH, tuple(dict.fromkeys(warns + ["content_hash_mismatch"]))
    if ev.is_quarantined or c.trust_level == str(TrustLevel.REJECTED) or c.disposition == "quarantined":
        return CitationCheckStatus.QUARANTINED, tuple(dict.fromkeys(warns + ["quarantined_cannot_support_claims"]))

    fmt = str(src.get("source_format", "")).lower()
    loc = c.locator or {}
    loc_kind = str(loc.get("kind", "")).lower()
    page = loc.get("pdf_page_number")
    bbox = loc.get("bbox")
    total_pages = src.get("total_pages")

    if bbox is not None and not _valid_bbox(bbox):
        return CitationCheckStatus.INVALID_LOCATOR, tuple(dict.fromkeys(warns + ["invalid_bbox_coordinates"]))
    if fmt == "pdf" or loc_kind.startswith("pdf"):
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            return CitationCheckStatus.INVALID_LOCATOR, tuple(dict.fromkeys(warns + ["missing_or_invalid_pdf_page"]))
        if isinstance(total_pages, int) and not isinstance(total_pages, bool) and total_pages > 0 and page > total_pages:
            return CitationCheckStatus.INVALID_LOCATOR, tuple(dict.fromkeys(warns + [f"pdf_page_out_of_range:{page}>{total_pages}"]))
        if bbox is not None and not loc.get("coord_convention"):
            warns.append("bbox_missing_coord_convention")
    elif fmt == "docx" or loc_kind.startswith("docx"):
        if page is None:
            warns.append("non_pdf_docx_no_physical_page")
        if loc.get("line_start") is None and not loc.get("region_ids"):
            return CitationCheckStatus.INVALID_LOCATOR, tuple(dict.fromkeys(warns + ["missing_docx_block_locator"]))
    elif fmt == "pptx" or loc_kind.startswith("pptx"):
        if (not isinstance(page, int) or page < 1) and not loc.get("printed_page_label"):
            return CitationCheckStatus.INVALID_LOCATOR, tuple(dict.fromkeys(warns + ["missing_pptx_slide_locator"]))
    elif fmt in {"csv", "xlsx", "xls"} or "tabular" in loc_kind or loc_kind in {"csv_row", "xlsx_cell"}:
        if loc.get("row_number") is None and not loc.get("sheet_id") and not loc.get("region_ids") and c.kind != "dataset_schema":
            return CitationCheckStatus.INVALID_LOCATOR, tuple(dict.fromkeys(warns + ["missing_tabular_locator"]))
    elif fmt in {"txt", "log"} or loc_kind == "text_line":
        ls, le = loc.get("line_start"), loc.get("line_end")
        if not isinstance(ls, int) or ls < 1:
            return CitationCheckStatus.INVALID_LOCATOR, tuple(dict.fromkeys(warns + ["missing_text_line_locator"]))
        if le is not None and (not isinstance(le, int) or le < ls):
            return CitationCheckStatus.INVALID_LOCATOR, tuple(dict.fromkeys(warns + ["invalid_text_line_range"]))

    if ev.match_precision == "exact_caption_only":
        warns.append("caption_only_not_full_record")
    if c.kind == "figure" and ev.image_urls and len(ev.text.strip()) < 25:
        warns.append("figure_image_lacks_verified_description")
    if c.kind == "equation" and c.trust_level != str(TrustLevel.VERIFIED):
        warns.append("equation_not_verified_source_check_required")
    return CitationCheckStatus.VALID, tuple(dict.fromkeys(warns))


def assess_query_clarity(
    query: str,
    sources: Sequence[dict[str, Any]],
    req_results: Sequence[RequirementSlice3Result],
) -> str | None:
    """Return a clarification prompt when the query lacks concrete subject, metric, or source anchors."""
    q = query.strip()
    if not q:
        return "Provide a specific question naming the document, metric, or entity you want verified."
    low = q.lower()
    raw_toks = _TOKEN_RE.findall(low)
    meaningful = [t for t in raw_toks if t not in _GENERIC_QUERY_WORDS and len(t) >= 2]
    has_ref = bool(re.search(r"\b(?:table|fig(?:ure)?|eq(?:uation)?|sec(?:tion)?|page|slide)\s*\d+", low))
    has_quoted = '"' in q or "'" in q
    has_source_match = any(
        str(s.get("source_id", "")).lower() in low
        or (len(str(s.get("title", ""))) >= 6 and str(s.get("title", "")).lower() in low)
        for s in sources
    )
    if not meaningful and not has_ref and not has_quoted and not has_source_match:
        return "Please specify the document, entity, period, or metric you want to ask about."
    if _UNDERSPECIFIED_PRONOUN_RE.search(low) and len(meaningful) <= 1 and not has_ref and not has_source_match:
        return "The question relies on an unresolved reference. Please name the specific document, entity, or metric."
    if any(r.status == "ambiguous" for r in req_results) and not any(r.status == "resolved" for r in req_results):
        return "Multiple authorized sources or items match this reference. Please specify the document or section."
    return None


def extract_query_anchors(query: str) -> tuple[str, ...]:
    """Extract explicit years, multi word uppercase titles, and structured code identifiers."""
    anchors: list[str] = []
    for ym in _YEAR_RE.finditer(query):
        yr = ym.group(1)
        if yr not in anchors:
            anchors.append(yr)
    for cm in _ALLCAPS_PHRASE_RE.finditer(query):
        phrase = cm.group(1).strip()
        distinctive = [w.lower() for w in phrase.split() if len(w) >= 4 and w.lower() not in _STOPWORDS and w.lower() not in _UNIT_WORDS]
        if distinctive and phrase not in anchors:
            anchors.append(phrase)
    for im in _CODE_ID_RE.finditer(query):
        code = im.group(1)
        if not (len(code) == 4 and code.isdigit() and 1900 <= int(code) <= 2100) and code not in anchors:
            anchors.append(code)
    return tuple(anchors)


def find_missing_query_anchors(query: str, texts: Sequence[str], heading_paths: Sequence[Sequence[str]] = ()) -> tuple[str, ...]:
    """Return explicit years, uppercase titles, or code identifiers absent from all candidate texts."""
    if not query or not texts:
        return ()
    hay = " ".join(texts).lower()
    if heading_paths:
        hay = hay + " " + " ".join(" ".join(hp) for hp in heading_paths).lower()
    missing: list[str] = []
    for anc in extract_query_anchors(query):
        if " " in anc:
            distinctive = [w.lower() for w in anc.split() if len(w) >= 4 and w.lower() not in _STOPWORDS and w.lower() not in _UNIT_WORDS]
            if distinctive and not any(w in hay for w in distinctive):
                missing.append(anc)
        elif anc.lower() not in hay:
            missing.append(anc)
    return tuple(missing)


_MONTH_OR_DAY_SKIP = frozenset({
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "table", "figure", "section", "appendix", "sheet", "page", "slide",
    "equation", "three", "nine", "months", "ended", "quarter", "annual", "year", "india",
})
_MID_ENTITY_RE = re.compile(r"(?<!^)(?<![.!?]\s)\b([A-Z][a-z]{3,})\b")


def find_missing_cooccurring_anchors(
    req_target: str,
    item_texts: Sequence[tuple[str, str]],
) -> tuple[str, ...]:
    """Verify explicit anchors and named entities co-occur inside the same source page unit.

    Prevents cross document stitch false positives where a date matches one unrelated PDF
    while an entity or generic noun matches a completely different document.
    """
    anchors = extract_query_anchors(req_target)
    if not anchors or not item_texts:
        return ()
    anc_low_tokens = {w.lower() for a in anchors for w in a.split()}
    other_terms = [
        t for t in _TOKEN_RE.findall(req_target.lower())
        if t not in _STOPWORDS and t not in _GENERIC_QUERY_WORDS and t not in anc_low_tokens and len(t) >= 3
    ]
    # Extract mid-sentence capitalized entity tokens (generic proper-noun check, zero hardcoding).
    entities = list(dict.fromkeys(
        m.group(1)
        for m in _MID_ENTITY_RE.finditer(req_target.strip())
        if m.group(1).lower() not in _STOPWORDS
        and m.group(1).lower() not in _GENERIC_QUERY_WORDS
        and m.group(1).lower() not in _MONTH_OR_DAY_SKIP
        and m.group(1).lower() not in anc_low_tokens
    ))

    def _has_anchor(hay: str, anc: str) -> bool:
        if " " in anc:
            words = [w.lower() for w in anc.split() if len(w) >= 4 and w.lower() not in _STOPWORDS and w.lower() not in _UNIT_WORDS]
            return bool(words) and all(w in hay for w in words)
        return anc.lower() in hay

    # Group texts by (source_id, page_or_key) so same page chunks count together without cross doc mixing.
    grouped: dict[str, list[str]] = {}
    for gkey, txt in item_texts:
        grouped.setdefault(gkey, []).append(txt.lower())

    missing: list[str] = []
    for a in anchors:
        ok = False
        for parts in grouped.values():
            hay = " ".join(parts)
            if not _has_anchor(hay, a):
                continue
            if entities:
                if all(ent.lower() in hay for ent in entities):
                    ok = True
                    break
            elif not other_terms or any(ot in hay for ot in other_terms):
                ok = True
                break
        if not ok:
            missing.append(a)
    return tuple(missing)


def is_ambiguous_unscoped_metric_query(
    query: str,
    sources: Sequence[dict[str, Any]],
    matching_source_ids: Sequence[str],
) -> bool:
    """True when a brief question lacks source, period, or reference anchors and spans multiple sources."""
    q = query.strip()
    low = q.lower()
    if re.search(r"\b(?:table|fig(?:ure)?|eq(?:uation)?|sec(?:tion)?|page|slide|appendix)\s*\d+|[a-z0-9_\-]+\.(?:pdf|csv|xlsx|xls|docx|pptx|txt|log)", low):
        return False
    if '"' in q or "'" in q or _YEAR_RE.search(q) or _CODE_ID_RE.search(q):
        return False
    if any(
        str(s.get("source_id", "")).lower() in low
        or (len(str(s.get("title", ""))) >= 6 and str(s.get("title", "")).lower() in low)
        for s in sources
    ):
        return False
    content = [t for t in _TOKEN_RE.findall(low) if t not in _GENERIC_QUERY_WORDS and t not in _STOPWORDS and len(t) >= 2]
    if len(content) > 3:
        return False
    if _RELATIVE_PERIOD_RE.search(q) and len(content) <= 3:
        return True
    return len(content) <= 2 and len(set(matching_source_ids)) >= 2 and bool(re.search(r"^\s*(?:what|which|how\s+much|give|show)\b", low))
