"""Deterministic PDF outline extraction and heading hierarchy repair (PageIndex/STAIR-inspired)."""

from __future__ import annotations

import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

__all__ = [
    "PdfOutlineItem",
    "extract_pdf_outline",
    "find_outline_parent_path",
    "is_concatenated_outline_titles",
    "is_figure_label_heading",
    "is_probable_table_header_heading",
    "match_outline_heading",
    "normalize_heading_key",
]

_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_NUM_PREFIX_RE = re.compile(
    r"^(?:appendix\s+)?(?:\d+(?:\.\d+)*\.?|[A-Z](?:\.\d+)*\.?)\s+",
    re.IGNORECASE,
)
_LEADING_STRUCT_MARKER_RE = re.compile(
    r"^(?:appendix\s+[A-Z](?:\.\d+)*\.?|\d+(?:\.\d+)*\.?|[A-Z]\.\d+(?:\.\d+)*\.?)\s+",
    re.IGNORECASE,
)
_STANDARD_UNNUMBERED_HEADINGS = frozenset({
    "abstract",
    "acknowledgments",
    "acknowledgements",
    "appendix",
    "bibliography",
    "conclusion",
    "conclusions",
    "contents",
    "glossary",
    "index",
    "introduction",
    "references",
    "summary",
})
_TABLE_HDR_TOKENS = frozenset({
    "model", "method", "top-1", "acc", "accuracy", "flops", "bleu", "ppl",
    "params", "train", "steps", "configuration", "en-de", "en-fr", "layer",
    "complexity", "sequential", "operations", "path", "length", "parser",
})


@dataclass(frozen=True)
class PdfOutlineItem:
    """Single bookmark node from an embedded PDF outline."""

    title: str
    page_number: int
    level: int  # 1 = top-level section (H2 under H1 doc title), 2 = subsection (H3), ...


def _clean_ligatures(text: str) -> str:
    return text.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\ufb00", "ff")


def normalize_heading_key(text: str) -> str:
    """Normalize a heading for exact matching against embedded PDF outlines."""
    cleaned = _clean_ligatures(text.strip().lstrip("#").strip())
    if cleaned.startswith("- "):
        cleaned = cleaned[2:].strip()
    cleaned = _NUM_PREFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
    return cleaned


def _parse_outline_element(el: ET.Element, depth: int, out: list[PdfOutlineItem]) -> None:
    children = list(el)
    idx = 0
    while idx < len(children):
        child = children[idx]
        if child.tag == "item":
            title = " ".join("".join(child.itertext()).split())
            raw_page = child.attrib.get("page", "0")
            try:
                page_no = int(raw_page)
            except ValueError:
                page_no = 0
            if title and page_no > 0:
                out.append(PdfOutlineItem(title=title, page_number=page_no, level=min(5, depth)))
            if idx + 1 < len(children) and children[idx + 1].tag == "outline":
                _parse_outline_element(children[idx + 1], depth + 1, out)
                idx += 1
        elif child.tag == "outline":
            _parse_outline_element(child, depth + 1, out)
        idx += 1


def extract_pdf_outline(pdf_path: Path | None) -> tuple[PdfOutlineItem, ...]:
    """Extract embedded PDF bookmark outline via pdftohtml -i -xml (returns () if absent)."""
    if pdf_path is None or not pdf_path.is_file():
        return ()
    try:
        proc = subprocess.run(
            ["pdftohtml", "-i", "-xml", "-f", "1", "-l", "1", "-stdout", str(pdf_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    if proc.returncode != 0 or not proc.stdout:
        return ()
    cleaned = _CTRL_CHARS_RE.sub("", proc.stdout)
    try:
        root = ET.fromstring(cleaned)
    except ET.ParseError:
        return ()
    top_outline = root.find("outline")
    if top_outline is None:
        return ()
    items: list[PdfOutlineItem] = []
    _parse_outline_element(top_outline, 1, items)
    return tuple(items)


def is_probable_table_header_heading(text: str, page_table_texts: Sequence[str] = ()) -> bool:
    """Detect falsely tagged table-header rows (e.g. 'Model Method Top-1 Acc (%) FLOPs (G)')."""
    cleaned = " ".join(text.strip().lstrip("#").strip().split())
    if not cleaned:
        return False
    if _LEADING_STRUCT_MARKER_RE.match(cleaned):
        return False
    low = cleaned.lower()
    for tbl_txt in page_table_texts:
        hdr_line = tbl_txt.splitlines()[0].lower() if tbl_txt else ""
        hdr_tokens = set(re.findall(r"[a-z0-9\-]+", hdr_line))
        cand_tokens = set(re.findall(r"[a-z0-9\-]+", low))
        if len(cand_tokens) >= 3 and len(cand_tokens & hdr_tokens) / len(cand_tokens) >= 0.75:
            return True
    tokens = [t.strip("(),%") for t in low.split() if t.strip("(),%")]
    if len(tokens) >= 3 and sum(1 for t in tokens if t in _TABLE_HDR_TOKENS) >= 3:
        return True
    return False


def is_concatenated_outline_titles(
    text: str,
    page_number: int,
    outline: Sequence[PdfOutlineItem],
) -> bool:
    """Detect unnumbered diagram panel titles concatenating 2+ distinct outline headings."""
    if not outline:
        return False
    cleaned = _clean_ligatures(text.strip().lstrip("#").strip())
    if cleaned.startswith("- "):
        cleaned = cleaned[2:].strip()
    if _LEADING_STRUCT_MARKER_RE.match(cleaned):
        return False
    cand_key = normalize_heading_key(cleaned)
    if not cand_key:
        return False
    page_keys = [
        normalize_heading_key(it.title)
        for it in outline
        if abs(it.page_number - page_number) <= 1 and len(normalize_heading_key(it.title)) >= 6
    ]
    distinct_hits = [k for k in dict.fromkeys(page_keys) if k != cand_key and f" {k} " in f" {cand_key} "]
    return len(distinct_hits) >= 2


def is_figure_label_heading(
    text: str,
    page_number: int,
    page_layout: str,
    outline: Sequence[PdfOutlineItem],
) -> bool:
    """Detect unnumbered figure/visualization labels falsely tagged as headings.

    Generalized rule:
      - Never demotes numbered sections or standard headings (Abstract, References, Appendix, etc.).
      - Never demotes headings present in the embedded PDF outline.
      - Demotes unnumbered non-outline labels on full-page visual fallback pages, or labels
        containing concatenated outline titles.
    """
    cleaned = _clean_ligatures(text.strip().lstrip("#").strip())
    if not cleaned:
        return False
    if _LEADING_STRUCT_MARKER_RE.match(cleaned):
        return False
    if is_concatenated_outline_titles(cleaned, page_number, outline):
        return True
    key = normalize_heading_key(cleaned)
    if not key or key in _STANDARD_UNNUMBERED_HEADINGS:
        return False
    # Never demote headings that genuinely appear in the PDF outline.
    if any(normalize_heading_key(it.title) == key for it in outline):
        return False
    if page_layout == "full_page_visual_fallback":
        return True
    # Catch obvious glued panel labels like "Input-Input Layer5" on image pages.
    if re.search(r"\b([A-Za-z]{3,})-\1\b", cleaned) or re.search(r"\b[A-Za-z]+\d+\b", cleaned) and not outline:
        return False
    return False


def _split_heading_after_outline_title(raw_line: str, item: PdfOutlineItem) -> tuple[str, str | None]:
    """Split `raw_line` cleanly right after the matched outline title's words."""
    work = raw_line.strip()
    if work.startswith("- "):
        work = work[2:].strip()
    item_key = normalize_heading_key(item.title)
    item_words = item_key.split()
    if not item_words:
        return work, None

    # Strip optional leading section/appendix prefix to locate where the title words begin.
    m_pref = _LEADING_STRUCT_MARKER_RE.match(work)
    prefix = m_pref.group(0) if m_pref else ""
    body = work[len(prefix):].strip()

    # Walk token spans in `body` so punctuation/ligatures match accurately without mangling casing.
    raw_tokens = list(re.finditer(r"[A-Za-z0-9\ufb00-\ufb02]+", body))
    norm_tokens = [_clean_ligatures(m.group(0)).lower() for m in raw_tokens]
    if len(norm_tokens) < len(item_words):
        return work, None
    if norm_tokens[: len(item_words)] != item_words:
        return work, None
    if len(norm_tokens) == len(item_words):
        return work, None

    end_pos = raw_tokens[len(item_words) - 1].end()
    head = (prefix + body[:end_pos]).rstrip(" .:;,-")
    trailing = body[end_pos:].strip()
    # Keep single trailing punctuation attached only if it's closing parens like "(FCAM)".
    if trailing.startswith(")"):
        close_idx = trailing.find(")")
        head = (prefix + body[: end_pos + close_idx + 1]).strip()
        trailing = trailing[close_idx + 1 :].strip()
    return head, (trailing or None)


def match_outline_heading(
    block_text: str,
    page_number: int,
    outline: Sequence[PdfOutlineItem],
) -> tuple[PdfOutlineItem | None, str | None]:
    """Match a block against the real PDF outline on page_number (±1 page).

    Returns (matched_item, trailing_body_text_if_merged_into_same_line).
    Never invents headings absent from the source PDF and rejects concatenated panel titles.
    """
    if not outline:
        return None, None
    cleaned = block_text.strip()
    if cleaned.startswith("- "):
        cleaned = cleaned[2:].strip()
    if not cleaned or len(cleaned) > 260:
        return None, None
    if is_concatenated_outline_titles(cleaned, page_number, outline):
        return None, None

    has_marker = bool(_LEADING_STRUCT_MARKER_RE.match(cleaned))
    cand_key = normalize_heading_key(cleaned)
    if not cand_key or len(cand_key) < 3:
        return None, None

    # Sort longest titles first so specific subsections win over shorter prefixes.
    candidates = [it for it in outline if abs(it.page_number - page_number) <= 1]
    candidates.sort(key=lambda it: -len(normalize_heading_key(it.title)))

    for item in candidates:
        item_key = normalize_heading_key(item.title)
        if not item_key:
            continue
        if cand_key == item_key:
            return item, None
        # Prefix match with trailing body text:
        # - If line carries an explicit section/appendix marker (e.g. "3.2.3 ...", "1.1. ...",
        #   "Appendix A. ...", "A.1 ..."), split any trailing sentence or sibling subsection.
        # - Otherwise, only split when line is short and does not end like ordinary prose.
        if cand_key.startswith(item_key + " "):
            if has_marker:
                head, trailing = _split_heading_after_outline_title(cleaned, item)
                if head and normalize_heading_key(head) == item_key:
                    return item, trailing
            elif len(cleaned.split()) <= len(item.title.split()) + 3 and not cleaned.endswith("."):
                head, trailing = _split_heading_after_outline_title(cleaned, item)
                if head and trailing is None:
                    return item, None
    return None, None


def find_outline_parent_path(
    item: PdfOutlineItem,
    outline: Sequence[PdfOutlineItem],
) -> list[str]:
    """Return the exact ancestor title chain for an outline item from the PDF bookmark tree."""
    chain: list[str] = []
    for cand in outline:
        if cand == item:
            break
        while chain and cand.level <= len(chain):
            chain.pop()
        if cand.level == len(chain) + 1:
            chain.append(cand.title)
    return chain
