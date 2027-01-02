import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.kre_core.aws.bedrock import Bedrock, HeadingCandidate
from .deterministic_repair import (
    BorderlessTable,
    VisualLine,
    _detect_borderless_tables_on_page,
    _detect_page_layout,
    _extract_visual_lines_by_page,
    _is_formula_kid,
    _is_valid_bbox,
)
from .native_table_proof import verify_simple_native_table
from .figure_grouping import (
    FigureGroup,
    _extract_element_text,
    group_page_figures,
    is_sparse_figure_table,
    table_fill_ratio,
)
from .math_verify import (
    PageXmlSpans,
    SourceMathGeometry,
    extract_page_xml_spans,
    extract_region_math_geometry,
    verify_latex_against_geometry,
)
from .pdf_repair import _get_pdf_page_size, crop_pdf_region
from src.kre_core.aws.s3 import S3Storage
from .textract import Textract, TextractError

__all__ = [
    "PDFRepairPipeline",
    "PipelineReport",
]

logger = logging.getLogger(__name__)

_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\s+[A-Za-z]")
_FENCE_RE = re.compile(r"^```(?:markdown|md|latex)?\s*\n(.*?)\n```$", re.DOTALL)
_AXIS_TICK_NOISE_RE = re.compile(r"^[\d\s.,\-+/()%xXyYzZ]+$")
_TABLE_SCORE_TEXTRACT_THRESHOLD = 92.0
_TEXTRACT_MIN_CONFIDENCE = 60.0

_FORMULA_PROMPT = (
    "Transcribe ONLY the complete mathematical formula(s) or equation(s) inside this cropped "
    "PDF region into clean Markdown LaTeX using $$...$$ block notation.\n"
    "Strict accuracy rules:\n"
    "- Preserve EVERY negative or fractional exponent exactly (e.g. ^{-0.5}, ^{-1.5}, ^{2i/d_{model}}).\n"
    "- Preserve EVERY subscript and superscript exactly (e.g. head_h NOT head_n, W_i^Q/W_i^K/W_i^V, W^O, hd_v).\n"
    "- Preserve equation numbers using \\tag{N}.\n"
    "- Do NOT guess unreadable symbols — emit \\text{[UNCLEAR]} instead.\n"
    "- Ignore clipped partial words at the crop edges.\n"
    "- Do NOT wrap plain English prose sentences inside $$...$$.\n"
    "- Do NOT explain, duplicate lines, or wrap the response in code fences."
)

_IMAGE_DESCRIPTION_PROMPT = (
    "Describe this figure, chart, plot, or multi-panel diagram accurately and concisely. "
    "Mention panel labels (e.g., (a), (b)) if visible. Do NOT invent numbers or text."
)

_FULL_PAGE_FALLBACK_PROMPT = (
    "This PDF page contains a visual diagram, attention visualization, or rotated text "
    "that broke standard line extraction into vertical single-word fragments. "
    "Describe the VISUAL diagram itself (layout, colored arcs/connections, highlighted words, "
    "and what the figure illustrates) in 2-4 concise factual sentences. "
    "Do NOT copy or repeat the figure caption verbatim, and do NOT output single words one per line."
)


@dataclass(frozen=True)
class PipelineReport:
    """Structured audit report produced by the 5-stage PDF repair pipeline."""

    document_id: str
    total_pages: int
    multi_column_pages: int
    headings_repaired: int
    tables_deterministic: int
    tables_textract: int
    formulas_repaired: int
    figures_total: int
    figures_reused_caption: int
    figures_described_by_llm: int
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    textract_calls: int = 0
    raw_recall_vs_pdf: float | None = None
    repaired_recall_vs_pdf: float | None = None
    unverified_numbers: list[dict[str, Any]] = field(default_factory=list)
    table_details: list[dict[str, Any]] = field(default_factory=list)
    figure_details: list[dict[str, Any]] = field(default_factory=list)
    formula_details: list[dict[str, Any]] = field(default_factory=list)
    page_layouts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "total_pages": self.total_pages,
            "multi_column_pages": self.multi_column_pages,
            "headings_repaired": self.headings_repaired,
            "tables_deterministic": self.tables_deterministic,
            "tables_textract": self.tables_textract,
            "formulas_repaired": self.formulas_repaired,
            "figures_total": self.figures_total,
            "figures_reused_caption": self.figures_reused_caption,
            "figures_described_by_llm": self.figures_described_by_llm,
            "llm_calls": self.llm_calls,
            "llm_input_tokens": self.llm_input_tokens,
            "llm_output_tokens": self.llm_output_tokens,
            "textract_calls": self.textract_calls,
            "raw_recall_vs_pdf": self.raw_recall_vs_pdf,
            "repaired_recall_vs_pdf": self.repaired_recall_vs_pdf,
            "unverified_numbers": self.unverified_numbers,
            "page_layouts": self.page_layouts,
            "table_details": self.table_details,
            "formula_details": self.formula_details,
            "figure_details": self.figure_details,
        }


def _strip_fence(text: str) -> str:
    cleaned = text.strip()
    m = _FENCE_RE.match(cleaned)
    return m.group(1).strip() if m else cleaned


def _is_vertical_margin_stamp(kid: dict[str, Any], page_width: float = 612.0) -> bool:
    """Detect rotated vertical margin watermarks (e.g., arXiv stamps along the page edge)."""
    bb = kid.get("bounding box")
    if not _is_valid_bbox(bb):
        return False
    width = bb[2] - bb[0]
    height = bb[3] - bb[1]
    near_edge = bb[2] <= 60.0 or bb[0] >= page_width - 60.0
    return near_edge and width <= 32.0 and height >= 100.0 and (height / max(1.0, width)) >= 4.0


def _order_page_kids_by_layout(
    page_kids: list[dict[str, Any]],
    layout: str,
    page_width: float = 612.0,
) -> list[dict[str, Any]]:
    """Order elements for single-column, multi-column, or multi-block grid reading order."""
    with_bbox = [k for k in page_kids if _is_valid_bbox(k.get("bounding box"))]
    without_bbox = [k for k in page_kids if not _is_valid_bbox(k.get("bounding box"))]

    # Keep rotated vertical margin stamps out of row/column anchors so they never scramble text.
    stamps = [k for k in with_bbox if _is_vertical_margin_stamp(k, page_width)]
    body_kids = [k for k in with_bbox if not _is_vertical_margin_stamp(k, page_width)]

    if layout == "multi_block_grid":
        # Cluster short blocks into cohesive vertical card stacks (e.g., name + affiliation/email)
        # so multi-line cards stay intact instead of interleaving across columns.
        used: set[int] = set()
        cards: list[tuple[list[float], list[dict[str, Any]]]] = []
        sorted_body = sorted(body_kids, key=lambda k: (-k["bounding box"][3], k["bounding box"][0]))
        for i, kid in enumerate(sorted_body):
            if i in used:
                continue
            bb = kid["bounding box"]
            width = bb[2] - bb[0]
            height = bb[3] - bb[1]
            # Only stack narrow card blocks (skip wide headings/prose paragraphs).
            if width <= page_width * 0.42 and height <= 45.0:
                group = [kid]
                used.add(i)
                cur_bb = list(bb)
                for j in range(i + 1, len(sorted_body)):
                    if j in used:
                        continue
                    nxt = sorted_body[j]
                    nb = nxt["bounding box"]
                    nw = nb[2] - nb[0]
                    if nw > page_width * 0.42 or (nb[3] - nb[1]) > 45.0:
                        continue
                    x_ov = min(cur_bb[2], nb[2]) - max(cur_bb[0], nb[0])
                    y_gap = cur_bb[1] - nb[3]
                    if x_ov >= 15.0 and -6.0 <= y_gap <= 14.0:
                        group.append(nxt)
                        used.add(j)
                        cur_bb = [
                            min(cur_bb[0], nb[0]),
                            min(cur_bb[1], nb[1]),
                            max(cur_bb[2], nb[2]),
                            max(cur_bb[3], nb[3]),
                        ]
                cards.append((cur_bb, group))
            else:
                used.add(i)
                cards.append((list(bb), [kid]))

        # Group cards into horizontal row bands by vertical center, then read left-to-right.
        rows: list[tuple[float, list[tuple[list[float], list[dict[str, Any]]]]]] = []
        for cbb, cgroup in sorted(cards, key=lambda item: (-((item[0][1] + item[0][3]) / 2.0), item[0][0])):
            cy = (cbb[1] + cbb[3]) / 2.0
            if rows and abs(cy - rows[-1][0]) <= 18.0 and (cbb[2] - cbb[0]) <= page_width * 0.45:
                row_items = rows[-1][1]
                row_items.append((cbb, cgroup))
                new_cy = sum((it[0][1] + it[0][3]) / 2.0 for it in row_items) / len(row_items)
                rows[-1] = (new_cy, row_items)
            else:
                rows.append((cy, [(cbb, cgroup)]))

        ordered: list[dict[str, Any]] = []
        for _, row_items in rows:
            for _, cgroup in sorted(row_items, key=lambda item: item[0][0]):
                ordered.extend(cgroup)
        return stamps + ordered + without_bbox

    if layout != "multi_column":
        return stamps + sorted(body_kids, key=lambda k: (-k["bounding box"][3], k["bounding box"][0])) + without_bbox

    mid = page_width / 2.0
    spanning: list[dict[str, Any]] = []
    left_col: list[dict[str, Any]] = []
    right_col: list[dict[str, Any]] = []

    for kid in body_kids:
        bb = kid["bounding box"]
        width = bb[2] - bb[0]
        if width > page_width * 0.58:
            spanning.append(kid)
        elif bb[2] <= mid + 24.0:
            left_col.append(kid)
        elif bb[0] >= mid - 24.0:
            right_col.append(kid)
        else:
            spanning.append(kid)

    spanning.sort(key=lambda k: (-k["bounding box"][3], k["bounding box"][0]))
    left_col.sort(key=lambda k: -k["bounding box"][3])
    right_col.sort(key=lambda k: -k["bounding box"][3])

    # Emit spanning headers at top, then full left column, then full right column,
    # keeping bottom spanning footers after columns.
    top_y = max((k["bounding box"][3] for k in left_col + right_col), default=0.0)
    top_span = [k for k in spanning if k["bounding box"][1] >= top_y - 10.0]
    other_span = [k for k in spanning if k["bounding box"][1] < top_y - 10.0]
    return stamps + top_span + left_col + right_col + other_span + without_bbox


def _render_odl_table_md(kid: dict[str, Any]) -> str:
    rows = kid.get("rows", [])
    if not isinstance(rows, list) or not rows:
        return ""
    md_rows: list[list[str]] = []
    max_cols = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        cells: list[str] = []
        for cell in row.get("cells", []):
            if not isinstance(cell, dict):
                continue
            txt = " ".join(
                str(c.get("content", "")).strip()
                for c in cell.get("kids", [])
                if isinstance(c, dict)
            ).strip()
            cells.append(" ".join(txt.split()).replace("|", "\\|"))
        max_cols = max(max_cols, len(cells))
        md_rows.append(cells)

    if max_cols == 0 or not md_rows:
        return ""
    padded = [r + [""] * (max_cols - len(r)) for r in md_rows]
    out = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join("---" for _ in range(max_cols)) + " |",
    ]
    for r in padded[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def _score_odl_table(kid: dict[str, Any]) -> float:
    """Score an explicit ODL table from 0..100 (below 85 escalates to AWS Textract)."""
    rows = kid.get("rows", [])
    if not isinstance(rows, list) or not rows:
        return 0.0
    score = 100.0
    fill = table_fill_ratio(kid)
    if fill < 0.5:
        score -= (0.5 - fill) * 80.0

    header_cells = rows[0].get("cells", []) if isinstance(rows[0], dict) else []
    if header_cells:
        empty_hdr = sum(
            1
            for c in header_cells
            if not "".join(str(x.get("content", "")) for x in c.get("kids", []) if isinstance(x, dict)).strip()
        )
        if empty_hdr:
            score -= (empty_hdr / len(header_cells)) * 30.0

    smashed = sum(
        1
        for r in rows
        if isinstance(r, dict)
        for c in r.get("cells", [])
        if isinstance(c, dict) and len(c.get("kids", [])) >= 2
    )
    score -= min(40.0, smashed * 10.0)

    # Also detect merged multi-row cells (e.g., multiple '[NN]' citations packed in one cell).
    multi_cite_cells = 0
    for r in rows:
        if not isinstance(r, dict):
            continue
        for c in r.get("cells", []):
            if not isinstance(c, dict):
                continue
            txt = " ".join(
                str(x.get("content", "")) for x in c.get("kids", []) if isinstance(x, dict)
            )
            if len(re.findall(r"\[\d+\]", txt)) >= 2:
                multi_cite_cells += 1
    if multi_cite_cells:
        score -= min(45.0, multi_cite_cells * 20.0)
    return max(0.0, min(100.0, round(score, 1)))


def _score_borderless_table(table: BorderlessTable) -> float:
    """Score a deterministic borderless table from 0..100 (below 85 escalates to AWS Textract)."""
    if not table.rows or table.column_count < 2:
        return 0.0
    score = 100.0 * table.confidence
    # Penalize excessive empty cells (misaligned columns like spacer gaps).
    total_cells = len(table.rows) * table.column_count
    empty_cells = sum(1 for row in table.rows for c in row if not c.strip())
    empty_ratio = empty_cells / max(1, total_cells)
    if empty_ratio > 0.35:
        score -= (empty_ratio - 0.35) * 60.0
    # Penalize header rows with empty first-column dates or > 1 blank cell,
    # unless row 0 is a valid spanning group header over a fully populated sub-header row.
    blank_hdr = sum(1 for c in table.rows[0] if not c.strip())
    is_spanning_group_hdr = (
        len(table.rows) >= 2
        and bool(any(c.strip() for c in table.rows[0][1:]))
        and all(c.strip() for c in table.rows[1][1:])
    )
    if blank_hdr >= 2 and not is_spanning_group_hdr:
        score -= 10.0
    return max(0.0, min(100.0, round(score, 1)))


def _deterministic_heading_level(text: str) -> int | None:
    """Assign exact heading level for numbered academic/technical sections."""
    m = _NUMBERED_HEADING_RE.match(text.strip())
    if not m:
        return None
    depth = len(m.group(1).split("."))
    # Top-level "1 Introduction" -> H2 (H1 reserved for document title).
    return min(6, depth + 1)


def _is_axis_tick_near_figure(
    kid: dict[str, Any],
    figure_groups: list[FigureGroup],
    margin: float = 16.0,
) -> bool:
    if kid.get("type") not in {"paragraph", "caption"}:
        return False
    text = str(kid.get("content", "")).strip()
    if not text or not _AXIS_TICK_NOISE_RE.match(text):
        return False
    bbox = kid.get("bounding box")
    if not _is_valid_bbox(bbox):
        return False
    for fg in figure_groups:
        fb = fg.bbox
        if (
            bbox[2] >= fb[0] - margin
            and bbox[0] <= fb[2] + margin
            and bbox[3] >= fb[1] - margin
            and bbox[1] <= fb[3] + margin
        ):
            return True
    return False


def _is_vertical_word_soup_page(
    page_kids: list[dict[str, Any]],
    *,
    min_run: int = 5,
) -> bool:
    """Detect rotated/visualization-ONLY pages extracted as 1-word vertical lines.

    Never trigger on mixed pages that contain real running prose paragraphs (>= 25 words),
    so full-page visual fallback can never delete real source text.
    """
    paras = [k for k in page_kids if k.get("type") == "paragraph"]
    if len(paras) < min_run:
        return False

    run = 0
    max_run = 0
    single_word = 0
    non_numeric_paras = 0
    prose_paras = 0
    for kid in paras:
        raw = str(kid.get("content", "")).strip()
        if not raw or _AXIS_TICK_NOISE_RE.match(raw):
            continue
        non_numeric_paras += 1
        words = raw.split()
        if len(words) >= 25:
            prose_paras += 1
        if len(words) == 1:
            single_word += 1
        if len(words) == 1 and len(words[0]) <= 20:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0

    if prose_paras > 0:
        return False
    if max_run >= min_run:
        return True
    return non_numeric_paras >= 8 and (single_word / non_numeric_paras) >= 0.60


def _merge_formula_clusters(
    formula_kids: list[dict[str, Any]],
    page_kids: list[dict[str, Any]] | None = None,
    y_tol: float = 10.0,
    max_cluster_height: float = 95.0,
    max_cluster_elements: int = 12,
) -> list[tuple[list[int], list[float]]]:
    """Merge adjacent formula fragments while capping cluster height/size to keep equations separate."""
    items = [
        (kid["id"], [float(v) for v in kid["bounding box"]])
        for kid in formula_kids
        if isinstance(kid.get("id"), int) and _is_valid_bbox(kid.get("bounding box"))
    ]
    if not items:
        return []

    n = len(items)
    parent = list(range(n))
    comp_bbox: list[list[float]] = [list(b) for _, b in items]
    comp_size: list[int] = [1] * n

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx == ry:
            return
        merged_h = max(comp_bbox[rx][3], comp_bbox[ry][3]) - min(comp_bbox[rx][1], comp_bbox[ry][1])
        if merged_h > max_cluster_height or (comp_size[rx] + comp_size[ry]) > max_cluster_elements:
            return
        parent[ry] = rx
        comp_bbox[rx] = [
            min(comp_bbox[rx][0], comp_bbox[ry][0]),
            min(comp_bbox[rx][1], comp_bbox[ry][1]),
            max(comp_bbox[rx][2], comp_bbox[ry][2]),
            max(comp_bbox[rx][3], comp_bbox[ry][3]),
        ]
        comp_size[rx] += comp_size[ry]

    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i][1], items[j][1]
            y_ov = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            y_gap = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
            x_gap = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
            # Require horizontal proximity so two-column equations never merge across columns.
            if (y_ov > 0 or y_gap <= y_tol) and x_gap <= 90.0:
                _union(i, j)

    groups: dict[int, list[tuple[int, list[float]]]] = {}
    for idx, item in enumerate(items):
        groups.setdefault(_find(idx), []).append(item)

    merged: list[tuple[list[int], list[float]]] = []
    used_ids = {fid for fid, _ in items}
    for grp in groups.values():
        ids = sorted(i for i, _ in grp)
        bb = [
            round(min(b[0] for _, b in grp), 2),
            round(min(b[1] for _, b in grp), 2),
            round(max(b[2] for _, b in grp), 2),
            round(max(b[3] for _, b in grp), 2),
        ]
        # Absorb short non-prose sibling fragments sitting directly on the same line
        # (e.g., ')V (1)', 'k', '(2)') while skipping English prose words like 'would be'.
        if page_kids is not None:
            for sib in page_kids:
                sid = sib.get("id")
                if not isinstance(sid, int) or sid in used_ids or sib.get("type") != "paragraph":
                    continue
                sb = sib.get("bounding box")
                if not _is_valid_bbox(sb):
                    continue
                stxt = str(sib.get("content", "")).strip()
                if not stxt or len(stxt.split()) > 4:
                    continue
                if re.fullmatch(r"[a-z]{2,}(?:\s+[a-z]{2,})+", stxt):
                    continue
                y_ov = max(0.0, min(bb[3], sb[3]) - max(bb[1], sb[1]))
                x_gap = max(0.0, max(bb[0], sb[0]) - min(bb[2], sb[2]))
                if y_ov >= 2.0 and x_gap <= 60.0:
                    ids.append(sid)
                    used_ids.add(sid)
                    bb = [
                        round(min(bb[0], sb[0]), 2),
                        round(min(bb[1], sb[1]), 2),
                        round(max(bb[2], sb[2]), 2),
                        round(max(bb[3], sb[3]), 2),
                    ]
            ids.sort()
        merged.append((ids, bb))
    return merged


def _is_orphan_math_fragment(kid: dict[str, Any]) -> bool:
    """True for isolated 1-2 char fraction/subscript fragments like 'k', '.', 'd'."""
    if kid.get("type") != "paragraph":
        return False
    text = str(kid.get("content", "")).strip()
    if not text:
        return False
    return text in {".", ",", "k", "d", "n", "m", "i", "j", "dk", "dv"}


def _normalize_heading_spacing(text: str) -> str:
    """Split smashed camelCase heading tokens like 'AttentionInput-InputVisualizationsLayer5'."""
    def _fix_tok(match: re.Match[str]) -> str:
        tok = match.group(0)
        return re.sub(r"([a-z])([A-Z])", r"\1 \2", tok)
    return re.sub(r"[A-Za-z]{12,}", _fix_tok, text)


def _find_unverified_numbers(
    candidate_text: str,
    pdf_page_text: str,
) -> list[str]:
    """Return multi-digit numbers in LLM/Textract output not present in the source PDF page."""
    if not pdf_page_text:
        return []
    pdf_digits = re.sub(r"[,.\s]", "", pdf_page_text)
    unverified: list[str] = []
    seen: set[str] = set()
    for raw_num in re.findall(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b", candidate_text):
        norm = raw_num.replace(",", "")
        digits_only = norm.replace(".", "")
        if len(digits_only) < 2 or norm in seen:
            continue
        if norm not in pdf_page_text and digits_only not in pdf_digits:
            seen.add(norm)
            unverified.append(raw_num)
    return unverified


_LEGIT_MATH_TEXT_LABELS = frozenset({
    "model", "step", "num", "warmup", "steps", "head", "where", "if", "else", "and",
    "or", "softmax", "max", "min", "exp", "log", "sin", "cos", "tan", "attn", "ffn",
    "layernorm", "multihead", "concat", "attention", "var", "mean", "return", "true",
    "false", "const", "independent", "draw", "unclear", "bias", "norm", "relu", "gelu",
    "loss", "score", "prob", "mask", "pad", "eos", "bos", "cls", "sep", "dim", "out",
    "inp", "src", "tgt", "enc", "dec", "mlp", "cnn", "rnn", "lstm", "gru", "arg", "sup",
    "inf", "lim", "det", "tr", "diag", "rank", "sign", "abs", "kl", "mse", "mae", "ce",
})

_TEXT_CMD_RE = re.compile(r"\\(?:text|mathrm|mbox|textrm)\{([^{}]*)\}")


def _is_prose_wrapped_latex(inner: str) -> bool:
    """Detect plain English prose wrapped inside $$...$$ or \\text{...} arguments.

    Preserves legitimate mathematical labels (e.g. \\text{warmup\\_steps}, \\text{softmax},
    \\text{where}, \\text{Independent-Draw}).
    """
    cleaned = inner.strip()
    if not cleaned:
        return True

    # 1. Inspect every \text{...} / \mathrm{...} / \mbox{...} argument explicitly.
    for match in _TEXT_CMD_RE.finditer(cleaned):
        arg = match.group(1).replace(r"\_", " ").replace("_", " ").replace("-", " ")
        tokens = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", arg)]
        non_label_words = [w for w in tokens if w not in _LEGIT_MATH_TEXT_LABELS]
        # Trailing incomplete '=' (e.g. "A \text{ bad attention model might have } \alpha =")
        is_incomplete_eq = cleaned.rstrip().endswith("=")
        if len(non_label_words) >= 4:
            return True
        if is_incomplete_eq and len(non_label_words) >= 2:
            return True
        if len(non_label_words) >= 3 and "=" not in cleaned and "\\frac" not in cleaned and "\\sum" not in cleaned:
            return True

    # 2. Check outside LaTeX commands.
    has_math_op = any(tok in cleaned for tok in ("=", "\\frac", "\\sum", "\\int", "\\max", "\\min", "\\cdot", "\\in", "^", "_"))
    plain = cleaned.replace(r"\ ", " ")
    plain = re.sub(r"\\[A-Za-z]+", " ", plain)
    plain = re.sub(r"[{}\[\](),.;:]", " ", plain)
    alpha_words = [w for w in plain.split() if re.match(r"^[a-z]{3,}$", w) and w not in _LEGIT_MATH_TEXT_LABELS]
    if not has_math_op and len(alpha_words) >= 3:
        return True
    if len(alpha_words) >= 4 and "=" not in cleaned and "\\sum" not in cleaned and "\\frac" not in cleaned:
        return True
    return False


def _count_all_image_nodes(kids: list[dict[str, Any]]) -> int:
    """Count all image nodes recursively (top-level and nested inside list items/kids)."""
    count = 0

    def _walk(node: Any) -> None:
        nonlocal count
        if not isinstance(node, dict):
            return
        if node.get("type") == "image":
            count += 1
        for child in node.get("kids", []):
            _walk(child)
        for item in node.get("list items", []):
            _walk(item)

    for kid in kids:
        _walk(kid)
    return count


def _render_list_item_parts(item: dict[str, Any], page_no: int) -> tuple[list[str], int]:
    """Recursively render a list item's direct text, nested kids, lists, tables, and images."""
    parts: list[str] = []
    nested_images = 0
    direct = " ".join(str(item.get("content", "")).split())
    if direct:
        parts.append(direct)
    for child in item.get("kids", []):
        if not isinstance(child, dict):
            continue
        c_type = child.get("type")
        if c_type == "image":
            src_url = str(child.get("source", "")).strip()
            if src_url:
                parts.append(f"![Figure on page {page_no}]({src_url})")
                nested_images += 1
        elif c_type == "list":
            sub_md, sub_imgs = _render_list_element_md(child, page_no)
            nested_images += sub_imgs
            if sub_md:
                parts.append(sub_md)
        elif c_type == "table":
            if is_sparse_figure_table(child):
                # Preserve non-table diagram labels as text instead of emitting fake Markdown tables.
                label_txt = " ".join(
                    " ".join(str(x.get("content", "")).strip() for x in cell.get("kids", []) if isinstance(x, dict)).strip()
                    for row in child.get("rows", []) if isinstance(row, dict)
                    for cell in row.get("cells", []) if isinstance(cell, dict)
                ).strip()
                if label_txt:
                    parts.append(" ".join(label_txt.split()))
            else:
                tbl_md = _render_odl_table_md(child)
                if tbl_md:
                    parts.append(tbl_md)
        else:
            txt = _extract_element_text(child)
            if txt:
                parts.append(txt)
    return parts, nested_images


def _render_list_element_md(kid: dict[str, Any], page_no: int) -> tuple[str, int]:
    """Render an ODL list element without dropping nested paragraphs, sub-lists, or images."""
    lines: list[str] = []
    nested_images = 0
    for it in kid.get("list items", []):
        if not isinstance(it, dict):
            continue
        parts, imgs = _render_list_item_parts(it, page_no)
        nested_images += imgs
        if parts:
            lines.append(f"- {parts[0]}")
            for extra in parts[1:]:
                lines.append(extra)
    return "\n\n".join(lines), nested_images


def _detect_multilevel_header_above(
    table_bbox: list[float],
    page_lines: list[VisualLine],
    *,
    max_gap_pts: float = 30.0,
) -> dict[str, Any] | None:
    """Detect hierarchical parent/child header lines above or at top of ANY table."""
    if not page_lines or not _is_valid_bbox(table_bbox):
        return None
    top_y = table_bbox[3]
    # Include the top header row inside table_bbox (borderless tables often absorb
    # the child header line while leaving the parent header line right above it).
    candidates = [
        ln for ln in page_lines
        if ln.bbox_pdf[1] >= top_y - 14.0
        and ln.bbox_pdf[1] <= top_y + max_gap_pts
        and len(ln.split_cells(gap_pts=10.0)) >= 1
    ]
    if len(candidates) < 2:
        return None
    # Sort top-to-bottom (higher PDF y first).
    candidates.sort(key=lambda ln: -ln.bbox_pdf[3])
    multi_lines = [ln for ln in candidates if len(ln.split_cells(gap_pts=10.0)) >= 2]
    if len(multi_lines) < 2:
        return None
    stub_headers = [
        ln.split_cells(gap_pts=10.0)[0][2]
        for ln in candidates
        if len(ln.split_cells(gap_pts=10.0)) == 1
        and (multi_lines[0].bbox_pdf[3] >= ln.bbox_pdf[1] - 4.0)
        and (ln.bbox_pdf[3] >= multi_lines[-1].bbox_pdf[1] - 4.0)
    ]
    for i, parent in enumerate(multi_lines):
        p_cells = parent.split_cells(gap_pts=10.0)
        # Skip running prose lines sitting above tables (sentences ending with '.' or > 6 words per cell).
        if any(len(t.split()) > 6 or t.strip().endswith((".", ",")) for _, _, t in p_cells):
            continue
        for child in multi_lines[i + 1 :]:
            c_cells = child.split_cells(gap_pts=10.0)
            if any(len(t.split()) > 5 or t.strip().endswith(".") for _, _, t in c_cells):
                continue
            if 1 < len(p_cells) < len(c_cells):
                spanned = 0
                for px0, px1, _ in p_cells:
                    covered = sum(
                        1 for cx0, cx1, _ in c_cells
                        if min(px1 + 12.0, cx1) - max(px0 - 12.0, cx0) > 0
                    )
                    if covered >= 2:
                        spanned += 1
                if spanned >= 1:
                    combined_children: list[str] = []
                    for cx0, cx1, ctext in c_cells:
                        parent_label = next(
                            (
                                ptext
                                for px0, px1, ptext in p_cells
                                if min(px1 + 12.0, cx1) - max(px0 - 12.0, cx0) > 0
                            ),
                            "",
                        )
                        combined_children.append(f"{parent_label} / {ctext}" if parent_label else ctext)
                    result: dict[str, Any] = {
                        "parent_headers": [t for _, _, t in p_cells],
                        "child_headers": [t for _, _, t in c_cells],
                        "combined_headers": combined_children,
                    }
                    if stub_headers:
                        result["stub_headers"] = stub_headers
                    return result
    return None


def _apply_multilevel_header_md(md: str, ml_hdr: dict[str, Any] | None) -> str:
    """Render detected multi-level headers into the Markdown table presentation row."""
    if not md or not ml_hdr:
        return md
    combined = ml_hdr.get("combined_headers")
    children = ml_hdr.get("child_headers")
    stubs = ml_hdr.get("stub_headers") or []
    if not isinstance(combined, list) or not isinstance(children, list) or not combined:
        return md
    lines = md.splitlines()
    if len(lines) < 2 or not lines[0].lstrip().startswith("|"):
        return md
    hdr_cells = [c.strip() for c in lines[0].strip().strip("|").split("|")]
    # Case 1: leading blank stub cell(s) + child headers matching exact column count.
    if len(hdr_cells) == len(children) + 1 and not hdr_cells[0] and hdr_cells[1:] == children:
        new_cells = [stubs[0] if stubs else ""] + [str(c) for c in combined]
        lines[0] = "| " + " | ".join(new_cells) + " |"
        return "\n".join(lines)
    # Case 2: child headers span every column directly.
    if len(hdr_cells) == len(children) and hdr_cells == children:
        lines[0] = "| " + " | ".join(str(c) for c in combined) + " |"
        return "\n".join(lines)
    return md


_MODEL_CHATTER_RE = re.compile(
    r"(?i)(^\s*(?:sure[,!]|certainly[,!]|here(?:'s| is) (?:the |your )?(?:transcribed|latex|markdown|corrected|table|equation|formula|description)|"
    r"as requested[,!]|let me (?:help|transcribe|explain)|explanation:|note:\s*i\b)|"
    r"blocked by our content filters?|content filter|i cannot (?:assist|process|describe|view|transcribe|fulfill)|"
    r"i am unable to|i'm unable to|i apologize|against my (?:guidelines|policy))"
)


def _is_model_chatter_or_refusal(text: str) -> bool:
    """Detect LLM preambles, explanations, or content-filter refusals at publication boundary."""
    return any(_MODEL_CHATTER_RE.search(ln) for ln in text.splitlines() if ln.strip())


def _audit_image_and_region_duplicates(
    kids: list[dict[str, Any]],
    emitted_region_ids: list[int],
    repaired_md: str,
) -> dict[str, Any]:
    """Distinguish legitimate repeated source images from accidental duplicate region emissions."""
    from collections import Counter

    src_url_counts: Counter[str] = Counter()

    def _walk_imgs(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "image":
            url = str(node.get("source", "")).strip()
            if url:
                src_url_counts[url] += 1
        for child in node.get("kids", []):
            _walk_imgs(child)
        for item in node.get("list items", []):
            _walk_imgs(item)

    for kid in kids:
        _walk_imgs(kid)

    md_url_counts = Counter(re.findall(r"!\[[^\]]*\]\((https?://[^)]+)\)", repaired_md))
    repeated_source_images = {
        u: {"source_count": c, "emitted_count": md_url_counts.get(u, 0)}
        for u, c in src_url_counts.items()
        if c > 1
    }
    unexpected_duplicate_images = {
        u: {"source_count": src_url_counts.get(u, 0), "emitted_count": c}
        for u, c in md_url_counts.items()
        if c > src_url_counts.get(u, 0) and src_url_counts.get(u, 0) > 0
    }
    id_counts = Counter(emitted_region_ids)
    duplicate_region_ids = sorted(eid for eid, c in id_counts.items() if c > 1)
    return {
        "repeated_source_images": repeated_source_images,
        "unexpected_duplicate_images": unexpected_duplicate_images,
        "duplicate_region_ids": duplicate_region_ids,
    }


def _sanitize_latex_output(text: str) -> str:
    """Reject chatter/refusals, garbled words, truncated \\end, empty $$, and prose-in-math."""
    cleaned = _strip_fence(text)
    if _is_model_chatter_or_refusal(cleaned):
        return ""
    seen: set[str] = set()
    out_lines: list[str] = []
    for line in cleaned.splitlines():
        norm = " ".join(line.split())
        if not norm:
            continue
        if re.search(r"[a-z]{22,}", norm):
            return ""
        if norm not in seen:
            seen.add(norm)
            out_lines.append(line)
    result = "\n".join(out_lines).strip()
    if not result:
        return ""
    # Drop truncated bare '\end' (missing '{env}') emitted on max-token cutoffs.
    result = re.sub(r"\\end(?![{\w])", "", result).strip()
    if not result:
        return ""
    # Remove any empty display-math blocks (e.g. '$$$$').
    result = re.sub(r"\$\$\s*\$\$", "", result).strip()
    if not result:
        return ""
    if result.count("$$") % 2 != 0:
        stripped = result.replace("$$", "").strip()
        if not stripped:
            return ""
        if len(stripped.split()) <= 18 and any(op in stripped for op in ("=", "\\", "^", "_")):
            result = f"$$\n{stripped}\n$$"
        else:
            return stripped
    # Reject blocks that only wrap plain English prose inside $$...$$.
    dd_blocks = re.findall(r"\$\$(.*?)\$\$", result, re.DOTALL)
    if dd_blocks and all(_is_prose_wrapped_latex(b) for b in dd_blocks):
        return ""
    return result


def _bboxes_overlap_2d(a: list[float], b: list[float], tol: float = 2.0) -> bool:
    """True when two bounding boxes overlap on BOTH X and Y axes (safe for multi-column pages)."""
    return (
        a[3] >= b[1] - tol
        and b[3] >= a[1] - tol
        and a[2] >= b[0] - tol
        and b[2] >= a[0] - tol
    )


class PDFRepairPipeline:
    """5-stage non-destructive PDF repair pipeline writing repaired.md + repair_report.json.

    Stage order:
      1. Layout & reading order (multi-column + visual line separation)
      2. Header repair (deterministic numbering + Bedrock Nova Micro)
      3. Table repair (deterministic score; < 85% escalates to AWS Textract)
      4. Math formula repair (cropped bbox -> Bedrock vision LaTeX)
      5. Image grouping (horizontal/vertical) & conditional description
         (reuses sufficient original captions to skip LLM calls)
    """

    def __init__(
        self,
        *,
        bedrock: Bedrock | None = None,
        textract: Textract | None = None,
        storage: S3Storage | None = None,
        dpi: int = 200,
        use_llm: bool = True,
        use_textract: bool = True,
        upload_crops_to_s3: bool = False,
        table_score_threshold: float = _TABLE_SCORE_TEXTRACT_THRESHOLD,
    ) -> None:
        self._bedrock = bedrock
        self._textract = textract
        self._storage = storage
        self.dpi = dpi
        self.use_llm = use_llm
        self.use_textract = use_textract
        self.upload_crops_to_s3 = upload_crops_to_s3
        self.table_score_threshold = table_score_threshold

    def _get_bedrock(self) -> Bedrock:
        if self._bedrock is None:
            self._bedrock = Bedrock()
        return self._bedrock

    def _get_textract(self) -> Textract:
        if self._textract is None:
            self._textract = Textract()
        return self._textract

    def _get_storage(self) -> S3Storage:
        if self._storage is None:
            self._storage = S3Storage()
        return self._storage

    def _resolve_heading_levels(self, kids: list[dict[str, Any]]) -> tuple[dict[int, int], int]:
        decisions: dict[int, int] = {}
        ambiguous: list[HeadingCandidate] = []
        for kid in kids:
            if kid.get("type") != "heading" or not isinstance(kid.get("id"), int):
                continue
            content = str(kid.get("content", "")).strip()
            if not content:
                continue
            det_level = _deterministic_heading_level(content)
            if det_level is not None:
                decisions[kid["id"]] = det_level
            else:
                ambiguous.append(
                    HeadingCandidate(
                        id=kid["id"],
                        content=content,
                        page_number=int(kid.get("page number", 1)),
                        current_level=int(kid.get("heading level", 6)),
                        font_size=float(kid["font size"]) if isinstance(kid.get("font size"), (int, float)) else None,
                        font=str(kid["font"]) if kid.get("font") else None,
                    )
                )

        if ambiguous and self.use_llm:
            try:
                decisions.update(self._get_bedrock().repair_headings(ambiguous))
            except Exception as exc:
                logger.warning("Heading repair via Bedrock failed; keeping existing levels: %s", exc)
        return decisions, len(decisions)

    def _repair_single_table(
        self,
        *,
        pdf_path: Path | None,
        page_number: int,
        bbox: list[float],
        det_md: str,
        det_score: float,
        kind: str,
        textract_budget: list[int],
    ) -> tuple[str, dict[str, Any]]:
        use_tx = (
            self.use_textract
            and pdf_path is not None
            and det_score < self.table_score_threshold
            and textract_budget[0] > 0
            and _is_valid_bbox(bbox)
        )
        if use_tx and pdf_path is not None:
            textract_budget[0] -= 1
            try:
                png = crop_pdf_region(pdf_path, page_number, bbox, dpi=self.dpi)
                tx_tables = self._get_textract().extract_tables_from_bytes(png)
                if tx_tables:
                    best = max(tx_tables, key=lambda t: t.row_count * t.column_count)
                    if best.confidence >= _TEXTRACT_MIN_CONFIDENCE:
                        return best.to_markdown(), {
                            "page_number": page_number,
                            "kind": kind,
                            "bbox": bbox,
                            "deterministic_score": det_score,
                            "source": "textract",
                            "textract_confidence": round(best.confidence, 2),
                            "rows": best.row_count,
                            "cols": best.column_count,
                            "header_rows": list(best.header_rows),
                            "merged_cells": list(best.merged_cells),
                            "row_groups": list(best.row_groups),
                            "records": best.to_records(),
                        }
                    return det_md, {
                        "page_number": page_number,
                        "kind": kind,
                        "bbox": bbox,
                        "deterministic_score": det_score,
                        "source": "deterministic_kept_low_tx_conf",
                        "textract_confidence": round(best.confidence, 2),
                    }
            except (TextractError, Exception) as exc:
                logger.warning("Textract fallback failed on p%d %s: %s", page_number, bbox, exc)
                return det_md, {
                    "page_number": page_number,
                    "kind": kind,
                    "bbox": bbox,
                    "deterministic_score": det_score,
                    "source": "deterministic_fallback",
                    "error": str(exc),
                }

        return det_md, {
            "page_number": page_number,
            "kind": kind,
            "bbox": bbox,
            "deterministic_score": det_score,
            "source": "deterministic",
        }

    def _upload_crop_and_get_url(
        self,
        doc_id: str,
        page_number: int,
        png_bytes: bytes,
    ) -> str | None:
        if not self.upload_crops_to_s3:
            return None
        try:
            digest = hashlib.sha256(png_bytes).hexdigest()[:16]
            key = f"repaired_figures/{doc_id}/p{page_number}_{digest}.png"
            s3 = self._get_storage()
            s3.upload_file(key, png_bytes, content_type="image/png")
            return f"https://{s3.bucket_name}.s3.{s3.region_name}.amazonaws.com/{key}"
        except Exception as exc:
            logger.warning("Failed to upload figure crop for %s p%d: %s", doc_id, page_number, exc)
            return None

    def repair_document(
        self,
        doc_dir: Path,
        *,
        pdf_path: Path | None = None,
        max_textract_calls: int = 20,
        max_formula_calls: int = 25,
        max_image_calls: int | None = None,
    ) -> tuple[PipelineReport, Path]:
        """Run all 5 repair stages without modifying raw <stem>.md or <stem>.json."""
        stem = doc_dir.name
        json_path = doc_dir / f"{stem}.json"
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing JSON file: {json_path}")

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        elements = payload.get("elements", {})
        kids: list[dict[str, Any]] = [
            k for k in (elements.get("kids", []) if isinstance(elements, dict) else elements)
            if isinstance(k, dict)
        ]
        total_pages = int(elements.get("number of pages", 0)) if isinstance(elements, dict) else 0
        if total_pages == 0:
            total_pages = max((int(k.get("page number", 1)) for k in kids), default=0)

        doc_id = str(payload.get("document_id", stem))
        image_refs = [
            str(ref.get("url", ""))
            for ref in payload.get("image_s3_keys", [])
            if isinstance(ref, dict) and ref.get("url")
        ]
        image_ref_cursor = 0

        # Stage 1 data: visual PDF lines for layout & borderless tables.
        visual_lines_by_page: dict[int, list[VisualLine]] = (
            _extract_visual_lines_by_page(pdf_path) if pdf_path and pdf_path.is_file() else {}
        )
        kids_by_page: dict[int, list[dict[str, Any]]] = {}
        for kid in kids:
            kids_by_page.setdefault(int(kid.get("page number", 1)), []).append(kid)

        if self._bedrock is not None:
            self._bedrock.usage.reset()

        # Stage 2: Heading repair decisions across document.
        heading_decisions, headings_repaired = self._resolve_heading_levels(kids)

        initial_tx_budget = max_textract_calls
        textract_budget = [max_textract_calls]
        formula_budget = [max_formula_calls]
        effective_img_cap = (
            min(35, max(15, total_pages * 4)) if max_image_calls is None else max_image_calls
        )
        image_budget = [effective_img_cap]

        md_sections: list[str] = []
        page_layouts: list[dict[str, Any]] = []
        table_details: list[dict[str, Any]] = []
        formula_details: list[dict[str, Any]] = []
        figure_details: list[dict[str, Any]] = []
        unverified_numbers: list[dict[str, Any]] = []
        math_structure_warnings: list[dict[str, Any]] = []
        source_geometry_verified_formulas = 0
        silently_dropped_ids: list[int] = []
        multilevel_headers_detected = 0
        page_xml_cache: dict[int, PageXmlSpans | None] = {}
        page_size_cache: dict[int, tuple[float, float]] = {}
        multi_col_pages = 0
        tables_det = 0
        tables_tx = 0
        formulas_fixed = 0
        figs_total = 0
        figs_reused = 0
        figs_llm = 0

        for page_no in range(1, total_pages + 1):
            page_kids = kids_by_page.get(page_no, [])
            page_lines = visual_lines_by_page.get(page_no, [])
            layout = _detect_page_layout(page_kids)
            if layout == "multi_column":
                multi_col_pages += 1
            ordered_kids = _order_page_kids_by_layout(page_kids, layout)
            page_layouts.append({"page_number": page_no, "layout": layout, "elements": len(page_kids)})

            # Global edge-case fallback: pages extracted as 5+ consecutive 1-word vertical lines
            # (e.g., attention visualizations / rotated diagrams) -> send entire page to LLM.
            if _is_vertical_word_soup_page(page_kids):
                page_heading = next(
                    (
                        str(k.get("content", "")).strip()
                        for k in ordered_kids
                        if k.get("type") == "heading" and str(k.get("content", "")).strip()
                    ),
                    "",
                )
                page_caption = next(
                    (
                        _extract_element_text(k)
                        for k in ordered_kids
                        if re.match(r"^(?:figure|fig\.?)\s+\d+", _extract_element_text(k), re.IGNORECASE)
                    ),
                    "",
                )
                page_blocks: list[str] = [f"<!-- page: {page_no} | layout: full_page_visual_fallback -->"]
                if page_heading:
                    page_blocks.append(f"## {_normalize_heading_spacing(page_heading)}")
                if self.use_llm and pdf_path is not None and image_budget[0] > 0:
                    image_budget[0] -= 1
                    try:
                        pw, ph = _get_pdf_page_size(pdf_path, page_no)
                        png = crop_pdf_region(pdf_path, page_no, [0.0, 0.0, pw, ph], dpi=150, padding_pts=0.0)
                        page_url = self._upload_crop_and_get_url(doc_id, page_no, png)
                        desc = self._get_bedrock().describe_image(
                            png,
                            image_format="png",
                            prompt=_FULL_PAGE_FALLBACK_PROMPT,
                            max_tokens=500,
                        )
                        figs_total += 1
                        figs_llm += 1
                        parts: list[str] = []
                        if page_url:
                            parts.append(f"![Page {page_no} visual content]({page_url})")
                        if page_caption:
                            parts.append(f"**Original caption:** {page_caption}")
                        # Reject AI descriptions that merely repeat the original caption verbatim.
                        cap_words = set(re.findall(r"[a-z]{4,}", page_caption.lower())) if page_caption else set()
                        desc_words = set(re.findall(r"[a-z]{4,}", desc.lower()))
                        is_caption_dup = bool(cap_words) and (len(cap_words & desc_words) / len(cap_words)) >= 0.70
                        is_chatter = _is_model_chatter_or_refusal(desc)
                        if is_chatter:
                            logger.warning("Rejected LLM chatter/refusal in full-page fallback on p%d", page_no)
                        elif not is_caption_dup:
                            parts.append(f"**AI-generated visual description (full-page fallback):** {desc}")
                        page_blocks.append("\n\n".join(parts))
                        figure_details.append({
                            "page_number": page_no,
                            "bbox": [0.0, 0.0, round(pw, 1), round(ph, 1)],
                            "element_ids": [k["id"] for k in page_kids if isinstance(k.get("id"), int)],
                            "caption_element_id": None,
                            "panel_count": 1,
                            "arrangement": "full_page_fallback",
                            "description_source": "rejected_model_chatter" if is_chatter else "bedrock_vision_page_fallback",
                            "image_url": page_url,
                        })
                    except Exception as exc:
                        logger.warning("Full-page visual fallback failed on p%d: %s", page_no, exc)
                        if page_caption:
                            page_blocks.append(f"**Original caption:** {page_caption}")
                else:
                    if page_caption:
                        page_blocks.append(f"**Original caption:** {page_caption}")
                    page_blocks.append(f"*(Page {page_no} flagged as vertical word-soup visualization — full-page LLM fallback pending.)*")
                page_layouts[-1]["layout"] = "full_page_visual_fallback"
                md_sections.append("\n\n".join(page_blocks))
                continue

            # Stage 5 grouping first so sparse figure-tables are NOT sent to Textract!
            figure_groups = group_page_figures(page_no, page_kids)
            figure_member_ids = {eid for g in figure_groups for eid in g.element_ids}
            caption_ids_consumed = {
                g.caption_element_id for g in figure_groups if g.caption_element_id is not None
            }
            group_by_first_id = {g.element_ids[0]: g for g in figure_groups}

            # Merge overlapping / same-line formula fragments into ONE crop per equation line.
            page_formula_kids = [k for k in page_kids if _is_formula_kid(k)]
            formula_clusters = _merge_formula_clusters(page_formula_kids, page_kids=page_kids)
            formula_member_ids = {fid for ids, _ in formula_clusters for fid in ids}
            formula_cluster_by_first = {ids[0]: (ids, bb) for ids, bb in formula_clusters}

            # Stage 3 borderless tables on this page (skipping explicit tables, figure groups,
            # and multi_block_grid author/card pages).
            excluded_bboxes = [
                k["bounding box"]
                for k in page_kids
                if k.get("type") == "table" and _is_valid_bbox(k.get("bounding box"))
            ] + [g.bbox for g in figure_groups]
            borderless_tables = (
                []
                if layout == "multi_block_grid"
                else _detect_borderless_tables_on_page(page_lines, excluded_bboxes)
            )
            borderless_emitted: set[int] = set()

            page_no_text = " ".join(ln.text for ln in page_lines)
            page_blocks: list[str] = [f"<!-- page: {page_no} | layout: {layout} -->"]
            accounted_ids: set[int] = set()
            replaced_formula_ids: set[int] = set()

            for kid in ordered_kids:
                kid_id = kid.get("id")
                kid_type = kid.get("type")
                bbox = kid.get("bounding box")

                # Skip axis-tick captions/elements consumed by a composite figure group.
                if isinstance(kid_id, int) and kid_id in caption_ids_consumed:
                    accounted_ids.add(kid_id)
                    continue
                if _is_axis_tick_near_figure(kid, figure_groups):
                    if isinstance(kid_id, int):
                        accounted_ids.add(kid_id)
                    continue

                # Emit composite FigureGroup once at the position of its first panel,
                # preserving ALL original ODL panel image URLs so no image is ever dropped.
                if isinstance(kid_id, int) and kid_id in figure_member_ids:
                    accounted_ids.add(kid_id)
                    fg = group_by_first_id.get(kid_id)
                    if fg is None:
                        continue
                    figs_total += 1
                    panel_urls: list[str] = []
                    for eid in fg.element_ids:
                        member = next((k for k in page_kids if k.get("id") == eid), None)
                        if member is None or member.get("type") != "image":
                            continue
                        direct_url = str(member.get("source", "")).strip()
                        if direct_url:
                            panel_urls.append(direct_url)
                        elif image_ref_cursor < len(image_refs):
                            panel_urls.append(image_refs[image_ref_cursor])
                            image_ref_cursor += 1
                    img_url: str | None = panel_urls[0] if panel_urls else None

                    if fg.has_sufficient_caption and fg.original_caption:
                        figs_reused += 1
                        lines = []
                        if len(panel_urls) == 1:
                            lines.append(f"![Figure on page {page_no}]({panel_urls[0]})")
                        else:
                            for p_idx, p_url in enumerate(panel_urls, start=1):
                                lines.append(f"![Figure on page {page_no} (panel {p_idx})]({p_url})")
                        lines.append(f"**Original caption:** {fg.original_caption}")
                        page_blocks.append("\n\n".join(lines))
                        figure_details.append({
                            "page_number": page_no,
                            "bbox": fg.bbox,
                            "element_ids": list(fg.element_ids),
                            "caption_element_id": fg.caption_element_id,
                            "panel_count": fg.panel_count,
                            "arrangement": fg.arrangement,
                            "description_source": "original_caption",
                            "image_url": img_url,
                            "panel_image_urls": panel_urls,
                        })
                    elif self.use_llm and pdf_path is not None and image_budget[0] > 0:
                        image_budget[0] -= 1
                        try:
                            png = crop_pdf_region(pdf_path, page_no, fg.bbox, dpi=self.dpi)
                            if not panel_urls:
                                uploaded_url = self._upload_crop_and_get_url(doc_id, page_no, png)
                                if uploaded_url:
                                    panel_urls.append(uploaded_url)
                                    img_url = uploaded_url
                            desc = self._get_bedrock().describe_image(
                                png,
                                image_format="png",
                                prompt=_IMAGE_DESCRIPTION_PROMPT,
                                max_tokens=400,
                            )
                            figs_llm += 1
                            lines = []
                            if len(panel_urls) == 1:
                                lines.append(f"![Figure on page {page_no}]({panel_urls[0]})")
                            else:
                                for p_idx, p_url in enumerate(panel_urls, start=1):
                                    lines.append(f"![Figure on page {page_no} (panel {p_idx})]({p_url})")
                            if fg.original_caption:
                                lines.append(f"**Original caption:** {fg.original_caption}")
                            if _is_model_chatter_or_refusal(desc):
                                logger.warning("Rejected LLM chatter/refusal in image description on p%d", page_no)
                                desc_source = "rejected_model_chatter"
                            else:
                                lines.append(f"**AI-generated visual description:** {desc}")
                                desc_source = "bedrock_vision"
                            page_blocks.append("\n\n".join(lines))
                            figure_details.append({
                                "page_number": page_no,
                                "bbox": fg.bbox,
                                "element_ids": list(fg.element_ids),
                                "caption_element_id": fg.caption_element_id,
                                "panel_count": fg.panel_count,
                                "arrangement": fg.arrangement,
                                "description_source": desc_source,
                                "image_url": img_url,
                                "panel_image_urls": panel_urls,
                            })
                        except Exception as exc:
                            logger.warning("Image description failed on p%d: %s", page_no, exc)
                    else:
                        lines = []
                        if len(panel_urls) == 1:
                            lines.append(f"![Figure on page {page_no}]({panel_urls[0]})")
                        else:
                            for p_idx, p_url in enumerate(panel_urls, start=1):
                                lines.append(f"![Figure on page {page_no} (panel {p_idx})]({p_url})")
                        if fg.original_caption:
                            lines.append(f"**Original caption:** {fg.original_caption}")
                        if lines:
                            page_blocks.append("\n\n".join(lines))
                        figure_details.append({
                            "page_number": page_no,
                            "bbox": fg.bbox,
                            "element_ids": list(fg.element_ids),
                            "caption_element_id": fg.caption_element_id,
                            "panel_count": fg.panel_count,
                            "arrangement": fg.arrangement,
                            "description_source": "skipped",
                            "image_url": img_url,
                            "panel_image_urls": panel_urls,
                        })
                    continue

                # Emit borderless table in place of its overlapping non-prose paragraphs only.
                # NEVER swallow lists, headings, captions, formulas, or prose paragraphs.
                if (
                    kid_type == "paragraph"
                    and _is_valid_bbox(bbox)
                    and borderless_tables
                    and not (isinstance(kid_id, int) and kid_id in formula_member_ids)
                ):
                    kid_text = str(kid.get("content", "")).strip()
                    kid_words = kid_text.split()
                    alpha_words = sum(1 for w in kid_words if re.match(r"^[A-Za-z][A-Za-z'-]*[.,;:)]?$", w))
                    is_prose_para = (
                        len(kid_words) >= 18
                        and (alpha_words / max(1, len(kid_words))) >= 0.65
                    )
                    hit_idx = None if is_prose_para else next(
                        (idx for idx, bt in enumerate(borderless_tables) if _bboxes_overlap_2d(bbox, bt.bbox)),
                        None,
                    )
                    if hit_idx is not None:
                        if isinstance(kid_id, int):
                            accounted_ids.add(kid_id)
                        if hit_idx not in borderless_emitted:
                            borderless_emitted.add(hit_idx)
                            bt = borderless_tables[hit_idx]
                            det_score = _score_borderless_table(bt)
                            # Check for multi-level headers INDEPENDENT of table quality score.
                            ml_hdr = _detect_multilevel_header_above(bt.bbox, page_lines)
                            repaired_md, meta = self._repair_single_table(
                                pdf_path=pdf_path,
                                page_number=page_no,
                                bbox=bt.bbox,
                                det_md=bt.to_markdown(),
                                det_score=det_score,
                                kind="borderless_table",
                                textract_budget=textract_budget,
                            )
                            if meta["source"] != "textract" and not meta.get("records"):
                                bt_headers, bt_records, bt_groups = bt.to_records()
                                if bt_records:
                                    meta["header_rows"] = [bt_headers]
                                    meta["row_groups"] = bt_groups
                                    meta["records"] = bt_records
                                    if (
                                        bt.confidence >= 0.85
                                        and not _find_unverified_numbers(repaired_md, page_no_text)
                                    ):
                                        meta["source"] = "deterministic_source_verified"
                            if ml_hdr is not None:
                                meta["multilevel_header"] = ml_hdr
                                multilevel_headers_detected += 1
                                repaired_md = _apply_multilevel_header_md(repaired_md, ml_hdr)
                            table_details.append(meta)
                            if meta["source"] == "textract":
                                tables_tx += 1
                                bad_nums = _find_unverified_numbers(repaired_md, page_no_text)
                                if bad_nums:
                                    unverified_numbers.append({
                                        "page_number": page_no,
                                        "source": "textract_borderless_table",
                                        "numbers": bad_nums,
                                    })
                            else:
                                tables_det += 1
                            page_blocks.append(repaired_md)
                        continue

                # Explicit real table (non-sparse).
                if kid_type == "table" and not is_sparse_figure_table(kid):
                    if isinstance(kid_id, int):
                        accounted_ids.add(kid_id)
                    det_md = _render_odl_table_md(kid)
                    det_score = _score_odl_table(kid)
                    t_bbox = bbox if _is_valid_bbox(bbox) else [0, 0, 0, 0]
                    ml_hdr = _detect_multilevel_header_above(t_bbox, page_lines)
                    repaired_md, meta = self._repair_single_table(
                        pdf_path=pdf_path,
                        page_number=page_no,
                        bbox=t_bbox,
                        det_md=det_md,
                        det_score=det_score,
                        kind="explicit_table",
                        textract_budget=textract_budget,
                    )
                    if meta["source"] != "textract" and ml_hdr is None and det_score >= 85.0:
                        proof = verify_simple_native_table(repaired_md, page_lines, t_bbox)
                        if proof is not None:
                            meta.update(proof)
                    if ml_hdr is not None:
                        meta["multilevel_header"] = ml_hdr
                        multilevel_headers_detected += 1
                        repaired_md = _apply_multilevel_header_md(repaired_md, ml_hdr)
                    table_details.append(meta)
                    if meta["source"] == "textract":
                        tables_tx += 1
                        bad_nums = _find_unverified_numbers(repaired_md, page_no_text)
                        if bad_nums:
                            unverified_numbers.append({
                                "page_number": page_no,
                                "source": "textract_explicit_table",
                                "numbers": bad_nums,
                            })
                    else:
                        tables_det += 1
                    if repaired_md:
                        page_blocks.append(repaired_md)
                    continue

                # Math formula repair (Stage 4): merged overlapping fragments -> 1 clean crop.
                # Only skip sibling fragments if their cluster was ACTUALLY replaced by LaTeX;
                # otherwise fall through so no source text is ever silently deleted.
                if isinstance(kid_id, int) and kid_id in replaced_formula_ids:
                    accounted_ids.add(kid_id)
                    continue
                if isinstance(kid_id, int) and kid_id in formula_member_ids:
                    cluster = formula_cluster_by_first.get(kid_id)
                    if cluster is not None and self.use_llm and pdf_path is not None and formula_budget[0] > 0:
                        c_ids, c_bbox = cluster
                        formula_budget[0] -= 1
                        try:
                            # Use tight vertical padding for narrow inline fractions so adjacent
                            # prose lines ('multiplicative' / 'a single') never bleed into the crop.
                            is_inline_narrow = (c_bbox[2] - c_bbox[0]) <= 100.0
                            pad_x = 2.0 if is_inline_narrow else 4.0
                            pad_y = 1.0 if is_inline_narrow else 3.0
                            png = crop_pdf_region(
                                pdf_path,
                                page_no,
                                c_bbox,
                                dpi=self.dpi,
                                padding_x=pad_x,
                                padding_y=pad_y,
                            )
                            bedrock_client = self._get_bedrock()
                            latex = _sanitize_latex_output(
                                bedrock_client.describe_image(
                                    png,
                                    image_format="png",
                                    prompt=_FORMULA_PROMPT,
                                    max_tokens=512,
                                    model_id=bedrock_client.formula_model,
                                )
                            )
                            if latex:
                                src_cluster_text = " ".join(
                                    str(k.get("content", "")) for k in page_kids if k.get("id") in c_ids
                                )
                                if page_no not in page_xml_cache:
                                    page_xml_cache[page_no] = extract_page_xml_spans(pdf_path, page_no)
                                page_xml = page_xml_cache[page_no]
                                geom: SourceMathGeometry | None = None
                                if page_xml is not None:
                                    if page_no not in page_size_cache:
                                        page_size_cache[page_no] = _get_pdf_page_size(pdf_path, page_no)
                                    pw, ph = page_size_cache[page_no]
                                    geom = extract_region_math_geometry(page_xml, c_bbox, pw, ph)

                                bad_nums = _find_unverified_numbers(latex, page_no_text)
                                ver = verify_latex_against_geometry(latex, geom, source_text=src_cluster_text)
                                f_warns = list(ver.warnings)
                                begin_cnt = len(re.findall(r"\\begin\{", latex))
                                end_cnt = len(re.findall(r"\\end\{", latex))
                                if begin_cnt != end_cnt:
                                    f_warns.append("unbalanced_begin_end")

                                # Bounded 1-shot reverification retry when source-backed checks fail.
                                if (f_warns or bad_nums) and formula_budget[0] > 0:
                                    formula_budget[0] -= 1
                                    defect_list = f_warns + [f"unverified_number_{n}" for n in bad_nums]
                                    retry_prompt = (
                                        f"{_FORMULA_PROMPT}\n"
                                        f"Your previous attempt failed source verification: {', '.join(defect_list)}. "
                                        "Carefully re-transcribe EVERY symbol, subscript, superscript, fraction, and \\tag{N} from the image."
                                    )
                                    try:
                                        retry_latex = _sanitize_latex_output(
                                            bedrock_client.describe_image(
                                                png,
                                                image_format="png",
                                                prompt=retry_prompt,
                                                max_tokens=512,
                                                model_id=bedrock_client.formula_model,
                                            )
                                        )
                                        if retry_latex:
                                            r_bad_nums = _find_unverified_numbers(retry_latex, page_no_text)
                                            r_ver = verify_latex_against_geometry(retry_latex, geom, source_text=src_cluster_text)
                                            r_warns = list(r_ver.warnings)
                                            if len(re.findall(r"\\begin\{", retry_latex)) != len(re.findall(r"\\end\{", retry_latex)):
                                                r_warns.append("unbalanced_begin_end")
                                            if (len(r_warns) + len(r_bad_nums)) < (len(f_warns) + len(bad_nums)):
                                                latex, bad_nums, ver, f_warns = retry_latex, r_bad_nums, r_ver, r_warns
                                    except Exception as retry_exc:
                                        logger.warning("Formula retry failed on p%d ids=%s: %s", page_no, c_ids, retry_exc)

                                formulas_fixed += 1
                                accounted_ids.add(kid_id)
                                replaced_formula_ids.update(c_ids)
                                if bad_nums:
                                    unverified_numbers.append({
                                        "page_number": page_no,
                                        "source": "bedrock_formula",
                                        "numbers": bad_nums,
                                    })
                                if ver.source_available:
                                    source_geometry_verified_formulas += 1
                                if f_warns:
                                    math_structure_warnings.append({
                                        "page_number": page_no,
                                        "ids": c_ids,
                                        "warnings": f_warns,
                                    })
                                formula_details.append({
                                    "page_number": page_no,
                                    "ids": c_ids,
                                    "bbox": c_bbox,
                                    "source": "bedrock_vision",
                                    "source_geometry_verified": ver.source_available,
                                    "checked_superscripts": list(ver.checked_superscripts),
                                    "checked_subscripts": list(ver.checked_subscripts),
                                    "warnings": f_warns,
                                })
                                page_blocks.append(latex)
                                continue
                        except Exception as exc:
                            logger.warning("Formula repair failed on p%d ids=%s: %s", page_no, c_ids, exc)

                # Headings (Stage 2 decisions) — checked after formula_member_ids so math-font
                # equations mis-tagged as 'heading' by ODL are repaired as formulas first.
                if kid_type == "heading":
                    if isinstance(kid_id, int):
                        accounted_ids.add(kid_id)
                    text = _normalize_heading_spacing(str(kid.get("content", "")).strip())
                    if not text:
                        continue
                    level = heading_decisions.get(kid_id, int(kid.get("heading level", 6))) if isinstance(kid_id, int) else 6
                    page_blocks.append(text if level == 0 else f"{'#' * min(6, max(1, level))} {text}")
                    continue

                # Suppress isolated orphan inline fraction fragments ('k', '.', etc.).
                if _is_orphan_math_fragment(kid):
                    if isinstance(kid_id, int):
                        accounted_ids.add(kid_id)
                    continue

                # Regular text / list / caption elements (preserving nested kids & images).
                if isinstance(kid_id, int):
                    accounted_ids.add(kid_id)
                if kid_type == "list":
                    list_md, _nested_imgs = _render_list_element_md(kid, page_no)
                    if list_md:
                        page_blocks.append(list_md)
                elif kid.get("kids"):
                    parts, _nested_imgs = _render_list_item_parts(kid, page_no)
                    if parts:
                        page_blocks.append("\n\n".join(parts))
                else:
                    text = str(kid.get("content", "")).strip()
                    if text:
                        page_blocks.append(text)

            for k in page_kids:
                kid_id = k.get("id")
                if isinstance(kid_id, int) and kid_id not in accounted_ids:
                    has_content = bool(
                        str(k.get("content", "")).strip()
                        or k.get("rows")
                        or k.get("list items")
                    )
                    if has_content:
                        silently_dropped_ids.append(kid_id)
                        logger.warning("Unaccounted element p%d id=%d type=%s", page_no, kid_id, k.get("type"))
            md_sections.append("\n\n".join(page_blocks))

        repaired_md = "\n\n".join(md_sections) + "\n"
        repaired_path = doc_dir / "repaired.md"
        repaired_path.write_text(repaired_md, encoding="utf-8")

        raw_md_path = doc_dir / f"{stem}.md"
        raw_md = raw_md_path.read_text(encoding="utf-8") if raw_md_path.is_file() else ""
        raw_recall: float | None = None
        repaired_recall: float | None = None
        if visual_lines_by_page:
            pdf_tokens = {
                tok.lower()
                for page_lns in visual_lines_by_page.values()
                for ln in page_lns
                for tok in re.findall(r"[A-Za-z0-9]{2,}", ln.text)
            }
            if pdf_tokens:
                raw_tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9]{2,}", raw_md)}
                rep_tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9]{2,}", repaired_md)}
                raw_recall = round(100.0 * len(pdf_tokens & raw_tokens) / len(pdf_tokens), 1)
                repaired_recall = round(100.0 * len(pdf_tokens & rep_tokens) / len(pdf_tokens), 1)

        usage = self._bedrock.usage if self._bedrock is not None else None
        report = PipelineReport(
            document_id=doc_id,
            total_pages=total_pages,
            multi_column_pages=multi_col_pages,
            headings_repaired=headings_repaired,
            tables_deterministic=tables_det,
            tables_textract=tables_tx,
            formulas_repaired=formulas_fixed,
            figures_total=figs_total,
            figures_reused_caption=figs_reused,
            figures_described_by_llm=figs_llm,
            llm_calls=usage.calls if usage else 0,
            llm_input_tokens=usage.input_tokens if usage else 0,
            llm_output_tokens=usage.output_tokens if usage else 0,
            textract_calls=initial_tx_budget - textract_budget[0],
            raw_recall_vs_pdf=raw_recall,
            repaired_recall_vs_pdf=repaired_recall,
            unverified_numbers=unverified_numbers,
            table_details=table_details,
            formula_details=formula_details,
            figure_details=figure_details,
            page_layouts=page_layouts,
        )
        report_path = doc_dir / "repair_report.json"
        report_path.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Save machine-readable repair_quality.json for regression tracking on future runs.
        refusal_count = sum(1 for ln in repaired_md.splitlines() if _MODEL_CHATTER_RE.search(ln))
        table_rows = sum(1 for ln in repaired_md.splitlines() if ln.lstrip().startswith("|"))
        table_br = sum(ln.count("<br>") for ln in repaired_md.splitlines() if ln.lstrip().startswith("|"))
        smashed_22 = len(re.findall(r"\b[a-z]{22,}\b", repaired_md))
        json_img_nodes = _count_all_image_nodes(kids)
        emitted_img_urls = len(re.findall(r"!\[.*?\]\(https?://", repaired_md))
        emitted_region_ids = [
            eid for f in figure_details for eid in f.get("element_ids", []) if isinstance(eid, int)
        ] + [
            fid for f in formula_details for fid in f.get("ids", []) if isinstance(fid, int)
        ]
        dup_audit = _audit_image_and_region_duplicates(kids, emitted_region_ids, repaired_md)
        unverified_formula_regions = [
            {"page_number": f["page_number"], "ids": f["ids"], "warnings": f.get("warnings", [])}
            for f in formula_details
            if not f.get("source_geometry_verified") or f.get("warnings")
        ]
        balanced_latex = (repaired_md.count("$$") % 2 == 0)
        unv_count = sum(len(x.get("numbers", [])) for x in unverified_numbers)
        dd_blocks = re.findall(r"\$\$(.*?)\$\$", repaired_md, re.DOTALL)
        prose_in_latex = sum(1 for blk in dd_blocks if _is_prose_wrapped_latex(blk))
        unclear_markers = repaired_md.count("[UNCLEAR]")

        coverage_defects: list[str] = []
        if silently_dropped_ids:
            coverage_defects.append(f"{len(silently_dropped_ids)} silently dropped element(s)")

        fidelity_defects: list[str] = []
        if refusal_count:
            fidelity_defects.append(f"{refusal_count} content-filter refusal/chatter line(s)")
        if prose_in_latex:
            fidelity_defects.append(f"{prose_in_latex} prose-in-LaTeX block(s)")
        if unv_count:
            fidelity_defects.append(f"{unv_count} unverified number(s)")
        if math_structure_warnings:
            fidelity_defects.append(f"{len(math_structure_warnings)} math structure warning(s)")
        if unclear_markers:
            fidelity_defects.append(f"{unclear_markers} [UNCLEAR] formula marker(s)")

        structure_defects: list[str] = []
        if not balanced_latex:
            structure_defects.append("unbalanced $$ LaTeX delimiters")
        if table_br:
            structure_defects.append(f"{table_br} <br> tag(s) in tables")
        if smashed_22:
            structure_defects.append(f"{smashed_22} smashed 22+-char word(s)")
        if emitted_img_urls < json_img_nodes:
            structure_defects.append(f"dropped images ({emitted_img_urls}/{json_img_nodes})")
        if dup_audit["unexpected_duplicate_images"]:
            structure_defects.append(f"{len(dup_audit['unexpected_duplicate_images'])} unexpected duplicate image(s)")
        if dup_audit["duplicate_region_ids"]:
            structure_defects.append(f"{len(dup_audit['duplicate_region_ids'])} duplicate region emission(s)")

        all_defects = coverage_defects + fidelity_defects + structure_defects
        coverage_pass = len(coverage_defects) == 0
        fidelity_pass = len(fidelity_defects) == 0
        structure_pass = len(structure_defects) == 0
        # Never certify publication when unverified source regions or warnings remain.
        publication_pass = (
            coverage_pass
            and fidelity_pass
            and structure_pass
            and len(unverified_formula_regions) == 0
        )

        quality_payload = {
            "document_id": doc_id,
            "total_pages": total_pages,
            "authoritative_for_phase2": publication_pass,
            "gates": {
                "coverage_gate": {
                    "pass": coverage_pass,
                    "silently_dropped_ids": silently_dropped_ids,
                    "raw_recall_vs_pdf": raw_recall,
                    "repaired_recall_vs_pdf": repaired_recall,
                    "defects": coverage_defects,
                },
                "fidelity_gate": {
                    "pass": fidelity_pass,
                    "content_filter_refusals": refusal_count,
                    "prose_in_latex_count": prose_in_latex,
                    "unverified_numbers_count": unv_count,
                    "unverified_numbers": unverified_numbers,
                    "math_structure_warnings": math_structure_warnings,
                    "source_geometry_verified_formulas": source_geometry_verified_formulas,
                    "unverified_formula_regions": unverified_formula_regions,
                    "unclear_markers": unclear_markers,
                    "defects": fidelity_defects,
                },
                "structure_gate": {
                    "pass": structure_pass,
                    "balanced_latex": balanced_latex,
                    "table_rows": table_rows,
                    "table_br_count": table_br,
                    "multilevel_headers_detected": multilevel_headers_detected,
                    "smashed_words_22plus": smashed_22,
                    "images_json_nodes": json_img_nodes,
                    "images_emitted_urls": emitted_img_urls,
                    "repeated_source_images_count": len(dup_audit["repeated_source_images"]),
                    "unexpected_duplicate_images": dup_audit["unexpected_duplicate_images"],
                    "duplicate_region_ids": dup_audit["duplicate_region_ids"],
                    "defects": structure_defects,
                },
                "publication_gate": {
                    "pass": publication_pass,
                    "authoritative_for_phase2": publication_pass,
                    "defects": all_defects,
                },
            },
            "raw_recall_vs_pdf": raw_recall,
            "repaired_recall_vs_pdf": repaired_recall,
            "table_rows": table_rows,
            "table_br_count": table_br,
            "tables_deterministic": tables_det,
            "tables_textract": tables_tx,
            "textract_calls": report.textract_calls,
            "multilevel_headers_detected": multilevel_headers_detected,
            "formulas_repaired": formulas_fixed,
            "formula_blocks_dd": len(dd_blocks),
            "balanced_latex": balanced_latex,
            "prose_in_latex_count": prose_in_latex,
            "math_structure_warnings": math_structure_warnings,
            "unclear_markers": unclear_markers,
            "images_json_nodes": json_img_nodes,
            "images_emitted_urls": emitted_img_urls,
            "figures_total": figs_total,
            "figures_reused_caption": figs_reused,
            "figures_described_by_llm": figs_llm,
            "content_filter_refusals": refusal_count,
            "smashed_words_22plus": smashed_22,
            "unverified_numbers_count": unv_count,
            "unverified_numbers": unverified_numbers,
            "silently_dropped_ids": silently_dropped_ids,
            "llm_calls": report.llm_calls,
            "llm_input_tokens": report.llm_input_tokens,
            "llm_output_tokens": report.llm_output_tokens,
            "defects": all_defects,
            "quality_pass": publication_pass,
        }
        (doc_dir / "repair_quality.json").write_text(
            json.dumps(quality_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        total_tokens = report.llm_input_tokens + report.llm_output_tokens
        logger.info(
            "Pipeline complete for %s: multi_col=%d/%d headings=%d tables=(det=%d, tx=%d) "
            "tx_calls=%d formulas=%d figures=(total=%d, reused=%d, llm=%d) "
            "llm_calls=%d tokens=(in=%d, out=%d, total=%d)",
            doc_id,
            multi_col_pages,
            total_pages,
            headings_repaired,
            tables_det,
            tables_tx,
            report.textract_calls,
            formulas_fixed,
            figs_total,
            figs_reused,
            figs_llm,
            report.llm_calls,
            report.llm_input_tokens,
            report.llm_output_tokens,
            total_tokens,
        )
        return report, repaired_path
