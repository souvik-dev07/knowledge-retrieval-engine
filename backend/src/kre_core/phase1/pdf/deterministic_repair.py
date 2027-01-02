import json
import logging
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

__all__ = [
    "BorderlessTable",
    "DocumentAuditReport",
    "DeterministicRepairer",
    "IssueKind",
    "LayoutIssue",
    "PageScore",
    "Severity",
]

logger = logging.getLogger(__name__)

_TOKEN_NUMERIC_RE = re.compile(r"^\$?\(?-?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?%?$")
_TOKEN_BIG_O_RE = re.compile(r"^O\([^)]{1,16}\)?$")
_MATH_CHARS_RE = re.compile(r"[∑∫∏√∇∂∞≈≠≤≥∈∉∀∃±×÷ϵαβγδθλμσΩπℝ]")
_INVALID_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_MATH_FONTS_RE = re.compile(r"(?:CMMI|CMSY|CMEX|MSBM|MSAM|MTMI|Symbol)", re.IGNORECASE)
_FORMULA_KEYWORDS_RE = re.compile(r"(softmax\(|LayerNorm\(|Attention\(|MultiHead\(|FFN\(|Concat\(|sin\(|cos\(|tan\(|exp\(|log\(|PE\(|arg\s*max|arg\s*min)")
_DISPLAY_EQ_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_().,\s]{0,30}=\s*.+(?:\(\d+\))?$")
_MULTI_NUMBER_RE = re.compile(r"(?:\$\s*)?\(?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?")


class IssueKind(StrEnum):
    BORDERLESS_TABLE = "borderless_table"
    MERGED_LINES = "merged_lines"
    BROKEN_TABLE = "broken_table"
    IMAGE_REGION = "image_region"
    FORMULA_CANDIDATE = "formula_candidate"
    LOW_TEXT_PAGE = "low_text_page"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


_ISSUE_PENALTIES: dict[IssueKind, float] = {
    IssueKind.BORDERLESS_TABLE: 18.0,
    IssueKind.MERGED_LINES: 12.0,
    IssueKind.BROKEN_TABLE: 15.0,
    IssueKind.IMAGE_REGION: 6.0,
    IssueKind.FORMULA_CANDIDATE: 5.0,
    IssueKind.LOW_TEXT_PAGE: 35.0,
}


@dataclass(frozen=True)
class WordBox:
    """Single word with top-left PDF coordinates (points) from pdftotext -bbox-layout."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class VisualLine:
    """Words grouped onto one visual horizontal line on a PDF page."""

    page_number: int
    page_height: float
    words: tuple[WordBox, ...]

    @property
    def x0(self) -> float:
        return min(w.x0 for w in self.words)

    @property
    def x1(self) -> float:
        return max(w.x1 for w in self.words)

    @property
    def y0_top(self) -> float:
        return min(w.y0 for w in self.words)

    @property
    def y1_top(self) -> float:
        return max(w.y1 for w in self.words)

    @property
    def bbox_pdf(self) -> list[float]:
        """Convert top-left coordinates to standard PDF bottom-left [x0, y0, x1, y1]."""
        return [
            round(self.x0, 2),
            round(self.page_height - self.y1_top, 2),
            round(self.x1, 2),
            round(self.page_height - self.y0_top, 2),
        ]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    def split_cells(self, gap_pts: float = 10.0) -> list[tuple[float, float, str]]:
        """Split a visual line into horizontal cell spans whenever a wide gap occurs."""
        ordered = sorted(self.words, key=lambda w: w.x0)
        if not ordered:
            return []
        cells: list[tuple[float, float, str]] = []
        cur_words = [ordered[0]]
        for prev, curr in zip(ordered, ordered[1:]):
            # Keep currency symbol attached to the numeric value immediately following it.
            if prev.text != "$" and curr.x0 - prev.x1 >= gap_pts:
                cells.append((cur_words[0].x0, cur_words[-1].x1, " ".join(w.text for w in cur_words)))
                cur_words = [curr]
            else:
                cur_words.append(curr)
        cells.append((cur_words[0].x0, cur_words[-1].x1, " ".join(w.text for w in cur_words)))
        return cells


@dataclass(frozen=True)
class BorderlessTable:
    """A borderless table reconstructed deterministically from visual PDF line geometry."""

    page_number: int
    bbox: list[float]
    rows: tuple[tuple[str, ...], ...]
    column_count: int
    confidence: float

    def to_markdown(self) -> str:
        if not self.rows:
            return ""
        header = self.rows[0]
        body = self.rows[1:]
        lines = [
            "| " + " | ".join(cell.replace("|", "\\|") for cell in header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
        ]
        for row in body:
            lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |")
        return "\n".join(lines)

    def to_records(self) -> tuple[list[str], list[dict[str, Any]], list[str]]:
        """Convert reconstructed rows into canonical typed-table records preserving row groups.

        Returns (headers, records, row_groups). Generic multi-row header forward-fill:
        leading rows whose column 0 is empty or purely non-numeric label headers join vertically.
        """
        if not self.rows:
            return [], [], []
        num_cols = max(len(r) for r in self.rows)
        norm = [list(r) + [""] * (num_cols - len(r)) for r in self.rows]

        # Identify leading header rows (rows before the first data row with a non-empty label and >=1 numeric cell,
        # or rows where col 0 is empty across multi-line period headers).
        hdr_end = 0
        for idx, row in enumerate(norm):
            has_label = bool(row[0].strip())
            has_data_num = any(_count_numeric_tokens(c) >= 1 for c in row[1:])
            is_banner = has_label and row[0].strip().endswith(":") and all(not c.strip() for c in row[1:])
            if idx < 4 and (is_banner is False) and (not has_label or not has_data_num):
                hdr_end = idx + 1
            else:
                break
        if hdr_end == 0:
            hdr_end = 1
        hdr_rows = norm[:hdr_end]
        data_rows = norm[hdr_end:]

        # Forward-fill spanning group headers (only when col 0 is blank and multiple columns share the band).
        filled_hdr: list[list[str]] = []
        for hrow in hdr_rows:
            if not hrow[0].strip() and sum(1 for c in hrow[1:] if c.strip()) < (num_cols - 1):
                cur = ""
                ff: list[str] = [hrow[0]]
                for c in hrow[1:]:
                    if c.strip():
                        cur = c.strip()
                    ff.append(cur)
                filled_hdr.append(ff)
            else:
                filled_hdr.append(list(hrow))

        headers: list[str] = []
        for ci in range(num_cols):
            parts = [r[ci].strip() for r in filled_hdr if r[ci].strip()]
            joined = " ".join(parts).strip()
            headers.append(joined if joined else ("line_item" if ci == 0 else f"column_{ci + 1}"))
        # Ensure unique header keys so dict records never silently overwrite columns.
        seen_h: dict[str, int] = {}
        uniq_headers: list[str] = []
        for h in headers:
            cnt = seen_h.get(h, 0)
            seen_h[h] = cnt + 1
            uniq_headers.append(h if cnt == 0 else f"{h}_{cnt + 1}")

        records: list[dict[str, Any]] = []
        row_groups: list[str] = []
        cur_group: str | None = None
        for r_idx, row in enumerate(data_rows, start=1):
            label = row[0].strip()
            if label.endswith(":") and all(not c.strip() for c in row[1:]):
                cur_group = label[:-1].strip() or None
                if cur_group and cur_group not in row_groups:
                    row_groups.append(cur_group)
                continue
            if not any(c.strip() for c in row):
                continue
            vals: dict[str, str] = {}
            if cur_group is not None:
                vals["row_group"] = cur_group
            for ci, h in enumerate(uniq_headers):
                vals[h] = row[ci].strip()
            records.append({
                "row_index": r_idx,
                "row_group": cur_group,
                "values": vals,
            })
        return uniq_headers, records, row_groups

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "bbox": self.bbox,
            "row_count": len(self.rows),
            "column_count": self.column_count,
            "confidence": round(self.confidence, 3),
            "markdown": self.to_markdown(),
        }


@dataclass(frozen=True)
class LayoutIssue:
    """Single deterministic layout or extraction issue detected on a page."""

    page_number: int
    kind: IssueKind
    severity: Severity
    bbox: list[float]
    element_ids: tuple[int, ...]
    reason: str
    suggested_action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "kind": str(self.kind),
            "severity": str(self.severity),
            "bbox": self.bbox,
            "element_ids": list(self.element_ids),
            "reason": self.reason,
            "suggested_action": self.suggested_action,
        }


@dataclass(frozen=True)
class PageScore:
    """Quality score and structural summary for a single PDF page."""

    page_number: int
    score: float
    layout: str
    element_count: int
    detected_tables: int
    detected_borderless_tables: int
    detected_images: int
    detected_formulas: int
    merged_line_elements: int
    needs_vision_repair: bool
    needs_ocr: bool
    issue_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "score": round(self.score, 2),
            "layout": self.layout,
            "element_count": self.element_count,
            "detected_tables": self.detected_tables,
            "detected_borderless_tables": self.detected_borderless_tables,
            "detected_images": self.detected_images,
            "detected_formulas": self.detected_formulas,
            "merged_line_elements": self.merged_line_elements,
            "needs_vision_repair": self.needs_vision_repair,
            "needs_ocr": self.needs_ocr,
            "issue_counts": self.issue_counts,
        }


@dataclass(frozen=True)
class DocumentAuditReport:
    """Complete deterministic audit and quality score for a parsed PDF document."""

    document_id: str
    total_pages: int
    overall_score: float
    page_scores: tuple[PageScore, ...]
    issues: tuple[LayoutIssue, ...]
    borderless_tables: tuple[BorderlessTable, ...]
    summary_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "total_pages": self.total_pages,
            "overall_score": round(self.overall_score, 2),
            "summary_counts": self.summary_counts,
            "page_scores": [p.to_dict() for p in self.page_scores],
            "issues": [i.to_dict() for i in self.issues],
            "borderless_tables": [t.to_dict() for t in self.borderless_tables],
        }


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _is_valid_bbox(bbox: Any) -> bool:
    return (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox)
        and bbox[2] > bbox[0]
        and bbox[3] > bbox[1]
    )


def _merge_bboxes(bboxes: list[list[float]]) -> list[float]:
    return [
        round(min(b[0] for b in bboxes), 2),
        round(min(b[1] for b in bboxes), 2),
        round(max(b[2] for b in bboxes), 2),
        round(max(b[3] for b in bboxes), 2),
    ]


def _bboxes_overlap_y(a: list[float], b: list[float], tol: float = 2.0) -> bool:
    return a[3] >= b[1] - tol and b[3] >= a[1] - tol


def _extract_visual_lines_by_page(pdf_path: Path) -> dict[int, list[VisualLine]]:
    """Run pdftotext -bbox-layout and group positioned words into visual horizontal lines."""
    try:
        proc = subprocess.run(
            ["pdftotext", "-bbox-layout", str(pdf_path), "-"],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning("pdftotext -bbox-layout failed for %s: %s", pdf_path.name, exc)
        return {}

    try:
        cleaned_xml = _INVALID_XML_CHARS_RE.sub("", proc.stdout.decode("utf-8", errors="replace"))
        root = ET.fromstring(cleaned_xml)
    except ET.ParseError as exc:
        logger.warning("Failed to parse pdftotext XML for %s: %s", pdf_path.name, exc)
        return {}

    pages: dict[int, list[VisualLine]] = {}
    for page_idx, page_el in enumerate(
        (el for el in root.iter() if _strip_ns(el.tag) == "page"), start=1
    ):
        page_height = float(page_el.attrib.get("height", "792"))
        words: list[WordBox] = []
        for word_el in page_el.iter():
            if _strip_ns(word_el.tag) != "word":
                continue
            text = (word_el.text or "").strip()
            if not text:
                continue
            words.append(
                WordBox(
                    text=text,
                    x0=float(word_el.attrib["xMin"]),
                    y0=float(word_el.attrib["yMin"]),
                    x1=float(word_el.attrib["xMax"]),
                    y1=float(word_el.attrib["yMax"]),
                )
            )
        pages[page_idx] = _group_words_into_lines(words, page_idx, page_height)
    return pages


def _group_words_into_lines(
    words: list[WordBox],
    page_number: int,
    page_height: float,
    y_tol: float = 3.0,
) -> list[VisualLine]:
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (round((w.y0 + w.y1) / 2.0, 1), w.x0))
    groups: list[list[WordBox]] = []
    centers: list[float] = []

    for word in ordered:
        center = (word.y0 + word.y1) / 2.0
        if groups and abs(center - centers[-1]) <= y_tol:
            groups[-1].append(word)
            centers[-1] = sum((w.y0 + w.y1) / 2.0 for w in groups[-1]) / len(groups[-1])
        else:
            groups.append([word])
            centers.append(center)

    return [
        VisualLine(
            page_number=page_number,
            page_height=page_height,
            words=tuple(sorted(group, key=lambda w: w.x0)),
        )
        for group in groups
    ]


def _count_numeric_tokens(text: str) -> int:
    return sum(
        1
        for tok in text.split()
        if tok != "$"
        and (_TOKEN_NUMERIC_RE.match(tok.strip(",;:")) or _TOKEN_BIG_O_RE.match(tok.strip(",;:")))
    )


def _has_prose_cell(cells: list[tuple[float, float, str]]) -> bool:
    """True when a visual line contains a long lowercase prose clause (e.g. 2-column body text)."""
    for _, _, text in cells:
        alpha_words = [w for w in text.split() if re.match(r"^[a-z]{2,}[.,;:]?$", w)]
        if len(alpha_words) >= 5:
            return True
    return False


def _is_tabular_line(line: VisualLine) -> bool:
    cells = line.split_cells(gap_pts=10.0)
    num_count = _count_numeric_tokens(line.text)
    # Reject 2-column running prose lines, but keep multi-column table rows whose
    # descriptive row label happens to contain 5+ lowercase words alongside 2+ numbers.
    if _has_prose_cell(cells) and not (len(cells) >= 3 and num_count >= 2):
        return False
    if len(cells) >= 3 and num_count >= 1:
        return True
    if len(cells) >= 2 and num_count >= 2:
        return True
    return False


def _cluster_column_starts(rows_cells: list[list[tuple[float, float, str]]], tol: float = 28.0) -> list[float]:
    """Cluster table column anchors using right-edge alignment for numeric columns and left-edge for labels."""
    if not rows_cells:
        return []
    anchors: list[tuple[float, bool]] = []
    for row in rows_cells:
        for idx, (x0, x1, text) in enumerate(row):
            is_num = _count_numeric_tokens(text) >= 1 and idx > 0
            # Right-edge stays invariant across '$ 29,789', '572', and '(171)' in numeric columns.
            anchors.append((x1 if is_num else x0, is_num))
    # Cluster numeric right edges and text left edges separately when they do not share columns,
    # keeping x0/x1 intervals consistent by using cell x1 for numeric columns and x0 for label col 0.
    col_intervals: list[tuple[float, float]] = []
    all_cells = sorted(
        [(x0, x1, idx == 0) for row in rows_cells for idx, (x0, x1, _) in enumerate(row)],
        key=lambda c: c[0],
    )
    for x0, x1, is_label in all_cells:
        placed = False
        for c_idx, (cx0, cx1) in enumerate(col_intervals):
            ov = min(cx1, x1) - max(cx0, x0)
            if ov >= -4.0 or (abs(x0 - cx0) <= tol and not is_label and cx0 > 80.0):
                # Merge into this column unless a very wide spanning header bridges two distinct columns.
                if (max(cx1, x1) - min(cx0, x0)) <= 115.0 or (is_label and cx0 < 80.0):
                    col_intervals[c_idx] = (min(cx0, x0), max(cx1, x1))
                    placed = True
                    break
        if not placed:
            col_intervals.append((x0, x1))
    col_intervals.sort(key=lambda iv: iv[0])
    # Return representative center-x anchors? Wait: keep (cx0, cx1) midpoint for nearest-col matching.
    return [(cx0 + cx1) / 2.0 for cx0, cx1 in col_intervals]


def _align_rows_to_columns(
    rows_cells: list[list[tuple[float, float, str]]],
    col_starts: list[float],
) -> tuple[tuple[str, ...], ...]:
    num_cols = len(col_starts)
    aligned: list[tuple[str, ...]] = []
    for row in rows_cells:
        buckets = [""] * num_cols
        for x0, x1, text in row:
            mid_x = (x0 + x1) / 2.0
            best_col = min(range(num_cols), key=lambda idx: abs(col_starts[idx] - mid_x))
            buckets[best_col] = f"{buckets[best_col]} {text}".strip() if buckets[best_col] else text
        aligned.append(tuple(buckets))
    return tuple(aligned)


def _detect_borderless_tables_on_page(
    lines: list[VisualLine],
    existing_table_bboxes: list[list[float]],
    *,
    min_rows: int = 3,
    max_row_gap_pts: float = 22.0,
) -> list[BorderlessTable]:
    """Group consecutive visually aligned tabular lines into borderless table candidates."""
    if not lines:
        return []

    tables: list[BorderlessTable] = []
    current_group: list[VisualLine] = []

    def _flush() -> None:
        if len(current_group) < min_rows:
            current_group.clear()
            return
        # Prepend up to 2 immediately preceding header lines (allowing 1 wrapped sub-header
        # continuation line like 'Operations' under 'Sequential').
        first_idx = line_to_idx.get(id(current_group[0]), 0)
        prepended: list[VisualLine] = []
        cursor = first_idx - 1
        ref_y = current_group[0].y0_top
        while cursor >= 0 and len(prepended) < 2:
            cand = lines[cursor]
            if (ref_y - cand.y1_top) > max_row_gap_pts:
                break
            cell_count = len(cand.split_cells(gap_pts=10.0))
            if (cell_count >= 2 and len(cand.words) <= 14) or (cell_count == 1 and len(cand.words) <= 3):
                prepended.insert(0, cand)
                ref_y = cand.y0_top
                cursor -= 1
            else:
                break
        # Drop any leading 1-cell line if no multi-cell header preceded it.
        while prepended and len(prepended[0].split_cells(gap_pts=10.0)) < 2:
            prepended.pop(0)
        group_with_header = prepended + current_group
        bbox = _merge_bboxes([ln.bbox_pdf for ln in group_with_header])
        if any(_bboxes_overlap_y(bbox, tb) for tb in existing_table_bboxes):
            current_group.clear()
            return
        rows_cells = [ln.split_cells(gap_pts=10.0) for ln in group_with_header]
        col_starts = _cluster_column_starts(rows_cells, tol=28.0)
        if len(col_starts) < 2:
            current_group.clear()
            return
        aligned = _align_rows_to_columns(rows_cells, col_starts)
        tabular_ratio = sum(1 for ln in current_group if _is_tabular_line(ln)) / len(current_group)
        tables.append(
            BorderlessTable(
                page_number=group_with_header[0].page_number,
                bbox=bbox,
                rows=aligned,
                column_count=len(col_starts),
                confidence=min(1.0, 0.5 + 0.5 * tabular_ratio),
            )
        )
        current_group.clear()

    line_to_idx = {id(ln): idx for idx, ln in enumerate(lines)}
    for line in lines:
        if _is_tabular_line(line):
            if current_group and (line.y0_top - current_group[-1].y1_top) > max_row_gap_pts:
                _flush()
            current_group.append(line)
        else:
            # Allow a single short sub-header/label line inside a table section.
            if current_group and len(line.words) <= 6 and (line.y0_top - current_group[-1].y1_top) <= max_row_gap_pts:
                current_group.append(line)
            else:
                _flush()
    _flush()
    return tables


def _detect_page_layout(
    page_kids: list[dict[str, Any]],
    page_width: float = 612.0,
) -> str:
    """Classify a page as 'multi_column', 'multi_block_grid', or 'single_column'."""
    mid = page_width / 2.0
    left_prose: list[list[float]] = []
    right_prose: list[list[float]] = []
    card_blocks: list[list[float]] = []

    for kid in page_kids:
        if kid.get("type") not in {"paragraph", "heading"}:
            continue
        content = str(kid.get("content", "")).strip()
        bbox = kid.get("bounding box")
        if not content or not _is_valid_bbox(bbox):
            continue
        width = bbox[2] - bbox[0]
        if width <= page_width * 0.42:
            card_blocks.append(bbox)

        if kid.get("type") == "paragraph" and len(content.split()) >= 8 and width <= page_width * 0.50:
            if bbox[2] <= mid + 10.0:
                left_prose.append(bbox)
            elif bbox[0] >= mid - 10.0:
                right_prose.append(bbox)

    if len(left_prose) >= 2 and len(right_prose) >= 2:
        overlapping_pairs = sum(
            1
            for lb in left_prose
            for rb in right_prose
            if _bboxes_overlap_y(lb, rb, tol=0.0)
        )
        if overlapping_pairs >= 2:
            return "multi_column"

    # Detect 3+ side-by-side author/card blocks sharing the same horizontal row band.
    row_groups: list[list[list[float]]] = []
    for bb in sorted(card_blocks, key=lambda b: -b[3]):
        placed = False
        for grp in row_groups:
            if _bboxes_overlap_y(bb, grp[0], tol=4.0):
                grp.append(bb)
                placed = True
                break
        if not placed:
            row_groups.append([bb])

    for grp in row_groups:
        if len(grp) >= 3:
            xs = sorted(b[0] for b in grp)
            distinct_cols = 1 + sum(1 for a, b in zip(xs, xs[1:]) if b - a >= 40.0)
            if distinct_cols >= 3:
                # Date/numeric column headers on tables share a row band just like author grids.
                # Only call it multi_block_grid when the page lacks tabular numeric rows.
                tabular_like = sum(
                    1
                    for k in page_kids
                    if k.get("type") == "paragraph" and _count_numeric_tokens(str(k.get("content", ""))) >= 3
                )
                if tabular_like >= 3:
                    return "single_column"
                return "multi_block_grid"

    return "single_column"


def _normalize_tokens(text: str) -> set[str]:
    return {tok.lower() for tok in re.findall(r"[A-Za-z0-9$%,.()-]+", text) if len(tok) >= 2}


def _apply_borderless_tables_to_md(
    original_md: str,
    borderless_tables: tuple[BorderlessTable, ...],
) -> tuple[str, int]:
    """Produce repaired Markdown by replacing paragraphs matching borderless tables.

    Never mutates the original extracted Markdown file on disk.
    """
    if not borderless_tables:
        return original_md, 0

    paragraphs = original_md.split("\n\n")
    consumed: set[int] = set()
    replaced = 0

    table_token_sets = [
        _normalize_tokens(" ".join(" ".join(row) for row in tbl.rows))
        for tbl in borderless_tables
    ]

    out_blocks: list[str] = []
    idx = 0
    while idx < len(paragraphs):
        block = paragraphs[idx]
        if block.lstrip().startswith(("#", "|", "![")):
            out_blocks.append(block)
            idx += 1
            continue

        block_tokens = _normalize_tokens(block)
        matched_table: int | None = None
        if len(block_tokens) >= 4:
            for t_idx, t_tokens in enumerate(table_token_sets):
                if t_idx in consumed or not t_tokens:
                    continue
                overlap = len(block_tokens & t_tokens) / len(block_tokens)
                if overlap >= 0.72:
                    matched_table = t_idx
                    break

        if matched_table is not None:
            t_tokens = table_token_sets[matched_table]
            consumed.add(matched_table)
            out_blocks.append(borderless_tables[matched_table].to_markdown())
            replaced += 1
            idx += 1
            # Skip immediately following paragraphs that belong to the same replaced table.
            while idx < len(paragraphs):
                nxt = paragraphs[idx]
                nxt_tokens = _normalize_tokens(nxt)
                if not nxt_tokens or nxt.lstrip().startswith(("#", "|", "![")):
                    break
                if len(nxt_tokens & t_tokens) / len(nxt_tokens) >= 0.72:
                    idx += 1
                else:
                    break
            continue

        out_blocks.append(block)
        idx += 1

    return "\n\n".join(out_blocks), replaced


def _is_broken_table_kid(kid: dict[str, Any]) -> bool:
    rows = kid.get("rows")
    if not isinstance(rows, list) or not rows:
        return True
    first_cells = rows[0].get("cells", []) if isinstance(rows[0], dict) else []
    empty_headers = sum(
        1
        for cell in first_cells
        if not "".join(
            str(item.get("content", "")) for item in cell.get("kids", []) if isinstance(item, dict)
        ).strip()
    )
    if first_cells and empty_headers / len(first_cells) >= 0.34:
        return True
    for row in rows:
        cells = row.get("cells", []) if isinstance(row, dict) else []
        for cell in cells:
            kids = cell.get("kids", []) if isinstance(cell, dict) else []
            if len(kids) >= 3:
                return True
    return False


def _is_merged_lines_kid(
    kid: dict[str, Any],
    page_lines: list[VisualLine],
) -> tuple[bool, int]:
    """Detect when ODL collapsed multiple visual PDF lines into one paragraph element."""
    if kid.get("type") != "paragraph":
        return False, 0
    bbox = kid.get("bounding box")
    if not _is_valid_bbox(bbox):
        return False, 0
    content = str(kid.get("content", "")).strip()
    if not content:
        return False, 0

    overlapping = [
        ln for ln in page_lines
        if _bboxes_overlap_y(ln.bbox_pdf, bbox, tol=1.0)
        and ln.x1 >= bbox[0] - 2.0
        and ln.x0 <= bbox[2] + 2.0
    ]
    if len(overlapping) >= 2:
        tabular_hits = sum(1 for ln in overlapping if _is_tabular_line(ln))
        if tabular_hits >= 2 or len(_MULTI_NUMBER_RE.findall(content)) >= 4:
            return True, len(overlapping)
        # Non-prose lines merged together (e.g., short labels or currency pairs)
        short_lines = sum(1 for ln in overlapping if len(ln.words) <= 10)
        if short_lines >= 2 and len(content.splitlines()) == 1 and "$" in content:
            return True, len(overlapping)

    # Fallback heuristic when pdftotext lines are unavailable
    if not page_lines and len(_MULTI_NUMBER_RE.findall(content)) >= 6:
        return True, 0
    return False, len(overlapping)


_ALGORITHM_BLOCK_RE = re.compile(
    r"(?:\bReturn\s*\(|\bInput\s*:|\bOutput\s*:|\bfor\s+\w+\s+in\b|\bwhile\s+.+:)",
)
_PSEUDOCODE_ASSIGN_RE = re.compile(r"[A-Za-z0-9_*\)\]]\s*(?:=|←|<-|:=)\s*[A-Za-z0-9_(\[]")
_HYPHEN_CALL_RHS_RE = re.compile(r"(?:=|←|<-|:=)\s*[A-Z][a-z]+-[A-Z][a-z]+\(")
_TABLE_PERCENT_LABEL_RE = re.compile(r"^\s*[A-Za-z]{1,4}\s*=\s*\d+(?:\.\d+)?\s*%\s*$")
_TABLE_HEADER_WORDS_RE = re.compile(
    r"\b(?:algorithm|averaging|accuracy|mechanism|layer|model|configuration|flops|bleu|params|dataset)\b",
    re.IGNORECASE,
)


def _is_algorithm_block_kid(kid: dict[str, Any]) -> bool:
    """True when an element is pseudocode/algorithm lines rather than a single equation."""
    if kid.get("type") != "paragraph":
        return False
    content = str(kid.get("content", "")).strip()
    if not content:
        return False
    if _ALGORITHM_BLOCK_RE.search(content):
        return True
    assigns = len(_PSEUDOCODE_ASSIGN_RE.findall(content))
    if assigns >= 2 and _HYPHEN_CALL_RHS_RE.search(content):
        return True
    return assigns >= 3


def _is_formula_kid(kid: dict[str, Any]) -> bool:
    kid_type = str(kid.get("type", "")).lower()
    if kid_type in {"formula", "equation"}:
        return True
    if kid_type not in {"paragraph", "heading"}:
        return False
    content = str(kid.get("content", "")).strip()
    if not content or len(content) > 220:
        return False
    # Never hijack genuine numbered section headings (e.g., '3.2 Attention').
    if kid_type == "heading" and re.match(r"^\d+(?:\.\d+)*\s+[A-Za-z]", content):
        return False
    # Never misclassify algorithm blocks, table-header labels, or 'C= 12.5%' metric headers.
    if _is_algorithm_block_kid(kid):
        return False
    if _TABLE_PERCENT_LABEL_RE.match(content):
        return False
    if "=" not in content and len(_TABLE_HEADER_WORDS_RE.findall(content)) >= 2:
        return False
    font = str(kid.get("font") or "")
    has_math_font = bool(_MATH_FONTS_RE.search(font))
    has_eq_num = bool(re.search(r"=\s*[^.]+\(\d+\)$", content))
    if kid_type == "heading" and not (has_math_font or "=" in content or _MATH_CHARS_RE.search(content)):
        return False
    if _MATH_CHARS_RE.search(content) or _FORMULA_KEYWORDS_RE.search(content):
        # Never replace running prose sentences that merely mention a math symbol inline.
        if len(content.split()) >= 16 and not has_eq_num:
            return False
        return True
    if has_math_font and ("=" in content or len(content.split()) <= 8):
        return True
    return bool(_DISPLAY_EQ_RE.match(content) and any(op in content for op in ("+", "-", "(", "max")))


class DeterministicRepairer:
    """Deterministic PDF layout auditor, borderless-table detector, and quality scorer."""

    def audit_document(
        self,
        doc_dir: Path,
        *,
        pdf_path: Path | None = None,
    ) -> DocumentAuditReport:
        """Analyze extracted JSON bounding boxes (and optional PDF layout) with no LLM calls."""
        stem = doc_dir.name
        json_path = doc_dir / f"{stem}.json"
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing JSON file: {json_path}")

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        elements = payload.get("elements", {})
        kids = elements.get("kids", []) if isinstance(elements, dict) else elements
        if not isinstance(kids, list):
            raise ValueError(f"Invalid elements structure in {json_path}")

        total_pages = int(elements.get("number of pages", 0)) if isinstance(elements, dict) else 0
        if total_pages == 0:
            total_pages = max(
                (int(k.get("page number", 1)) for k in kids if isinstance(k, dict)),
                default=0,
            )

        visual_lines_by_page = (
            _extract_visual_lines_by_page(pdf_path) if pdf_path and pdf_path.is_file() else {}
        )

        kids_by_page: dict[int, list[dict[str, Any]]] = {}
        for kid in kids:
            if isinstance(kid, dict):
                page_no = int(kid.get("page number", 1))
                kids_by_page.setdefault(page_no, []).append(kid)

        all_issues: list[LayoutIssue] = []
        all_borderless: list[BorderlessTable] = []
        page_scores: list[PageScore] = []
        summary_counts: dict[str, int] = {k.value: 0 for k in IssueKind}

        for page_no in range(1, total_pages + 1):
            page_kids = kids_by_page.get(page_no, [])
            page_lines = visual_lines_by_page.get(page_no, [])
            page_issues: list[LayoutIssue] = []

            table_kids = [k for k in page_kids if k.get("type") == "table"]
            image_kids = [k for k in page_kids if k.get("type") == "image"]
            caption_kids = [k for k in page_kids if k.get("type") == "caption"]
            formula_kids = [k for k in page_kids if _is_formula_kid(k)]

            existing_table_bboxes = [
                k["bounding box"] for k in table_kids if _is_valid_bbox(k.get("bounding box"))
            ]

            # 1. Explicit broken tables
            for tk in table_kids:
                if _is_broken_table_kid(tk):
                    bbox = tk.get("bounding box", [0, 0, 0, 0])
                    page_issues.append(
                        LayoutIssue(
                            page_number=page_no,
                            kind=IssueKind.BROKEN_TABLE,
                            severity=Severity.HIGH,
                            bbox=bbox,
                            element_ids=(int(tk.get("id", -1)),),
                            reason="Explicit table has empty headers or smashed multi-item cells.",
                            suggested_action="vision_table_repair",
                        )
                    )

            # 2. Borderless tables reconstructed from visual PDF lines
            borderless = _detect_borderless_tables_on_page(page_lines, existing_table_bboxes)
            all_borderless.extend(borderless)
            for bt in borderless:
                overlapping_ids = tuple(
                    int(k["id"])
                    for k in page_kids
                    if isinstance(k.get("id"), int)
                    and _is_valid_bbox(k.get("bounding box"))
                    and _bboxes_overlap_y(k["bounding box"], bt.bbox)
                )
                page_issues.append(
                    LayoutIssue(
                        page_number=page_no,
                        kind=IssueKind.BORDERLESS_TABLE,
                        severity=Severity.HIGH,
                        bbox=bt.bbox,
                        element_ids=overlapping_ids,
                        reason=(
                            f"Detected borderless table ({len(bt.rows)} rows x "
                            f"{bt.column_count} cols, confidence={bt.confidence:.2f})."
                        ),
                        suggested_action="reconstruct_or_vision_table",
                    )
                )

            # 3. Merged lines inside single ODL paragraph elements
            merged_count = 0
            for pk in page_kids:
                is_merged, line_count = _is_merged_lines_kid(pk, page_lines)
                if is_merged:
                    merged_count += 1
                    page_issues.append(
                        LayoutIssue(
                            page_number=page_no,
                            kind=IssueKind.MERGED_LINES,
                            severity=Severity.HIGH,
                            bbox=pk.get("bounding box", [0, 0, 0, 0]),
                            element_ids=(int(pk.get("id", -1)),),
                            reason=(
                                f"ODL paragraph merges {line_count} visual PDF lines "
                                "into one block."
                            ),
                            suggested_action="split_by_pdf_lines",
                        )
                    )

            # 4. Images missing captions
            has_caption = len(caption_kids) > 0
            for ik in image_kids:
                if not has_caption:
                    page_issues.append(
                        LayoutIssue(
                            page_number=page_no,
                            kind=IssueKind.IMAGE_REGION,
                            severity=Severity.LOW,
                            bbox=ik.get("bounding box", [0, 0, 0, 0]),
                            element_ids=(int(ik.get("id", -1)),),
                            reason="Image element has no caption on this page.",
                            suggested_action="bedrock_image_description",
                        )
                    )

            # 5. Formula candidates
            for fk in formula_kids:
                page_issues.append(
                    LayoutIssue(
                        page_number=page_no,
                        kind=IssueKind.FORMULA_CANDIDATE,
                        severity=Severity.MEDIUM,
                        bbox=fk.get("bounding box", [0, 0, 0, 0]),
                        element_ids=(int(fk.get("id", -1)),),
                        reason="Element contains mathematical symbols or equation keywords.",
                        suggested_action="vision_formula_repair",
                    )
                )

            # 6. Low-text page (possible scanned page needing OCR/Textract)
            text_len = sum(len(str(k.get("content", "")).strip()) for k in page_kids)
            needs_ocr = text_len < 60 and len(image_kids) > 0
            if needs_ocr:
                page_issues.append(
                    LayoutIssue(
                        page_number=page_no,
                        kind=IssueKind.LOW_TEXT_PAGE,
                        severity=Severity.HIGH,
                        bbox=[0.0, 0.0, 0.0, 0.0],
                        element_ids=(),
                        reason=f"Only {text_len} text chars extracted with {len(image_kids)} image(s).",
                        suggested_action="textract_ocr",
                    )
                )

            # Score calculation (0..100)
            score = 100.0
            issue_counts: dict[str, int] = {}
            for issue in page_issues:
                key = str(issue.kind)
                issue_counts[key] = issue_counts.get(key, 0) + 1
                summary_counts[key] = summary_counts.get(key, 0) + 1
                score -= _ISSUE_PENALTIES.get(issue.kind, 0.0)
            score = max(0.0, min(100.0, score))

            needs_vision = any(
                i.kind in {IssueKind.BROKEN_TABLE, IssueKind.BORDERLESS_TABLE, IssueKind.FORMULA_CANDIDATE}
                for i in page_issues
            )
            page_layout = _detect_page_layout(page_kids)
            page_scores.append(
                PageScore(
                    page_number=page_no,
                    score=score,
                    layout=page_layout,
                    element_count=len(page_kids),
                    detected_tables=len(table_kids),
                    detected_borderless_tables=len(borderless),
                    detected_images=len(image_kids),
                    detected_formulas=len(formula_kids),
                    merged_line_elements=merged_count,
                    needs_vision_repair=needs_vision,
                    needs_ocr=needs_ocr,
                    issue_counts=issue_counts,
                )
            )
            all_issues.extend(page_issues)

        overall_score = (
            sum(p.score for p in page_scores) / len(page_scores) if page_scores else 100.0
        )
        return DocumentAuditReport(
            document_id=str(payload.get("document_id", stem)),
            total_pages=total_pages,
            overall_score=overall_score,
            page_scores=tuple(page_scores),
            issues=tuple(all_issues),
            borderless_tables=tuple(all_borderless),
            summary_counts=summary_counts,
        )

    def save_report(self, report: DocumentAuditReport, output_path: Path) -> Path:
        """Write a deterministic audit report JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        logger.info(
            "Saved deterministic audit for %s: score=%.1f/100 issues=%s -> %s",
            report.document_id,
            report.overall_score,
            report.summary_counts,
            output_path,
        )
        return output_path

    def repair_to_markdown(
        self,
        doc_dir: Path,
        *,
        pdf_path: Path | None = None,
    ) -> tuple[DocumentAuditReport, Path]:
        """Audit the document and write separate deterministic_audit.json + repaired.md.

        Leaves the raw extracted <stem>.md and <stem>.json files untouched.
        """
        report = self.audit_document(doc_dir, pdf_path=pdf_path)
        self.save_report(report, doc_dir / "deterministic_audit.json")

        raw_md_path = doc_dir / f"{doc_dir.name}.md"
        if not raw_md_path.is_file():
            raise FileNotFoundError(f"Missing raw Markdown file: {raw_md_path}")

        original_md = raw_md_path.read_text(encoding="utf-8")
        repaired_md, tables_applied = _apply_borderless_tables_to_md(
            original_md,
            report.borderless_tables,
        )
        repaired_path = doc_dir / "repaired.md"
        repaired_path.write_text(repaired_md, encoding="utf-8")

        multi_col_pages = sum(1 for p in report.page_scores if p.layout == "multi_column")
        logger.info(
            "Wrote %s for %s (score=%.1f/100, multi_column_pages=%d/%d, borderless_tables_applied=%d/%d)",
            repaired_path.name,
            report.document_id,
            report.overall_score,
            multi_col_pages,
            report.total_pages,
            tables_applied,
            len(report.borderless_tables),
        )
        return report, repaired_path
