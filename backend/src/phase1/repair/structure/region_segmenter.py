"""Segment a positioned PDF page into independent layout regions before gridless table detection.

Requires positive structural evidence before classifying any region as a table so
multi-column prose, key-value blocks, formulas, and mathematical matrices stay intact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from statistics import median

from phase1.repair.structure.caption_tables import _cells, _row_y
from phase1.repair.structure.layout import PageLayout, SourceText

__all__ = [
    "LayoutRegion",
    "RegionKind",
    "segment_page_regions",
]

_MATH_SYMBOL = re.compile(r"[∑∫∏√±×÷≤≥≠≈∞λμσαβγδθπφω∇∂]|\\(?:frac|sum|int|sqrt|begin|end)")
_KEY_LABEL = re.compile(r"^[A-Za-z][A-Za-z0-9 _/-]{0,30}:\s*$")
_NUMBER_OR_UNIT = re.compile(r"^[+−-]?\d+(?:[.,]\d+)*(?:%|px|ms|pt|kg|usd|inr|\$)?\*?$", re.IGNORECASE)
_CAPTION_ONLY = re.compile(r"^(?:Table|Figure|Fig\.)\s+\d+\s*[:.]", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?][\"')\]]?$")


class RegionKind(StrEnum):
    PROSE = "prose"
    MULTI_COLUMN_PROSE = "multi_column_prose"
    TABLE = "table"
    KEY_VALUE = "key_value"
    FORMULA = "formula"
    FIGURE = "figure"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class LayoutRegion:
    kind: RegionKind
    bbox: tuple[float, float, float, float]
    rows: tuple[tuple[SourceText, ...], ...]
    column_count: int
    reason: str
    table_evidence: str | None = None


def _region_bbox(rows: list[tuple[SourceText, ...]]) -> tuple[float, float, float, float]:
    all_spans = [span for row in rows for span in row]
    return (
        min(s.x for s in all_spans),
        min(s.y for s in all_spans),
        max(s.right for s in all_spans),
        max(s.y + s.height for s in all_spans),
    )


def _group_vertical_bands(
    layout: PageLayout,
    *,
    gap_factor: float = 1.9,
) -> list[list[tuple[SourceText, ...]]]:
    """Split page rows into vertical bands at large whitespace jumps."""
    if not layout.rows:
        return []
    heights = [span.height for row in layout.rows for span in row if span.height > 0]
    line_height = median(heights) if heights else 10.0
    max_gap = max(14.0, line_height * gap_factor)

    bands: list[list[tuple[SourceText, ...]]] = [[layout.rows[0]]]
    prev_y = _row_y(layout.rows[0])
    for row in layout.rows[1:]:
        y = _row_y(row)
        if y - prev_y > max_gap:
            bands.append([])
        bands[-1].append(row)
        prev_y = y
    return bands


def _is_math_or_matrix(cell_rows: list[list[SourceText]]) -> bool:
    text = " ".join(c.text for row in cell_rows for c in row)
    if _MATH_SYMBOL.search(text):
        return True
    bracket_hits = sum(1 for row in cell_rows for c in row if c.text.strip() in {"[", "]", "(", ")", "⎡", "⎣", "⎤", "⎦", "|"})
    if bracket_hits >= 2:
        return True
    tokens = [c.text.strip() for row in cell_rows for c in row if c.text.strip()]
    if tokens and sum(1 for t in tokens if "=" in t) >= max(1, len(cell_rows) // 2):
        # Equation lines often align around '=' signs.
        if not any(len(r) >= 3 for r in cell_rows):
            return True
    return False


def _is_prose_like_columns(cell_rows: list[list[SourceText]], col_count: int) -> bool:
    """Detect flowing multi-column prose via word density and sentence continuity."""
    if col_count < 2:
        return False
    multi_rows = [r for r in cell_rows if len(r) == col_count]
    if not multi_rows:
        return False
    word_counts = [len(c.text.split()) for r in multi_rows for c in r]
    avg_words = sum(word_counts) / len(word_counts)
    sentence_punct = sum(1 for r in multi_rows for c in r if _SENTENCE_END.search(c.text.strip()))
    numeric_cells = sum(1 for r in multi_rows for c in r if _NUMBER_OR_UNIT.fullmatch(c.text.strip()))
    # Long text cells with sentence punctuation and almost no numeric cells are prose, not tables.
    if avg_words >= 4.0 and numeric_cells <= max(1, len(word_counts) // 8):
        return True
    if avg_words >= 3.0 and sentence_punct >= max(2, len(multi_rows) // 2) and numeric_cells == 0:
        return True
    return False


def _is_key_value_block(cell_rows: list[list[SourceText]]) -> bool:
    if len(cell_rows) < 2:
        return False
    two_col = [r for r in cell_rows if len(r) == 2]
    if len(two_col) < max(2, int(len(cell_rows) * 0.7)):
        return False
    colon_labels = sum(1 for r in two_col if _KEY_LABEL.match(r[0].text.strip()))
    return colon_labels == len(two_col)


def _columns_aligned(multi_rows: list[list[SourceText]], *, tolerance_pt: float = 12.0) -> bool:
    """Check whether repeated cell X-positions stay aligned across body rows."""
    if len(multi_rows) < 2:
        return False
    width = max(len(r) for r in multi_rows)
    full_rows = [r for r in multi_rows if len(r) == width]
    if len(full_rows) < 2:
        return False
    for col in range(width):
        lefts = [r[col].x for r in full_rows]
        rights = [r[col].right for r in full_rows]
        centers = [r[col].center for r in full_rows]
        aligned = (
            max(lefts) - min(lefts) <= tolerance_pt
            or max(rights) - min(rights) <= tolerance_pt
            or max(centers) - min(centers) <= tolerance_pt
        )
        if not aligned:
            return False
    return True


def _split_prose_and_table_subbands(band: list[tuple[SourceText, ...]]) -> list[list[tuple[SourceText, ...]]]:
    """Split a band where cell-column count shifts persistently (e.g. table inside multi-column page)."""
    if len(band) < 3:
        return [band]
    counts = [len(_cells(row)) for row in band]
    segments: list[list[tuple[SourceText, ...]]] = [[band[0]]]
    prev_is_wide = counts[0] >= 3
    for i, (row, count) in enumerate(zip(band[1:], counts[1:]), start=1):
        is_wide = count >= 3
        # Ignore isolated 1-row multiline continuations inside a table; require persistence.
        next_matches = (i + 1 < len(counts)) and ((counts[i + 1] >= 3) == is_wide)
        if is_wide != prev_is_wide and len(segments[-1]) >= 2 and next_matches:
            segments.append([])
            prev_is_wide = is_wide
        segments[-1].append(row)
    return segments


def _classify_band(rows: list[tuple[SourceText, ...]]) -> LayoutRegion:
    cell_rows = [_cells(row) for row in rows]
    bbox = _region_bbox(rows)
    max_cols = max((len(r) for r in cell_rows), default=1)
    if max_cols == 1:
        text = " ".join(c.text for r in cell_rows for c in r).strip()
        if _is_math_or_matrix(cell_rows):
            return LayoutRegion(RegionKind.FORMULA, bbox, tuple(rows), 1, "math_symbols_or_matrix")
        if _CAPTION_ONLY.match(text):
            return LayoutRegion(RegionKind.AMBIGUOUS, bbox, tuple(rows), 1, "caption_without_grid")
        return LayoutRegion(RegionKind.PROSE, bbox, tuple(rows), 1, "single_column_text")

    if _is_math_or_matrix(cell_rows):
        return LayoutRegion(RegionKind.FORMULA, bbox, tuple(rows), max_cols, "math_symbols_or_matrix")

    if _is_key_value_block(cell_rows):
        return LayoutRegion(RegionKind.KEY_VALUE, bbox, tuple(rows), 2, "colon_key_value_pairs")

    if _is_prose_like_columns(cell_rows, max_cols):
        return LayoutRegion(RegionKind.MULTI_COLUMN_PROSE, bbox, tuple(rows), max_cols, "sentence_prose_columns")

    multi_rows = [r for r in cell_rows if len(r) >= 2]
    # Positive structural evidence required for TABLE: >=3 rows (header + >=2 body) or >=2 aligned
    # multi-column rows with a clear repeating column structure (aligned X-positions).
    if len(multi_rows) >= 3 and _columns_aligned(multi_rows):
        non_stub_numeric = sum(
            1 for r in multi_rows[1:] for c in r[1:] if _NUMBER_OR_UNIT.fullmatch(c.text.strip())
        )
        all_words = [len(c.text.split()) for r in multi_rows for c in r]
        short_cells = all(w <= 4 for w in all_words)
        if non_stub_numeric >= 2:
            return LayoutRegion(
                RegionKind.TABLE, bbox, tuple(rows), max_cols,
                "aligned_numeric_columns", table_evidence="aligned_numeric_grid",
            )
        if short_cells:
            return LayoutRegion(
                RegionKind.TABLE, bbox, tuple(rows), max_cols,
                "aligned_text_only_cells", table_evidence="aligned_text_grid",
            )

    # Support multiline cells inside a verified aligned grid (continuation rows with fewer cells).
    full_rows = [r for r in cell_rows if len(r) == max_cols]
    if max_cols >= 2 and len(full_rows) >= 3 and _columns_aligned(full_rows):
        cont_rows = [r for r in cell_rows if len(r) < max_cols]
        if len(cont_rows) <= len(full_rows):
            return LayoutRegion(
                RegionKind.TABLE, bbox, tuple(rows), max_cols,
                "aligned_grid_with_multiline_cells", table_evidence="aligned_multiline_grid",
            )

    return LayoutRegion(RegionKind.AMBIGUOUS, bbox, tuple(rows), max_cols, "insufficient_table_evidence")


def segment_page_regions(layout: PageLayout | None) -> tuple[LayoutRegion, ...]:
    """Segment a positioned PageLayout into independent, typed layout regions."""
    if layout is None or not layout.rows:
        return ()
    regions: list[LayoutRegion] = []
    for band in _group_vertical_bands(layout):
        for subband in _split_prose_and_table_subbands(band):
            regions.append(_classify_band(subband))
    return tuple(regions)
