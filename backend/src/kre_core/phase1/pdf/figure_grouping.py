import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "FigureGroup",
    "group_page_figures",
    "is_sparse_figure_table",
    "is_sufficient_caption",
    "table_fill_ratio",
]

_FIGURE_CAPTION_RE = re.compile(r"^\s*(?:figure|fig\.?)\s+\d+\s*[:.\-–]?", re.IGNORECASE)
_AXIS_TICKS_ONLY_RE = re.compile(r"^[\d\s.,\-+/()%xXyYzZ]+$")


@dataclass(frozen=True)
class FigureGroup:
    """One or more adjacent image/plot panels grouped horizontally or vertically."""

    page_number: int
    bbox: list[float]
    element_ids: tuple[int, ...]
    panel_count: int
    arrangement: str  # "single" | "horizontal" | "vertical" | "grid"
    original_caption: str | None = None
    caption_element_id: int | None = None
    has_sufficient_caption: bool = False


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


def _extract_element_text(kid: dict[str, Any]) -> str:
    """Extract plain text recursively from paragraph, caption, heading, list, or nested kids."""
    parts: list[str] = []
    direct = str(kid.get("content", "")).strip()
    if direct:
        parts.append(" ".join(direct.split()))
    for item in kid.get("list items", []):
        if isinstance(item, dict):
            txt = _extract_element_text(item)
            if txt:
                parts.append(txt)
    for child in kid.get("kids", []):
        if isinstance(child, dict) and child.get("type") != "image":
            txt = _extract_element_text(child)
            if txt:
                parts.append(txt)
    return " ".join(parts)


_DIAGRAM_LABEL_RE = re.compile(
    r"^(?:bg|fg_?\d*|[A-Za-z](?:\s+[A-Za-z]){2,}|[\d\s.,\-+/()%]+)$",
    re.IGNORECASE,
)


def _table_cell_texts(kid: dict[str, Any]) -> tuple[list[str], int]:
    """Return all non-empty cell strings and total cell count in an ODL table."""
    rows = kid.get("rows")
    if not isinstance(rows, list) or not rows:
        return [], 0
    non_empty: list[str] = []
    total = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        for cell in row.get("cells", []):
            if not isinstance(cell, dict):
                continue
            total += 1
            txt = " ".join(
                str(c.get("content", "")).strip()
                for c in cell.get("kids", [])
                if isinstance(c, dict)
            ).strip()
            if txt:
                non_empty.append(" ".join(txt.split()))
    return non_empty, total


def table_fill_ratio(kid: dict[str, Any]) -> float:
    """Return fraction of cells containing non-empty text in an ODL table element."""
    non_empty, total = _table_cell_texts(kid)
    return (len(non_empty) / total) if total else 0.0


def is_sparse_figure_table(kid: dict[str, Any], *, threshold: float = 0.12) -> bool:
    """Return True when an ODL 'table' is a chart, heatmap, mosaic, or architecture diagram.

    Keeps the conservative 0.12 fill threshold AND rejects single-cell diagram/mosaic
    grids (e.g., 'Focus Net', 'Classif cation Net', 'bg', 'c a r', '1') that happen
    to exceed 0.12 purely because the grid only has 4-6 total cells.
    """
    if kid.get("type") != "table":
        return False
    non_empty, total = _table_cell_texts(kid)
    if total == 0:
        return True
    if (len(non_empty) / total) < threshold:
        return True
    if len(non_empty) < 2:
        return True
    # Small mosaic/heatmap label grids where every cell is a diagram token or bare number.
    if len(non_empty) <= 3 and all(_DIAGRAM_LABEL_RE.match(t) for t in non_empty):
        return True
    return False


def is_sufficient_caption(text: str) -> bool:
    """Decide whether an existing figure caption is descriptive enough to skip LLM vision."""
    cleaned = " ".join(text.split())
    if len(cleaned) < 35:
        return False
    if _AXIS_TICKS_ONLY_RE.match(cleaned):
        return False
    if _FIGURE_CAPTION_RE.match(cleaned):
        return True
    # Treat non-label prose descriptions (>= 60 chars, >= 8 words) as sufficient too.
    return len(cleaned) >= 60 and len(cleaned.split()) >= 8


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _are_panels_adjacent(
    a: list[float],
    b: list[float],
    *,
    max_x_gap: float = 120.0,
    max_y_gap: float = 36.0,
) -> bool:
    """True if two visual panels sit side-by-side (horizontal) or stacked (vertical)."""
    x_gap = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    y_gap = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    y_ov = _overlap(a[1], a[3], b[1], b[3])
    x_ov = _overlap(a[0], a[2], b[0], b[2])

    min_h = min(a[3] - a[1], b[3] - b[1])
    min_w = min(a[2] - a[0], b[2] - b[0])

    # Side-by-side horizontally with strong vertical overlap (catches Figure 2 left/right panels).
    if x_gap <= max_x_gap and y_ov >= 0.50 * max(1.0, min_h):
        return True
    # Stacked vertically with meaningful horizontal overlap
    if y_gap <= max_y_gap and x_ov >= 0.35 * max(1.0, min_w):
        return True
    # Overlapping directly
    return y_ov > 0 and x_ov > 0


def _classify_arrangement(bboxes: list[list[float]]) -> str:
    if len(bboxes) <= 1:
        return "single"
    xs = [((b[0] + b[2]) / 2.0) for b in bboxes]
    ys = [((b[1] + b[3]) / 2.0) for b in bboxes]
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    if x_span > 25.0 and y_span > 25.0:
        return "grid"
    return "horizontal" if x_span >= y_span else "vertical"


def _has_embedded_media(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    if node.get("type") in {"image", "table"}:
        return True
    for child in node.get("kids", []):
        if _has_embedded_media(child):
            return True
    for item in node.get("list items", []):
        if _has_embedded_media(item):
            return True
    return False


def _find_best_caption(
    group_bbox: list[float],
    page_kids: list[dict[str, Any]],
    group_ids: set[int],
    used_caption_ids: set[int],
) -> tuple[str | None, int | None]:
    """Find the closest original Figure caption below (preferred) or above a figure group."""
    best: tuple[float, str, int] | None = None
    for kid in page_kids:
        kid_id = kid.get("id")
        if not isinstance(kid_id, int) or kid_id in group_ids or kid_id in used_caption_ids:
            continue
        if kid.get("type") not in {"caption", "paragraph", "list", "heading"}:
            continue
        # Never swallow a container element holding nested images, tables, or multiple list items.
        if _has_embedded_media(kid):
            continue
        if kid.get("type") == "list" and len(kid.get("list items", [])) > 1:
            continue
        bbox = kid.get("bounding box")
        if not _is_valid_bbox(bbox):
            continue
        text = _extract_element_text(kid)
        if not text or _AXIS_TICKS_ONLY_RE.match(text):
            continue

        is_fig_label = bool(_FIGURE_CAPTION_RE.match(text))
        if not is_fig_label and kid.get("type") != "caption":
            continue

        # Must horizontally overlap the figure group region (with slight margin).
        if _overlap(group_bbox[0] - 40.0, group_bbox[2] + 40.0, bbox[0], bbox[2]) <= 0:
            continue

        # Prefer captions directly BELOW the figure (group_bbox[1] >= bbox[3] in bottom-left PDF coords).
        if group_bbox[1] >= bbox[3] - 10.0:
            dist = max(0.0, group_bbox[1] - bbox[3])
            if dist <= 110.0:
                score = dist if is_fig_label else dist + 15.0
                if best is None or score < best[0]:
                    best = (score, text, kid_id)
        elif bbox[1] >= group_bbox[3] - 10.0:
            dist = max(0.0, bbox[1] - group_bbox[3])
            if dist <= 60.0:
                score = dist + 25.0
                if best is None or score < best[0]:
                    best = (score, text, kid_id)

    if best is None:
        return None, None
    return best[1], best[2]


def group_page_figures(
    page_number: int,
    page_kids: list[dict[str, Any]],
) -> list[FigureGroup]:
    """Group side-by-side/stacked images and sparse misclassified chart-tables on a page."""
    panels: list[tuple[int, list[float]]] = []
    for kid in page_kids:
        kid_id = kid.get("id")
        if not isinstance(kid_id, int):
            continue
        bbox = kid.get("bounding box")
        if not _is_valid_bbox(bbox):
            continue
        if kid.get("type") == "image" or is_sparse_figure_table(kid):
            panels.append((kid_id, [float(v) for v in bbox]))

    if not panels:
        return []

    n = len(panels)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        for j in range(i + 1, n):
            if _are_panels_adjacent(panels[i][1], panels[j][1]):
                _union(i, j)

    clusters: dict[int, list[tuple[int, list[float]]]] = {}
    for i, item in enumerate(panels):
        clusters.setdefault(_find(i), []).append(item)

    used_caption_ids: set[int] = set()
    groups: list[FigureGroup] = []
    for items in clusters.values():
        bboxes = [b for _, b in items]
        merged = _merge_bboxes(bboxes)
        ids = tuple(sorted(i for i, _ in items))
        caption_text, caption_id = _find_best_caption(
            merged, page_kids, set(ids), used_caption_ids
        )
        if caption_id is not None:
            used_caption_ids.add(caption_id)
        groups.append(
            FigureGroup(
                page_number=page_number,
                bbox=merged,
                element_ids=ids,
                panel_count=len(items),
                arrangement=_classify_arrangement(bboxes),
                original_caption=caption_text,
                caption_element_id=caption_id,
                has_sufficient_caption=bool(caption_text and is_sufficient_caption(caption_text)),
            )
        )

    # Reading order: top-to-bottom (higher y1 first), left-to-right (smaller x0 first).
    groups.sort(key=lambda g: (-g.bbox[3], g.bbox[0]))
    return groups
