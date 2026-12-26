"""Recover table grids adjacent to a positioned caption."""

import re
from statistics import median

from phase1.repair.structure.layout import (
    PageLayout,
    SourceTable,
    SourceText,
    TableCell,
    text_rows_in_box,
)


def _row_y(row: tuple[SourceText, ...]) -> float:
    return median(span.y for span in row)


def _cell_text(spans: list[SourceText]) -> str:
    base_height = max(span.height for span in spans)
    base_y = median(span.y for span in spans if span.height >= base_height * .84)
    output = ""
    previous = None
    script = ""
    for span in spans:
        marker = ""
        if span.height < base_height * .81:
            if span.y < base_y - .6:
                marker = "^"
            elif span.y > base_y + .6:
                marker = "_"
        if script != marker:
            if script:
                output += "}"
            if marker:
                output += marker + "{"
        if previous is not None and span.x - previous.right > 1.25 and not marker:
            output += " "
        output += span.text
        script = marker
        previous = span
    if script:
        output += "}"
    return output


def _cells(row: tuple[SourceText, ...]) -> list[SourceText]:
    groups: list[list[SourceText]] = []
    for span in row:
        if not groups or span.x - groups[-1][-1].right > 7.5:
            groups.append([])
        groups[-1].append(span)
    return [
        SourceText(_cell_text(group), group[0].x, group[0].y, group[-1].right - group[0].x, group[0].height)
        for group in groups
    ]


def table_below_caption(layout: PageLayout | None, bbox: tuple[float, ...] | list[float] | None) -> SourceTable | None:
    if layout is None or bbox is None or len(bbox) != 4:
        return None
    left, bottom, right, _ = bbox
    top = layout.height - bottom
    rows: list[list[SourceText]] = []
    previous_y = top
    for line in layout.rows:
        y = _row_y(line)
        if y < top - 2:
            continue
        if y - previous_y > (34 if not rows else 21):
            break
        words = tuple(span for span in line if left - 3 <= span.x and span.right <= right + 3)
        if words:
            rows.append(_cells(words))
            previous_y = y
    measurement = re.compile(r"[+−-]?\d+(?:[.,]\d+)*%?\*?")
    data_start = next((i for i, row in enumerate(rows) if len(row) > 1 and any(
        re.search(r"\d", cell.text) for cell in row[1:]
    )), 0)
    if data_start == 0 and len(rows) >= 3:
        # A numeric-only row can label the measures when its stub is absent
        # and the following rows introduce a separate, aligned stub column.
        body_rows = [row for row in rows[1:] if len(row) > 1]
        if (len(body_rows) >= 2 and len(rows[0]) >= 2
            and all(measurement.fullmatch(cell.text) for cell in rows[0])
            and all(len(row) == len(rows[0]) + 1 and row[0].right < rows[0][0].x for row in body_rows)):
            data_start = 1
    if not data_start or len(rows) - data_start < 2:
        return None
    body = rows[data_start:]
    sample = max(body, key=len)
    if len(sample) < 2:
        return None
    centers = [cell.center for cell in sample]
    if any(b - a < 15 for a, b in zip(centers, centers[1:])):
        return None
    headings: list[list[str]] = [[] for _ in centers]
    grouped = [(i, (a + b) / 2) for i, (a, b) in enumerate(zip(centers, centers[1:])) if i > 0]
    for row in rows[:data_start]:
        for cell in row:
            if abs(cell.x - sample[0].x) < 4:
                headings[0].append(cell.text)
                continue
            group = next((i for i, center in grouped if abs(center - cell.center) < 5), None)
            if group is not None:
                headings[group].append(cell.text)
                headings[group + 1].append(cell.text)
            else:
                nearest = min(range(1, len(centers)), key=lambda i: abs(centers[i] - cell.center))
                headings[nearest].append(cell.text)
    if any(not parts for parts in headings[1:]):
        return None
    if not headings[0]:
        headings[0] = [""]
    result_rows: list[tuple[TableCell, ...]] = []
    for row in body:
        if len(row) == 1 and row[0].text.strip():
            result_rows.append((TableCell(row[0].text, len(centers)),))
            continue
        if len(row) < 2 or abs(row[0].x - sample[0].x) > 4:
            return None
        placed: dict[int, TableCell] = {0: TableCell(row[0].text)}
        next_column = 1
        for cell in row[1:]:
            group = next((i for i, center in grouped if abs(center - cell.center) < 5), None)
            column = group if group is not None else min(range(1, len(centers)), key=lambda i: abs(centers[i] - cell.center))
            width = 2 if group is not None else 1
            if column < next_column or (width == 1 and abs(centers[column] - cell.center) > 12):
                return None
            placed[column] = TableCell(cell.text, width)
            next_column = column + width
        result_rows.append(tuple(
            placed.get(i, TableCell("")) for i in range(len(centers))
            if i == 0 or placed.get(i - 1, TableCell("")).colspan == 1
        ))
    extraction_text = " ".join(re.sub(r"[_^]\{([^{}]*)\}", r"\1", cell.text) for row in rows for cell in row)
    return SourceTable(tuple(" ".join(parts) for parts in headings), tuple(result_rows), extraction_text)


def _table_above_caption_pass(
    layout: PageLayout,
    bbox,
    *,
    scope_to_caption: bool,
    allow_center: bool,
) -> SourceTable | None:
    left, _, right, top = (float(v) for v in bbox)
    caption_y = layout.height - top
    preceding = []
    next_y = caption_y
    for row in reversed(layout.rows):
        y = _row_y(row)
        if y >= caption_y - 2:
            continue
        if next_y - y > (45 if not preceding else 23):
            break
        if scope_to_caption:
            scoped = tuple(span for span in row if left - 3 <= span.x and span.right <= right + 3)
            if not scoped:
                continue
            preceding.append(_cells(scoped))
        else:
            preceding.append(_cells(row))
        next_y = y
    grid = list(reversed(preceding))
    if len(grid) < 3:
        return None
    # Skip leading 1-cell super-header rows when promoting the primary multi-column header.
    super_headers: list[SourceText] = []
    while len(grid) >= 3 and len(grid[0]) == 1 and len(grid[1]) >= 2:
        super_headers.extend(grid.pop(0))
    if len(grid) < 3 or len(grid[0]) < 2:
        return None
    extraction_text = " ".join(
        re.sub(r"[_^]\{([^{}]*)\}", r"\1", cell.text)
        for row in ([super_headers] + grid if super_headers else grid)
        for cell in row
    )
    header = list(grid[0])
    for cell in super_headers:
        matches = [i for i, h in enumerate(header) if abs(cell.center - h.center) <= 12]
        if len(matches) != 1:
            return None
        i = matches[0]
        h = header[i]
        header[i] = SourceText(cell.text + " " + h.text, h.x, h.y, h.width, h.height)
    alignments = []
    body = []
    checks = (("x", 5), ("right", 5), ("center", 8)) if allow_center else (("x", 3), ("right", 3))
    for row in grid[1:]:
        if len(row) == len(header):
            if not any(char.isdecimal() for cell in row for char in cell.text):
                return None
            if not alignments:
                alignments = [{
                    side for side, tol in checks if abs(getattr(h, side) - getattr(cell, side)) <= tol
                } for h, cell in zip(header, row, strict=True)]
            for sides, h, cell in zip(alignments, header, row, strict=True):
                sides.intersection_update(
                    side for side, tol in checks if abs(getattr(h, side) - getattr(cell, side)) <= tol
                )
            if not all(alignments):
                return None
            body.append([cell.text for cell in row])
        elif not body:
            for cell in row:
                matches = [
                    i for i, h in enumerate(header)
                    if abs(cell.right - h.right) <= (5 if allow_center else 3)
                    or (allow_center and abs(cell.center - h.center) <= 8)
                ]
                if len(matches) != 1:
                    return None
                i = matches[0]
                h = header[i]
                header[i] = SourceText(h.text + " " + cell.text, h.x, h.y, h.width, h.height)
        elif len(row) == 1 and abs(row[0].x - header[-1].x) <= (5 if allow_center else 3) and "x" in alignments[-1]:
            body[-1][-1] += " " + row[0].text
        else:
            return None
    if len(body) < 2:
        return None
    return SourceTable(
        tuple(cell.text for cell in header), tuple(tuple(TableCell(cell) for cell in row) for row in body),
        extraction_text=extraction_text,
    )


def _dense_aligned_table_above_caption(layout: PageLayout, bbox) -> SourceTable | None:
    """Recover dense multi-column numeric tables where pdftohtml merges adjacent column spans."""
    left, _, right, top = (float(v) for v in bbox)
    caption_y = layout.height - top
    preceding = []
    next_y = caption_y
    for row in reversed(layout.rows):
        y = _row_y(row)
        if y >= caption_y - 2:
            continue
        if next_y - y > (45 if not preceding else 23):
            break
        scoped = tuple(span for span in row if left - 5 <= span.x and span.right <= right + 5)
        if not scoped:
            continue
        preceding.append(" ".join(span.text for span in scoped))
        next_y = y
    lines = list(reversed(preceding))
    if len(lines) < 3:
        return None
    header_tokens = lines[0].split()
    # Require a dense wide header (>= 5 single-token headers) and matching trailing numeric/unit cells.
    if len(header_tokens) < 5:
        return None
    measurement = re.compile(r"^[+−-]?\d+(?:[.,]\d+)*%?\*?$")
    body_rows: list[tuple[TableCell, ...]] = []
    for line in lines[1:]:
        tokens = line.split()
        if len(tokens) < len(header_tokens):
            return None
        tail_count = len(header_tokens) - 2
        stub_and_second = tokens[:len(tokens) - tail_count]
        tail = tokens[len(tokens) - tail_count:]
        if len(stub_and_second) < 2 or not all(measurement.fullmatch(t) for t in tail):
            return None
        stub = " ".join(stub_and_second[:-1])
        second = stub_and_second[-1]
        body_rows.append(tuple(TableCell(c) for c in (stub, second, *tail)))
    if len(body_rows) < 2:
        return None
    extraction_text = " ".join(lines)
    return SourceTable(tuple(header_tokens), tuple(body_rows), extraction_text=extraction_text)


def _multiline_text_table_above_caption(layout: PageLayout, bbox) -> SourceTable | None:
    """Recover 2-column multiline text tables separated by a clean vertical gutter."""
    left, _, right, top = (float(v) for v in bbox)
    caption_y = layout.height - top
    preceding = []
    next_y = caption_y
    for row in reversed(layout.rows):
        y = _row_y(row)
        if y >= caption_y - 2:
            continue
        if next_y - y > (45 if not preceding else 23):
            break
        scoped = tuple(span for span in row if left - 5 <= span.x and span.right <= right + 5)
        if not scoped:
            continue
        preceding.append(scoped)
        next_y = y
    rows = list(reversed(preceding))
    if len(rows) < 4:
        return None
    header = _cells(rows[0])
    if len(header) != 2 or any(len(h.text.split()) > 3 for h in header):
        return None
    gutter_left, gutter_right = header[0].right, header[1].x
    if gutter_right - gutter_left < 30.0:
        return None
    split_x = (gutter_left + gutter_right) / 2.0

    # Partition body lines into right-column paragraph blocks using vertical gaps (>= 11pt).
    right_blocks: list[list[tuple[float, str]]] = []
    left_labels: list[tuple[float, str]] = []
    prev_right_y: float | None = None
    for row in rows[1:]:
        y = _row_y(row)
        l_spans = sorted((s for s in row if s.right <= split_x + 15.0), key=lambda s: (round(s.y, 1), s.x))
        r_spans = sorted((s for s in row if s.x >= split_x - 15.0), key=lambda s: (round(s.y, 1), s.x))
        if any(s.x < gutter_left and s.right > gutter_right for s in row):
            return None
        if r_spans:
            r_text = " ".join(s.text for s in r_spans)
            r_min_y = min(s.y for s in r_spans)
            r_max_y = max(s.y for s in r_spans)
            if prev_right_y is None or (r_min_y - prev_right_y) >= 11.0:
                right_blocks.append([])
            right_blocks[-1].append((r_min_y, r_text))
            prev_right_y = r_max_y
        if l_spans:
            left_labels.append((min(s.y for s in l_spans), " ".join(s.text for s in l_spans)))
    if len(right_blocks) < 2 or not left_labels:
        return None
    # Group consecutive left-column stub lines belonging to the same vertical block.
    matched_rows: list[tuple[TableCell, ...]] = []
    for block in right_blocks:
        y_min, y_max = block[0][0], block[-1][0]
        stub_parts = [txt for ly, txt in left_labels if y_min - 5.0 <= ly <= y_max + 20.0]
        if not stub_parts:
            return None
        body_text = " ".join(txt for _, txt in block)
        matched_rows.append((TableCell(" ".join(stub_parts)), TableCell(body_text)))
    extraction_text = " ".join(s.text for row in rows for s in row)
    return SourceTable(
        (header[0].text, header[1].text),
        tuple(matched_rows),
        extraction_text=extraction_text,
    )


def table_above_caption(layout: PageLayout | None, bbox) -> SourceTable | None:
    """Read a grid bounded by its following caption and a gap above the header."""
    if layout is None or bbox is None or len(bbox) != 4 or not text_rows_in_box(layout, bbox):
        return None
    # Preserve full-row recovery for tables wider than their caption; fall back to
    # caption-column scoping + center alignment, dense numeric columns, and 2-col multiline text tables.
    return (
        _table_above_caption_pass(layout, bbox, scope_to_caption=False, allow_center=False)
        or _table_above_caption_pass(layout, bbox, scope_to_caption=True, allow_center=True)
        or _dense_aligned_table_above_caption(layout, bbox)
        or _multiline_text_table_above_caption(layout, bbox)
    )
