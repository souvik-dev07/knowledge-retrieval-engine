"""Read source PDF text positions for independent table and formula evidence."""

import re
import subprocess
from dataclasses import dataclass
from html import escape
from pathlib import Path
from xml.etree import ElementTree


@dataclass(frozen=True, slots=True)
class SourceText:
    text: str
    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> float:
        return self.x + self.width / 2

    @property
    def right(self) -> float:
        return self.x + self.width


@dataclass(frozen=True, slots=True)
class PageLayout:
    height: float
    rows: tuple[tuple[SourceText, ...], ...]
    horizontal_rules: tuple[tuple[float, float, float], ...] = ()
    math_rules: tuple[tuple[float, float, float], ...] = ()
    proof_strokes: tuple[tuple[float, float, float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class TableCell:
    text: str
    colspan: int = 1
    rowspan: int = 1
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class SourceTable:
    headers: tuple[str, ...]
    rows: tuple[tuple[TableCell, ...], ...]

    extraction_text: str | None = None
    header_rows: tuple[tuple[TableCell, ...], ...] = ()
    bbox: tuple[float, float, float, float] | None = None
    caption: str | None = None
    context_labels: tuple[str, ...] = ()

    def matches_extraction(self, text: str) -> bool:
        """Require the entire extracted span to agree with the positioned source grid."""
        if self.extraction_text is None:
            return False
        return table_extraction_glyphs(text) == table_extraction_glyphs(self.extraction_text)

    def markdown(self) -> str:
        if not self.header_rows and all(cell.colspan == cell.rowspan == 1 for row in self.rows for cell in row):
            rows = [self.headers, ("---",) * len(self.headers)]
            rows.extend(tuple(cell.text for cell in row) for row in self.rows)
            return "\n".join("| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in rows)
        def html_rows(rows, tag):
            def render_cell(cell):
                spans = "".join(f' {attr}="{size}"' for attr, size in (
                    ("colspan", cell.colspan), ("rowspan", cell.rowspan),
                ) if size > 1)
                return f"<{tag}{spans}>{escape(cell.text)}</{tag}>"
            return "\n".join("<tr>" + "".join(map(render_cell, row)) + "</tr>" for row in rows)

        header = html_rows(self.header_rows or (tuple(map(TableCell, self.headers)),), "th")
        return f"<table>\n<thead>{header}</thead>\n<tbody>\n" + html_rows(self.rows, "td") + "\n</tbody>\n</table>"


_TABLE_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})


def table_extraction_glyphs(text: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"(?m)^[-*+] +", "", text).translate(_TABLE_LIGATURES))


def read_page_layout(path: Path, page: int) -> PageLayout | None:
    """Use Poppler positions at source scale, independent of ODL and model output."""
    try:
        reply = subprocess.run(
            ["pdftohtml", "-xml", "-noroundcoord", "-i", "-stdout", "-zoom", "1",
             "-f", str(page), "-l", str(page), str(path.resolve())],
            capture_output=True, check=True, timeout=15,
        )
        xml_page = ElementTree.fromstring(reply.stdout).find("page")
        if xml_page is None:
            return None
        spans = [
            SourceText("".join(node.itertext()).strip(), float(node.attrib["left"]),
                       float(node.attrib["top"]), float(node.attrib["width"]), float(node.attrib["height"]))
            for node in xml_page.findall("text")
        ]
        height = float(xml_page.attrib["height"])
    except (OSError, subprocess.SubprocessError, ElementTree.ParseError, KeyError, ValueError):
        return None
    rows: list[list[SourceText]] = []
    last_center = -float("inf")
    for span in sorted((span for span in spans if span.text), key=lambda span: span.y + span.height / 2):
        vertical = span.y + span.height / 2
        if vertical - last_center > 5:
            rows.append([])
        rows[-1].append(span)
        last_center = vertical
    return PageLayout(height, tuple(tuple(sorted(row, key=lambda span: span.x)) for row in rows))


def text_rows_in_box(
    layout: PageLayout | None, bbox: tuple[float, ...] | list[float] | None,
) -> tuple[tuple[SourceText, ...], ...]:
    if layout is None or bbox is None or len(bbox) != 4:
        return ()
    left, bottom, right, top = bbox
    return tuple(
        spans for row in layout.rows
        if (spans := tuple(
            span for span in row
            if left - 2 <= span.x and span.right <= right + 2
            and layout.height - top - 2 <= span.y + span.height / 2 <= layout.height - bottom + 2
        ))
    )


def heading_prefix(layout: PageLayout | None, bbox: tuple[float, ...] | list[float] | None, text: str,
                   *, require_size_change: bool = False) -> str | None:
    rows = text_rows_in_box(layout, bbox)
    if len(rows) < 2:
        return None
    if require_size_change and min(span.height for span in rows[0]) < 1.2 * max(
        span.height for row in rows[1:] for span in row
    ):
        return None
    row_text = [" ".join(span.text for span in row) for row in rows]
    return row_text[0] if " ".join(" ".join(row_text).split()) == " ".join(text.split()) else None
