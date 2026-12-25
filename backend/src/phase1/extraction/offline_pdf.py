"""Recover the local PDF text layer with explicit, partial layout coverage."""

import re
import subprocess
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

from phase1.publication.identity import publication_version
from phase1.extraction.offline_prose import merge_prose_fragments
from phase1.repair.structure.layout import read_page_layout, text_rows_in_box

_NS = {"pdf": "http://www.w3.org/1999/xhtml"}
_PROSE = re.compile(r"[^\W\d_]{3,}")
_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.? +[A-Z][^.!?\n]{2,85}$")
_CAPTION = re.compile(r"^\s*(?:fig(?:ure)?\.?|table)\s+[A-Z]?\d[\w.]*\s*[:.]", re.IGNORECASE)
_LINK_LINE = re.compile(r"^(?:[A-Za-z][A-Za-z ]{0,30}:\s*)?https?://\S+$", re.I)
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _continuous_prose(lines):
    return (
        bool(lines) and not _CAPTION.match(lines[0])
        and all(len(_PROSE.findall(line)) >= 5 for line in lines[:-1])
        and sum(len(_PROSE.findall(line)) for line in lines) >= 8
        and bool(re.search(r"""[.!?]["'”’)\]]*(?:\s*(?:\[[^\]\n]{1,80}\]|:\d+(?:[-–]\d+)*))*\s*$""", lines[-1]))
        and all("\ufffd" not in line for line in lines)
    )


def _bbox(element, height):
    return [
        round(float(element.attrib["xMin"]), 3), round(height - float(element.attrib["yMax"]), 3),
        round(float(element.attrib["xMax"]), 3), round(height - float(element.attrib["yMin"]), 3),
    ]


def _paragraphs(page, number):
    height = float(page.attrib["height"])
    for flow_index, flow in enumerate(page.findall("pdf:flow", _NS), 1):
        for block_index, source in enumerate(flow.findall("pdf:block", _NS), 1):
            positioned = [
                (" ".join(word.text or "" for word in line.findall("pdf:word", _NS)).strip(), line)
                for line in source.findall("pdf:line", _NS)
            ]
            positioned = [(text, element) for text, element in positioned if text]
            lines = [text for text, _ in positioned]
            if not lines:
                continue
            block = {
                "id": f"local-{number}-{flow_index}-{block_index}", "page": number, "type": "paragraph",
                "content": "\n".join(lines), "bbox": _bbox(source, height),
                "locator": {"page": number, "flow": flow_index, "block": block_index},
                "text_provenance": "pdf_text_layer",
                "source_line_fragments": [{"text": text, "bbox": _bbox(element, height),
                                           "line": i} for i, (text, element) in enumerate(positioned, 1)],
            }
            # Poppler may combine a complete paragraph with trailing standalone
            # resource links. Separate their source boxes instead of declaring
            # the whole paragraph unresolved or accepting links as prose.
            split = len(lines)
            while split and _LINK_LINE.fullmatch(lines[split - 1]):
                split -= 1
            if 0 < split < len(lines) and _continuous_prose(lines[:split]):
                for start, end, suffix in ((0, split, ""), (split, len(lines), "-links")):
                    boxes = [_bbox(element, height) for _, element in positioned[start:end]]
                    part = {**block, "id": block["id"] + suffix, "content": "\n".join(lines[start:end]),
                            "bbox": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                     max(b[2] for b in boxes), max(b[3] for b in boxes)],
                            "locator": {**block["locator"], "line_start": start + 1, "line_end": end},
                            "source_line_fragments": block["source_line_fragments"][start:end]}
                    if suffix:
                        part["structural_unresolved_reason"] = "offline_text_requires_layout_review"
                    yield part
                continue
            if not _continuous_prose(lines):
                block["structural_unresolved_reason"] = "offline_text_requires_layout_review"
            yield block



def _column_order(blocks, page_width):
    """Keep Poppler order unless two nonoverlapping body columns share a vertical band."""
    midpoint = page_width / 2
    left = [b for b in blocks if b["bbox"][2] <= midpoint]
    right = [b for b in blocks if b["bbox"][0] >= midpoint]
    wide = [[b for b in side if b["bbox"][2] - b["bbox"][0] >= page_width * .28
             and b["bbox"][3] - b["bbox"][1] >= 18] for side in (left, right)]
    if not all(len(side) >= 2 for side in wide):
        return blocks
    if min(b["bbox"][0] for b in wide[1]) - max(b["bbox"][2] for b in wide[0]) < 8:
        return blocks
    top = min(max(b["bbox"][3] for b in side) for side in wide)
    bottom = max(min(b["bbox"][1] for b in side) for side in wide)
    if top - bottom < 30:
        return blocks
    # Include short headings but leave titles, marginalia and running footers in place.
    left_edge = min(b["bbox"][0] for b in wide[0])
    right_edge = max(b["bbox"][2] for b in wide[1])
    sides = [[b for b in side if b["bbox"][3] >= bottom and b["bbox"][1] <= top + 20
              and left_edge - 2 <= b["bbox"][0] < b["bbox"][2] <= right_edge + 2]
             for side in (left, right)]
    members = {b["id"] for side in sides for b in side}
    if any(b["id"] not in members and b["bbox"][0] < midpoint < b["bbox"][2]
           and b["bbox"][3] > bottom and b["bbox"][1] < top for b in blocks):
        return blocks
    ordered = iter(b for side in sides for b in sorted(side, key=lambda b: -b["bbox"][3]))
    return [next(ordered) if b["id"] in members else b for b in blocks]


def _promote_headings(blocks, pdf, number):
    layout = read_page_layout(pdf, number)
    if layout is None or not layout.rows:
        return
    all_heights = [span.height for row in layout.rows for span in row if span.height > 0]
    if not all_heights:
        return
    page_median = median(all_heights)
    prose_boxes = [block["bbox"] for block in blocks if not block.get("structural_unresolved_reason")]

    # Numbered headings directly above body blocks
    candidates = [(heading, body, match) for heading, body in pairwise(blocks)
                  if (match := _HEADING.fullmatch(heading["content"]))
                  and abs(heading["bbox"][0] - body["bbox"][0]) <= 3
                  and 0 < heading["bbox"][1] - body["bbox"][3] < 30
                  and len(body["content"].split()) >= 12]
    for heading, body, match in candidates:
        rows = text_rows_in_box(layout, heading["bbox"])
        body_rows = text_rows_in_box(layout, body["bbox"])
        if (len(rows) == 1 and " ".join(span.text for span in rows[0]) == heading["content"]
                and body_rows and min(span.height for span in rows[0])
                >= 1.15 * max(span.height for span in body_rows[0])):
            heading.update(type="heading", level=min(6, 2 + match[1].count(".")),
                           heading_provenance="source_positioned_text")
            heading.pop("structural_unresolved_reason", None)

    # Typography alone also identifies legends and diagram labels.
    for block in blocks:
        if block.get("type") == "heading":
            continue
        text = " ".join(block["content"].split())
        words = text.split()
        if not (1 <= len(words) <= 14) or _CAPTION.match(text):
            continue
        if re.search(r"[.!?]\s*$", text) or sum(ch.isalpha() for ch in text) < 3:
            continue
        left, bottom, right, top = block["bbox"]
        if right - left <= top - bottom:
            continue
        rows = text_rows_in_box(layout, block["bbox"])
        if not rows or len(rows) > 2:
            continue
        min_h = min(span.height for row in rows for span in row)
        # A leading title can be separated from prose by author and affiliation lines.
        leading_title = block is blocks[0] and top >= 0.8 * layout.height and min_h >= 1.4 * page_median
        max_gap = 0.2 * layout.height if leading_title else 40
        if not any(
            0 <= bottom - body_top <= max_gap and body_left - 4 <= left <= body_right
            and min(right, body_right) - left >= (right - left) / 2
            for body_left, _, body_right, body_top in prose_boxes
        ):
            continue
        if min_h >= 1.15 * page_median:
            match = _HEADING.fullmatch(text)
            level = min(6, 2 + match[1].count(".")) if match else (1 if min_h >= 1.4 * page_median else 2)
            block.update(type="heading", level=level, heading_provenance="source_positioned_text")
            block.pop("structural_unresolved_reason", None)


def extract_positioned_pdf(pdf: Path):
    """Extract positioned text locally. OCR, graphics and grid fidelity remain unqualified."""
    source_hash = sha256(pdf.read_bytes()).hexdigest()
    extraction = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", "-bbox-layout", str(pdf.resolve()), "-"],
        capture_output=True, check=True, timeout=120,
    )
    xml = _INVALID_XML.sub("\ufffd", extraction.stdout.decode("utf-8", errors="replace"))
    root = ElementTree.fromstring(xml)
    pages = root.findall("pdf:body/pdf:doc/pdf:page", _NS)
    if not pages:
        raise ValueError("Offline extraction returned no physical pages")

    blocks = []
    issues = [{"kind": "extraction", "reason": "offline_visual_layout_unverified"}]
    for number, page in enumerate(pages, 1):
        extracted = list(_paragraphs(page, number))
        page_blocks = _column_order(extracted, float(page.attrib["width"]))
        page_blocks = merge_prose_fragments(page_blocks, _continuous_prose)
        if page_blocks:
            _promote_headings(page_blocks, pdf, number)
        if not page_blocks:
            issues.append({"kind": "missing_page", "page": number, "reason": "offline_pdf_text_layer_missing"})
        blocks.extend(page_blocks)
    markdown = "\n\n".join(block["content"] for block in blocks) + "\n" if blocks else ""
    document_id = f"pdf-{source_hash[:24]}"
    for block in blocks:
        block["source_version"] = source_hash
    version = publication_version(document_id, source_hash, markdown, blocks, {})
    for block in blocks:
        block["published_version"] = version
    return markdown, {
        "publication_schema": 2, "filename": pdf.name, "document_id": document_id,
        "source_version": source_hash, "source_sha256": source_hash, "published_version": version,
        "blocks": blocks, "source_pages": list(range(1, len(pages) + 1)), "figures": {},
        "unresolved": issues, "document_status": "PARTIAL" if blocks else "FAILED",
        "extraction_provenance": "poppler_pdftotext_bbox_layout",
    }
