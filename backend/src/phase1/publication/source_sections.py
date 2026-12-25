"""Restore section hierarchy where native text agrees with positioned headings."""

import re
import unicodedata

from phase1.repair.structure.layout import text_rows_in_box

_APPENDIX = re.compile(r"^(?:[A-Z]\s+APPENDIX(?:\s|$)|APPENDIX(?:\s+[A-Z][.:]|ES\b|$))", re.I)
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)\.?\s+(.+)$")
_REFERENCE_SECTION = re.compile(r"^(?:references|bibliography)$", re.I)
_CAPTION_DEMOTE = re.compile(
    r"^(?:(?:fig(?:ure|\.)|table|chart)\s+(?:[A-Z]?\d+|[A-Z]\s*[.:])|(?:source|note|notes)\s*:)",
    re.I,
)
_VALUE_DEMOTE = re.compile(r"^[+\-−]?\d+(?:\.\d+)?%?(?:\s*[–-]\s*[+\-−]?\d+(?:\.\d+)?%?)?$")
_BOX_TITLE = re.compile(r"^box\s+(?:\d+(?:\.\d+)*|[A-Z])\s*[.:]\s+\S", re.I)


def _panel_heading(block, parent, blocks_by_id, layout):
    if (not parent or parent.get("page") != block.get("page") or not parent.get("bbox")
            or block["id"] not in parent.get("child_ids", ())):
        return False
    left, bottom, right, top = parent["bbox"]
    x0, y0, x1, y1 = block["bbox"]
    if not (left <= x0 < x1 <= right and bottom <= y0 < y1 <= top):
        return False
    if parent["type"] in {"aside", "sidebar", "figure", "image", "table"}:
        return True
    if _BOX_TITLE.match(unicodedata.normalize("NFKC", block["content"].strip())):
        return True
    for ident in parent.get("child_ids", ()):
        title = blocks_by_id.get(ident, {})
        content, box = title.get("content"), title.get("bbox")
        if not content or not box or title.get("page") != block.get("page") or box[1] < y1:
            continue
        if (left <= box[0] <= box[2] <= right and box[3] <= top
                and _BOX_TITLE.match(unicodedata.normalize("NFKC", content.strip()))
                and _glyphs(content) == _glyphs("".join(
                    span.text for row in text_rows_in_box(layout, box) for span in row
                ))):
            return True
    return False


def _glyphs(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()


def _is_heading_row(row):
    letters = [char for span in row for char in span.text if char.isalpha()]
    return bool(letters) and sum(char.isupper() for char in letters) >= .85 * len(letters)


def _prefix_length(text, source):
    count = 0
    for offset, char in enumerate(text, 1):
        if not char.isspace():
            count += len(char.casefold())
        if count == len(source):
            return offset if _glyphs(text[:offset]) == source and (offset == len(text) or text[offset].isspace()) else None
    return None


def restore_source_sections(blocks, page_layout):
    result = []
    blocks_by_id = {block["id"]: block for block in blocks}
    for block in blocks:
        result.append(block)
        if (block["type"] not in {"heading", "paragraph", "text block", "list item"} or not block.get("bbox")
                or not (content := block.get("content")) or block.get("exclusion_reason")):
            continue
        text = content.strip()
        appendix = _APPENDIX.match(text) or _REFERENCE_SECTION.fullmatch(text)
        numbered = _NUMBERED.fullmatch(" ".join(text.split()))
        if block["type"] == "heading" and isinstance(block.get("level"), str) and block.get("bbox"):
            layout = page_layout(block.get("page"))
            rows = text_rows_in_box(layout, block["bbox"])
            if layout is not None and rows and _glyphs(text) == _glyphs(
                "".join(span.text for row in rows for span in row)
            ):
                nfkc_text = unicodedata.normalize("NFKC", text)
                if _CAPTION_DEMOTE.match(nfkc_text):
                    updated = {k: v for k, v in block.items() if k != "level"}
                    updated.update(type="caption", heading_provenance="source_demoted_caption")
                    result[-1] = updated
                    continue
                if _VALUE_DEMOTE.fullmatch(nfkc_text):
                    updated = {k: v for k, v in block.items() if k != "level"}
                    updated.update(type="paragraph", heading_provenance="source_demoted_value")
                    result[-1] = updated
                    continue
                if _panel_heading(block, blocks_by_id.get(block.get("parent_id")), blocks_by_id, layout):
                    updated = {k: v for k, v in block.items() if k != "level"}
                    updated.update(
                        type="paragraph",
                        structural_role="panel_heading",
                        heading_provenance="source_local_panel_title",
                    )
                    result[-1] = updated
                    continue
        if block["type"] == "heading" and not _APPENDIX.match(text):
            continue
        if not appendix and not numbered:
            continue
        layout = page_layout(block.get("page"))
        rows = text_rows_in_box(layout, block["bbox"])
        if not rows or layout is None:
            continue
        is_subsection_list = (
            block["type"] == "list item"
            and numbered is not None
            and "." in numbered[1]
            and len(rows) == 1
            and not text.endswith(".")
            and _glyphs(text) == _glyphs("".join(span.text for span in rows[0]))
        )
        if numbered and not appendix and not is_subsection_list and not _is_heading_row(rows[0]):
            continue
        if block["type"] == "heading":
            if _glyphs(text) == _glyphs("".join(span.text for row in rows for span in row)):
                result[-1] = {**block, "level": 2, "heading_provenance": "source_positioned_text"}
            continue
        selected = [rows[0]]
        for row in rows[1:]:
            if not _is_heading_row(row):
                break
            selected.append(row)
        glyphs = _glyphs("".join(span.text for row in selected for span in row))
        limit = _prefix_length(text, glyphs)
        if limit is None:
            continue
        title, body = text[:limit], text[limit:].strip()
        remainder = rows[len(selected):]
        if body and _glyphs(body) != _glyphs("".join(span.text for row in remainder for span in row)):
            continue
        level = 2 if appendix else min(6, 2 + numbered[1].count("."))
        header_spans=[span for row in selected for span in row]
        result[-1] = {
            **block, "type": "heading", "level": level, "content": title,
            "heading_provenance": "source_positioned_text",
            "bbox": [min(span.x for span in header_spans),layout.height-max(span.y+span.height for span in header_spans),
                     max(span.right for span in header_spans),layout.height-min(span.y for span in header_spans)],
        }
        if body:
            spans = [span for row in remainder for span in row]
            result.append({
                **block, "id": f"section-body-{block['id']}", "type": "paragraph", "content": body,
                "bbox": [min(span.x for span in spans), layout.height - max(span.y + span.height for span in spans),
                         max(span.right for span in spans), layout.height - min(span.y for span in spans)],
                "source_block_ids": [block["id"]],
            })
    return result
