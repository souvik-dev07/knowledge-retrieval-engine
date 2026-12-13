"""Recover numbered PDF displays as positioned glyphs, with no inferred notation."""

import re
from statistics import median

from phase1.repair.structure.math_layout import recover_fraction

_NUMBER = re.compile(r"\(([A-Z]?[0-9]+(?:\.[0-9]+)*)\)")


def _box(spans, height):
    return [min(span.x for span in spans), height - max(span.y + span.height for span in spans),
            max(span.right for span in spans), height - min(span.y for span in spans)]


_DISPLAY_OPERATOR = re.compile(r"[=+−×÷∑∏∫√≤≥≈∝]|[<>](?=\s*\d)")


def _math_core(spans):
    text = " ".join(span.text for span in spans)
    return (_DISPLAY_OPERATOR.search(text) and all(len(span.text.split()) <= 7 for span in spans)
            and ("=" in text or sum(c in text for c in "()[]{}|") >= 2
                 or any(c in text for c in "∑∏∫√≤≥")))


def _display_rows(layout):
    for row_index, row in enumerate(layout.rows):
        for index, label in enumerate(row):
            number = _NUMBER.fullmatch(label.text)
            if not number:
                continue
            if index:
                preceding = row[:index]
            elif row_index and len(row) == 1:
                preceding = layout.rows[row_index - 1]
                if _NUMBER.fullmatch(preceding[-1].text) or label.y - max(s.y for s in preceding) > 2 * label.height:
                    continue
            else:
                continue
            last = preceding[-1]
            if label.x - last.right < label.height:
                continue
            core = [last]
            for span in reversed(preceding[:-1]):
                if core[0].x - span.right > 2.5 * label.height:
                    break
                core.insert(0, span)
            if not _math_core(core):
                continue
            left, _, right, _ = _box(core, layout.height)
            nearby = []
            for surrounding in layout.rows:
                if surrounding is row or any(span in core or _NUMBER.fullmatch(span.text) for span in surrounding):
                    continue
                if all(left-7 <= span.x and span.right <= right+4
                       and abs(span.y-label.y) <= 2.6*label.height
                       and len(span.text.split()) <= 3 for span in surrounding):
                    # A radical-only line belongs to the formula below its bar.
                    if all(span.text == "√" for span in surrounding) and surrounding[0].y > label.y:
                        continue
                    if not any(len(span.text) >= 12 and span.text.replace(" ", "").isalpha()
                               for span in surrounding):
                        nearby.extend(surrounding)
            yield number[1], label, core + nearby


def _render(spans, left):
    lines = []
    step = max(2.0, median(span.height for span in spans) / 2)
    for span in sorted(spans, key=lambda item: (item.y, item.x)):
        if not lines or span.y - lines[-1][0] > 2:
            lines.append((span.y, [span]))
        else:
            lines[-1][1].append(span)
    rows = []
    for _, row in lines:
        text = ""
        for span in sorted(row, key=lambda item: item.x):
            text += " " * max(0, round((span.x - left) / step) - len(text)) + span.text
        rows.append(text.rstrip())
    return "\n".join(rows)


def recover_numbered_displays(blocks, page_layout):
    by_page = {}
    for index, block in enumerate(blocks):
        if block.get("page") is not None and block.get("bbox"):
            by_page.setdefault(block["page"], []).append((index, block))
    existing = {str(block["id"]): block for block in blocks}
    insertions = {}
    for page, rows in by_page.items():
        if (layout := page_layout(page)) is None:
            continue
        for label, tag, spans in _display_rows(layout):
            ident = f"display-{page}-{label}-{round(tag.y * 100)}"
            recovered = recover_fraction(layout, tag, spans)
            bbox = _box([*spans, tag], layout.height)
            v_tol = max(12.0, 1.5 * tag.height)
            contained = [
                (index, block) for index, block in rows
                if block["type"] in {"paragraph", "text block", "formula", "equation"}
                and (box := block["bbox"])
                and bbox[0] - 5 <= box[0] and box[2] <= bbox[2] + 5
                and bbox[1] - v_tol <= box[1] and box[3] <= bbox[3] + v_tol
            ]
            if ident in existing:
                if recovered and not existing[ident].get("evidence_origin"):
                    existing[ident].update(content=recovered, formula_provenance="source_vector_fraction")
                    if existing[ident].get("reason") == "formula_structure_unverified":
                        existing[ident].pop("reason")
                for _, block in contained:
                    if (
                        str(block["id"]) != ident
                        and block["type"] in {"paragraph", "text block"}
                        and not block.get("exclusion_reason")
                    ):
                        block["exclusion_reason"] = "source_display_component"
                        block["formula_id"] = ident
                continue
            if any(
                block["type"] in {"formula", "equation"} and block.get("content") and not block.get("damaged")
                and not block.get("structural_unresolved_reason")
                for _, block in contained
            ):
                continue
            for _, block in contained:
                block["exclusion_reason"] = "source_display_component"
                block["formula_id"] = ident
            anchor = contained[0][0] if contained else next(
                (index for index, block in rows if block["bbox"][3] < bbox[1]
                 and block["bbox"][0] < tag.x), rows[-1][0] + 1,
            )
            insertions.setdefault(anchor, []).append({
                "id": ident, "type": "formula", "page": page, "bbox": bbox, "label": label,
                "content": recovered or _render(spans, bbox[0]),
                "formula_provenance": "source_vector_fraction" if recovered else "source_positioned_glyphs",
                "locator": {"page": page, "bbox": bbox},
                "source_block_ids": [block["id"] for _, block in contained],
                "source_fragments": [{"text": span.text, "bbox": _box([span], layout.height)}
                                     for span in [*spans, tag]],
            })
    result = []
    for index, block in enumerate(blocks):
        result.extend(insertions.get(index, ()))
        result.append(block)
    result.extend(insertions.get(len(blocks), ()))
    return result
