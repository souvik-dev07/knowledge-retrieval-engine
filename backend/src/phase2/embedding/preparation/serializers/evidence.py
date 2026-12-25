"""Deterministic text representations of canonical typed evidence."""

import json
import re

FIGURES = {"figure", "image", "picture"}
FORMULAS = {"formula", "equation"}
CODE = {"code", "code block", "algorithm"}
DATASETS = {"csv", "xls", "xlsx", "xlsm"}
_NUMBER = r"(?:[a-z]\.?)?\d+(?:\.\d+)*[a-z]?"
_REFERENCE = re.compile(rf"\b(table|fig(?:ure)?\.?|eq(?:uation)?\.?)\s*\(?\s*({_NUMBER})\b", re.I)


def references(text):
    for kind, number in _REFERENCE.findall(text):
        yield ("figure" if kind.lower().startswith("fig") else
               "equation" if kind.lower().startswith("eq") else "table", number.lower())


def reference_labels(block, caption):
    kind = block["type"]
    expected = "equation" if kind in FORMULAS else "figure" if kind in FIGURES else kind
    label = block.get("label")
    if expected == "equation" and not label:
        match = re.search(r"\\tag\{([^}]+)\}", block.get("content") or "")
        label = match[1] if match else None
    if isinstance(label, str) and re.fullmatch(rf"\(?{_NUMBER}\)?", label, re.I):
        yield expected, label.strip("()").lower()
    first = _REFERENCE.match(caption.lstrip()) if isinstance(caption, str) else None
    if first:
        yield from (ref for ref in references(first[0]) if ref[0] == expected)


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _table_row(row):
    cells = row.get("cells") if isinstance(row, dict) else row
    if not isinstance(cells, (list, tuple)):
        return row
    result = []
    for cell in cells:
        if not isinstance(cell, dict):
            result.append(cell)
            continue
        entry = {name: cell[name] for name in ("rowspan", "colspan") if name in cell}
        text = cell.get("text", cell.get("content"))
        if text is None:
            children = cell.get("kids", ())
            text = "\n".join(str(child.get("content", child.get("text", ""))) for child in children
                             if isinstance(child, dict))
        result.append({"text": text, **entry})
    return result


def _table_row_unit(block, index, row):
    cells = _table_row(row)
    unit = f"Row {index}: {compact(cells)}"
    if (block.get("native_grid_proof") == "physical_cells_and_span_occupancy"
            and block.get("grid_verified") is True and isinstance(row, dict)
            and row.get("physical_row_provenance") == "unique_page_glyphs_and_verified_cells"
            and isinstance(raw := row.get("physical_row_text"), str)
            and isinstance(cells, list) and all(isinstance(c, dict) and isinstance(c.get("text"), str) for c in cells)):
        offsets = row.get("physical_row_offsets")
        if (isinstance(offsets, list) and len(offsets) == 2
                and all(type(i) is int for i in offsets) and offsets[0] >= 0
                and offsets[1] - offsets[0] == len(raw)
                and "".join(raw.split()) == "".join("".join(c["text"].split()) for c in cells)):
            unit += "\tSource row: " + " ".join(raw.split())
    return unit


def typed_content(block, filename, caption):
    """Return type, repeated context, source units, and an optional exclusion reason."""
    kind = block["type"]
    content = block.get("content")
    suffix = filename.rsplit(".", 1)[-1].lower()
    if kind == "table" and suffix in DATASETS:
        scope = f"Sheet: {block['sheet_name']}" if block.get("sheet_name") else "Dataset schema"
        headers = block.get("headers") or []
        if not any(str(header).strip() for header in headers):
            return "dataset_schema", [], [], "dataset_headers_missing"
        navigation = [scope, f"Data rows: {block['row_count']}"] if "row_count" in block else [scope]
        columns = [f"Column {i}: {compact(header)}" for i, header in enumerate(headers, 1)]
        return "dataset_schema", navigation, columns, None
    if kind == "table":
        verified = block.get("grid_verified") is True or (
            block.get("table_provenance") in (None, "native", "source_layout") and "rows" in block
            and block.get("grid_verified") is not False
        )
        if not verified:
            return kind, [], [], "table_grid_unverified"
        context = [caption] if caption else []
        labels=block.get("table_context") if block.get("grid_verified") and block.get("table_provenance")=="source_positions" else None
        if isinstance(labels,list) and all(isinstance(v,str) and v.strip() for v in labels):
            context.extend(f"Source header context: {label}" for label in labels)
        headers = ([_table_row(row) for row in block["header_rows"]] if block.get("header_rows")
                   else _table_row(block.get("headers")))
        if headers:
            context.append(f"Headers: {compact(headers)}")
        return kind, context, [_table_row_unit(block,i,row) for i, row in enumerate(block.get("rows") or [], 1)], None
    if kind in FIGURES:
        labels = block.get("source_labels") if block.get("figure_provenance") == "source_layout" else None
        units = []
        if block.get("description") and block.get("description_provenance") == "source_transcription":
            units.append(f"Visual description: {block['description']}")
        if block.get("alt_text"):
            units.append(f"Source alt text: {block['alt_text']}")
        if labels:
            units.append(f"Verified source labels: {compact(labels)}")
        if not units:
            return "figure", [], [], "figure_description_or_verified_labels_missing"
        return "figure", [caption] if isinstance(caption, str) and caption else [], units, None
    if kind in FORMULAS:
        context = [caption] if caption else []
        return "formula", context, [content] if content else [], None
    if kind in CODE:
        code = block.get("pseudocode") if kind == "algorithm" else content
        return "code", [content] if kind == "algorithm" and content else [], code.splitlines(keepends=True) if code else [], None
    if kind == "caption" and content:
        return "caption", [], [content], None
    return kind, [], [], "standalone_caption" if kind == "caption" else "unsupported_evidence_type"
