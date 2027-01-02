"""Bounded, security-hardened stdlib zipfile/XML reader for supported .xlsx workbooks."""

from __future__ import annotations

import hashlib
import io
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .structured import (
    ColumnType,
    DatasetDescriptor,
    StructuredDataError,
    StructuredRecord,
    TabularDataset,
    build_column_descriptors,
    build_representative_sample_rows,
    classify_cell_text,
)

__all__ = [
    "ingest_xlsx_workbook",
]

_CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")
_UNSAFE_XML_DECL_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_NS_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_NS_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_BUILTIN_DATE_NUMFMTS = frozenset({14, 15, 16, 17, 18, 19, 20, 21, 22, 45, 46, 47})


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx


def _parse_xml_safe(raw: bytes, *, max_depth: int = 64, label: str = "xml") -> ET.Element:
    """Reject DTD/entity expansion and enforce max XML element nesting depth."""
    if _UNSAFE_XML_DECL_RE.search(raw):
        raise StructuredDataError(f"Unsafe XML declaration (DOCTYPE/ENTITY) rejected in {label}.")
    depth = 0
    root: ET.Element | None = None
    try:
        for event, elem in ET.iterparse(io.BytesIO(raw), events=("start", "end")):
            if event == "start":
                depth += 1
                if depth > max_depth:
                    raise StructuredDataError(f"XML depth limit exceeded ({depth} > {max_depth}) in {label}.")
                if root is None:
                    root = elem
            else:
                depth -= 1
    except ET.ParseError as exc:
        raise StructuredDataError(f"Malformed XML in {label}: {exc}") from exc
    if root is None:
        raise StructuredDataError(f"Empty XML in {label}.")
    return root


def _validate_zip_path(name: str) -> None:
    if name.startswith("/") or name.startswith("\\") or "\\" in name:
        raise StructuredDataError(f"Unsafe archive member path rejected: {name!r}")
    parts = Path(name).parts
    if any(p == ".." for p in parts):
        raise StructuredDataError(f"Path traversal member rejected: {name!r}")


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_member_bytes: int,
    max_ratio: float,
) -> bytes:
    _validate_zip_path(info.filename)
    if info.file_size > max_member_bytes:
        raise StructuredDataError(f"Archive member {info.filename!r} exceeds inflated size limit ({info.file_size}).")
    comp = max(1, info.compress_size)
    if info.file_size > 4096 and (info.file_size / comp) > max_ratio:
        raise StructuredDataError(f"Archive member {info.filename!r} exceeds compression ratio limit.")
    data = zf.read(info.filename)
    if len(data) > max_member_bytes:
        raise StructuredDataError(f"Archive member {info.filename!r} decompressed past limit.")
    return data


def _excel_serial_to_iso(serial: float, *, date1904: bool) -> str | None:
    try:
        if date1904:
            base = date(1904, 1, 1)
            return (base + timedelta(days=int(serial))).isoformat()
        # 1900 date system includes the Lotus 1-2-3 fake 1900-02-29 at serial 60.
        days = int(serial)
        if days == 60:
            return None
        base = date(1899, 12, 30) if days > 60 else date(1899, 12, 31)
        return (base + timedelta(days=days)).isoformat()
    except (OverflowError, ValueError):
        return None


def _load_date_style_indices(styles_root: ET.Element | None) -> set[int]:
    if styles_root is None:
        return set()
    custom_date_fmts: set[int] = set()
    num_fmts = styles_root.find(f"{_NS_MAIN}numFmts")
    if num_fmts is not None:
        for nf in num_fmts.findall(f"{_NS_MAIN}numFmt"):
            code = nf.attrib.get("formatCode", "").lower()
            try:
                fid = int(nf.attrib.get("numFmtId", "-1"))
            except ValueError:
                continue
            if any(tok in code for tok in ("yy", "mm", "dd")) and "general" not in code:
                custom_date_fmts.add(fid)
    date_styles: set[int] = set()
    cell_xfs = styles_root.find(f"{_NS_MAIN}cellXfs")
    if cell_xfs is not None:
        for idx, xf in enumerate(cell_xfs.findall(f"{_NS_MAIN}xf")):
            try:
                fid = int(xf.attrib.get("numFmtId", "0"))
            except ValueError:
                continue
            if fid in _BUILTIN_DATE_NUMFMTS or fid in custom_date_fmts:
                date_styles.add(idx)
    return date_styles


def _load_shared_strings(zf: zipfile.ZipFile, info_map: dict[str, zipfile.ZipInfo], *, max_member_bytes: int, max_ratio: float) -> list[str]:
    if "xl/sharedStrings.xml" not in info_map:
        return []
    raw = _read_zip_member_bounded(zf, info_map["xl/sharedStrings.xml"], max_member_bytes=max_member_bytes, max_ratio=max_ratio)
    root = _parse_xml_safe(raw, label="xl/sharedStrings.xml")
    strings: list[str] = []
    for si in root.findall(f"{_NS_MAIN}si"):
        parts = [t.text or "" for t in si.iter(f"{_NS_MAIN}t")]
        strings.append("".join(parts))
    return strings


def _resolve_sheet_targets(zf: zipfile.ZipFile, info_map: dict[str, zipfile.ZipInfo], *, max_member_bytes: int, max_ratio: float) -> tuple[bool, list[tuple[str, str, str, bool]]]:
    if "xl/workbook.xml" not in info_map or "xl/_rels/workbook.xml.rels" not in info_map:
        raise StructuredDataError("Missing workbook.xml or workbook.xml.rels in XLSX archive.")
    wb_root = _parse_xml_safe(
        _read_zip_member_bounded(zf, info_map["xl/workbook.xml"], max_member_bytes=max_member_bytes, max_ratio=max_ratio),
        label="xl/workbook.xml",
    )
    rels_root = _parse_xml_safe(
        _read_zip_member_bounded(zf, info_map["xl/_rels/workbook.xml.rels"], max_member_bytes=max_member_bytes, max_ratio=max_ratio),
        label="xl/_rels/workbook.xml.rels",
    )
    wb_pr = wb_root.find(f"{_NS_MAIN}workbookPr")
    date1904 = bool(wb_pr is not None and wb_pr.attrib.get("date1904", "0") in {"1", "true"})
    rels_map: dict[str, str] = {}
    for rel in rels_root:
        rid = rel.attrib.get("Id")
        target = rel.attrib.get("Target", "")
        if rid and target:
            norm = target.lstrip("/")
            if not norm.startswith("xl/"):
                norm = f"xl/{norm}"
            _validate_zip_path(norm)
            rels_map[rid] = norm

    sheets: list[tuple[str, str, str, bool]] = []
    sheets_el = wb_root.find(f"{_NS_MAIN}sheets")
    if sheets_el is None:
        return date1904, []
    for sh in sheets_el.findall(f"{_NS_MAIN}sheet"):
        name = sh.attrib.get("name", "Sheet")
        sid = sh.attrib.get("sheetId", str(len(sheets) + 1))
        rid = sh.attrib.get(f"{_NS_REL}id", "")
        hidden = sh.attrib.get("state", "visible") != "visible"
        target = rels_map.get(rid, "")
        if target:
            sheets.append((f"s{int(sid):03d}" if sid.isdigit() else sid, name, target, hidden))
    return date1904, sheets


def ingest_xlsx_workbook(
    path: Path,
    *,
    workspace_id: str,
    source_id: str | None = None,
    source_version: str = "v1",
    header_policy: str = "first_row",
    max_file_bytes: int = 25 * 1024 * 1024,
    max_entries: int = 256,
    max_total_inflated_bytes: int = 50 * 1024 * 1024,
    max_member_bytes: int = 20 * 1024 * 1024,
    max_ratio: float = 100.0,
    max_rows_per_sheet: int = 100_000,
    max_seconds: float = 15.0,
) -> list[TabularDataset]:
    """Read supported .xlsx sheets securely via stdlib zipfile + XML with strict resource limits."""
    if not path.is_file():
        raise StructuredDataError(f"XLSX file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".xls", ".xlsb"}:
        raise StructuredDataError(f"unsupported_excel_format:{suffix}")
    fsize = path.stat().st_size
    if fsize > max_file_bytes:
        raise StructuredDataError(f"XLSX file exceeds byte bound ({fsize} > {max_file_bytes}).")
    raw_head = path.read_bytes()[:8]
    if raw_head.startswith(_OLE2_MAGIC):
        raise StructuredDataError("unsupported_encrypted_or_legacy_ole2_workbook")

    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    resolved_src = source_id or f"{path.stem}-{content_hash[:12]}"
    deadline = time.monotonic() + max_seconds

    try:
        zf = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        raise StructuredDataError(f"Malformed XLSX archive: {exc}") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise StructuredDataError(f"Archive entry count exceeded ({len(infos)} > {max_entries}).")
        total_inflated = sum(i.file_size for i in infos)
        if total_inflated > max_total_inflated_bytes:
            raise StructuredDataError(f"Archive total inflated size exceeded ({total_inflated} > {max_total_inflated_bytes}).")

        info_map: dict[str, zipfile.ZipInfo] = {}
        unsupported: list[str] = []
        for info in infos:
            _validate_zip_path(info.filename)
            low = info.filename.lower()
            if "vbaproject" in low or low.endswith(".bin") and "macro" in low:
                unsupported.append("macros_not_executed")
            if "externallinks/" in low:
                unsupported.append("external_links_present")
            if "encryptioninfo" in low:
                raise StructuredDataError("encrypted_workbook_unsupported")
            info_map[info.filename] = info

        shared = _load_shared_strings(zf, info_map, max_member_bytes=max_member_bytes, max_ratio=max_ratio)
        styles_root = None
        if "xl/styles.xml" in info_map:
            styles_root = _parse_xml_safe(
                _read_zip_member_bounded(zf, info_map["xl/styles.xml"], max_member_bytes=max_member_bytes, max_ratio=max_ratio),
                label="xl/styles.xml",
            )
        date_styles = _load_date_style_indices(styles_root)
        date1904, sheet_entries = _resolve_sheet_targets(zf, info_map, max_member_bytes=max_member_bytes, max_ratio=max_ratio)

        datasets: list[TabularDataset] = []
        for sheet_id, sheet_name, target, hidden in sheet_entries:
            if time.monotonic() >= deadline:
                raise StructuredDataError("XLSX parse deadline exceeded.")
            if target not in info_map:
                datasets.append(
                    TabularDataset(
                        descriptor=DatasetDescriptor(
                            workspace_id=workspace_id, source_id=resolved_src, source_version=source_version,
                            content_hash=content_hash, dataset_id=resolved_src, source_format="xlsx",
                            sheet_id=sheet_id, sheet_name=sheet_name, schema_version="kre-tabular-v1",
                            header_policy=header_policy, formula_provenance="missing_sheet_xml",
                            row_count=0, examined_rows=0, rejected_row_count=0, columns=(),
                            hidden=hidden, incomplete=True, unsupported_features=tuple(sorted(set(unsupported + ["missing_sheet_target"]))),
                        ),
                        records=(),
                    )
                )
                continue

            ws_root = _parse_xml_safe(
                _read_zip_member_bounded(zf, info_map[target], max_member_bytes=max_member_bytes, max_ratio=max_ratio),
                label=target,
            )
            merges = [
                mc.attrib.get("ref", "")
                for mc in ws_root.findall(f".//{_NS_MAIN}mergeCell")
                if mc.attrib.get("ref")
            ]
            sheet_warnings = list(sorted(set(unsupported)))
            if hidden:
                sheet_warnings.append("hidden_sheet")
            if merges:
                sheet_warnings.append("merged_cells_present")

            raw_grid: list[tuple[int, dict[int, tuple[str, dict[str, Any]]]]] = []
            max_col = 0
            formula_count = 0
            missing_cache_count = 0
            incomplete = False

            sheet_data = ws_root.find(f"{_NS_MAIN}sheetData")
            if sheet_data is not None:
                for row_el in sheet_data.findall(f"{_NS_MAIN}row"):
                    if time.monotonic() >= deadline or len(raw_grid) >= max_rows_per_sheet:
                        incomplete = True
                        sheet_warnings.append("row_or_time_limit_exceeded")
                        break
                    row_num = int(row_el.attrib.get("r", len(raw_grid) + 1))
                    row_cells: dict[int, tuple[str, dict[str, Any]]] = {}
                    for c_el in row_el.findall(f"{_NS_MAIN}c"):
                        ref = c_el.attrib.get("r", "")
                        m = _CELL_REF_RE.match(ref)
                        if not m:
                            continue
                        col_idx = _col_letters_to_index(m.group(1))
                        max_col = max(max_col, col_idx)
                        ctype = c_el.attrib.get("t", "")
                        style_raw = c_el.attrib.get("s")
                        style_idx = int(style_raw) if (style_raw and style_raw.isdigit()) else -1
                        f_el = c_el.find(f"{_NS_MAIN}f")
                        v_el = c_el.find(f"{_NS_MAIN}v")
                        is_el = c_el.find(f"{_NS_MAIN}is")

                        formula_expr = f_el.text if f_el is not None else None
                        raw_val: str | None = None
                        tagged: dict[str, Any]
                        if formula_expr is not None:
                            formula_count += 1
                            if v_el is None or v_el.text is None:
                                missing_cache_count += 1
                                tagged = {
                                    "type": ColumnType.INVALID.value,
                                    "value": None,
                                    "formula": formula_expr,
                                    "cache_status": "missing_formula_cache",
                                }
                            else:
                                raw_val = v_el.text
                                tagged = classify_cell_text(raw_val)
                                tagged["formula"] = formula_expr
                                tagged["cache_status"] = "unverified_cached_value"
                        elif ctype == "s" and v_el is not None and v_el.text is not None:
                            s_idx = int(v_el.text)
                            raw_val = shared[s_idx] if 0 <= s_idx < len(shared) else ""
                            tagged = classify_cell_text(raw_val)
                        elif ctype == "inlineStr" and is_el is not None:
                            raw_val = "".join(t.text or "" for t in is_el.iter(f"{_NS_MAIN}t"))
                            tagged = classify_cell_text(raw_val)
                        elif ctype == "b" and v_el is not None and v_el.text is not None:
                            tagged = {"type": ColumnType.BOOL.value, "value": v_el.text == "1", "raw": v_el.text}
                            raw_val = v_el.text
                        elif v_el is not None and v_el.text is not None:
                            raw_val = v_el.text
                            if style_idx in date_styles:
                                try:
                                    iso = _excel_serial_to_iso(float(raw_val), date1904=date1904)
                                except ValueError:
                                    iso = None
                                if iso is not None:
                                    tagged = {"type": ColumnType.DATE.value, "value": iso, "raw": raw_val, "date_system": "1904" if date1904 else "1900"}
                                else:
                                    tagged = {"type": ColumnType.INVALID.value, "value": None, "raw": raw_val, "reason": "ambiguous_excel_date"}
                            else:
                                tagged = classify_cell_text(raw_val)
                        else:
                            tagged = {"type": ColumnType.EMPTY.value, "value": "", "raw": ""}
                        row_cells[col_idx] = (ref, tagged)
                    raw_grid.append((row_num, row_cells))

            if missing_cache_count > 0:
                sheet_warnings.append(f"missing_formula_cache:{missing_cache_count}")
            formula_prov = (
                "missing_or_unverified_cache" if missing_cache_count > 0
                else ("unverified_cached_values" if formula_count > 0 else "no_formulas")
            )

            if not raw_grid:
                sheet_warnings.append("empty_sheet")
            elif header_policy == "first_row" and len(raw_grid) == 1:
                only_cells = [tagged for _, tagged in raw_grid[0][1].values()]
                has_non_text = any(str(t.get("type", "")) in {"int", "decimal", "number", "date"} for t in only_cells)
                if has_non_text or len(only_cells) == 2:
                    sheet_warnings.append("single_row_sheet_headerless_kv_suspected")

            headers = [f"column_{i}" for i in range(1, max_col + 1)]
            data_rows = raw_grid
            if header_policy == "first_row" and raw_grid:
                _, hdr_cells = raw_grid[0]
                headers = [
                    str(hdr_cells[i][1].get("value") or "").strip() if i in hdr_cells else f"column_{i}"
                    for i in range(1, max_col + 1)
                ]
                data_rows = raw_grid[1:]

            records: list[StructuredRecord] = []
            for row_num, rcells in data_rows:
                vals: dict[str, dict[str, Any]] = {}
                clocs: dict[str, dict[str, Any]] = {}
                raw_fields: list[str] = []
                for ci in range(1, max_col + 1):
                    cid = f"c{ci:03d}"
                    if ci in rcells:
                        ref, tagged = rcells[ci]
                        vals[cid] = tagged
                        clocs[cid] = {"kind": "xlsx_cell", "sheet_id": sheet_id, "cell_ref": ref, "row": row_num, "col": ci}
                        raw_fields.append(str(tagged.get("raw") if tagged.get("raw") is not None else ""))
                    else:
                        vals[cid] = {"type": ColumnType.NULL.value, "value": None, "raw": None}
                        clocs[cid] = {"kind": "xlsx_cell", "sheet_id": sheet_id, "row": row_num, "col": ci, "sparse_missing": True}
                        raw_fields.append("")
                records.append(
                    StructuredRecord(
                        record_id=f"{resolved_src}:{sheet_id}:r{row_num}",
                        row_number=row_num,
                        row_locator={"kind": "xlsx_row", "file": str(path), "sheet_id": sheet_id, "sheet_name": sheet_name, "row_number": row_num},
                        values=vals,
                        raw_fields=tuple(raw_fields),
                        cell_locators=clocs,
                    )
                )

            cols = build_column_descriptors(headers, records, stats_sampled=incomplete)
            samples, samples_trunc = build_representative_sample_rows(records, cols, content_hash=content_hash)
            datasets.append(
                TabularDataset(
                    descriptor=DatasetDescriptor(
                        workspace_id=workspace_id,
                        source_id=resolved_src,
                        source_version=source_version,
                        content_hash=content_hash,
                        dataset_id=resolved_src,
                        source_format="xlsx",
                        sheet_id=sheet_id,
                        sheet_name=sheet_name,
                        schema_version="kre-tabular-v1",
                        header_policy=header_policy,
                        formula_provenance=formula_prov,
                        row_count=len(records),
                        examined_rows=len(records),
                        rejected_row_count=0,
                        columns=cols,
                        hidden=hidden,
                        stats_sampled=incomplete,
                        incomplete=incomplete,
                        warnings=tuple(sheet_warnings),
                        unsupported_features=tuple(sorted(set(unsupported))),
                        sample_rows=samples,
                        sample_rows_seed=content_hash,
                        sample_rows_truncated=samples_trunc,
                    ),
                    records=tuple(records),
                )
            )
        return datasets
