import csv
import json
import logging
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from .upload import SourceFormat, ValidatedUpload

__all__ = [
    "HeaderPolicy",
    "TabularArtifact",
    "TabularExtractionError",
    "extract_tabular_dataset",
]

logger = logging.getLogger(__name__)

HeaderPolicy = Literal["auto", "first_row", "none"]

_INT_RE = re.compile(r"^-?\d+$")
_BOOL_MAP = {"true": True, "false": False}


class TabularExtractionError(RuntimeError):
    """Raised when extracting a CSV or Excel dataset artifact fails."""


@dataclass(frozen=True)
class TabularArtifact:
    """Paths and metadata for a generated Phase 1 dataset artifact (REFACTOR.md §4.2)."""

    artifact_dir: Path
    manifest_path: Path
    dataset_md_path: Path
    index_md_path: Path
    sheet_jsonl_paths: tuple[Path, ...]
    manifest: dict[str, Any]


def _tag_value(raw: Any) -> dict[str, Any]:
    """Encode cell values with explicit type tags preserving decimals and empty vs null."""
    if raw is None:
        return {"type": "null", "value": None}
    if isinstance(raw, bool):
        return {"type": "bool", "value": raw}
    if isinstance(raw, int):
        return {"type": "int", "value": str(raw)}
    if isinstance(raw, Decimal):
        return {"type": "decimal", "value": str(raw)}
    if isinstance(raw, float):
        return {"type": "decimal", "value": str(raw)}

    text = str(raw)
    if text == "":
        return {"type": "empty", "value": ""}
    stripped = text.strip()
    if stripped == "":
        return {"type": "string", "value": text}

    low = stripped.lower()
    if low in _BOOL_MAP:
        return {"type": "bool", "value": _BOOL_MAP[low]}

    normalized = stripped.replace(",", "")
    if _INT_RE.match(normalized):
        return {"type": "int", "value": normalized}
    try:
        dec = Decimal(normalized)
        if dec.is_finite():
            return {"type": "decimal", "value": normalized}
    except InvalidOperation:
        pass
    return {"type": "string", "value": text}


def _open_csv_rows(path: Path) -> tuple[str, list[list[str]]]:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as fh:
                return encoding, list(csv.reader(fh))
        except UnicodeDecodeError:
            continue
    raise TabularExtractionError(f"Unable to decode CSV file {path.name!r}.")


def _read_excel_sheets(path: Path, source_format: SourceFormat) -> list[tuple[str, list[list[Any]]]]:
    if source_format in {SourceFormat.XLSX, SourceFormat.XLSM}:
        try:
            import openpyxl
        except ImportError as exc:
            raise TabularExtractionError(
                "openpyxl is required to extract .xlsx/.xlsm files. Install with: uv add openpyxl"
            ) from exc
        wb = openpyxl.load_workbook(path, read_only=True, data_only=False)
        try:
            return [
                (name, [list(row) for row in wb[name].iter_rows(values_only=True)])
                for name in wb.sheetnames
            ]
        finally:
            wb.close()

    try:
        import xlrd
    except ImportError as exc:
        raise TabularExtractionError(
            "xlrd is required to extract legacy .xls files. Install with: uv add xlrd"
        ) from exc
    book = xlrd.open_workbook(str(path))
    return [
        (sheet.name, [sheet.row_values(r) for r in range(sheet.nrows)])
        for sheet in book.sheets()
    ]


def _write_sheet_artifact(
    *,
    sheet_id: str,
    sheet_name: str,
    raw_rows: list[list[Any]],
    header_policy: HeaderPolicy,
    jsonl_path: Path,
    include_samples: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not raw_rows:
        jsonl_path.write_text("", encoding="utf-8")
        return {
            "sheet_id": sheet_id,
            "sheet_name": sheet_name,
            "status": "unavailable",
            "row_count": 0,
            "header_row_present": False,
            "columns": [],
        }, []

    max_cols = max((len(r) for r in raw_rows), default=0)
    header_labels: list[str]
    data_start_idx = 0
    header_row_present = False

    if header_policy == "first_row" and raw_rows:
        header_labels = [
            str(raw_rows[0][c]).strip() if c < len(raw_rows[0]) and raw_rows[0][c] is not None else ""
            for c in range(max_cols)
        ]
        data_start_idx = 1
        header_row_present = True
    else:
        # Conservative 'auto' and 'none' policies keep row 1 inside data records (REFACTOR.md §4.2).
        header_labels = [f"column_{c + 1}" for c in range(max_cols)]

    col_types: list[set[str]] = [set() for _ in range(max_cols)]
    null_counts = [0] * max_cols
    empty_counts = [0] * max_cols
    sample_records: list[dict[str, Any]] = []
    data_row_count = 0

    with jsonl_path.open("w", encoding="utf-8") as fh:
        if header_row_present:
            header_record = {
                "record_type": "header",
                "row_number": 1,
                "cells": {
                    f"c{c + 1:03d}": _tag_value(raw_rows[0][c] if c < len(raw_rows[0]) else None)
                    for c in range(max_cols)
                },
            }
            fh.write(json.dumps(header_record, ensure_ascii=False) + "\n")

        for offset, row in enumerate(raw_rows[data_start_idx:], start=data_start_idx + 1):
            cells: dict[str, Any] = {}
            for c in range(max_cols):
                col_id = f"c{c + 1:03d}"
                raw_val = row[c] if c < len(row) else None
                tagged = _tag_value(raw_val)
                cells[col_id] = tagged
                col_types[c].add(tagged["type"])
                if tagged["type"] == "null":
                    null_counts[c] += 1
                elif tagged["type"] == "empty":
                    empty_counts[c] += 1

            record = {
                "record_type": "data",
                "row_number": offset,
                "cells": cells,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            data_row_count += 1
            if include_samples and len(sample_records) < 5:
                sample_records.append(record)

    columns = [
        {
            "column_id": f"c{c + 1:03d}",
            "position": c + 1,
            "label": header_labels[c] or f"column_{c + 1}",
            "observed_types": sorted(col_types[c]),
            "null_count": null_counts[c],
            "empty_count": empty_counts[c],
        }
        for c in range(max_cols)
    ]

    return {
        "sheet_id": sheet_id,
        "sheet_name": sheet_name,
        "status": "available",
        "header_policy": header_policy,
        "header_row_present": header_row_present,
        "row_count": data_row_count,
        "column_count": max_cols,
        "columns": columns,
        "jsonl_file": f"sheets/{jsonl_path.name}",
    }, sample_records


def extract_tabular_dataset(
    upload: ValidatedUpload,
    artifact_dir: Path,
    *,
    header_policy: HeaderPolicy = "first_row",
    include_samples: bool = False,
) -> TabularArtifact:
    """Extract CSV or Excel into OKF-style dataset.md, index.md, dataset.json, and JSONL sheets."""
    sheets_dir = artifact_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    encoding: str | None = None
    if upload.source_format is SourceFormat.CSV:
        encoding, rows = _open_csv_rows(upload.local_path)
        raw_sheets = [(upload.local_path.stem, rows)]
    elif upload.source_format in {SourceFormat.XLSX, SourceFormat.XLSM, SourceFormat.XLS}:
        raw_sheets = _read_excel_sheets(upload.local_path, upload.source_format)
    else:
        raise TabularExtractionError(f"Unsupported tabular format: {upload.source_format}")

    sheet_manifests: list[dict[str, Any]] = []
    sheet_paths: list[Path] = []
    md_sections: list[str] = [
        f"# Dataset: {upload.file_name}",
        f"- `workspace_id`: `{upload.workspace_id}`\n"
        f"- `source_id`: `{upload.source_id}`\n"
        f"- `source_version`: `{upload.source_version}`\n"
        f"- `content_hash`: `{upload.content_hash}`\n"
        f"- `source_format`: `{upload.source_format}`\n"
        f"- `header_policy`: `{header_policy}`"
        + (f"\n- `encoding`: `{encoding}`" if encoding else ""),
    ]
    index_lines = [f"# Index: {upload.file_name}", ""]

    for s_idx, (sheet_name, rows) in enumerate(raw_sheets, start=1):
        sheet_id = f"s{s_idx:03d}"
        jsonl_path = sheets_dir / f"{sheet_id}.jsonl"
        meta, samples = _write_sheet_artifact(
            sheet_id=sheet_id,
            sheet_name=sheet_name,
            raw_rows=rows,
            header_policy=header_policy,
            jsonl_path=jsonl_path,
            include_samples=include_samples,
        )
        sheet_manifests.append(meta)
        sheet_paths.append(jsonl_path)
        index_lines.append(
            f"- `{sheet_id}` ({sheet_name}): {meta['row_count']} data row(s), "
            f"{meta.get('column_count', 0)} col(s) -> `sheets/{jsonl_path.name}`"
        )

        md_sections.append(f"## Sheet `{sheet_id}`: {sheet_name}")
        md_sections.append(
            f"Status: `{meta['status']}` | Rows: `{meta['row_count']}` | "
            f"Columns: `{meta.get('column_count', 0)}`"
        )
        if meta["columns"]:
            col_lines = [
                "| Column ID | Position | Label | Observed Types | Nulls | Empty |",
                "| --- | ---: | --- | --- | ---: | ---: |",
            ]
            for col in meta["columns"]:
                label = col["label"].replace("|", "\\|")
                types = ", ".join(col["observed_types"])
                col_lines.append(
                    f"| `{col['column_id']}` | {col['position']} | {label} | {types} | {col['null_count']} | {col['empty_count']} |"
                )
            md_sections.append("\n".join(col_lines))

        if include_samples and samples:
            col_ids = [c["column_id"] for c in meta["columns"]]
            sample_lines = [
                "### Sample Rows (authorized, max 5)",
                "| row | " + " | ".join(col_ids) + " |",
                "| ---: | " + " | ".join("---" for _ in col_ids) + " |",
            ]
            for rec in samples:
                vals = [str(rec["cells"][cid]["value"] or "").replace("|", "\\|") for cid in col_ids]
                sample_lines.append(f"| {rec['row_number']} | " + " | ".join(vals) + " |")
            md_sections.append("\n".join(sample_lines))

    formula_provenance = (
        "unavailable" if upload.source_format is SourceFormat.XLS else "unverified_cache"
    )
    manifest = {
        "schema_version": "okf-v0.3-phase1",
        "workspace_id": upload.workspace_id,
        "source_id": upload.source_id,
        "source_version": upload.source_version,
        "content_hash": upload.content_hash,
        "source_format": str(upload.source_format),
        "file_name": upload.file_name,
        "encoding": encoding,
        "header_policy": header_policy,
        "formula_provenance": formula_provenance,
        "sheet_count": len(sheet_manifests),
        "sheets": sheet_manifests,
    }

    manifest_path = artifact_dir / "dataset.json"
    dataset_md_path = artifact_dir / "dataset.md"
    index_md_path = artifact_dir / "index.md"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    dataset_md_path.write_text("\n\n".join(md_sections) + "\n", encoding="utf-8")
    index_md_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    logger.info(
        "Extracted dataset %s: %d sheet(s), total_rows=%d -> %s",
        upload.file_name,
        len(sheet_manifests),
        sum(s["row_count"] for s in sheet_manifests),
        artifact_dir,
    )
    return TabularArtifact(
        artifact_dir=artifact_dir,
        manifest_path=manifest_path,
        dataset_md_path=dataset_md_path,
        index_md_path=index_md_path,
        sheet_jsonl_paths=tuple(sheet_paths),
        manifest=manifest,
    )
