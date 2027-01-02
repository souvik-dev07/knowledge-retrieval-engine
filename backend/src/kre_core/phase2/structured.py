"""Shared typed tabular contract, bounded stdlib CSV streaming adapter, and PDF table adapter."""

from __future__ import annotations

import csv
import hashlib
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Sequence

__all__ = [
    "ColumnDescriptor",
    "ColumnType",
    "DatasetDescriptor",
    "HeaderPolicy",
    "RejectedRow",
    "SampleRow",
    "StructuredDataError",
    "StructuredRecord",
    "TabularDataset",
    "build_column_descriptors",
    "build_representative_sample_rows",
    "classify_cell_text",
    "extract_header_unit",
    "ingest_csv_streaming",
    "normalize_column_name",
    "normalize_identifier_tokens",
    "pdf_table_to_dataset",
]

HeaderPolicy = Literal["first_row", "none", "auto"]
_INT_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")
_LEADING_ZERO_ID_RE = re.compile(r"^0\d+$")
_BOOL_MAP = {"true": True, "false": False}
_NULL_TOKENS = frozenset({"null", "none", "n/a", "na", "nil", "-"})
_UNIT_PAREN_RE = re.compile(r"\((%|G|M|B|K|ms|s|FLOPs|Hz|dB|KB|MB|GB|TB|USD|INR|EUR|GBP|\$)\)")
_CURRENCY_PREFIX_RE = re.compile(r"^([$\u20ac\u00a3\u20b9])\s*(-?\d[\d,]*(?:\.\d+)?)$")
_ACCT_PAREN_NUM_RE = re.compile(
    r"^(?:([$\u20ac\u00a3\u20b9])\s*\(\s*(\d[\d,]*(?:\.\d+)?)\s*\)|\(\s*([$\u20ac\u00a3\u20b9])?\s*(\d[\d,]*(?:\.\d+)?)\s*\))$"
)
_CURRENCY_MAP = {"$": "USD", "\u20ac": "EUR", "\u00a3": "GBP", "\u20b9": "INR"}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$")
_SCI_RE = re.compile(r"^-?\d+(?:\.\d+)?[eE][+-]?\d+$")


class StructuredDataError(RuntimeError):
    """Raised on invalid encoding, exceeded bounds, malformed archive, or unverified table reuse."""


class ColumnType(StrEnum):
    INT = "int"
    DECIMAL = "decimal"
    STRING = "string"
    ID_STRING = "id_string"
    BOOL = "bool"
    DATE = "date"
    DATETIME = "datetime"
    NULL = "null"
    EMPTY = "empty"
    MIXED = "mixed"
    INVALID = "invalid"


@dataclass(frozen=True)
class ColumnDescriptor:
    column_id: str
    position: int
    original_header: str
    normalized_name: str
    data_type: ColumnType
    observed_types: tuple[str, ...]
    unit: str | None = None
    currency: str | None = None
    precision: int | None = None
    null_policy: str = "preserve_null_and_empty_distinct"
    null_count: int = 0
    empty_count: int = 0
    zero_count: int = 0
    invalid_count: int = 0
    leading_zero_count: int = 0
    type_confidence: float = 1.0
    observed_type_counts: dict[str, int] = field(default_factory=dict)
    frequent_values: tuple[tuple[str, int], ...] = ()
    frequent_values_truncated: bool = False
    non_numeric_samples: tuple[tuple[str, int], ...] = ()
    mixed_composition: str | None = None
    distinct_count: int | None = None
    distinct_is_approximate: bool = False
    min_value: str | None = None
    max_value: str | None = None
    date_min: str | None = None
    date_max: str | None = None
    stats_sampled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "column_id": self.column_id,
            "position": self.position,
            "original_header": self.original_header,
            "normalized_name": self.normalized_name,
            "data_type": str(self.data_type),
            "observed_types": list(self.observed_types),
            "observed_type_counts": dict(self.observed_type_counts),
            "type_confidence": self.type_confidence,
            "mixed_composition": self.mixed_composition,
            "non_numeric_samples": [[v, c] for v, c in self.non_numeric_samples],
            "unit": self.unit,
            "currency": self.currency,
            "precision": self.precision,
            "null_policy": self.null_policy,
            "null_count": self.null_count,
            "empty_count": self.empty_count,
            "zero_count": self.zero_count,
            "invalid_count": self.invalid_count,
            "leading_zero_count": self.leading_zero_count,
            "distinct_count": self.distinct_count,
            "distinct_is_approximate": self.distinct_is_approximate,
            "frequent_values": [[v, c] for v, c in self.frequent_values],
            "frequent_values_truncated": self.frequent_values_truncated,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "date_min": self.date_min,
            "date_max": self.date_max,
            "stats_sampled": self.stats_sampled,
        }


@dataclass(frozen=True)
class RejectedRow:
    row_number: int
    line_start: int
    reason: str
    raw_fields: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_number": self.row_number,
            "line_start": self.line_start,
            "reason": self.reason,
            "raw_fields": list(self.raw_fields),
        }


@dataclass(frozen=True)
class StructuredRecord:
    record_id: str
    row_number: int
    row_locator: dict[str, Any]
    values: dict[str, dict[str, Any]]
    raw_fields: tuple[str, ...]
    row_group: str | None = None
    cell_locators: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "row_number": self.row_number,
            "row_locator": self.row_locator,
            "values": self.values,
            "raw_fields": list(self.raw_fields),
            "row_group": self.row_group,
            "cell_locators": self.cell_locators,
        }


@dataclass(frozen=True)
class SampleRow:
    """Advisory, content-seeded representative row sample (never authoritative for calculations)."""

    row_number: int
    record_id: str
    row_locator: dict[str, Any]
    values: dict[str, Any]
    raw_values: dict[str, Any]
    cell_types: dict[str, str]
    row_group: str | None = None
    selection_reason: str = ""
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        obj: dict[str, Any] = {
            "row_number": self.row_number,
            "record_id": self.record_id,
            "row_locator": self.row_locator,
            "values": self.values,
            "raw_values": self.raw_values,
            "cell_types": self.cell_types,
            "selection_reason": self.selection_reason,
        }
        if self.row_group is not None:
            obj["row_group"] = self.row_group
        if self.truncated:
            obj["truncated"] = True
        return obj


@dataclass(frozen=True)
class DatasetDescriptor:
    workspace_id: str
    source_id: str
    source_version: str
    content_hash: str
    dataset_id: str
    source_format: str
    sheet_id: str
    sheet_name: str
    schema_version: str
    header_policy: str
    formula_provenance: str
    row_count: int
    examined_rows: int
    rejected_row_count: int
    columns: tuple[ColumnDescriptor, ...]
    hidden: bool = False
    stats_sampled: bool = False
    incomplete: bool = False
    warnings: tuple[str, ...] = ()
    unsupported_features: tuple[str, ...] = ()
    sample_rows: tuple[SampleRow, ...] = ()
    sample_rows_seed: str = ""
    sample_rows_truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_id": self.workspace_id,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "content_hash": self.content_hash,
            "dataset_id": self.dataset_id,
            "source_format": self.source_format,
            "sheet_id": self.sheet_id,
            "sheet_name": self.sheet_name,
            "schema_version": self.schema_version,
            "header_policy": self.header_policy,
            "formula_provenance": self.formula_provenance,
            "row_count": self.row_count,
            "examined_rows": self.examined_rows,
            "rejected_row_count": self.rejected_row_count,
            "columns": [c.to_dict() for c in self.columns],
            "hidden": self.hidden,
            "stats_sampled": self.stats_sampled,
            "incomplete": self.incomplete,
            "warnings": list(self.warnings),
            "unsupported_features": list(self.unsupported_features),
            "sample_rows_seed": self.sample_rows_seed,
            "sample_rows_truncated": self.sample_rows_truncated,
            "sample_rows": [sr.to_dict() for sr in self.sample_rows],
        }


@dataclass(frozen=True)
class TabularDataset:
    descriptor: DatasetDescriptor
    records: tuple[StructuredRecord, ...]
    rejected_rows: tuple[RejectedRow, ...] = ()

    def to_markdown_summary(self) -> str:
        """Compact metadata summary for discovery only (never replaces exhaustive execution)."""
        d = self.descriptor
        lines = [
            f"### Dataset `{d.dataset_id}` sheet `{d.sheet_id}` ({d.sheet_name})",
            f"Format: `{d.source_format}` | Rows: `{d.row_count}` | Rejected: `{d.rejected_row_count}` | "
            f"Incomplete: `{d.incomplete}` | Source version: `{d.source_version}`",
            "| Column ID | Header | Type | Unit/Currency | Null | Empty | Min | Max |",
            "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
        ]
        for c in d.columns:
            unit_txt = c.currency or c.unit or ""
            lines.append(
                f"| `{c.column_id}` | {c.original_header.replace('|', '/')} | `{c.data_type}` | "
                f"{unit_txt} | {c.null_count} | {c.empty_count} | "
                f"{c.min_value or c.date_min or ''} | {c.max_value or c.date_max or ''} |"
            )
        if d.warnings:
            lines.append("Warnings: " + ", ".join(d.warnings))
        return "\n".join(lines)


def normalize_column_name(header: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", header.strip().lower()).strip("_")
    return cleaned or fallback


def normalize_identifier_tokens(text: str) -> tuple[str, ...]:
    """Split CamelCase, PascalCase, acronyms, snake/kebab-case, Unicode, and hierarchical headers."""
    norm = unicodedata.normalize("NFKD", text or "")
    folded = "".join(ch for ch in norm if not unicodedata.combining(ch))
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", folded)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Za-z])((?:19|20)\d{2})\b", r"\1 \2", s)
    s = re.sub(r"[_\-/|.,;:()\[\]{}]+", " ", s)
    return tuple(re.findall(r"[a-z0-9]+", s.lower()))


def normalize_morphological_stem(token: str) -> str:
    """Conservative English inflection normalization shared across schema matching and verification.

    Normalizes plurals (-s, -es, -ies) and regular -ed/-ing verb/participle endings while
    preserving short words, digits, acronyms, and distinct root semantics (e.g. gross vs net).
    """
    t = (token or "").strip().lower()
    if not t or t.isdigit() or len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) >= 5:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) >= 6:
        stem = t[:-3]
        if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in {"s", "l", "z"}:
            stem = stem[:-1]
        return stem
    if t.endswith("ed") and len(t) >= 6:
        stem = t[:-2]
        if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in {"s", "l", "z"}:
            stem = stem[:-1]
        return stem
    if t.endswith("es") and len(t) >= 5 and (
        t[:-2].endswith(("ch", "sh", "ss", "x", "z", "o"))
    ):
        return t[:-2]
    if t.endswith("s") and not t.endswith(("ss", "us", "is")) and len(t) >= 4:
        return t[:-1]
    return t


def extract_header_unit(header: str) -> tuple[str | None, str | None]:
    m = _UNIT_PAREN_RE.search(header)
    if not m:
        return None, None
    tok = m.group(1)
    if tok in {"$", "USD", "INR", "EUR", "GBP"}:
        return None, "USD" if tok == "$" else tok
    return tok, None


def classify_cell_text(raw: str | None) -> dict[str, Any]:
    """Classify a raw string cell without losing leading zeros, empty vs null, or Decimal precision."""
    if raw is None:
        return {"type": ColumnType.NULL.value, "value": None, "raw": None}
    if raw == "":
        return {"type": ColumnType.EMPTY.value, "value": "", "raw": ""}
    stripped = raw.strip()
    if not stripped:
        return {"type": ColumnType.STRING.value, "value": raw, "raw": raw}
    low = stripped.lower()
    if low in _NULL_TOKENS:
        return {"type": ColumnType.NULL.value, "value": None, "raw": raw}
    if low in _BOOL_MAP:
        return {"type": ColumnType.BOOL.value, "value": _BOOL_MAP[low], "raw": raw}
    if _LEADING_ZERO_ID_RE.match(stripped):
        return {"type": ColumnType.ID_STRING.value, "value": stripped, "raw": raw}
    m_acct = _ACCT_PAREN_NUM_RE.match(stripped)
    if m_acct:
        sym = m_acct.group(1) or m_acct.group(3)
        num_txt = (m_acct.group(2) or m_acct.group(4)).replace(",", "")
        try:
            dec = Decimal(num_txt)
            if dec.is_finite():
                neg = Decimal("0") if dec == 0 else -dec
                exp = neg.as_tuple().exponent
                scale = max(0, -exp) if isinstance(exp, int) else 0
                is_int = "." not in num_txt
                out: dict[str, Any] = {
                    "type": ColumnType.INT.value if is_int else ColumnType.DECIMAL.value,
                    "value": str(int(neg)) if is_int else str(neg),
                    "precision": 0 if is_int else scale,
                    "accounting_negative": dec != 0,
                    "raw": raw,
                }
                if sym:
                    out["currency"] = _CURRENCY_MAP.get(sym, sym)
                return out
        except InvalidOperation:
            return {"type": ColumnType.INVALID.value, "value": None, "raw": raw}
    m_cur = _CURRENCY_PREFIX_RE.match(stripped)
    if m_cur:
        sym, num_txt = m_cur.group(1), m_cur.group(2).replace(",", "")
        try:
            dec = Decimal(num_txt)
            if dec.is_finite():
                scale = max(0, -dec.as_tuple().exponent)
                return {
                    "type": ColumnType.DECIMAL.value,
                    "value": str(dec),
                    "currency": _CURRENCY_MAP.get(sym, sym),
                    "precision": scale,
                    "raw": raw,
                }
        except InvalidOperation:
            return {"type": ColumnType.INVALID.value, "value": None, "raw": raw}
    if _DATE_RE.match(stripped):
        try:
            date.fromisoformat(stripped)
            return {"type": ColumnType.DATE.value, "value": stripped, "raw": raw}
        except ValueError:
            return {"type": ColumnType.INVALID.value, "value": None, "raw": raw}
    if _DATETIME_RE.match(stripped):
        try:
            datetime.fromisoformat(stripped.replace("Z", "+00:00"))
            return {"type": ColumnType.DATETIME.value, "value": stripped, "raw": raw}
        except ValueError:
            return {"type": ColumnType.INVALID.value, "value": None, "raw": raw}
    no_comma = stripped.replace(",", "")
    if _INT_RE.match(no_comma):
        return {"type": ColumnType.INT.value, "value": no_comma, "precision": 0, "raw": raw}
    if _SCI_RE.match(no_comma) or re.match(r"^-?\d+\.\d+$", no_comma):
        try:
            dec = Decimal(no_comma)
            if dec.is_finite():
                exp = dec.as_tuple().exponent
                scale = max(0, -exp) if isinstance(exp, int) else 0
                return {"type": ColumnType.DECIMAL.value, "value": str(dec), "precision": scale, "raw": raw}
        except InvalidOperation:
            return {"type": ColumnType.INVALID.value, "value": None, "raw": raw}
    if low in {"nan", "inf", "-inf", "infinity", "-infinity"}:
        return {"type": ColumnType.INVALID.value, "value": None, "raw": raw}
    return {"type": ColumnType.STRING.value, "value": raw, "raw": raw}


def _sha256_file_bounded(path: Path, max_bytes: int) -> str:
    size = path.stat().st_size
    if size > max_bytes:
        raise StructuredDataError(f"Input file exceeds byte bound ({size} > {max_bytes}).")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_column_descriptors(
    headers: Sequence[str],
    records: Sequence[StructuredRecord],
    *,
    distinct_cap: int = 5000,
    frequent_cap: int = 12,
    stats_sampled: bool = False,
) -> tuple[ColumnDescriptor, ...]:
    from collections import Counter

    out: list[ColumnDescriptor] = []
    for idx, hdr in enumerate(headers):
        col_id = f"c{idx + 1:03d}"
        hdr_unit, hdr_cur = extract_header_unit(hdr)
        observed: set[str] = set()
        type_counts: Counter[str] = Counter()
        val_freq: Counter[str] = Counter()
        non_num_freq: Counter[str] = Counter()
        currencies: set[str] = set()
        null_cnt = empty_cnt = zero_cnt = invalid_cnt = leading_zero_cnt = 0
        max_prec: int | None = None
        num_min: Decimal | None = None
        num_max: Decimal | None = None
        dt_min: str | None = None
        dt_max: str | None = None
        distinct_vals: set[str] = set()
        approx = False
        freq_overflow = False

        for rec in records:
            cell = rec.values.get(col_id) or {"type": ColumnType.NULL.value, "value": None}
            ctype = str(cell.get("type", ColumnType.NULL.value))
            observed.add(ctype)
            type_counts[ctype] += 1
            if ctype == ColumnType.NULL.value:
                null_cnt += 1
                continue
            if ctype == ColumnType.EMPTY.value:
                empty_cnt += 1
                continue
            if ctype == ColumnType.INVALID.value:
                invalid_cnt += 1
                raw_bad = cell.get("raw")
                if raw_bad is not None and len(non_num_freq) < 32:
                    non_num_freq[str(raw_bad).strip()[:48]] += 1
                continue
            if ctype == ColumnType.ID_STRING.value:
                leading_zero_cnt += 1
            val = cell.get("value")
            if val is not None:
                sval = str(val)
                if len(distinct_vals) < distinct_cap:
                    distinct_vals.add(sval)
                elif sval not in distinct_vals:
                    approx = True
                if len(sval) <= 80:
                    if sval in val_freq or len(val_freq) < distinct_cap:
                        val_freq[sval] += 1
                    else:
                        freq_overflow = True
            cur = cell.get("currency")
            if cur:
                currencies.add(str(cur))
            prec = cell.get("precision")
            if isinstance(prec, int):
                max_prec = prec if max_prec is None else max(max_prec, prec)
            if ctype in {ColumnType.INT.value, ColumnType.DECIMAL.value}:
                try:
                    dv = Decimal(str(val))
                    if dv == 0:
                        zero_cnt += 1
                    num_min = dv if num_min is None else min(num_min, dv)
                    num_max = dv if num_max is None else max(num_max, dv)
                except InvalidOperation:
                    pass
            elif ctype in {ColumnType.DATE.value, ColumnType.DATETIME.value}:
                sv = str(val)
                dt_min = sv if dt_min is None else min(dt_min, sv)
                dt_max = sv if dt_max is None else max(dt_max, sv)
            elif ctype in {ColumnType.STRING.value, ColumnType.ID_STRING.value, ColumnType.BOOL.value}:
                raw_s = str(cell.get("raw") if cell.get("raw") is not None else val).strip()
                if raw_s and (raw_s in non_num_freq or len(non_num_freq) < 32):
                    non_num_freq[raw_s[:48]] += 1

        value_types = observed - {ColumnType.NULL.value, ColumnType.EMPTY.value}
        non_empty_total = sum(type_counts[t] for t in value_types)
        if not value_types:
            dtype = ColumnType.NULL
            type_conf = 1.0
        elif len(value_types) == 1:
            dtype = ColumnType(next(iter(value_types)))
            type_conf = 1.0
        elif value_types == {ColumnType.INT.value, ColumnType.DECIMAL.value}:
            dtype = ColumnType.DECIMAL
            type_conf = 1.0
        else:
            dtype = ColumnType.MIXED
            dom_cnt = max(type_counts[t] for t in value_types)
            type_conf = round(dom_cnt / max(1, non_empty_total), 4)

        if len(currencies) > 1:
            resolved_cur = None
            dtype = ColumnType.MIXED
            type_conf = round(1.0 / len(currencies), 4)
        else:
            resolved_cur = next(iter(currencies), hdr_cur)

        mixed_comp: str | None = None
        non_num_samples: tuple[tuple[str, int], ...] = ()
        if dtype is ColumnType.MIXED and non_empty_total > 0:
            if len(currencies) > 1:
                mixed_comp = "mixed_currencies: " + ", ".join(sorted(currencies))
            else:
                parts = [
                    f"{round(100.0 * type_counts[t] / non_empty_total, 1)}% {t}"
                    for t in sorted(value_types, key=lambda x: -type_counts[x])
                ]
                mixed_comp = ", ".join(parts)
            non_num_samples = tuple(non_num_freq.most_common(8))

        # Expose bounded frequent categorical values for string/id/bool columns only;
        # numeric columns expose min/max/precision/zero/distinct summaries instead of raw values.
        expose_freq = dtype in {ColumnType.STRING, ColumnType.ID_STRING, ColumnType.BOOL}
        freq_vals: tuple[tuple[str, int], ...] = ()
        freq_trunc = False
        if expose_freq and val_freq:
            freq_vals = tuple(val_freq.most_common(frequent_cap))
            freq_trunc = freq_overflow or len(val_freq) > frequent_cap or approx

        out.append(
            ColumnDescriptor(
                column_id=col_id,
                position=idx + 1,
                original_header=hdr,
                normalized_name=normalize_column_name(hdr, col_id),
                data_type=dtype,
                observed_types=tuple(sorted(observed)),
                observed_type_counts=dict(sorted(type_counts.items())),
                type_confidence=type_conf,
                mixed_composition=mixed_comp,
                non_numeric_samples=non_num_samples,
                unit=hdr_unit,
                currency=resolved_cur,
                precision=max_prec,
                null_count=null_cnt,
                empty_count=empty_cnt,
                zero_count=zero_cnt,
                invalid_count=invalid_cnt,
                leading_zero_count=leading_zero_cnt,
                distinct_count=len(distinct_vals),
                distinct_is_approximate=approx,
                frequent_values=freq_vals,
                frequent_values_truncated=freq_trunc,
                min_value=str(num_min) if num_min is not None else None,
                max_value=str(num_max) if num_max is not None else None,
                date_min=dt_min,
                date_max=dt_max,
                stats_sampled=stats_sampled,
            )
        )
    return tuple(out)


def _clip_sample_val(val: Any, max_len: int = 80) -> tuple[Any, bool]:
    if isinstance(val, str) and len(val) > max_len:
        return val[:max_len], True
    return val, False


def build_representative_sample_rows(
    records: Sequence[StructuredRecord],
    columns: Sequence[ColumnDescriptor],
    *,
    content_hash: str,
    max_rows: int = 7,
    max_total_bytes: int = 4096,
    max_scan_rows: int = 5000,
) -> tuple[tuple[SampleRow, ...], bool]:
    """Select up to 7 deterministic, content-seeded representative sample rows within byte budget.

    Prefers coverage of mixed-type markers, invalid cells, nulls/empties, numeric formats
    (negative, decimal, zero, leading-zero IDs), dates, and distinct categorical values.
    Never random per query; avoids duplicate raw rows; never modifies authoritative records.
    """
    import json

    if not records or max_rows <= 0:
        return (), False

    seed_base = content_hash or "no_hash"
    mixed_cols = {c.column_id for c in columns if c.data_type is ColumnType.MIXED}
    cat_cols = {c.column_id for c in columns if c.data_type in {ColumnType.STRING, ColumnType.ID_STRING, ColumnType.BOOL}}

    # Deterministically bound candidate scan for huge sheets without losing early/mid/late coverage.
    if len(records) <= max_scan_rows:
        candidates = list(records)
    else:
        step = max(1, len(records) // max_scan_rows)
        candidates = list(records[::step][:max_scan_rows])

    # Pre-tag feature sets per candidate row (deduplicated by exact raw_fields).
    seen_raw: set[tuple[str, ...]] = set()
    tagged: list[tuple[str, StructuredRecord, set[str]]] = []
    for rec in candidates:
        if rec.raw_fields in seen_raw:
            continue
        seen_raw.add(rec.raw_fields)
        feats: set[str] = set()
        for c in columns:
            cid = c.column_id
            cell = rec.values.get(cid) or {}
            ct = str(cell.get("type", ColumnType.NULL.value))
            val = cell.get("value")
            if cid in mixed_cols and ct in {ColumnType.STRING.value, ColumnType.ID_STRING.value, ColumnType.BOOL.value}:
                feats.add(f"mixed_marker:{cid}")
            elif ct == ColumnType.INVALID.value:
                feats.add(f"invalid:{cid}")
            elif ct in {ColumnType.NULL.value, ColumnType.EMPTY.value}:
                feats.add(f"missing:{cid}:{ct}")
            elif ct == ColumnType.ID_STRING.value:
                feats.add(f"leading_zero:{cid}")
            elif ct in {ColumnType.DATE.value, ColumnType.DATETIME.value}:
                feats.add(f"date:{cid}")
            elif ct in {ColumnType.INT.value, ColumnType.DECIMAL.value} and val is not None:
                sv = str(val)
                if sv.startswith("-"):
                    feats.add(f"negative:{cid}")
                if sv in {"0", "0.0", "0.00"}:
                    feats.add(f"zero:{cid}")
                if "." in sv:
                    feats.add(f"decimal:{cid}")
                if cell.get("currency"):
                    feats.add(f"currency:{cid}:{cell['currency']}")
            elif cid in cat_cols and val is not None:
                sv = str(val).strip()
                if sv and len(sv) <= 48:
                    feats.add(f"cat:{cid}:{sv[:32]}")
        tie = hashlib.sha256(f"{seed_base}:{rec.record_id}".encode("utf-8")).hexdigest()[:16]
        tagged.append((tie, rec, feats))

    def _feat_priority(f: str) -> int:
        if f.startswith("mixed_marker:"):
            return 10
        if f.startswith("invalid:"):
            return 9
        if f.startswith("currency:"):
            return 7
        if f.startswith("missing:"):
            return 6
        if f.startswith("negative:") or f.startswith("zero:") or f.startswith("leading_zero:") or f.startswith("decimal:"):
            return 5
        if f.startswith("date:"):
            return 4
        return 2

    covered: set[str] = set()
    chosen: list[SampleRow] = []
    remaining = list(tagged)
    used_bytes = 0
    truncated = False

    while remaining and len(chosen) < max_rows:
        best_idx = -1
        best_key = (-1, "")
        best_new: list[str] = []
        for i, (tie, _rec, feats) in enumerate(remaining):
            new_feats = feats - covered
            score = sum(_feat_priority(f) for f in new_feats)
            # Invert tie string ordering for deterministic min-hash tie breaking.
            key = (score, chr(255) if not tie else "".join(chr(ord("f") - ord(ch) + ord("0")) if ch.isdigit() else ch for ch in tie))
            if score > best_key[0] or (score == best_key[0] and (best_idx == -1 or tie < remaining[best_idx][0])):
                best_key = (score, tie)
                best_idx = i
                best_new = sorted(new_feats)
        if best_idx < 0:
            break
        _, rec, feats = remaining.pop(best_idx)
        # If nothing new left to cover, still fill first row once; otherwise stop to stay compact.
        if chosen and not best_new and len(chosen) >= 1:
            break
        row_vals: dict[str, Any] = {}
        row_raws: dict[str, Any] = {}
        row_types: dict[str, str] = {}
        row_trunc = False
        for c in columns:
            cid = c.column_id
            cell = rec.values.get(cid) or {"type": ColumnType.NULL.value, "value": None, "raw": None}
            v_clip, t1 = _clip_sample_val(cell.get("value"))
            r_clip, t2 = _clip_sample_val(cell.get("raw"))
            row_vals[cid] = v_clip
            row_raws[cid] = r_clip
            row_types[cid] = str(cell.get("type", ColumnType.NULL.value))
            row_trunc = row_trunc or t1 or t2
        reason = ",".join(f.split(":", 2)[0] for f in best_new[:3]) or "seed_baseline"
        sr = SampleRow(
            row_number=rec.row_number,
            record_id=rec.record_id,
            row_locator=dict(rec.row_locator),
            values=row_vals,
            raw_values=row_raws,
            cell_types=row_types,
            row_group=rec.row_group,
            selection_reason=reason,
            truncated=row_trunc,
        )
        size = len(json.dumps(sr.to_dict(), ensure_ascii=False).encode("utf-8"))
        if chosen and used_bytes + size > max_total_bytes:
            truncated = True
            break
        if not chosen and size > max_total_bytes:
            truncated = True
            # Enforce hard byte ceiling even on wide sheets: drop redundant raw_values first,
            # then keep only a compact subset of columns so serialized bytes stay <= max_total_bytes.
            slim_raws = {k: v for k, v in row_raws.items() if str(v) != str(row_vals.get(k))}
            slim_vals: dict[str, Any] = {}
            slim_types: dict[str, str] = {}
            keep_raws: dict[str, Any] = {}
            for c in columns:
                cid = c.column_id
                if cid not in row_vals:
                    continue
                cand_vals = {**slim_vals, cid: row_vals[cid]}
                cand_types = {**slim_types, cid: row_types[cid]}
                cand_raws = {**keep_raws, **({cid: slim_raws[cid]} if cid in slim_raws else {})}
                cand_sr = SampleRow(
                    row_number=rec.row_number,
                    record_id=rec.record_id,
                    row_locator=dict(rec.row_locator),
                    values=cand_vals,
                    raw_values=cand_raws,
                    cell_types=cand_types,
                    row_group=rec.row_group,
                    selection_reason=reason,
                    truncated=True,
                )
                if len(json.dumps(cand_sr.to_dict(), ensure_ascii=False).encode("utf-8")) > max_total_bytes:
                    break
                slim_vals, slim_types, keep_raws = cand_vals, cand_types, cand_raws
            sr = SampleRow(
                row_number=rec.row_number,
                record_id=rec.record_id,
                row_locator=dict(rec.row_locator),
                values=slim_vals,
                raw_values=keep_raws,
                cell_types=slim_types,
                row_group=rec.row_group,
                selection_reason=reason,
                truncated=True,
            )
            size = len(json.dumps(sr.to_dict(), ensure_ascii=False).encode("utf-8"))
            if size > max_total_bytes or not slim_vals:
                break
        used_bytes += size
        chosen.append(sr)
        covered |= feats

    if len(remaining) > 0 and len(chosen) >= max_rows:
        truncated = True
    return tuple(chosen), truncated


def ingest_csv_streaming(
    path: Path,
    *,
    workspace_id: str,
    source_id: str | None = None,
    source_version: str = "v1",
    header_policy: HeaderPolicy = "first_row",
    delimiter: str | None = None,
    encoding: str | None = None,
    max_bytes: int = 25 * 1024 * 1024,
    max_rows: int = 200_000,
    max_fields: int = 512,
    max_field_size: int = 65_536,
    max_seconds: float = 15.0,
) -> TabularDataset:
    """Stream CSV strictly with stdlib csv, preserving raw values, leading zeros, Decimals, and rejected rows."""
    if not path.is_file():
        raise StructuredDataError(f"CSV file not found: {path}")
    content_hash = _sha256_file_bounded(path, max_bytes)
    resolved_src = source_id or f"{path.stem}-{content_hash[:12]}"
    deadline = time.monotonic() + max_seconds
    csv.field_size_limit(max_field_size)

    encodings_to_try = (encoding,) if encoding else ("utf-8-sig", "utf-8")
    chosen_enc: str | None = None
    sample_text = ""
    for enc in encodings_to_try:
        try:
            with path.open("r", encoding=enc, newline="") as fh:
                sample_text = fh.read(8192)
            chosen_enc = enc
            break
        except UnicodeDecodeError:
            continue
    if chosen_enc is None:
        raise StructuredDataError(f"Invalid CSV encoding for {path.name!r} (tried {encodings_to_try}).")

    warnings: list[str] = []
    if delimiter is not None:
        used_delim = delimiter
    else:
        try:
            sniff = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
            used_delim = sniff.delimiter
        except csv.Error:
            used_delim = ","
            warnings.append("dialect_sniff_ambiguous_defaulted_comma")

    records: list[StructuredRecord] = []
    rejected: list[RejectedRow] = []
    headers: list[str] = []
    col_ids: tuple[str, ...] = ()
    incomplete = False
    row_num = 0
    examined = 0
    path_str = str(path)

    with path.open("r", encoding=chosen_enc, newline="") as fh:
        reader = csv.reader(fh, delimiter=used_delim, quotechar='"', doublequote=True)
        try:
            for raw_row in reader:
                if time.monotonic() >= deadline:
                    incomplete = True
                    warnings.append("deadline_exceeded")
                    break
                row_num += 1
                line_start = reader.line_num
                if not raw_row or (len(raw_row) == 1 and raw_row[0].strip() == ""):
                    rejected.append(RejectedRow(row_num, line_start, "blank_row", tuple(raw_row)))
                    continue
                if len(raw_row) > max_fields:
                    rejected.append(RejectedRow(row_num, line_start, "too_many_fields", tuple(raw_row[:10])))
                    continue

                if row_num == 1 and header_policy == "first_row":
                    headers = [h.strip() for h in raw_row]
                    col_ids = tuple(f"c{i + 1:03d}" for i in range(len(headers)))
                    continue

                if not headers:
                    headers = [f"column_{i + 1}" for i in range(len(raw_row))]
                    col_ids = tuple(f"c{i + 1:03d}" for i in range(len(headers)))

                if len(raw_row) != len(headers):
                    rejected.append(RejectedRow(row_num, line_start, f"row_width_mismatch:{len(raw_row)}!={len(headers)}", tuple(raw_row)))
                    continue

                examined += 1
                if examined > max_rows:
                    incomplete = True
                    warnings.append("max_rows_exceeded")
                    break

                # Avoid allocating per-cell locator dicts on CSV rows (row_number/line_end live on row_locator).
                vals = {col_ids[i]: classify_cell_text(raw_row[i]) for i in range(len(headers))}
                rec_id = f"{resolved_src}:s001:r{row_num}"
                records.append(
                    StructuredRecord(
                        record_id=rec_id,
                        row_number=row_num,
                        row_locator={"kind": "csv_row", "file": path_str, "row_number": row_num, "line_end": line_start},
                        values=vals,
                        raw_fields=tuple(raw_row),
                    )
                )
        except csv.Error as exc:
            rejected.append(RejectedRow(row_num + 1, reader.line_num, f"csv_parse_error:{exc}", ()))
            incomplete = True
            warnings.append("csv_parse_error")

    cols = build_column_descriptors(headers, records, stats_sampled=incomplete)
    samples, samples_trunc = build_representative_sample_rows(records, cols, content_hash=content_hash)
    if any(c.data_type is ColumnType.MIXED for c in cols):
        warnings.append("mixed_column_types_detected")
    desc = DatasetDescriptor(
        workspace_id=workspace_id,
        source_id=resolved_src,
        source_version=source_version,
        content_hash=content_hash,
        dataset_id=resolved_src,
        source_format="csv",
        sheet_id="s001",
        sheet_name=path.stem,
        schema_version="kre-tabular-v1",
        header_policy=header_policy,
        formula_provenance="not_applicable",
        row_count=len(records),
        examined_rows=examined,
        rejected_row_count=len(rejected),
        columns=cols,
        stats_sampled=incomplete,
        incomplete=incomplete,
        warnings=tuple(warnings),
        sample_rows=samples,
        sample_rows_seed=content_hash,
        sample_rows_truncated=samples_trunc,
    )
    return TabularDataset(descriptor=desc, records=tuple(records), rejected_rows=tuple(rejected))


def pdf_table_to_dataset(region: dict[str, Any]) -> TabularDataset:
    """Adapt a verified Phase 2 PDF TABLE region into the shared TabularDataset contract.

    Rejects uncertain, rejected, or record-less tables so unverified numbers cannot enter aggregates.
    """
    if region.get("kind") != "table":
        raise StructuredDataError("Region is not a table.")
    if region.get("trust_level") != "verified":
        raise StructuredDataError(
            f"PDF table {region.get('evidence_id')} is not verified (trust={region.get('trust_level')})."
        )
    sd = region.get("structured_data") or {}
    raw_records = sd.get("records") or []
    if not raw_records:
        raise StructuredDataError(f"PDF table {region.get('evidence_id')} has no structured records.")

    headers: list[str] = []
    for rec in raw_records:
        for k in (rec.get("values") or {}).keys():
            if k not in headers:
                headers.append(str(k))
    if not headers:
        raise StructuredDataError("PDF table records contain no columns.")

    loc = region.get("locator") or {}
    page_no = loc.get("pdf_page_number")
    bbox = loc.get("bbox")
    ws = str(region["workspace_id"])
    src = str(region["source_id"])
    ver = str(region["source_version"])
    ev_id = str(region["evidence_id"])

    records: list[StructuredRecord] = []
    for idx, rec in enumerate(raw_records, start=1):
        vals_in = rec.get("values") or {}
        row_idx = int(rec.get("row_index", idx))
        row_group = rec.get("row_group")
        tagged: dict[str, dict[str, Any]] = {}
        cell_locs: dict[str, dict[str, Any]] = {}
        raw_fields: list[str] = []
        for ci, h in enumerate(headers):
            cid = f"c{ci + 1:03d}"
            raw_v = vals_in.get(h)
            raw_s = None if raw_v is None else str(raw_v)
            raw_fields.append("" if raw_s is None else raw_s)
            tagged[cid] = classify_cell_text(raw_s)
            cell_locs[cid] = {
                "kind": "pdf_table_cell",
                "evidence_id": ev_id,
                "pdf_page_number": page_no,
                "bbox": bbox,
                "row_index": row_idx,
                "header": h,
            }
        records.append(
            StructuredRecord(
                record_id=f"{ev_id}:r{row_idx}",
                row_number=row_idx,
                row_locator={"kind": "pdf_table_row", "evidence_id": ev_id, "pdf_page_number": page_no, "bbox": bbox, "row_index": row_idx},
                values=tagged,
                raw_fields=tuple(raw_fields),
                row_group=str(row_group) if row_group is not None else None,
                cell_locators=cell_locs,
            )
        )

    cols = build_column_descriptors(headers, records, stats_sampled=False)
    chash = str(region.get("content_hash", ""))
    samples, samples_trunc = build_representative_sample_rows(records, cols, content_hash=chash)
    desc = DatasetDescriptor(
        workspace_id=ws,
        source_id=src,
        source_version=ver,
        content_hash=chash,
        dataset_id=ev_id,
        source_format="pdf_table",
        sheet_id=ev_id,
        sheet_name=f"p{page_no}_{ev_id[:8]}",
        schema_version="kre-tabular-v1",
        header_policy="textract_headers",
        formula_provenance="not_applicable",
        row_count=len(records),
        examined_rows=len(records),
        rejected_row_count=0,
        columns=cols,
        warnings=("merged_cells_preserved",) if sd.get("merged_cells") else (),
        sample_rows=samples,
        sample_rows_seed=chash,
        sample_rows_truncated=samples_trunc,
    )
    return TabularDataset(descriptor=desc, records=tuple(records))
