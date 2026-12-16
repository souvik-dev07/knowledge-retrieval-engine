"""Canonical PDF table grid loader with multi-page continuity and unit verification."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re

from phase2.contracts import CanonicalArtifact
from phase2.embedding.preparation.serializers.evidence import typed_content
from phase2.pipeline.canonical import CanonicalPublication
from phase2.pipeline.contracts import CommitPointer, CorruptedArtifactError

_NULL_TOKENS = frozenset({"", "-", "—", "–", "n/a", "na", "null", "none"})
_NUM_WITH_UNIT_RE = re.compile(
    r"^\s*(?P<prefix>[$€£¥])?\s*(?P<num>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?P<suffix>%|percent|million|billion|thousand|usd|eur|gbp|kg|g|m|km|ms|s|mw|kw|gw)?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class GridCellValue:
    raw: str
    is_null: bool
    numeric: Decimal | None
    unit: str | None
    row_number: int
    column_number: int
    page_number: int


@dataclass(frozen=True, slots=True)
class VerifiedGridRow:
    row_number: int
    page_number: int
    block_id: str
    cells: tuple[GridCellValue, ...]
    cell_coordinates: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, slots=True)
class VerifiedPdfGrid:
    document_id: str
    artifact_id: str
    source_version: str
    published_version: str
    block_id: str
    headers: tuple[str, ...]
    rows: tuple[VerifiedGridRow, ...]


def parse_grid_cell(
    raw_text: str,
    *,
    row_number: int,
    column_number: int,
    page_number: int,
    header_unit: str | None = None,
) -> GridCellValue:
    cleaned = " ".join(raw_text.strip().split())
    if cleaned.casefold() in _NULL_TOKENS:
        return GridCellValue(
            raw=cleaned,
            is_null=True,
            numeric=None,
            unit=header_unit,
            row_number=row_number,
            column_number=column_number,
            page_number=page_number,
        )
    match = _NUM_WITH_UNIT_RE.match(cleaned)
    if match:
        num_str = match.group("num").replace(",", "")
        try:
            dec = Decimal(num_str)
        except InvalidOperation:
            dec = None
        if dec is not None:
            prefix = match.group("prefix") or ""
            suffix = (match.group("suffix") or "").casefold()
            if suffix == "percent":
                suffix = "%"
            unit = f"{prefix}{suffix}".strip() or header_unit
            return GridCellValue(
                raw=cleaned,
                is_null=False,
                numeric=dec,
                unit=unit,
                row_number=row_number,
                column_number=column_number,
                page_number=page_number,
            )
    return GridCellValue(
        raw=cleaned,
        is_null=False,
        numeric=None,
        unit=header_unit,
        row_number=row_number,
        column_number=column_number,
        page_number=page_number,
    )


def _cell_text(cell: object) -> str:
    if isinstance(cell, dict):
        return str(cell.get("text") or cell.get("content") or "").strip()
    return str(cell).strip()


def _extract_block_grid(
    block_dict: dict,
    filename: str,
) -> tuple[tuple[str, ...], list[VerifiedGridRow]] | str:
    if block_dict.get("status") != "evidence":
        return "unverified_table_block"
    kind, _context_lines, row_lines, reason = typed_content(block_dict, filename, None)
    if kind != "table" or reason is not None or not row_lines:
        return reason or "unverified_table_grid"

    raw_headers = block_dict.get("headers") or ()
    headers = tuple(" ".join(str(h).strip().split()) for h in raw_headers)
    if not headers or any(not h for h in headers):
        return "missing_table_headers"

    default_page = block_dict.get("page")
    if type(default_page) is not int or default_page < 1:
        return "missing_table_page"

    raw_rows = block_dict.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        return "empty_table_grid"

    rows: list[VerifiedGridRow] = []
    block_id = str(block_dict.get("id", ""))
    for r_idx, raw_row in enumerate(raw_rows, start=1):
        row_num = r_idx
        row_page = default_page
        cells_out: list[GridCellValue] = []
        coords: list[tuple[int, int, int]] = []
        if isinstance(raw_row, dict):
            rn = raw_row.get("row number")
            if type(rn) is int and rn > 0:
                row_num = rn
            raw_cells = raw_row.get("cells") or []
            if len(raw_cells) != len(headers):
                return "table_column_count_mismatch"
            for c_idx, cell in enumerate(raw_cells, start=1):
                if isinstance(cell, dict):
                    cr = cell.get("row number") if type(cell.get("row number")) is int else row_num
                    cc = cell.get("column number") if type(cell.get("column number")) is int else c_idx
                    cp = cell.get("page number")
                    if type(cp) is not int or cp < 1:
                        cp = default_page
                    txt = _cell_text(cell)
                else:
                    cr, cc, cp = row_num, c_idx, default_page
                    txt = _cell_text(cell)
                if c_idx == 1:
                    row_page = cp
                cells_out.append(parse_grid_cell(txt, row_number=cr, column_number=cc, page_number=cp))
                coords.append((cr, cc, cp))
        elif isinstance(raw_row, list):
            if len(raw_row) != len(headers):
                return "table_column_count_mismatch"
            for c_idx, cell in enumerate(raw_row, start=1):
                txt = _cell_text(cell)
                cells_out.append(parse_grid_cell(txt, row_number=row_num, column_number=c_idx, page_number=default_page))
                coords.append((row_num, c_idx, default_page))
        else:
            return "invalid_table_row_structure"
        rows.append(
            VerifiedGridRow(
                row_number=row_num,
                page_number=row_page,
                block_id=block_id,
                cells=tuple(cells_out),
                cell_coordinates=tuple(coords),
            )
        )
    return headers, rows


def load_verified_pdf_grid(
    pointer: CommitPointer,
    retained: CanonicalPublication,
    *,
    block_id: str,
    continuation_block_ids: tuple[str, ...] = (),
) -> tuple[VerifiedPdfGrid | None, str | None]:
    """Load and verify a canonical PDF table grid and optional multi-page continuations."""
    identity = (pointer.document_id, pointer.source_version, pointer.published_version)
    if retained.digest != pointer.canonical_digest or not retained.matches(identity):
        raise CorruptedArtifactError("Canonical PDF identity mismatch")

    artifact = CanonicalArtifact.model_validate_json(retained.chunked)
    filename = artifact.filename or "doc.pdf"
    blocks = artifact.blocks

    primary = blocks.get(block_id)
    if primary is None:
        return None, "missing_table_block"
    primary_dict = primary.model_dump()
    if primary_dict.get("type") != "table":
        return None, "not_a_table_block"

    first = _extract_block_grid(primary_dict, filename)
    if isinstance(first, str):
        return None, first
    headers, all_rows = first

    for cont_id in continuation_block_ids:
        cont = blocks.get(cont_id)
        if cont is None:
            return None, "missing_table_continuation"
        cont_dict = cont.model_dump()
        if cont_dict.get("type") != "table":
            return None, "invalid_table_continuation"
        parsed = _extract_block_grid(cont_dict, filename)
        if isinstance(parsed, str):
            return None, parsed
        cont_headers, cont_rows = parsed
        if cont_headers != headers:
            return None, "table_continuation_header_mismatch"
        all_rows.extend(cont_rows)

    return VerifiedPdfGrid(
        document_id=pointer.document_id,
        artifact_id=retained.digest,
        source_version=pointer.source_version,
        published_version=pointer.published_version,
        block_id=block_id,
        headers=headers,
        rows=tuple(all_rows),
    ), None
