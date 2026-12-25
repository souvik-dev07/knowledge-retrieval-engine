"""Canonical PDF table grid loader with multi-page continuity and unit verification."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from time import monotonic

from phase2.contracts import CanonicalArtifact
from phase2.embedding.preparation.serializers.evidence import typed_content
from phase2.pipeline.canonical import CanonicalPublication
from phase2.pipeline.contracts import CommitPointer, CorruptedArtifactError

_NULL_TOKENS = frozenset({"", "-", "—", "–", "n/a", "na", "null", "none"})
_NUM_WITH_UNIT_RE = re.compile(
    r"^\s*(?P<prefix>[$€£¥])?\s*(?P<num>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?P<suffix>%|percent|million|billion|thousand|usd|eur|gbp|kg|g|mg|cm|mm|m|km|ms|s|h|mw|kw|gw|w|kwh|l|ml|ha|km²|m²|°c|°f)?\s*$",
    re.IGNORECASE,
)


# A metric's printed parenthetic measurement unit is schema, not a synonym.
# Exclude free-form parentheses (categories, geography or notes).
_HEADER_UNIT_RE = re.compile(
    r"^(.+?)\s*\((%|percent|kg|g|mg|m|cm|mm|km|ms|s|h|mw|kw|gw|w|kwh|usd|eur|gbp|l|ml|ha|km²|m²|°c|°f)\)\s*$",
    re.IGNORECASE,
)

def metric_header_unit(header: str) -> tuple[str, str | None]:
    match = _HEADER_UNIT_RE.fullmatch(header)
    if not match:
        return header, None
    metric, unit = match.groups()
    return metric.strip(), "%" if unit.casefold() == "percent" else unit.casefold()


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


def verified_pdf_data_rows(grid: VerifiedPdfGrid, artifact, block_ids: tuple[str,...]):
    """For exact record selection, exclude only independently bound header rows.

    Positioned grid publications already separate headers from body. A native
    physical occupancy proof verifies cell content, not a free-form header
    name: its declared header must equal the first verified physical row.
    """
    rows=list(grid.rows)
    for bid in block_ids:
        block=artifact.blocks.get(bid)
        if block is None:return None,"missing_table_block"
        extra=block.model_extra or {}
        if extra.get("native_grid_proof")!="physical_cells_and_span_occupancy":continue
        if extra.get("table_provenance")!="source_positions" or extra.get("grid_verified") is not True:
            return None,"table_grid_unverified"
        first=next((row for row in rows if row.block_id==bid),None)
        declared=extra.get("headers") or []
        if (first is None or not isinstance(declared,(list,tuple)) or any(not isinstance(h,str) for h in declared)
                or [c.raw for c in first.cells]!=[" ".join(h.split()) for h in declared]
                or any(c.is_null for c in first.cells)):
            return None,"native_table_header_source_unverified"
        rows.remove(first)
    return tuple(rows),None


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
            explicit = f"{prefix}{suffix}".strip()
            unit = explicit or header_unit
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


def _data_cell_text(cell: object, *, native_proof: bool) -> str | None:
    """Use the same direct native child content that Phase 1 and the index attest.

    A missing/unreadable cell is not a null value. Nested children and merged
    data cells require their own structural proof and remain unsupported here.
    """
    if not isinstance(cell, dict):
        return None if native_proof else _cell_text(cell)
    for field in ("rowspan", "colspan", "row span", "column span"):
        if field in cell and (type(cell[field]) is not int or cell[field] != 1):
            return None
    if native_proof or "kids" in cell:
        kids = cell.get("kids")
        if (not isinstance(kids, list)
                or any(not isinstance(child, dict) or not isinstance(child.get("content"), str)
                       or any(child.get(key) for key in ("kids", "list items", "children", "rows", "cells"))
                       for child in kids)):
            return None
        raw = "\n".join(child["content"] for child in kids)
        top = [cell[key] for key in ("text", "content") if key in cell and cell[key] is not None]
        if any(not isinstance(value, str) or " ".join(value.split()) != " ".join(raw.split()) for value in top):
            return None
        # Only a positive native physical-cell proof authorizes a children-only
        # value. Legacy grids with already bound explicit text remain usable.
        if not native_proof and not top:
            return None
        return raw
    return _cell_text(cell)


def _extract_block_grid(
    block_dict: dict,
    filename: str,
    *,
    max_rows: int,
    deadline: float | None,
) -> tuple[tuple[str, ...], list[VerifiedGridRow]] | str:
    if block_dict.get("status") != "evidence":
        return "unverified_table_block"
    if block_dict.get("grid_verified") is not True:
        return "table_grid_unverified"
    if block_dict.get("native_header_role_unverified") is True:
        return "native_table_header_role_unverified"
    if block_dict.get("grid_coverage", "complete") != "complete" or block_dict.get("grid_complete") is False:
        return "incomplete_table_grid"
    native_proof = block_dict.get("native_grid_proof") == "physical_cells_and_span_occupancy"
    if native_proof and block_dict.get("table_provenance") != "source_positions":
        return "native_table_provenance_mismatch"
    raw_rows = block_dict.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        return "empty_table_grid"
    if len(raw_rows) > max_rows:
        return "scan_row_budget_exceeded"
    kind, _context_lines, row_lines, reason = typed_content(block_dict, filename, None)
    if kind != "table" or reason is not None or not row_lines:
        return reason or "unverified_table_grid"

    raw_headers = block_dict.get("headers") or ()
    headers = tuple(" ".join(str(h).strip().split()) for h in raw_headers)
    if not headers:
        return "missing_table_headers"
    if any(not h for h in headers):
        if (headers[0] != "" or any(not h for h in headers[1:])
                or not block_dict.get("unnamed_stub_column") or not block_dict.get("grid_verified")
                or block_dict.get("table_provenance") != "source_positions"
                or "Column 1 (unnamed)" in headers[1:]):
            return "missing_table_headers"
        # Display-only label for an explicitly verified physical stub column.
        headers = ("Column 1 (unnamed)", *headers[1:])

    default_page = block_dict.get("page")
    if type(default_page) is not int or default_page < 1:
        return "missing_table_page"

    # Physical group headers are not data records. Their indexes may only
    # be declared for independently verified source-positioned grids, and
    # the actual source row must be exactly one full-width label.
    non_data = block_dict.get("non_data_row_numbers", [])
    if not isinstance(non_data, list) or any(type(i) is not int or not 1 <= i <= len(raw_rows) for i in non_data):
        return "invalid_table_row_groups"
    if non_data and (not block_dict.get("grid_verified") or block_dict.get("table_provenance") != "source_positions"
                     or len(non_data) != len(set(non_data))):
        return "invalid_table_row_groups"
    skipped = set(non_data)
    rows: list[VerifiedGridRow] = []
    block_id = str(block_dict.get("id", ""))
    for r_idx, raw_row in enumerate(raw_rows, start=1):
        if deadline is not None and monotonic() >= deadline:
            return "query_deadline_exceeded"
        if r_idx in skipped:
            if (not isinstance(raw_row, list) or len(raw_row) != 1
                    or not isinstance(cell := raw_row[0], dict) or cell.get("colspan") != len(headers)
                    or cell.get("rowspan", 1) != 1 or not _cell_text(cell)):
                return "invalid_table_row_groups"
            continue
        row_num = r_idx
        row_page = default_page
        cells_out: list[GridCellValue] = []
        coords: list[tuple[int, int, int]] = []
        if isinstance(raw_row, dict):
            rn = raw_row.get("row number")
            if rn is not None and (type(rn) is not int or rn < 1):
                return "invalid_table_coordinates"
            row_num = rn if rn is not None else r_idx
            raw_cells = raw_row.get("cells") or []
            if len(raw_cells) != len(headers):
                return "table_column_count_mismatch"
            for c_idx, cell in enumerate(raw_cells, start=1):
                if isinstance(cell, dict):
                    cr = cell.get("row number", row_num)
                    cc = cell.get("column number", c_idx)
                    cp = cell.get("page number")
                    if cp is None:
                        cp = default_page
                    if (type(cp) is not int or cp < 1 or type(cr) is not int or type(cc) is not int
                            or cr != row_num or cc != c_idx):
                        return "invalid_table_coordinates"
                    txt = _data_cell_text(cell, native_proof=native_proof)
                else:
                    cr, cc, cp = row_num, c_idx, default_page
                    txt = _data_cell_text(cell, native_proof=native_proof)
                if txt is None:
                    return "unverified_table_cell_text"
                if c_idx == 1:
                    row_page = cp
                if cp != row_page or cp < default_page:
                    return "invalid_table_coordinates"
                cells_out.append(parse_grid_cell(txt, row_number=cr, column_number=cc, page_number=cp, header_unit=metric_header_unit(headers[c_idx-1])[1]))
                coords.append((cr, cc, cp))
        elif isinstance(raw_row, list):
            if len(raw_row) != len(headers):
                return "table_column_count_mismatch"
            for c_idx, cell in enumerate(raw_row, start=1):
                txt = _data_cell_text(cell, native_proof=native_proof)
                if txt is None:
                    return "unverified_table_cell_text"
                cells_out.append(parse_grid_cell(txt, row_number=row_num, column_number=c_idx, page_number=default_page, header_unit=metric_header_unit(headers[c_idx-1])[1]))
                coords.append((row_num, c_idx, default_page))
        else:
            return "invalid_table_row_structure"
        if rows and (row_num <= rows[-1].row_number
                     or row_num - rows[-1].row_number - 1 != sum(rows[-1].row_number < i < row_num for i in skipped)
                     or row_page not in (rows[-1].page_number, rows[-1].page_number + 1)):
            return "incomplete_or_duplicate_grid_rows"
        rows.append(
            VerifiedGridRow(
                row_number=row_num,
                page_number=row_page,
                block_id=block_id,
                cells=tuple(cells_out),
                cell_coordinates=tuple(coords),
            )
        )
    return (headers, rows) if rows else "empty_table_grid"


def load_verified_pdf_grid(
    pointer: CommitPointer,
    retained: CanonicalPublication,
    *,
    block_id: str,
    continuation_block_ids: tuple[str, ...] = (),
    max_rows: int = 100_000,
    deadline: float | None = None,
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
    if primary_dict.get("continues_block_id"):
        return None, "table_continuation_requires_root"

    successors: dict[str, list[str]] = {}
    for candidate_id, candidate in blocks.items():
        previous = (candidate.model_extra or {}).get("continues_block_id")
        if candidate.type == "table" and previous is not None:
            successors.setdefault(str(previous), []).append(str(candidate_id))
    chain: list[str] = []
    previous = block_id
    while next_ids := successors.get(previous):
        if len(next_ids) != 1 or next_ids[0] in {block_id, *chain}:
            return None, "ambiguous_table_continuation"
        previous = next_ids[0]
        chain.append(previous)
    if continuation_block_ids != tuple(chain):
        return None, "table_continuation_identity_or_coverage_mismatch"
    if (blocks[previous].model_extra or {}).get("continues_on_next_page"):
        return None, "incomplete_table_continuation"

    first = _extract_block_grid(primary_dict, filename, max_rows=max_rows, deadline=deadline)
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
        parsed = _extract_block_grid(cont_dict, filename, max_rows=max_rows - len(all_rows), deadline=deadline)
        if isinstance(parsed, str):
            return None, parsed
        cont_headers, cont_rows = parsed
        if cont_headers != headers:
            return None, "table_continuation_header_mismatch"
        if (cont_rows[0].page_number != all_rows[-1].page_number + 1
                or cont_rows[0].row_number != all_rows[-1].row_number + 1):
            return None, "table_continuation_order_or_coverage_mismatch"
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
