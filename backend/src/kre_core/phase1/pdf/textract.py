import logging
from dataclasses import dataclass
from typing import Any

from botocore.exceptions import ClientError

from src.kre_core.aws.client import get_aws_client
from src.kre_core.aws.config import get_aws_config

__all__ = [
    "Textract",
    "TextractError",
    "TextractTable",
]

logger = logging.getLogger(__name__)


class TextractError(RuntimeError):
    """Raised when an AWS Textract call fails."""


@dataclass(frozen=True)
class TextractTable:
    """Canonical structured table extracted from Textract TABLE/CELL/MERGED_CELL/WORD blocks.

    Markdown is generated strictly as a presentation layer from the canonical grid,
    preserving row/column spans, merged cells, hierarchical headers, and row groups.
    """

    rows: tuple[tuple[str, ...], ...]
    row_count: int
    column_count: int
    confidence: float
    cells: tuple[dict[str, Any], ...] = ()
    merged_cells: tuple[dict[str, Any], ...] = ()
    header_rows: tuple[int, ...] = ()
    row_groups: tuple[dict[str, Any], ...] = ()

    def to_markdown(self) -> str:
        """Render the canonical table grid as Markdown (presentation layer only)."""
        if not self.rows:
            return ""
        render_rows = [list(r) for r in self.rows]

        # Flatten multi-level column headers cleanly using ' / ' (e.g. 'BLEU / EN-DE').
        header_end = 1
        if len(self.header_rows) >= 2 and sorted(self.header_rows)[:2] == [1, 2]:
            parent = render_rows[0]
            child = render_rows[1]
            combined = [
                f"{p} / {c}" if (p and c and p != c) else (c or p)
                for p, c in zip(parent, child)
            ]
            body = render_rows[2:]
            header_end = 2
            header = combined
        else:
            header = render_rows[0]
            body = render_rows[header_end:]

        lines = [
            "| " + " | ".join(_escape_md_cell(c) for c in header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
        ]
        for row in body:
            lines.append("| " + " | ".join(_escape_md_cell(c) for c in row) + " |")
        return "\n".join(lines)

    def to_records(self) -> list[dict[str, Any]]:
        """Return canonical entity-to-value row records preserving row groups and headers."""
        if len(self.rows) < 2:
            return []
        if len(self.header_rows) >= 2 and sorted(self.header_rows)[:2] == [1, 2]:
            headers = [
                f"{p} / {c}" if (p and c and p != c) else (c or p)
                for p, c in zip(self.rows[0], self.rows[1])
            ]
            body_start = 2
        else:
            headers = list(self.rows[0])
            body_start = 1
        norm_headers = [h.strip() or f"col_{i + 1}" for i, h in enumerate(headers)]
        records: list[dict[str, Any]] = []
        for offset, row in enumerate(self.rows[body_start:], start=body_start + 1):
            row_group = next(
                (g["label"] for g in self.row_groups if g["start_row"] <= offset <= g["end_row"]),
                None,
            )
            values = {norm_headers[i]: row[i] for i in range(min(len(norm_headers), len(row)))}
            records.append({"row_index": offset, "row_group": row_group, "values": values})
        return records

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "confidence": round(self.confidence, 2),
            "header_rows": list(self.header_rows),
            "merged_cells": list(self.merged_cells),
            "row_groups": list(self.row_groups),
            "cells": list(self.cells),
            "records": self.to_records(),
            "markdown": self.to_markdown(),
        }


def _escape_md_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _extract_cell_text(cell: dict[str, Any], block_map: dict[str, dict[str, Any]]) -> str:
    words: list[str] = []
    for rel in cell.get("Relationships", []):
        if rel.get("Type") != "CHILD":
            continue
        for child_id in rel.get("Ids", []):
            child = block_map.get(child_id)
            if not child:
                continue
            btype = child.get("BlockType")
            if btype == "WORD":
                text = str(child.get("Text", "")).strip()
                if text:
                    words.append(text)
            elif btype == "SELECTION_ELEMENT" and child.get("SelectionStatus") == "SELECTED":
                words.append("[x]")
    return " ".join(words)


def _parse_tables(blocks: list[dict[str, Any]]) -> list[TextractTable]:
    block_map = {str(b["Id"]): b for b in blocks if "Id" in b}
    tables: list[TextractTable] = []

    for block in blocks:
        if block.get("BlockType") != "TABLE":
            continue

        grid: dict[tuple[int, int], str] = {}
        canonical_cells: list[dict[str, Any]] = []
        merged_cells: list[dict[str, Any]] = []
        header_row_set: set[int] = set()
        row_groups: list[dict[str, Any]] = []
        max_row = 0
        max_col = 0
        confidences: list[float] = []

        for rel in block.get("Relationships", []):
            rel_type = rel.get("Type")
            if rel_type not in {"CHILD", "MERGED_CELL"}:
                continue
            for child_id in rel.get("Ids", []):
                cell = block_map.get(child_id)
                if not cell:
                    continue
                btype = cell.get("BlockType")
                if btype == "MERGED_CELL":
                    r_idx = int(cell.get("RowIndex", 1))
                    c_idx = int(cell.get("ColumnIndex", 1))
                    r_span = int(cell.get("RowSpan", 1))
                    c_span = int(cell.get("ColumnSpan", 1))
                    # Collect text from child CELL blocks referenced by this MERGED_CELL.
                    parts: list[str] = []
                    for mrel in cell.get("Relationships", []):
                        if mrel.get("Type") != "CHILD":
                            continue
                        for sub_id in mrel.get("Ids", []):
                            sub = block_map.get(sub_id)
                            if sub and sub.get("BlockType") == "CELL":
                                txt = _extract_cell_text(sub, block_map)
                                if txt:
                                    parts.append(txt)
                    merged_text = " ".join(parts)
                    max_row = max(max_row, r_idx + r_span - 1)
                    max_col = max(max_col, c_idx + c_span - 1)
                    merged_cells.append({
                        "row_index": r_idx,
                        "col_index": c_idx,
                        "row_span": r_span,
                        "col_span": c_span,
                        "text": merged_text,
                    })
                    if c_idx == 1 and r_span > 1 and merged_text:
                        row_groups.append({
                            "label": merged_text,
                            "start_row": r_idx,
                            "end_row": r_idx + r_span - 1,
                            "row_span": r_span,
                        })
                    continue

                if btype != "CELL":
                    continue
                row_idx = int(cell.get("RowIndex", 1))
                col_idx = int(cell.get("ColumnIndex", 1))
                row_span = int(cell.get("RowSpan", 1))
                col_span = int(cell.get("ColumnSpan", 1))
                entity_types = [str(e) for e in cell.get("EntityTypes", [])]
                is_header = "COLUMN_HEADER" in entity_types
                if is_header:
                    header_row_set.add(row_idx)

                text = _extract_cell_text(cell, block_map)
                conf = float(cell["Confidence"]) if isinstance(cell.get("Confidence"), (int, float)) else 0.0
                if conf:
                    confidences.append(conf)

                max_row = max(max_row, row_idx + row_span - 1)
                max_col = max(max_col, col_idx + col_span - 1)

                canonical_cells.append({
                    "row_index": row_idx,
                    "col_index": col_idx,
                    "row_span": row_span,
                    "col_span": col_span,
                    "text": text,
                    "is_header": is_header,
                    "confidence": round(conf, 2),
                })

                # Record span-based merges and populate covered grid positions so headers
                # and row-group labels propagate cleanly in the presentation grid.
                if row_span > 1 or col_span > 1:
                    merged_cells.append({
                        "row_index": row_idx,
                        "col_index": col_idx,
                        "row_span": row_span,
                        "col_span": col_span,
                        "text": text,
                    })
                if col_idx == 1 and row_span > 1 and text:
                    row_groups.append({
                        "label": text,
                        "start_row": row_idx,
                        "end_row": row_idx + row_span - 1,
                        "row_span": row_span,
                    })

                for dr in range(row_span):
                    for dc in range(col_span):
                        target = (row_idx + dr, col_idx + dc)
                        if target not in grid or not grid[target]:
                            # Propagate header text across spanned columns and group labels across spanned rows.
                            if (dr == 0 and col_span > 1 and is_header) or (dc == 0 and row_span > 1 and col_idx == 1):
                                grid[target] = text
                            elif dr == 0 and dc == 0:
                                grid[target] = text

        if max_row == 0 or max_col == 0:
            continue

        # Apply MERGED_CELL spans AFTER all individual CELL blocks are loaded so split
        # headers (e.g. 'C=' + '12.5%' -> 'C= 12.5%') and multi-row entity groups
        # (e.g. 'DeiT-Tiny' spanning rows 3..5) overwrite partial/blank child cells cleanly.
        for mc in merged_cells:
            mc_text = str(mc.get("text", "")).strip()
            if not mc_text:
                continue
            r0 = int(mc["row_index"])
            c0 = int(mc["col_index"])
            rs = int(mc["row_span"])
            cs = int(mc["col_span"])
            is_hdr_merge = r0 in header_row_set and cs > 1
            is_group_merge = c0 == 1 and rs > 1
            if is_hdr_merge or is_group_merge:
                for dr in range(rs):
                    for dc in range(cs):
                        grid[(r0 + dr, c0 + dc)] = mc_text

        rows = tuple(
            tuple(grid.get((r, c), "") for c in range(1, max_col + 1))
            for r in range(1, max_row + 1)
        )
        avg_conf = sum(confidences) / len(confidences) if confidences else float(block.get("Confidence", 0.0))
        tables.append(
            TextractTable(
                rows=rows,
                row_count=max_row,
                column_count=max_col,
                confidence=avg_conf,
                cells=tuple(canonical_cells),
                merged_cells=tuple(merged_cells),
                header_rows=tuple(sorted(header_row_set)),
                row_groups=tuple(row_groups),
            )
        )
    return tables


class Textract:
    """AWS Textract adapter for extracting structured tables and OCR text from cropped regions."""

    def __init__(
        self,
        *,
        region_name: str | None = None,
        client: Any | None = None,
    ) -> None:
        cfg = get_aws_config()
        resolved_region = region_name or cfg.aws_region
        if not resolved_region or not resolved_region.strip():
            raise ValueError("AWS_REGION is required for Textract.")
        self.region_name: str = resolved_region.strip()
        self._client: Any | None = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = get_aws_client("textract", region_name=self.region_name)
        return self._client

    def extract_tables_from_bytes(self, image_bytes: bytes) -> list[TextractTable]:
        """Run Textract AnalyzeDocument (TABLES) on image bytes and return typed tables."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty.")
        try:
            response = self._get_client().analyze_document(
                Document={"Bytes": image_bytes},
                FeatureTypes=["TABLES"],
            )
        except ClientError as exc:
            raise TextractError("AWS Textract analyze_document failed.") from exc

        blocks = response.get("Blocks", [])
        if not isinstance(blocks, list):
            raise TextractError("AWS Textract response missing 'Blocks' list.")
        return _parse_tables(blocks)
