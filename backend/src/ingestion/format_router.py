from collections.abc import Callable
from pathlib import Path

from ingestion.adapters import (
    csv_adapter,
    docx_adapter,
    pdf_adapter,
    pptx_adapter,
    xls_adapter,
    xlsx_adapter,
)
from schemas.models import Chunk

SUPPORTED_FORMATS = {".pdf", ".docx", ".xlsx", ".xls", ".pptx", ".csv", ".txt", ".log"}
Adapter = Callable[[Path, str], list[Chunk]]


def _parse_plain_text(path: Path, document_id: str, **_kwargs) -> list[Chunk]:
    from phase1.extraction.plain_text import extract_plain_text_or_log

    raw = path.read_bytes()
    ext = path.suffix.lower() if path.suffix.lower() in {".txt", ".log"} else ".txt"
    _text, _struct, blocks = extract_plain_text_or_log(raw, extension=ext)
    return [
        Chunk(
            id=f"{document_id}:{blk['id']}",
            document_id=document_id,
            source_format=ext.lstrip("."),
            text=str(blk["content"]),
            element_type=str(blk["type"]),
            page_number=None,
            location_reference=f"lines {blk['line_start']}-{blk['line_end']}",
            metadata={
                "line_start": blk["line_start"],
                "line_end": blk["line_end"],
                "offset_start": blk["offset_start"],
                "offset_end": blk["offset_end"],
                "source_type": blk["type"],
            },
        )
        for blk in blocks
        if str(blk.get("content", "")).strip()
    ]


def route(path: Path) -> tuple[str, Adapter]:
    suffix = path.suffix.lower()
    adapters: dict[str, tuple[str, Adapter]] = {
        ".pdf": ("pdf", pdf_adapter.parse),
        ".docx": ("docx", docx_adapter.parse),
        ".xlsx": ("xlsx", xlsx_adapter.parse),
        ".xls": ("xls", xls_adapter.parse),
        ".pptx": ("pptx", pptx_adapter.parse),
        ".csv": ("csv", csv_adapter.parse),
        ".txt": ("txt", _parse_plain_text),
        ".log": ("log", _parse_plain_text),
    }
    try:
        return adapters[suffix]
    except KeyError as exc:
        raise ValueError(f"Unsupported format: {suffix or '<none>'}") from exc
