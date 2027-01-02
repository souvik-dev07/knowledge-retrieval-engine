import hashlib
import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from src.kre_core.aws.s3 import S3Storage

__all__ = [
    "SourceFormat",
    "UploadService",
    "UploadValidationError",
    "ValidatedUpload",
]

logger = logging.getLogger(__name__)

_DEFAULT_MAX_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class SourceFormat(StrEnum):
    PDF = "pdf"
    CSV = "csv"
    XLSX = "xlsx"
    XLSM = "xlsm"
    XLS = "xls"
    DOCX = "docx"
    PPTX = "pptx"
    TXT = "txt"


_EXT_TO_FORMAT: dict[str, SourceFormat] = {
    ".pdf": SourceFormat.PDF,
    ".csv": SourceFormat.CSV,
    ".xlsx": SourceFormat.XLSX,
    ".xlsm": SourceFormat.XLSM,
    ".xls": SourceFormat.XLS,
    ".docx": SourceFormat.DOCX,
    ".pptx": SourceFormat.PPTX,
    ".txt": SourceFormat.TXT,
    ".md": SourceFormat.TXT,
    ".markdown": SourceFormat.TXT,
    ".log": SourceFormat.TXT,
}

_FORMAT_TO_CONTENT_TYPE: dict[SourceFormat, str] = {
    SourceFormat.PDF: "application/pdf",
    SourceFormat.CSV: "text/csv",
    SourceFormat.XLSX: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    SourceFormat.XLSM: "application/vnd.ms-excel.sheet.macroEnabled.12",
    SourceFormat.XLS: "application/vnd.ms-excel",
    SourceFormat.DOCX: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    SourceFormat.PPTX: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    SourceFormat.TXT: "text/plain",
}


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails format, magic-byte, size, or integrity checks."""


@dataclass(frozen=True)
class ValidatedUpload:
    """Validated immutable source reference bound to workspace, version, and SHA-256."""

    workspace_id: str
    source_id: str
    source_version: str
    file_name: str
    local_path: Path
    source_format: SourceFormat
    content_type: str
    size_bytes: int
    content_hash: str
    s3_bucket: str | None = None
    s3_key: str | None = None
    s3_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_id": self.workspace_id,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "file_name": self.file_name,
            "source_format": str(self.source_format),
            "content_type": self.content_type,
            "size_bytes": self.size_bytes,
            "content_hash": self.content_hash,
            "s3_bucket": self.s3_bucket,
            "s3_key": self.s3_key,
            "s3_url": self.s3_url,
        }


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_filename(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name).strip("._")
    return cleaned or "document"


def _detect_and_verify_format(path: Path) -> SourceFormat:
    """Validate actual file signature using extension only as a hint (REFACTOR.md §3.1)."""
    ext = path.suffix.lower()
    hint = _EXT_TO_FORMAT.get(ext)
    if hint is None:
        supported = ", ".join(sorted(_EXT_TO_FORMAT))
        raise UploadValidationError(
            f"Unsupported file extension {ext!r}. Supported: {supported}"
        )

    with path.open("rb") as fh:
        head = fh.read(4096)

    if not head:
        raise UploadValidationError(f"File is empty: {path.name!r}")

    if hint is SourceFormat.PDF:
        if not head.startswith(b"%PDF-"):
            raise UploadValidationError(
                f"File {path.name!r} has .pdf extension but invalid PDF header."
            )
        return SourceFormat.PDF

    if hint in {SourceFormat.XLSX, SourceFormat.XLSM, SourceFormat.DOCX, SourceFormat.PPTX}:
        if not head.startswith(_ZIP_MAGICS):
            raise UploadValidationError(
                f"File {path.name!r} has {ext} extension but is not a valid OOXML/ZIP archive."
            )
        return hint

    if hint is SourceFormat.XLS:
        if not head.startswith(_OLE2_MAGIC):
            raise UploadValidationError(
                f"File {path.name!r} has .xls extension but invalid OLE2 header."
            )
        return SourceFormat.XLS

    # CSV / TXT: reject binary null bytes.
    if b"\x00" in head:
        raise UploadValidationError(
            f"File {path.name!r} has {ext} extension but contains binary null bytes."
        )
    return hint


class UploadService:
    """Validates uploaded files and optionally persists them to S3 with immutable identity."""

    def __init__(
        self,
        *,
        storage: S3Storage | None = None,
        max_size_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
    ) -> None:
        if max_size_bytes < 1:
            raise ValueError("max_size_bytes must be positive.")
        self._storage = storage
        self.max_size_bytes = max_size_bytes

    def _get_storage(self) -> S3Storage:
        if self._storage is None:
            self._storage = S3Storage()
        return self._storage

    def validate_and_upload(
        self,
        file_path: Path,
        *,
        workspace_id: str,
        source_id: str | None = None,
        source_version: str = "v1",
        upload_to_s3: bool = True,
    ) -> ValidatedUpload:
        """Validate file type, magic bytes, size, and SHA-256; optionally upload to S3."""
        if not workspace_id or not workspace_id.strip():
            raise UploadValidationError("workspace_id is required.")
        resolved = file_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Upload file not found: {resolved}")

        size_bytes = resolved.stat().st_size
        if size_bytes == 0:
            raise UploadValidationError(f"File is empty: {resolved.name!r}")
        if size_bytes > self.max_size_bytes:
            raise UploadValidationError(
                f"File {resolved.name!r} exceeds size limit ({size_bytes} > {self.max_size_bytes} bytes)."
            )

        source_format = _detect_and_verify_format(resolved)
        content_hash = _sha256_file(resolved)
        resolved_source_id = source_id or f"{_safe_filename(resolved.stem)}-{content_hash[:12]}"
        content_type = _FORMAT_TO_CONTENT_TYPE[source_format]

        s3_bucket: str | None = None
        s3_key: str | None = None
        s3_url: str | None = None

        if upload_to_s3:
            safe_name = _safe_filename(resolved.name)
            target_key = (
                f"workspaces/{workspace_id.strip()}/sources/"
                f"{resolved_source_id}/{source_version}/{safe_name}"
            )
            s3 = self._get_storage()
            with resolved.open("rb") as fh:
                s3_key = s3.upload_file(target_key, fh, content_type=content_type)
            s3_bucket = s3.bucket_name
            s3_url = f"s3://{s3_bucket}/{s3_key}"
            logger.info("Uploaded %s -> %s (sha256=%s)", resolved.name, s3_url, content_hash[:12])

        return ValidatedUpload(
            workspace_id=workspace_id.strip(),
            source_id=resolved_source_id,
            source_version=source_version,
            file_name=resolved.name,
            local_path=resolved,
            source_format=source_format,
            content_type=content_type,
            size_bytes=size_bytes,
            content_hash=content_hash,
            s3_bucket=s3_bucket,
            s3_key=s3_key,
            s3_url=s3_url,
        )
