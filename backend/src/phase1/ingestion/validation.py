"""Upload and format validation helpers for Phase One."""

import hashlib
import json
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath

from config import settings
from pypdf import PdfReader

__all__ = [
    "ALLOWED_PDF_MIME_TYPES",
    "ALLOWED_UPLOAD_EXTENSIONS",
    "PLAIN_TEXT_EXTENSIONS",
    "ValidatedFile",
    "sanitize_filename",
    "validate_file_bytes",
    "validate_s3_upload_binding",
]

ALLOWED_PDF_MIME_TYPES = frozenset({"application/pdf", "application/x-pdf"})
PLAIN_TEXT_EXTENSIONS = frozenset({
    ".txt",
    ".log",
    ".md",
    ".json",
    ".ps1",
    ".psm1",
    ".psd1",
    ".sh",
    ".bash",
    ".zsh",
    ".bat",
    ".cmd",
    ".vbs",
    ".vbe",
    ".js",
    ".jse",
    ".wsf",
    ".wsh",
    ".py",
    ".rb",
    ".pl",
    ".php",
})
ALLOWED_UPLOAD_EXTENSIONS = frozenset({
    ".pdf",
    ".csv",
    ".xlsx",
    ".xlsm",
    ".xls",
    ".docx",
    ".pptx",
}) | PLAIN_TEXT_EXTENSIONS

_ZIP_OFFICE_EXTENSIONS = frozenset({".docx", ".xlsx", ".xlsm", ".pptx"})
_ZIP_MAGIC = b"PK\x03\x04"
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


@dataclass(frozen=True, slots=True)
class ValidatedFile:
    """Result of validating raw file bytes against expected extension and size limits."""

    extension: str
    sha256: str
    size_bytes: int
    page_count: int | None = None
    detected_format: str = ""


def sanitize_filename(filename: str) -> str:
    """Validate and return a safe single-segment filename without path traversal."""
    if not filename or "\x00" in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Invalid filename: {filename!r}")
    name = PurePosixPath(filename).name
    if name in ("", ".", "..") or name != filename:
        raise ValueError(f"Invalid filename: {filename!r}")
    return name


def validate_s3_upload_binding(
    *,
    workspace_id: str,
    document_id: str,
    filename: str,
    s3_key: str,
    s3_bucket: str,
    expected_bucket: str,
) -> str:
    """Bind an upload completion request to the authorized workspace, document, bucket, and key."""
    if not workspace_id or "/" in workspace_id or "\\" in workspace_id or ".." in workspace_id:
        raise ValueError("Invalid workspace_id")
    if not document_id or "/" in document_id or "\\" in document_id or ".." in document_id:
        raise ValueError("Invalid document_id")
    safe_name = sanitize_filename(filename)
    if not expected_bucket or s3_bucket != expected_bucket:
        raise ValueError(f"Unauthorized S3 bucket {s3_bucket!r}; expected {expected_bucket!r}")
    if not s3_key or "\\" in s3_key or "\x00" in s3_key:
        raise ValueError(f"Invalid S3 key: {s3_key!r}")
    parts = PurePosixPath(s3_key).parts
    if ".." in parts or len(parts) not in (4, 5):
        raise ValueError(f"S3 key does not match authorized upload layout: {s3_key!r}")
    if parts[0] != "uploads" or parts[1] != workspace_id or parts[2] != document_id or parts[-1] != safe_name:
        raise ValueError(f"S3 key {s3_key!r} is not bound to workspace={workspace_id!r} document={document_id!r}")
    return safe_name


def validate_file_bytes(
    data: bytes,
    filename: str,
    *,
    content_type: str | None = None,
    max_size_bytes: int | None = None,
) -> ValidatedFile:
    """Validate actual file type, magic bytes, structure, and size before parsing."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}': {safe_name}")

    limit = max_size_bytes if max_size_bytes is not None else settings.PDF_MAX_SIZE_BYTES
    if not data:
        raise ValueError(f"File is empty: {safe_name}")
    if len(data) > limit:
        raise ValueError(f"File exceeds max size ({limit} bytes): {safe_name}")

    sha256 = hashlib.sha256(data).hexdigest()

    if ext == ".pdf":
        if content_type is not None:
            normalized_mime = content_type.split(";")[0].strip().lower()
            if normalized_mime not in ALLOWED_PDF_MIME_TYPES:
                raise ValueError(f"Invalid PDF content type: {content_type}")
        if not data.lstrip().startswith(b"%PDF"):
            raise ValueError(f"Invalid PDF header: {safe_name}")
        try:
            reader = PdfReader(BytesIO(data), strict=False)
            page_count = len(reader.pages)
        except Exception as exc:
            raise ValueError(f"Corrupt or unreadable PDF '{safe_name}': {exc}") from exc
        if page_count <= 0:
            raise ValueError(f"PDF has no pages: {safe_name}")
        return ValidatedFile(ext, sha256, len(data), page_count=page_count, detected_format="pdf")

    if ext in _ZIP_OFFICE_EXTENSIONS:
        if not data.startswith(_ZIP_MAGIC) or not zipfile.is_zipfile(BytesIO(data)):
            raise ValueError(f"Invalid Office OpenXML container for '{safe_name}'")
        return ValidatedFile(ext, sha256, len(data), detected_format=ext.lstrip("."))

    if ext == ".xls":
        if not data.startswith(_OLE2_MAGIC):
            raise ValueError(f"Invalid XLS OLE2 header for '{safe_name}'")
        return ValidatedFile(ext, sha256, len(data), detected_format="xls")

    if ext == ".json":
        if b"\x00" in data:
            raise ValueError(f"Binary content in JSON file '{safe_name}'")
        try:
            json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON file '{safe_name}': {exc}") from exc
        return ValidatedFile(ext, sha256, len(data), detected_format="json")

    # Plain text / CSV / code files
    if b"\x00" in data:
        raise ValueError(f"Binary content detected in text file '{safe_name}'")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        if ext != ".csv":
            raise ValueError(f"Invalid UTF-8 text in '{safe_name}'")
        data.decode("latin-1")
    return ValidatedFile(ext, sha256, len(data), detected_format=ext.lstrip("."))


def validate_pdf_bytes(
    data: bytes,
    filename: str,
    content_type: str = "application/pdf",
) -> tuple[str, int]:
    """Validate raw PDF bytes and return (sha256_hex, page_count)."""
    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF uploads are supported: {filename}")
    validated = validate_file_bytes(data, filename, content_type=content_type)
    assert validated.page_count is not None
    return validated.sha256, validated.page_count
