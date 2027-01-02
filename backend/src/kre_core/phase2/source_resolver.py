"""Authorized content-hash-based source resolution (never guesses by filename stem)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

__all__ = [
    "AuthorizedSourceRecord",
    "SourceResolutionResult",
    "resolve_authorized_pdf",
    "sha256_file_full",
]


@dataclass(frozen=True)
class AuthorizedSourceRecord:
    """Explicit separation of workspace, logical source, content hash, version, storage, and display name."""

    workspace_id: str
    source_id: str
    content_hash: str  # Full 64-char lowercase SHA-256 of original uploaded bytes
    source_version: str
    storage_ref: str | None = None
    display_name: str = ""


@dataclass(frozen=True)
class SourceResolutionResult:
    status: Literal["resolved", "hash_mismatch", "missing", "unauthorized", "unavailable"]
    path: Path | None = None
    verified_sha256: str | None = None
    reason: str = ""


def sha256_file_full(path: Path) -> str:
    """Compute the full 64-char SHA-256 hex digest of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_within_roots(candidate: Path, allowed_roots: Sequence[Path]) -> bool:
    if not allowed_roots:
        return True
    resolved = candidate.resolve()
    return any(resolved.is_relative_to(r.resolve()) for r in allowed_roots)


def _is_valid_sha256(digest: str | None) -> bool:
    if not digest or len(digest) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in digest.lower())


def resolve_authorized_pdf(
    record: AuthorizedSourceRecord | None = None,
    *,
    explicit_pdf_path: Path | None = None,
    expected_sha256: str | None = None,
    allowed_roots: Sequence[Path] = (),
) -> SourceResolutionResult:
    """Resolve an original PDF strictly via explicit storage_ref/path + full SHA-256 verification.

    Never scans unrelated directories for a matching filename stem.
    """
    target_hash = (expected_sha256 or (record.content_hash if record is not None else "") or "").strip().lower()
    if target_hash and not _is_valid_sha256(target_hash):
        return SourceResolutionResult(status="unavailable", reason=f"invalid_sha256_digest_length:{len(target_hash)}")

    candidate: Path | None = None
    if explicit_pdf_path is not None:
        candidate = explicit_pdf_path
    elif record is not None and record.storage_ref:
        ref = record.storage_ref.strip()
        if ref.startswith("s3://"):
            return SourceResolutionResult(status="unavailable", reason="remote_s3_pdf_not_cached_locally")
        candidate = Path(ref)
    else:
        return SourceResolutionResult(status="unavailable", reason="missing_authorized_storage_ref")

    if not candidate.is_file():
        return SourceResolutionResult(status="missing", reason=f"source_file_not_found:{candidate.name}")

    try:
        resolved = candidate.resolve()
    except OSError as exc:
        return SourceResolutionResult(status="unavailable", reason=f"path_resolution_error:{exc}")

    if not _is_within_roots(resolved, allowed_roots):
        return SourceResolutionResult(status="unauthorized", reason="source_path_outside_allowed_roots")

    actual_hash = sha256_file_full(resolved)
    if target_hash and actual_hash != target_hash:
        return SourceResolutionResult(
            status="hash_mismatch",
            verified_sha256=actual_hash,
            reason=f"sha256_mismatch:expected={target_hash[:12]}!=actual={actual_hash[:12]}",
        )

    return SourceResolutionResult(
        status="resolved",
        path=resolved,
        verified_sha256=actual_hash,
        reason="verified_content_hash" if target_hash else "resolved_explicit_path_no_expected_hash",
    )
