"""Independent local OCR evidence acquisition, bbox validation, and disabled secondary verifier seam.

Preserves strict anti-self-certification:
- Local OCR text creates a RegionAttestation bound to exact source and crop hashes.
- OCR text alone never certifies an inferred graphical description.
- The optional secondary vision verifier remains disabled until paid execution is approved.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from phase1.repair.contracts import RegionAttestation
from phase1.repair.vision.rendering import PdfPageInfo, normalize_odl_bbox

__all__ = [
    "DisabledSecondaryVisionVerifier",
    "SecondaryVisionVerifier",
    "build_local_ocr_attestation",
    "tesseract_ocr_bytes",
    "validate_clamped_bbox",
]


def validate_clamped_bbox(
    bbox: object,
    page_info: PdfPageInfo,
) -> tuple[float, float, float, float] | None:
    """Validate an ODL bbox against source geometry and clamp partial overshoot safely.

    Rejects malformed, boolean, non-finite (NaN/Inf), inverted, zero-area, or completely
    non-overlapping boxes.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox):
        return None
    fx0, fy0, fx1, fy1 = (float(v) for v in bbox)
    if fx0 >= fx1 or fy0 >= fy1:
        return None
    if normalize_odl_bbox(bbox, page_info) is not None:
        return (fx0, fy0, fx1, fy1)
    mx0, my0, mx1, my1 = page_info.cropbox
    clamped = (max(mx0, fx0), max(my0, fy0), min(mx1, fx1), min(my1, fy1))
    if clamped[0] >= clamped[2] or clamped[1] >= clamped[3]:
        return None
    return clamped


def tesseract_ocr_bytes(
    image_bytes: bytes,
    *,
    lang: str = "eng",
    timeout_s: float = 30.0,
) -> str | None:
    """Run local Tesseract OCR on PNG bytes, returning None if unavailable or unreadable."""
    binary = shutil.which("tesseract")
    if binary is None or not image_bytes:
        return None
    with TemporaryDirectory(prefix="kre-tess-") as tmpdir:
        img_path = Path(tmpdir) / "crop.png"
        img_path.write_bytes(image_bytes)
        try:
            proc = subprocess.run(
                [binary, str(img_path), "stdout", "-l", lang, "--psm", "6"],
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_s,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        text = proc.stdout.strip()
        return text or None


def build_local_ocr_attestation(
    *,
    pdf_sha256: str,
    page: int,
    bbox: tuple[float, float, float, float],
    crop_bytes: bytes,
    ocr_fn: Callable[[bytes], str | None] = tesseract_ocr_bytes,
) -> RegionAttestation | None:
    """Acquire an independent local-OCR RegionAttestation bound to exact source and crop hashes."""
    if not pdf_sha256 or not crop_bytes or page < 1:
        return None
    text = ocr_fn(crop_bytes)
    if text is None or not text.strip():
        return None
    return RegionAttestation(
        pdf_sha256=pdf_sha256,
        page=page,
        bbox=bbox,
        crop_sha256=sha256(crop_bytes).hexdigest(),
        transcription=text.strip(),
    )


class SecondaryVisionVerifier(Protocol):
    """Optional independent secondary verifier for handwriting, complex formulas, or graphics."""

    def verify_region(
        self,
        *,
        pdf_sha256: str,
        page: int,
        bbox: tuple[float, float, float, float],
        crop_bytes: bytes,
        kind: str,
    ) -> RegionAttestation | None: ...


class DisabledSecondaryVisionVerifier:
    """Fail-closed placeholder keeping paid secondary verification disabled pending approval."""

    def verify_region(
        self,
        *,
        pdf_sha256: str,
        page: int,
        bbox: tuple[float, float, float, float],
        crop_bytes: bytes,
        kind: str,
    ) -> RegionAttestation | None:
        return None
