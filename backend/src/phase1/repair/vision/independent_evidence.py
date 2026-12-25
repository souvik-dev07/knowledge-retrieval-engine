"""Independent local OCR evidence acquisition, bbox validation, and disabled secondary verifier seam.

Preserves strict anti-self-certification:
- Local OCR text creates a RegionAttestation bound to exact source and crop hashes ONLY when
  per-word Tesseract confidence passes reliability gates.
- Garbled/cursive/low-confidence OCR is rejected and never certified.
- OCR text alone never certifies an inferred graphical description.
- The optional secondary vision verifier remains disabled until paid execution is approved.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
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
    "LocalOcrResult",
    "SecondaryVisionVerifier",
    "build_local_ocr_attestation",
    "tesseract_ocr_bytes",
    "tesseract_ocr_with_confidence",
    "validate_clamped_bbox",
]

MAX_OCR_IMAGE_BYTES = 16 * 1024 * 1024
DEFAULT_MIN_MEAN_CONFIDENCE = 70.0
DEFAULT_MAX_LOW_CONF_RATIO = 0.30


@dataclass(frozen=True, slots=True)
class LocalOcrResult:
    text: str
    mean_confidence: float
    word_count: int
    low_confidence_words: int
    is_reliable: bool
    reason: str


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


def _parse_tesseract_tsv(
    tsv_text: str,
    *,
    min_mean_confidence: float = DEFAULT_MIN_MEAN_CONFIDENCE,
    max_low_conf_ratio: float = DEFAULT_MAX_LOW_CONF_RATIO,
) -> LocalOcrResult:
    words: list[str] = []
    confs: list[float] = []
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
    for row in reader:
        raw_text = (row.get("text") or "").strip()
        if not raw_text:
            continue
        try:
            conf = float(row.get("conf", "-1"))
        except ValueError:
            continue
        if conf < 0:
            continue
        words.append(raw_text)
        confs.append(conf)
    if not words:
        return LocalOcrResult("", 0.0, 0, 0, False, "empty_ocr_output")
    mean_conf = sum(confs) / len(confs)
    low_count = sum(1 for c in confs if c < 50.0)
    low_ratio = low_count / len(confs)
    if mean_conf < min_mean_confidence:
        return LocalOcrResult(" ".join(words), mean_conf, len(words), low_count, False, "low_ocr_confidence")
    if low_ratio > max_low_conf_ratio:
        return LocalOcrResult(" ".join(words), mean_conf, len(words), low_count, False, "garbled_ocr_tokens")
    return LocalOcrResult(" ".join(words), mean_conf, len(words), low_count, True, "ok")


def tesseract_ocr_with_confidence(
    image_bytes: bytes,
    *,
    lang: str = "eng",
    timeout_s: float = 30.0,
    max_image_bytes: int = MAX_OCR_IMAGE_BYTES,
    min_mean_confidence: float = DEFAULT_MIN_MEAN_CONFIDENCE,
) -> LocalOcrResult | None:
    """Run local Tesseract OCR with TSV confidence scoring and hard resource/deadline bounds."""
    if not image_bytes:
        return None
    if len(image_bytes) > max_image_bytes:
        return LocalOcrResult("", 0.0, 0, 0, False, "ocr_image_size_exceeded")
    if timeout_s <= 0:
        return LocalOcrResult("", 0.0, 0, 0, False, "ocr_deadline_exceeded")
    binary = shutil.which("tesseract")
    if binary is None:
        return None
    with TemporaryDirectory(prefix="kre-tess-") as tmpdir:
        img_path = Path(tmpdir) / "crop.png"
        img_path.write_bytes(image_bytes)
        try:
            proc = subprocess.run(
                [binary, str(img_path), "stdout", "-l", lang, "--psm", "6", "tsv"],
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return LocalOcrResult("", 0.0, 0, 0, False, "ocr_deadline_exceeded")
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        return _parse_tesseract_tsv(proc.stdout, min_mean_confidence=min_mean_confidence)


def tesseract_ocr_bytes(
    image_bytes: bytes,
    *,
    lang: str = "eng",
    timeout_s: float = 30.0,
) -> str | None:
    """Run local Tesseract OCR on PNG bytes, returning text only when confidence gates pass."""
    result = tesseract_ocr_with_confidence(image_bytes, lang=lang, timeout_s=timeout_s)
    if result is None or not result.is_reliable:
        return None
    return result.text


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
