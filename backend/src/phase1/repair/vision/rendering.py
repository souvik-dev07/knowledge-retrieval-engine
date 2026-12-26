"""Source-backed PDF page inspection, coordinate normalization, and bounded crop rendering."""

import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from aws.bedrock import (
    MAX_BEDROCK_IMAGE_BYTES,
    MAX_BEDROCK_IMAGE_DIMENSION,
    MAX_BEDROCK_IMAGE_PIXELS,
)
from PIL import Image
from pypdf import PdfReader

__all__ = [
    "CropRequest",
    "PdfPageInfo",
    "RenderStats",
    "RenderedCrop",
    "inspect_pdf_pages",
    "normalize_odl_bbox",
    "render_page_crops",
]

_BOUNDS_TOLERANCE_PT = 2.0
_CROP_PADDING_PX = 8


@dataclass(frozen=True, slots=True)
class PdfPageInfo:
    page: int
    mediabox: tuple[float, float, float, float]
    cropbox: tuple[float, float, float, float]
    rotation: int


@dataclass(frozen=True, slots=True)
class CropRequest:
    target_id: str
    bbox: Sequence[float] | None = None
    padding_px: int = _CROP_PADDING_PX


@dataclass(frozen=True, slots=True)
class RenderedCrop:
    target_id: str
    page: int
    image_bytes: bytes
    used_full_page: bool
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class RenderStats:
    pages_rendered: int
    crops_created: int
    peak_temp_disk_bytes: int
    decoded_pixels: int


def inspect_pdf_pages(pdf_path: Path) -> dict[int, PdfPageInfo]:
    """Read physical 1-indexed page bounds and rotation from the original PDF."""
    reader = PdfReader(str(pdf_path), strict=False)
    pages: dict[int, PdfPageInfo] = {}
    for index, page in enumerate(reader.pages, start=1):
        mb = page.mediabox
        cb = page.cropbox or mb
        mediabox = (float(mb.left), float(mb.bottom), float(mb.right), float(mb.top))
        cropbox = (float(cb.left), float(cb.bottom), float(cb.right), float(cb.top))
        rotation = int(page.get("/Rotate", 0) or 0) % 360
        pages[index] = PdfPageInfo(page=index, mediabox=mediabox, cropbox=cropbox, rotation=rotation)
    return pages


def normalize_odl_bbox(
    bbox: object,
    page_info: PdfPageInfo,
) -> tuple[float, float, float, float] | None:
    """Validate an ODL [x0, y0, x1, y1] bottom-left PDF-point bbox and convert to top-left [0..1]."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox):
        return None
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if x0 >= x1 or y0 >= y1:
        return None

    mx0, my0, mx1, my1 = page_info.cropbox
    pw = mx1 - mx0
    ph = my1 - my0
    if pw <= 0 or ph <= 0:
        return None

    # Reject completely out-of-bounds boxes; clamp minor rounding overshoot within tolerance.
    if (
        x1 <= mx0 - _BOUNDS_TOLERANCE_PT
        or x0 >= mx1 + _BOUNDS_TOLERANCE_PT
        or y1 <= my0 - _BOUNDS_TOLERANCE_PT
        or y0 >= my1 + _BOUNDS_TOLERANCE_PT
    ):
        return None
    if (
        x0 < mx0 - _BOUNDS_TOLERANCE_PT
        or x1 > mx1 + _BOUNDS_TOLERANCE_PT
        or y0 < my0 - _BOUNDS_TOLERANCE_PT
        or y1 > my1 + _BOUNDS_TOLERANCE_PT
    ):
        return None

    cx0 = max(mx0, min(mx1, x0))
    cx1 = max(mx0, min(mx1, x1))
    cy0 = max(my0, min(my1, y0))
    cy1 = max(my0, min(my1, y1))
    if cx0 >= cx1 or cy0 >= cy1:
        return None

    nx0 = (cx0 - mx0) / pw
    nx1 = (cx1 - mx0) / pw
    ny0_top = (my1 - cy1) / ph
    ny1_top = (my1 - cy0) / ph

    rot = page_info.rotation % 360
    if rot == 90:
        rx0, ry0, rx1, ry1 = 1.0 - ny1_top, nx0, 1.0 - ny0_top, nx1
    elif rot == 180:
        rx0, ry0, rx1, ry1 = 1.0 - nx1, 1.0 - ny1_top, 1.0 - nx0, 1.0 - ny0_top
    elif rot == 270:
        rx0, ry0, rx1, ry1 = ny0_top, 1.0 - nx1, ny1_top, 1.0 - nx0
    else:
        rx0, ry0, rx1, ry1 = nx0, ny0_top, nx1, ny1_top

    rx0 = max(0.0, min(1.0, rx0))
    ry0 = max(0.0, min(1.0, ry0))
    rx1 = max(0.0, min(1.0, rx1))
    ry1 = max(0.0, min(1.0, ry1))
    if rx0 >= rx1 or ry0 >= ry1:
        return None
    return (rx0, ry0, rx1, ry1)


def _encode_bounded_png(
    image: Image.Image,
    *,
    max_bytes: int,
    max_pixels: int,
) -> tuple[bytes, int, int]:
    current = image
    w, h = current.size
    # Pad extreme aspect ratios onto a white canvas (safe margin below Nova Lite's 20:1 limit)
    # without stretching or cropping any source pixels.
    max_ratio = 16.0
    if w > 0 and h > 0 and (w / h > max_ratio or h / w > max_ratio):
        new_w = max(w, math.ceil(h * (1.0 / max_ratio)))
        new_h = max(h, math.ceil(w / max_ratio))
        canvas = Image.new("RGB", (new_w, new_h), (255, 255, 255))
        paste_src = current.convert("RGB") if current.mode != "RGB" else current
        canvas.paste(paste_src, ((new_w - w) // 2, (new_h - h) // 2))
        current = canvas
        w, h = current.size
    if w > MAX_BEDROCK_IMAGE_DIMENSION or h > MAX_BEDROCK_IMAGE_DIMENSION or w * h > max_pixels:
        scale = min(
            MAX_BEDROCK_IMAGE_DIMENSION / max(w, 1),
            MAX_BEDROCK_IMAGE_DIMENSION / max(h, 1),
            math.sqrt(max_pixels / max(w * h, 1)),
        )
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        current = current.resize(new_size, Image.Resampling.LANCZOS)

    for _ in range(5):
        buf = BytesIO()
        current.save(buf, format="PNG", optimize=True)
        raw = buf.getvalue()
        if len(raw) <= max_bytes:
            return raw, current.size[0], current.size[1]
        cw, ch = current.size
        if cw <= 64 or ch <= 64:
            break
        current = current.resize((max(1, int(cw * 0.75)), max(1, int(ch * 0.75))), Image.Resampling.LANCZOS)

    raise ValueError("Rendered image exceeds maximum byte limit even after downscaling")


def render_page_crops(
    pdf_path: Path,
    page: int,
    page_info: PdfPageInfo,
    requests: Sequence[CropRequest],
    *,
    dpi: int = 150,
    max_image_bytes: int = MAX_BEDROCK_IMAGE_BYTES,
    max_decoded_pixels: int = MAX_BEDROCK_IMAGE_PIXELS,
    max_temp_disk_bytes: int | None = None,
    timeout_s: float = 30.0,
) -> tuple[dict[str, RenderedCrop], RenderStats]:
    """Render one PDF page once via pdftoppm, produce bounded crops, and clean up temp disk."""
    if not requests:
        return {}, RenderStats(0, 0, 0, 0)

    with TemporaryDirectory(prefix="kre-render-") as tmpdir:
        prefix = Path(tmpdir) / f"page-{page}"
        cmd = [
            "pdftoppm",
            "-cropbox",
            "-png",
            "-r",
            str(dpi),
            "-f",
            str(page),
            "-l",
            str(page),
            "-singlefile",
            str(pdf_path),
            str(prefix),
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=timeout_s)
        png_path = prefix.with_suffix(".png")
        if not png_path.exists():
            raise RuntimeError(f"pdftoppm did not produce rendered image for page {page}")

        temp_bytes = png_path.stat().st_size
        if max_temp_disk_bytes is not None and temp_bytes > max_temp_disk_bytes:
            raise ValueError(f"Rendered page {page} exceeds temporary disk limit")
        results: dict[str, RenderedCrop] = {}
        full_page_cache: tuple[bytes, int, int] | None = None
        crop_cache: dict[tuple[tuple[float, float, float, float], int], tuple[bytes, int, int]] = {}

        with Image.open(png_path) as full_img:
            img_w, img_h = full_img.size
            decoded_pixels = img_w * img_h
            if decoded_pixels > max_decoded_pixels:
                raise ValueError(f"Rendered page {page} exceeds decoded pixel limit ({decoded_pixels} > {max_decoded_pixels})")

            for req in requests:
                norm = normalize_odl_bbox(req.bbox, page_info) if req.bbox is not None else None
                if norm is not None:
                    pad = max(0, req.padding_px)
                    cache_key = (norm, pad)
                    cached = crop_cache.get(cache_key)
                    if cached is not None:
                        raw, cw, ch = cached
                        results[req.target_id] = RenderedCrop(
                            target_id=req.target_id,
                            page=page,
                            image_bytes=raw,
                            used_full_page=False,
                            width=cw,
                            height=ch,
                        )
                        continue
                    px0 = max(0, int(math.floor(norm[0] * img_w)) - pad)
                    py0 = max(0, int(math.floor(norm[1] * img_h)) - pad)
                    px1 = min(img_w, int(math.ceil(norm[2] * img_w)) + pad)
                    py1 = min(img_h, int(math.ceil(norm[3] * img_h)) + pad)
                    if px1 > px0 and py1 > py0:
                        with full_img.crop((px0, py0, px1, py1)) as cropped:
                            raw, cw, ch = _encode_bounded_png(
                                cropped, max_bytes=max_image_bytes, max_pixels=max_decoded_pixels
                            )
                        crop_cache[cache_key] = (raw, cw, ch)
                        results[req.target_id] = RenderedCrop(
                            target_id=req.target_id,
                            page=page,
                            image_bytes=raw,
                            used_full_page=False,
                            width=cw,
                            height=ch,
                        )
                        continue

                if full_page_cache is None:
                    full_page_cache = _encode_bounded_png(
                        full_img, max_bytes=max_image_bytes, max_pixels=max_decoded_pixels
                    )
                raw, fw, fh = full_page_cache
                results[req.target_id] = RenderedCrop(
                    target_id=req.target_id,
                    page=page,
                    image_bytes=raw,
                    used_full_page=True,
                    width=fw,
                    height=fh,
                )

    return results, RenderStats(
        pages_rendered=1,
        crops_created=len(results),
        peak_temp_disk_bytes=temp_bytes,
        decoded_pixels=decoded_pixels,
    )
