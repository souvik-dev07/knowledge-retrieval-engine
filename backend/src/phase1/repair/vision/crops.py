"""Render each selected physical page once within the repair job limits."""

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from subprocess import SubprocessError

from phase1.repair.contracts import SourceFigureTarget, _DamagedRegion
from phase1.repair.vision.rendering import (
    CropRequest,
    PdfPageInfo,
    RenderedCrop,
    RenderStats,
)

logger = logging.getLogger("phase1.pdf_repair")


@dataclass(frozen=True, slots=True)
class CropBatch:
    crops: dict[str, bytes]
    paths: dict[str, str]
    failures: dict[str, str]
    pages_rendered: int
    peak_temp_disk: int
    elapsed_ms: float


def render_repair_crops(
    source_pdf: Path | None, physical_pages: dict[int, PdfPageInfo],
    pending_regions: list[_DamagedRegion], pending_source_figures: list[str],
    source_figures: dict[str, SourceFigureTarget], deterministic_ids: set[str],
    *, deterministic_only: bool, deadline: float, max_decoded_pixels: int,
    max_buffered_bytes: int, max_temp_disk_bytes: int,
    render: Callable[..., tuple[dict[str, RenderedCrop], RenderStats]],
) -> CropBatch:
    # Stage 2: Source-backed rendering (each targeted page rendered once per job)
    t_render0 = time.perf_counter()
    rendered_crops: dict[str, bytes] = {}
    repair_paths: dict[str, str] = {tid: "source_word_positions" for tid in deterministic_ids}
    pages_rendered = 0
    peak_temp_disk = 0
    total_decoded_pixels = 0
    total_buffered_bytes = 0

    render_failures: dict[str, str] = {}
    if not deterministic_only and source_pdf is not None:
        by_page: dict[int, list[CropRequest]] = defaultdict(list)
        for reg in pending_regions:
            assert reg.page is not None
            # Prefer localized coordinates for tables and formulas; render_page_crops falls back
            # to the full page only when bbox is missing or fails normalization.
            padding_px = 20 if reg.kind == "table" else 8
            by_page[reg.page].append(CropRequest(reg.target_id, reg.bbox, padding_px=padding_px))
        for fig_id in pending_source_figures:
            figure = source_figures[fig_id]
            pg, bbox = figure.page, figure.bbox
            assert pg is not None
            by_page[pg].append(CropRequest(fig_id, bbox))

        for pg, reqs in sorted(by_page.items()):
            time_left = deadline - time.perf_counter()
            if time_left <= 0:
                render_failures.update((req.target_id, "job_deadline_exceeded") for req in reqs)
                continue
            if total_decoded_pixels >= max_decoded_pixels or total_buffered_bytes >= max_buffered_bytes:
                render_failures.update((req.target_id, "render_budget_exceeded") for req in reqs)
                continue
            try:
                crops_map, rstats = render(
                    source_pdf, pg, physical_pages[pg], reqs,
                    max_decoded_pixels=max_decoded_pixels - total_decoded_pixels,
                    max_temp_disk_bytes=max_temp_disk_bytes,
                    timeout_s=min(30.0, time_left),
                )
            except (OSError, SubprocessError, ValueError):
                render_failures.update((req.target_id, "source_render_unavailable") for req in reqs)
                logger.warning("pdf_repair.source_render_failed page=%d", pg)
                continue
            pages_rendered += rstats.pages_rendered
            peak_temp_disk = max(peak_temp_disk, rstats.peak_temp_disk_bytes)
            total_decoded_pixels += rstats.decoded_pixels
            for tid, crop in crops_map.items():
                if total_buffered_bytes + len(crop.image_bytes) > max_buffered_bytes:
                    render_failures[tid] = "render_budget_exceeded"
                    continue
                rendered_crops[tid] = crop.image_bytes
                repair_paths[tid] = "full_page" if crop.used_full_page else "localized_crop"
                total_buffered_bytes += len(crop.image_bytes)
    rendering_ms = (time.perf_counter() - t_render0) * 1000.0

    return CropBatch(rendered_crops, repair_paths, render_failures, pages_rendered, peak_temp_disk, rendering_ms)
