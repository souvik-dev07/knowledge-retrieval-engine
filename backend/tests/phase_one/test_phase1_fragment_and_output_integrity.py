"""Regression tests for fragment bbox derivation, union batch crops, and output integrity."""

from hashlib import sha256
from pathlib import Path
from PIL import Image

from phase1.extraction.odl import ODLExtractionResult
from phase1.repair.contracts import _DamagedRegion
from phase1.repair.plan import FigureTargets, RepairChanges, RepairPlan
from phase1.repair.region_detection import add_damaged_blocks, detect_regions
from phase1.repair.source import read_source
from phase1.repair.vision.crops import render_repair_crops
from phase1.repair.vision.rendering import (
    CropRequest,
    RenderedCrop,
    RenderStats,
    inspect_pdf_pages,
)


def _make_pdf(path: Path, pages: int = 1, size: tuple[int, int] = (400, 600)) -> Path:
    images = []
    for _ in range(pages):
        img = Image.new("RGB", size, (255, 255, 255))
        for x in range(40, 200):
            for y in range(80, 120):
                img.putpixel((x, y), (20, 20, 20))
        images.append(img)
    images[0].save(path, format="PDF", save_all=pages > 1, append_images=images[1:])
    return path


def test_fragment_targets_derive_union_bbox_from_source_blocks(tmp_path: Path):
    """detect_regions must attach a normalized union bbox to fragment- targets when source blocks have bboxes."""
    pdf_path = _make_pdf(tmp_path / "frag.pdf", pages=1, size=(400, 600))
    # detect_short_line_runs requires >=11 nonblank 1-2 word lines on the same page.
    labels = [f"Label{i}" for i in range(1, 13)]
    markdown = "\n".join(labels) + "\n"
    elements = [
        {
            "type": "paragraph",
            "id": f"b{i}",
            "content": lbl,
            "page number": 1,
            "bounding box": [20 + i * 2, 30 + i * 10, 120 + i * 5, 40 + i * 10],
        }
        for i, lbl in enumerate(labels)
    ]
    extraction = ODLExtractionResult("doc-frag", markdown, elements, [], {}, {"pages": [1]})
    source = read_source(extraction, pdf_path)
    plan = RepairPlan()
    changes = RepairChanges()
    detect_regions(source, plan, changes)
    frags = [r for r in plan.damaged_regions if r.target_id.startswith("fragment-")]
    assert frags, "Expected at least one fragment- target"
    assert frags[0].bbox is not None
    x0, y0, x1, y1 = frags[0].bbox
    assert x0 <= 20 and y0 <= 30 and x1 >= 175 and y1 >= 150


def test_fragment_batch_merges_into_single_union_localized_crop(tmp_path: Path):
    """Multiple fragment- targets on the same page with valid bboxes share ONE merged localized crop."""
    pdf_path = _make_pdf(tmp_path / "frag-union.pdf", pages=1, size=(400, 600))
    pages = inspect_pdf_pages(pdf_path)
    captured: list[CropRequest] = []

    def fake_render(pdf, pg, info, reqs, **kwargs):
        captured.extend(reqs)
        return (
            {
                r.target_id: RenderedCrop(r.target_id, pg, b"union-png", r.bbox is None, 200, 200)
                for r in reqs
            },
            RenderStats(1, len(reqs), 200, 40000),
        )

    f1 = _DamagedRegion("fragment-1", "key_value", 0, 3, "A\nB\nC", 1, (20.0, 100.0, 120.0, 200.0))
    f2 = _DamagedRegion("fragment-10", "key_value", 9, 12, "X\nY\nZ", 1, (150.0, 300.0, 320.0, 450.0))
    batch = render_repair_crops(
        pdf_path,
        pages,
        [f1, f2],
        [],
        {},
        set(),
        deterministic_only=False,
        deadline=1e12,
        max_decoded_pixels=10_000_000,
        max_buffered_bytes=10_000_000,
        max_temp_disk_bytes=10_000_000,
        render=fake_render,
    )
    assert len(captured) == 1
    assert captured[0].bbox == (20.0, 100.0, 320.0, 450.0)
    assert batch.crops["fragment-1"] == batch.crops["fragment-10"]
    assert batch.paths["fragment-1"] == "localized_crop"
    assert batch.paths["fragment-10"] == "localized_crop"


def test_fragment_batch_falls_back_to_full_page_when_any_bbox_missing(tmp_path: Path):
    """If any fragment- target on a page lacks a valid bbox, the batch crop must fall back to full_page."""
    pdf_path = _make_pdf(tmp_path / "frag-fallback.pdf", pages=1, size=(400, 600))
    pages = inspect_pdf_pages(pdf_path)
    captured: list[CropRequest] = []

    def fake_render(pdf, pg, info, reqs, **kwargs):
        captured.extend(reqs)
        return (
            {
                r.target_id: RenderedCrop(r.target_id, pg, b"full-png", r.bbox is None, 400, 600)
                for r in reqs
            },
            RenderStats(1, len(reqs), 400, 240000),
        )

    f1 = _DamagedRegion("fragment-1", "key_value", 0, 3, "A\nB\nC", 1, (20.0, 100.0, 120.0, 200.0))
    f2 = _DamagedRegion("fragment-10", "key_value", 9, 12, "X\nY\nZ", 1, None)
    batch = render_repair_crops(
        pdf_path,
        pages,
        [f1, f2],
        [],
        {},
        set(),
        deterministic_only=False,
        deadline=1e12,
        max_decoded_pixels=10_000_000,
        max_buffered_bytes=10_000_000,
        max_temp_disk_bytes=10_000_000,
        render=fake_render,
    )
    assert len(captured) == 1
    assert captured[0].bbox is None
    assert batch.paths["fragment-1"] == "full_page"
    assert batch.paths["fragment-10"] == "full_page"
