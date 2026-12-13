"""PDF adapter — invokes the ODL Parser Lambda for extraction in prod,
or falls back immediately to pypdf in dev/local environments.
"""

import logging
import uuid
from hashlib import sha256
from pathlib import Path
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

from aws import infra

from config import settings
from phase1.extraction.odl import ODLExtractionResult, PDFExtractor
from schemas.models import Chunk

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lambda invocation path (prod / staging)
# ---------------------------------------------------------------------------

def _invoke_lambda(
    path: Path,
    document_id: str,
    *,
    hybrid: bool | str | None = None,
    save_images: bool | None = None,
    confidential: bool = False,
) -> ODLExtractionResult | None:
    """Stage the PDF and use the Phase 1 ODL transport."""
    if settings.ENVIRONMENT in ("test", "dev"):
        return None

    bucket = settings.S3_BUCKET_NAME
    key = f"tmp/pdf-extraction/{document_id}/{uuid.uuid4().hex}/{path.name}"
    try:
        aws = infra.AWSClient()
        s3 = aws.s3()
        data = path.read_bytes()
        s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType="application/pdf")
        try:
            return PDFExtractor(aws).extract_pdf(
                bucket, key, document_id, hybrid=hybrid, save_images=save_images, confidential=confidential,
                source_version=sha256(data).hexdigest(),
            )
        finally:
            try:
                s3.delete_object(Bucket=bucket, Key=key)
            except (BotoCoreError, ClientError) as exc:
                logger.warning("pdf_adapter.s3_cleanup_failed doc_id=%s error=%s", document_id, exc)
    except (BotoCoreError, ClientError, OSError, RuntimeError) as exc:
        logger.warning("pdf_adapter.lambda_unavailable doc_id=%s error=%s", document_id, exc)
        return None


# ---------------------------------------------------------------------------
# Fallback: pypdf plain-text extraction (dev mode)
# ---------------------------------------------------------------------------

class ChunkList(list):
    """List subclass preserving chunk sequence while carrying extraction coverage metadata."""

    def __init__(
        self,
        iterable=(),
        exclusions: tuple[str, ...] = (),
        incomplete_coverage: bool = False,
    ):
        super().__init__(iterable)
        self.exclusions = tuple(exclusions)
        self.incomplete_coverage = incomplete_coverage


# ---------------------------------------------------------------------------
# Fallback: pypdf plain-text extraction (dev mode)
# ---------------------------------------------------------------------------

def _extract_page_visual_or_ocr(
    path: Path, page_num: int, page: Any, document_id: str
) -> str | None:
    """Attempt OCR or configured visual extraction for a PDF page without usable text."""
    try:
        images = list(getattr(page, "images", []) or [])
    except Exception:
        images = []
    if not images:
        return None
    # Try local pytesseract if installed
    try:
        import io
        import pytesseract  # type: ignore[import]
        from PIL import Image  # type: ignore[import]

        texts = []
        for img_obj in images:
            im = Image.open(io.BytesIO(img_obj.data))
            txt = (pytesseract.image_to_string(im) or "").strip()
            if txt:
                texts.append(txt)
        if texts:
            return "\n\n".join(texts)
    except Exception as exc:
        logger.debug("pdf_adapter.ocr_unavailable doc_id=%s page=%d error=%s", document_id, page_num, exc)

    return None


def _extract_with_pypdf(path: Path, document_id: str) -> tuple[list[dict], list[str]]:
    """Extract text via pypdf per page, isolating unreadable pages and recording exclusions."""
    try:
        from pypdf import PdfReader  # type: ignore[import]
    except ImportError:
        logger.error("pdf_adapter: pypdf not installed and Lambda unavailable — returning empty")
        return [], ["pypdf not installed"]

    elements: list[dict] = []
    exclusions: list[str] = []
    total_pages = 0

    try:
        with open(path, "rb") as f:
            reader = PdfReader(f)
            total_pages = len(reader.pages)
            for page_num, page in enumerate(reader.pages, start=1):
                try:
                    text = page.extract_text() or ""
                    if not text.strip():
                        ocr_text = _extract_page_visual_or_ocr(path, page_num, page, document_id)
                        if ocr_text and ocr_text.strip():
                            elements.append(
                                {
                                    "content": ocr_text.strip(),
                                    "type": "ocr_page_text",
                                    "page_number": page_num,
                                }
                            )
                        else:
                            msg = f"Page {page_num}: no usable text and OCR/visual extraction unavailable"
                            logger.warning("pdf_adapter.page_no_text doc_id=%s %s", document_id, msg)
                            exclusions.append(msg)
                        continue
                    # Split into rough paragraphs on blank lines
                    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                    if not paragraphs and text.strip():
                        paragraphs = [text.strip()]
                    for para in paragraphs:
                        elements.append(
                            {
                                "content": para,
                                "type": "paragraph",
                                "page_number": page_num,
                            }
                        )
                except Exception as page_err:
                    msg = f"Page {page_num}: unreadable or corrupted page ({page_err})"
                    logger.warning("pdf_adapter.page_skip doc_id=%s %s", document_id, msg)
                    exclusions.append(msg)
    except Exception as e:
        logger.error("pdf_adapter.pypdf_open_error doc_id=%s error=%s", document_id, e)
        return [], [f"Failed to open PDF: {e}"]

    logger.info(
        "pdf_adapter.pypdf_done doc_id=%s pages=%d elements=%d exclusions=%d",
        document_id,
        total_pages,
        len(elements),
        len(exclusions),
    )
    return elements, exclusions


# ---------------------------------------------------------------------------
# Chunk normaliser (shared by both paths)
# ---------------------------------------------------------------------------

def _normalize_elements(
    elements: list[dict], document_id: str, workspace_id: str = ""
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for index, element in enumerate(elements):
        if not isinstance(element, dict):
            continue

        text = str(
            element.get("content") or element.get("source") or element.get("text") or ""
        ).strip()
        if not text or (
            element.get("type") == "image" and text.endswith((".png", ".jpg", ".jpeg"))
        ):
            continue

        page_number = int(
            element.get("page number")
            or element.get("page_number")
            or element.get("page")
            or 1
        )
        raw_box = (
            element.get("bounding box")
            or element.get("bounding_box")
            or element.get("bbox")
        )
        bounding_box = None
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            bounding_box = {
                "x1": float(raw_box[0]),
                "y1": float(raw_box[1]),
                "x2": float(raw_box[2]),
                "y2": float(raw_box[3]),
            }
        elif isinstance(raw_box, dict):
            bounding_box = {k: float(v) for k, v in raw_box.items()}
        else:
            bounding_box = {
                "x1": 0.0,
                "y1": 0.0,
                "x2": 1.0,
                "y2": 1.0,
                "page_number": page_number,
            }

        element_type = str(
            element.get("type") or element.get("element_type") or "paragraph"
        )

        chunks.append(
            Chunk(
                id=f"{document_id}:page:{page_number}:element:{index}",
                document_id=document_id,
                source_format="pdf",
                text=text,
                element_type=element_type,
                page_number=page_number,
                bounding_box=bounding_box,
                location_reference=f"Page: {page_number}",
                workspace_id=workspace_id,
            )
        )

    from .chunk_util import merge_and_split_chunks

    return merge_and_split_chunks(chunks)


# ---------------------------------------------------------------------------
# Public entry point (called by format_router)
# ---------------------------------------------------------------------------

def parse(
    path: Path,
    document_id: str,
    workspace_id: str = "",
    *,
    hybrid: bool | str | None = None,
    save_images: bool | None = None,
    confidential: bool = False,
) -> list[Chunk]:
    """Parse a PDF through shared ODL transport or explicitly partial local text recovery."""
    extraction = _invoke_lambda(
        path, document_id, hybrid=hybrid, save_images=save_images, confidential=confidential,
    )
    if extraction is None:
        logger.info("pdf_adapter.using_fallback doc_id=%s path=%s", document_id, path.name)
        elements, exclusions = _extract_with_pypdf(path, document_id)
        exclusions.append("offline_visual_layout_unverified")
    else:
        elements = extraction.elements
        exclusions = list(extraction.incomplete_reasons)

    return ChunkList(
        _normalize_elements(elements, document_id, workspace_id=workspace_id),
        exclusions=tuple(exclusions),
        incomplete_coverage=bool(exclusions),
    )
