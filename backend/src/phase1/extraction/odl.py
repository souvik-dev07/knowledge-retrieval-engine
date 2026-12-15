"""Extract ordered Markdown, structured blocks and assets from the ODL Lambda."""

import json
from pathlib import Path
import logging
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass

from aws.infra import AWSClient
from botocore.exceptions import BotoCoreError, ClientError
from config import settings
from phase1.extraction.attempts import ODLAttemptJournal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ODLExtractionResult:
    document_id: str
    markdown: str
    elements: list[dict]
    image_s3_keys: list[dict]
    raw_json: dict
    page_metadata: dict
    source_version: str | None = None
    ordered_blocks: tuple[dict, ...] = ()
    unresolved_images: tuple[dict, ...] = ()
    incomplete: bool = False
    incomplete_reasons: tuple[str, ...] = ()
    confidential: bool = False


def element_page(element: dict) -> int | None:
    page = element.get("page number", element.get("page"))
    return page if type(page) is int and page > 0 else None


def _blocks(elements: object) -> list[dict]:
    if isinstance(elements, dict):
        elements = elements.get("kids", [])
    if not isinstance(elements, list) or any(not isinstance(block, dict) for block in elements):
        raise RuntimeError("Malformed ODL document elements")
    return elements


def iter_blocks(blocks: list[dict], parent_page: int | None = None) -> Iterator[tuple[dict, int | None]]:
    for block in blocks:
        page = element_page(block) or parent_page
        yield block, page
        for key in ("kids", "list items"):
            children = block.get(key)
            if isinstance(children, list):
                yield from iter_blocks([child for child in children if isinstance(child, dict)], page)


def _pages(blocks: list[dict]) -> set[int]:
    return {page for _, page in iter_blocks(blocks) if page is not None}


def _collect_unresolved_images(
    blocks: list[dict],
    assets: list[dict],
    *,
    confidential: bool,
) -> tuple[dict, ...]:
    known_refs: set[str] = set()
    if not confidential:
        for asset in assets:
            for key in ("url", "s3_uri"):
                val = asset.get(key)
                if isinstance(val, str) and val:
                    known_refs.add(val)
                    known_refs.add(val.partition("?")[0])

    unresolved: list[dict] = []
    for index, (block, page) in enumerate(iter_blocks(blocks)):
        if block.get("type") not in ("image", "figure", "picture"):
            continue
        ref = block.get("source")
        ref_str = ref if isinstance(ref, str) else ""
        if confidential or not ref_str or (ref_str not in known_refs and ref_str.partition("?")[0] not in known_refs):
            unresolved.append({
                "element_id": block.get("id") if block.get("id") is not None else f"fig-{index}",
                "page": page,
                "bbox": block.get("bounding box"),
                "source": ref_str or None,
                "reason": "confidential_source_crop_required" if confidential else "missing_asset_reference",
            })
    return tuple(unresolved)


class PDFExtractor:
    def __init__(
        self, aws_client: AWSClient, function_name: str | None = None, *,
        attempt_path: Path | None = None, max_attempts: int | None = None,
        cumulative_path: Path | None = None, cumulative_max_attempts: int | None = None,
        require_bounded_journal: bool | None = None,
    ) -> None:
        self.aws_client = aws_client
        self.function_name = function_name or settings.ODL_PARSER_LAMBDA_NAME
        path = attempt_path if attempt_path is not None else settings.ODL_ATTEMPT_JOURNAL
        limit = max_attempts if max_attempts is not None else settings.ODL_MAX_ATTEMPTS
        cum_path = cumulative_path if cumulative_path is not None else settings.ODL_CUMULATIVE_JOURNAL
        cum_limit = cumulative_max_attempts if cumulative_max_attempts is not None else settings.ODL_CUMULATIVE_MAX_ATTEMPTS
        require_bounded = (
            settings.ODL_REQUIRE_BOUNDED_JOURNAL if require_bounded_journal is None else require_bounded_journal
        )
        if (path is None) != (limit is None):
            raise ValueError("Configure both the ODL attempt journal and its invocation limit")
        if (cum_path is None) != (cum_limit is None):
            raise ValueError("Configure both the cumulative ODL journal and its limit")
        self.attempts = (
            ODLAttemptJournal(path, limit, cumulative_path=cum_path, cumulative_limit=cum_limit)
            if path is not None and limit is not None else None
        )
        if require_bounded and (self.attempts is None or self.attempts.cumulative_path is None):
            raise ValueError("Bounded ODL extraction requires both local and cumulative attempt journals")

    def extract_pdf(
        self,
        bucket: str,
        key: str,
        document_id: str,
        *,
        save_images: bool | None = None,
        hybrid: bool | str | None = None,
        confidential: bool = False,
        source_version: str | None = None,
    ) -> ODLExtractionResult:
        if not bucket or not key or not document_id:
            raise ValueError("bucket, key, and document_id are required")

        # Keep confidential PDFs private: disable ODL public image export and rely on authorized source crops.
        effective_save_images = not confidential and (settings.ODL_SAVE_IMAGES if save_images is None else save_images)
        effective_hybrid = settings.ODL_HYBRID_ENABLED if hybrid is None else hybrid

        url = self.aws_client.s3().generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=3600
        )
        payload = {
            "action": "extract_pdf",
            "documents": [{
                "document_id": document_id,
                "s3_bucket": bucket,
                "s3_key": key,
                "presigned_url": url,
            }],
            "save_images": effective_save_images,
            "hybrid": effective_hybrid,
        }
        def invoke():
            try:
                response = self.aws_client.lambda_client().invoke(
                    FunctionName=self.function_name,
                    InvocationType="RequestResponse",
                    Payload=json.dumps(payload).encode("utf-8"),
                )
                with closing(response["Payload"]) as stream:
                    result = json.load(stream)
            except (BotoCoreError, ClientError, TimeoutError, UnicodeError, json.JSONDecodeError) as exc:
                raise RuntimeError("ODL Lambda invocation or response decoding failed") from exc
            if response.get("FunctionError") or not isinstance(result, dict):
                raise RuntimeError("ODL Lambda returned an invalid response")
            return result

        if self.attempts is not None:
            if not source_version:
                raise ValueError("Journaled ODL extraction requires an immutable source version")
            identity = json.dumps([
                self.function_name, bucket, document_id, source_version,
                effective_hybrid, effective_save_images, confidential,
            ])
            result = self.attempts.invoke(identity, invoke)
        else:
            result = invoke()
        results = result.get("results")
        if result.get("error") or result.get("failed") or not isinstance(results, list) or len(results) != 1:
            raise RuntimeError("ODL Lambda did not return a successful single-document extraction")
        item = results[0]
        if not isinstance(item, dict) or item.get("document_id") not in (None, document_id):
            raise RuntimeError("ODL result does not match the requested document")

        reasons: list[str] = []
        raw_markdown = item.get("markdown")
        if not isinstance(raw_markdown, str):
            markdown = ""
            reasons.append("missing_markdown")
        else:
            markdown = raw_markdown
            if not markdown.strip():
                reasons.append("empty_markdown")

        raw_elements = item.get("elements")
        reported_pages = raw_elements.get("number of pages") if isinstance(raw_elements, dict) else None
        elements = _blocks(raw_elements if raw_elements is not None else [])
        if not elements:
            reasons.append("missing_elements")

        assets = item.get("image_s3_keys") or []
        if not isinstance(assets, list) or any(not isinstance(asset, dict) for asset in assets):
            raise RuntimeError("Malformed ODL image list")
        if confidential:
            assets = []

        ordered_blocks = tuple(block for block, _ in iter_blocks(elements))
        unresolved_images = _collect_unresolved_images(elements, assets, confidential=confidential)
        pages = sorted(_pages(elements))
        if isinstance(reported_pages, int) and reported_pages > 0 and len(pages) < reported_pages:
            reasons.append("incomplete_page_coverage")

        logger.info(
            "odl.extracted doc_id=%s blocks=%d images=%d unresolved_images=%d incomplete=%s",
            document_id,
            len(elements),
            len(assets),
            len(unresolved_images),
            bool(reasons),
        )
        return ODLExtractionResult(
            document_id,
            markdown,
            elements,
            assets,
            result,
            {
                "pages": pages,
                "reported_page_count": reported_pages if isinstance(reported_pages, int) else None,
                "element_count": len(elements),
                "ordered_block_count": len(ordered_blocks),
                "image_count": len(assets),
                "unresolved_image_count": len(unresolved_images),
                "hybrid": effective_hybrid,
                "save_images": effective_save_images,
                "confidential": confidential,
            },
            source_version=source_version,
            ordered_blocks=ordered_blocks,
            unresolved_images=unresolved_images,
            incomplete=bool(reasons),
            incomplete_reasons=tuple(reasons),
            confidential=confidential,
        )
