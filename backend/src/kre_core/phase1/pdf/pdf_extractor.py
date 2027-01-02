import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from botocore.config import Config
from botocore.exceptions import ClientError

from src.kre_core.aws.client import get_aws_client
from src.kre_core.aws.config import get_aws_config

__all__ = [
    "ODLDocumentRequest",
    "ODLDocumentResult",
    "ODLImageRef",
    "ODLParseResponse",
    "ODLPdfExtractor",
    "ODLPdfExtractorError",
]

logger = logging.getLogger(__name__)


class ODLPdfExtractorError(RuntimeError):
    """Raised when invoking or parsing the ODL parser Lambda fails."""


@dataclass(frozen=True)
class ODLDocumentRequest:
    """Input document reference for the ODL parser Lambda."""

    document_id: str
    s3_bucket: str
    s3_key: str
    save_images: bool | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "document_id": self.document_id,
            "s3_bucket": self.s3_bucket,
            "s3_key": self.s3_key,
        }
        if self.save_images is not None:
            payload["save_images"] = self.save_images
        return payload


@dataclass(frozen=True)
class ODLImageRef:
    """Image artifact reference returned by the ODL parser Lambda."""

    s3_uri: str
    url: str

    def to_dict(self) -> dict[str, str]:
        return {"s3_uri": self.s3_uri, "url": self.url}


@dataclass(frozen=True)
class ODLDocumentResult:
    """Parsed output for a single document from the ODL parser Lambda."""

    document_id: str
    markdown: str
    elements: dict[str, Any] | list[Any]
    image_s3_keys: tuple[ODLImageRef, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "markdown": self.markdown,
            "elements": self.elements,
            "image_s3_keys": [img.to_dict() for img in self.image_s3_keys],
        }


@dataclass(frozen=True)
class ODLParseResponse:
    """Structured response from the ODL parser Lambda."""

    results: tuple[ODLDocumentResult, ...]
    failed: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [item.to_dict() for item in self.results],
            "failed": list(self.failed),
        }


def _parse_image_refs(raw_images: Any) -> tuple[ODLImageRef, ...]:
    if raw_images is None:
        return ()
    if not isinstance(raw_images, list):
        raise ODLPdfExtractorError("ODL response field 'image_s3_keys' must be a list.")

    parsed: list[ODLImageRef] = []
    for item in raw_images:
        if not isinstance(item, dict):
            raise ODLPdfExtractorError("Each item in 'image_s3_keys' must be an object.")
        parsed.append(
            ODLImageRef(
                s3_uri=str(item.get("s3_uri", "")),
                url=str(item.get("url", "")),
            )
        )
    return tuple(parsed)


def _parse_response_payload(raw_bytes: bytes) -> ODLParseResponse:
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ODLPdfExtractorError("ODL Lambda returned invalid JSON.") from exc

    if not isinstance(decoded, dict):
        raise ODLPdfExtractorError("ODL Lambda response must be a JSON object.")

    raw_results = decoded.get("results")
    raw_failed = decoded.get("failed", [])
    if not isinstance(raw_results, list) or not isinstance(raw_failed, list):
        raise ODLPdfExtractorError(
            "ODL Lambda response must contain list fields 'results' and 'failed'."
        )

    results: list[ODLDocumentResult] = []
    for item in raw_results:
        if not isinstance(item, dict):
            raise ODLPdfExtractorError("Each entry in 'results' must be an object.")
        elements = item.get("elements", [])
        if not isinstance(elements, (dict, list)):
            raise ODLPdfExtractorError(
                "ODL result field 'elements' must be a dict or a list."
            )
        results.append(
            ODLDocumentResult(
                document_id=str(item.get("document_id", "")),
                markdown=str(item.get("markdown", "")),
                elements=elements,
                image_s3_keys=_parse_image_refs(item.get("image_s3_keys", [])),
            )
        )

    return ODLParseResponse(
        results=tuple(results),
        failed=tuple(raw_failed),
    )


class ODLPdfExtractor:
    """Client wrapper for invoking the AWS ODL parser Lambda function."""

    def __init__(
        self,
        *,
        function_name: str | None = None,
        region_name: str | None = None,
        client: Any | None = None,
    ) -> None:
        if function_name is None or region_name is None:
            cfg = get_aws_config()
            function_name = (
                cfg.odl_parser_lambda_name if function_name is None else function_name
            )
            region_name = cfg.aws_region if region_name is None else region_name

        if not function_name or not function_name.strip():
            raise ValueError("ODL_PARSER_LAMBDA_NAME is required.")
        if not region_name or not region_name.strip():
            raise ValueError("AWS_REGION is required.")

        self.function_name: str = function_name.strip()
        self.region_name: str = region_name.strip()
        self._client: Any | None = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = get_aws_client(
                "lambda",
                region_name=self.region_name,
                config=Config(read_timeout=180, connect_timeout=15),
            )
        return self._client

    def parse_documents(
        self,
        documents: Sequence[ODLDocumentRequest],
        *,
        save_images: bool = True,
    ) -> ODLParseResponse:
        """Invoke the ODL parser Lambda and return structured results and failures."""
        if not documents:
            raise ValueError("At least one document must be provided.")

        payload = {
            "documents": [doc.to_payload() for doc in documents],
            # Hardcoded to True so ODL always extracts and returns image S3 references.
            "save_images": True,
        }

        try:
            response = self._get_client().invoke(
                FunctionName=self.function_name,
                InvocationType="RequestResponse",
                Payload=json.dumps(payload).encode("utf-8"),
            )
        except ClientError as exc:
            raise ODLPdfExtractorError(
                f"Failed to invoke ODL parser Lambda {self.function_name!r}."
            ) from exc

        payload_stream = response["Payload"]
        try:
            raw_bytes = payload_stream.read()
        finally:
            payload_stream.close()

        function_error = response.get("FunctionError")
        if function_error:
            detail = raw_bytes.decode("utf-8", errors="replace")
            raise ODLPdfExtractorError(
                f"ODL parser Lambda failed ({function_error}): {detail}"
            )

        return _parse_response_payload(raw_bytes)
