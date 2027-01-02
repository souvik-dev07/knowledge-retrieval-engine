import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from botocore.exceptions import ClientError

from .client import get_aws_client
from .config import get_aws_config

__all__ = [
    "Bedrock",
    "BedrockError",
    "HeadingCandidate",
    "HeadingDecision",
]

logger = logging.getLogger(__name__)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_CONTENT_FILTER_RE = re.compile(
    r"(?i)(blocked by our content filters?|content filter|i cannot (?:assist|process|describe|view|transcribe)|"
    r"i am unable to|i'm unable to|against my (?:guidelines|policy)|cannot fulfill)"
)

_HEADING_REPAIR_SYSTEM_PROMPT = (
    "You fix Markdown heading levels extracted from a PDF. "
    "For each heading candidate, assign an integer 'level' from 0 to 6:\n"
    "- 0: NOT a heading (author name, affiliation, watermark, arXiv stamp, running header/footer, metadata, body text).\n"
    "- 1: Main document title (usually at most one per document).\n"
    "- 2: Top-level section heading (e.g., Abstract, 1 Introduction, 2 Background, References, Appendix).\n"
    "- 3: Subsection heading (e.g., 3.1 Encoder and Decoder Stacks).\n"
    "- 4: Sub-subsection heading (e.g., 3.2.1 Scaled Dot-Product Attention).\n"
    "- 5 or 6: Deeper nested headings.\n"
    "Rules:\n"
    "- Do NOT rewrite, omit, or invent heading text.\n"
    "- Use font size, page number, and numbering hierarchy together.\n"
    "- Respond ONLY with a valid JSON array of objects: "
    '[{"id": <int>, "level": <int 0-6>}, ...] '
    "containing every input id exactly once."
)


class BedrockError(RuntimeError):
    """Raised when a Bedrock invocation or response validation fails."""


@dataclass(frozen=True)
class HeadingCandidate:
    """A heading element extracted from a parsed PDF document."""

    id: int
    content: str
    page_number: int
    current_level: int
    font_size: float | None = None
    font: str | None = None

    def to_prompt_dict(self) -> dict[str, Any]:
        item: dict[str, Any] = {
            "id": self.id,
            "content": self.content,
            "page": self.page_number,
            "current_level": self.current_level,
        }
        if self.font_size is not None:
            item["font_size"] = round(self.font_size, 2)
        if self.font:
            item["font"] = self.font
        return item


@dataclass(frozen=True)
class HeadingDecision:
    """Validated heading level assignment returned by the repair model."""

    id: int
    level: int


def _extract_json_array(text: str) -> list[Any]:
    cleaned = text.strip()
    fence_match = _JSON_BLOCK_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise BedrockError("Bedrock repair model did not return a JSON array.")
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise BedrockError("Bedrock repair model returned invalid JSON.") from exc

    if not isinstance(parsed, list):
        raise BedrockError("Expected a JSON array from Bedrock repair model.")
    return parsed


def _validate_heading_decisions(
    raw_items: list[Any],
    expected_ids: set[int],
) -> list[HeadingDecision]:
    decisions: list[HeadingDecision] = []
    seen_ids: set[int] = set()

    for item in raw_items:
        if not isinstance(item, dict):
            raise BedrockError("Each heading decision must be a JSON object.")
        raw_id = item.get("id")
        raw_level = item.get("level")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int):
            raise BedrockError(f"Invalid heading id in model output: {raw_id!r}")
        if isinstance(raw_level, bool) or not isinstance(raw_level, int) or not 0 <= raw_level <= 6:
            raise BedrockError(f"Invalid heading level for id={raw_id}: {raw_level!r}")
        if raw_id not in expected_ids:
            raise BedrockError(f"Unexpected heading id in model output: {raw_id}")
        if raw_id in seen_ids:
            raise BedrockError(f"Duplicate heading id in model output: {raw_id}")
        seen_ids.add(raw_id)
        decisions.append(HeadingDecision(id=raw_id, level=raw_level))

    missing = expected_ids - seen_ids
    if missing:
        raise BedrockError(f"Model omitted heading ids: {sorted(missing)}")

    return decisions


@dataclass
class BedrockUsage:
    """Accumulated Bedrock call and token usage for cost accounting."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def reset(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def record(self, usage: dict[str, Any] | None) -> None:
        self.calls += 1
        if isinstance(usage, dict):
            self.input_tokens += int(usage.get("inputTokens", 0) or 0)
            self.output_tokens += int(usage.get("outputTokens", 0) or 0)

    def to_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


class Bedrock:
    """AWS Bedrock adapter for heading repair, Titan embeddings, and image description."""

    def __init__(
        self,
        *,
        region_name: str | None = None,
        repair_model: str | None = None,
        embedding_model: str | None = None,
        vision_model: str | None = None,
        formula_model: str | None = None,
        client: Any | None = None,
    ) -> None:
        cfg = get_aws_config()
        resolved_region = region_name or cfg.bedrock_region or cfg.aws_region
        if not resolved_region or not resolved_region.strip():
            raise ValueError("AWS_REGION or BEDROCK_REGION is required.")

        self.region_name: str = resolved_region.strip()
        self.repair_model: str | None = repair_model or cfg.repair_model
        self.embedding_model: str | None = embedding_model or cfg.embedding_model
        self.vision_model: str | None = vision_model or cfg.qna_model
        self.formula_model: str | None = formula_model or cfg.formula_repair_model or self.vision_model
        self._client: Any | None = client
        self.usage: BedrockUsage = BedrockUsage()

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = get_aws_client("bedrock-runtime", region_name=self.region_name)
        return self._client

    def _converse_text(
        self,
        *,
        model_id: str,
        messages: list[dict[str, Any]],
        system_prompt: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> str:
        kwargs: dict[str, Any] = {
            "modelId": model_id,
            "messages": messages,
            "inferenceConfig": {
                "maxTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_prompt:
            kwargs["system"] = [{"text": system_prompt}]

        try:
            response = self._get_client().converse(**kwargs)
        except ClientError as exc:
            raise BedrockError(f"Bedrock converse call failed for {model_id!r}.") from exc

        self.usage.record(response.get("usage"))

        blocks = (
            response.get("output", {})
            .get("message", {})
            .get("content", [])
        )
        texts = [block["text"] for block in blocks if isinstance(block, dict) and "text" in block]
        if not texts:
            raise BedrockError(f"Bedrock model {model_id!r} returned empty text content.")
        combined = "".join(texts)
        if _CONTENT_FILTER_RE.search(combined):
            raise BedrockError(f"Bedrock model {model_id!r} returned a content-filter refusal.")
        return combined

    def repair_headings(
        self,
        candidates: Sequence[HeadingCandidate],
        *,
        batch_size: int = 80,
    ) -> dict[int, int]:
        """Classify extracted heading candidates into levels 0..6 using the repair model.

        Returns a mapping of element id -> heading level (0 means demote to paragraph).
        """
        if not self.repair_model:
            raise ValueError("REPAIR_MODEL is required for heading repair.")
        if not candidates:
            return {}
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        decisions: dict[int, int] = {}
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            expected_ids = {item.id for item in batch}
            prompt = json.dumps(
                [item.to_prompt_dict() for item in batch],
                ensure_ascii=False,
            )
            max_tokens = max(512, min(4096, len(batch) * 28))
            raw_text = self._converse_text(
                model_id=self.repair_model,
                system_prompt=_HEADING_REPAIR_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            raw_items = _extract_json_array(raw_text)
            try:
                validated = _validate_heading_decisions(raw_items, expected_ids)
            except BedrockError as exc:
                if "omitted heading ids" not in str(exc):
                    raise
                # Keep valid partial decisions and run one bounded retry for omitted IDs only.
                partial: dict[int, int] = {}
                for item in raw_items:
                    if not isinstance(item, dict):
                        continue
                    rid, rlvl = item.get("id"), item.get("level")
                    if (
                        not isinstance(rid, bool)
                        and isinstance(rid, int)
                        and rid in expected_ids
                        and not isinstance(rlvl, bool)
                        and isinstance(rlvl, int)
                        and 0 <= rlvl <= 6
                    ):
                        partial[rid] = rlvl
                missing_batch = [item for item in batch if item.id not in partial]
                if not missing_batch:
                    raise
                logger.info("Retrying %d omitted heading id(s) via Bedrock.", len(missing_batch))
                retry_prompt = json.dumps(
                    [item.to_prompt_dict() for item in missing_batch],
                    ensure_ascii=False,
                )
                retry_text = self._converse_text(
                    model_id=self.repair_model,
                    system_prompt=_HEADING_REPAIR_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": [{"text": retry_prompt}]}],
                    max_tokens=max(256, len(missing_batch) * 28),
                    temperature=0.0,
                )
                retry_items = _extract_json_array(retry_text)
                retry_valid = _validate_heading_decisions(retry_items, {item.id for item in missing_batch})
                for rid, rlvl in partial.items():
                    decisions[rid] = rlvl
                for decision in retry_valid:
                    decisions[decision.id] = decision.level
                continue

            for decision in validated:
                decisions[decision.id] = decision.level

        return decisions

    def embed_text(
        self,
        text: str,
        *,
        dimensions: int = 1024,
        normalize: bool = True,
    ) -> list[float]:
        """Generate a dense embedding vector using the configured Amazon Titan model."""
        if not self.embedding_model:
            raise ValueError("EMBEDDING_MODEL is required for embeddings.")
        if not text or not text.strip():
            raise ValueError("Text to embed must not be empty.")

        body = {
            "inputText": text,
            "dimensions": dimensions,
            "normalize": normalize,
        }
        try:
            response = self._get_client().invoke_model(
                modelId=self.embedding_model,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body).encode("utf-8"),
            )
        except ClientError as exc:
            raise BedrockError(
                f"Bedrock embedding call failed for {self.embedding_model!r}."
            ) from exc

        stream = response["body"]
        try:
            payload = json.loads(stream.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BedrockError("Bedrock Titan model returned invalid JSON.") from exc
        finally:
            stream.close()

        embedding = payload.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise BedrockError("Bedrock Titan response is missing 'embedding' vector.")
        return [float(value) for value in embedding]

    def describe_image(
        self,
        image_bytes: bytes,
        *,
        image_format: str = "png",
        prompt: str = (
            "Describe this figure, chart, or diagram accurately and concisely. "
            "Do not invent numbers or text that are not clearly visible."
        ),
        max_tokens: int = 512,
        model_id: str | None = None,
    ) -> str:
        """Extract a factual visual description from an image using a Bedrock vision model."""
        target_model = model_id or self.vision_model
        if not target_model:
            raise ValueError("QNA_MODEL (vision model) is required for image descriptions.")
        if not image_bytes:
            raise ValueError("image_bytes must not be empty.")
        normalized_format = image_format.lower().lstrip(".")
        if normalized_format == "jpg":
            normalized_format = "jpeg"
        if normalized_format not in {"png", "jpeg", "gif", "webp"}:
            raise ValueError(f"Unsupported image format: {image_format!r}")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "image": {
                            "format": normalized_format,
                            "source": {"bytes": image_bytes},
                        }
                    },
                    {"text": prompt},
                ],
            }
        ]
        return self._converse_text(
            model_id=target_model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.0,
        ).strip()
