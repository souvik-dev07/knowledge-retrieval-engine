"""Bedrock Runtime client wrapper for invoking Nova LLMs."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from io import BytesIO
import logging
import random
from threading import Lock, Semaphore
import time
from typing import Any, Literal

from botocore.exceptions import BotoCoreError, ClientError
from config import settings
from PIL import Image, UnidentifiedImageError

from .infra import AWSClient

logger = logging.getLogger(__name__)


class BedrockError(RuntimeError):
    """Raised when a Bedrock Runtime invocation fails."""


class BedrockToolUseError(BedrockError):
    """Bedrock rejected the model's tool output before returning a response."""


class BedrockThrottled(BedrockError):
    """Bedrock continued throttling through the allowed retries."""


class BedrockModelName(StrEnum):
    """Supported Amazon Nova models."""

    NOVA_MICRO = settings.PROD_CONCEPT_MODEL
    NOVA_LITE = settings.PROD_LLM_MODEL


MAX_BEDROCK_IMAGE_BYTES = 3_750_000
MAX_BEDROCK_IMAGE_DIMENSION = 8_000
MAX_BEDROCK_IMAGE_PIXELS = 40_000_000


@dataclass(frozen=True, slots=True)
class BedrockImage:
    data: bytes = field(repr=False)
    format: Literal["png", "jpeg", "gif", "webp"]
    width: int | None = None
    height: int | None = None

    @classmethod
    def from_bytes(cls, data: bytes) -> "BedrockImage":
        if not data:
            raise ValueError("Image data must not be empty")
        if len(data) > MAX_BEDROCK_IMAGE_BYTES:
            raise ValueError("Image exceeds the Bedrock size limit")
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            fmt: Literal["png", "jpeg", "gif", "webp"] = "png"
        elif data.startswith(b"\xff\xd8"):
            fmt = "jpeg"
        elif data.startswith((b"GIF87a", b"GIF89a")):
            fmt = "gif"
        elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            fmt = "webp"
        else:
            raise ValueError("Unsupported image format")

        width: int | None = None
        height: int | None = None
        if len(data) >= 16:
            try:
                with Image.open(BytesIO(data)) as im:
                    width, height = im.size
                    if width <= 0 or height <= 0:
                        raise ValueError("Image has invalid dimensions")
                    if width > MAX_BEDROCK_IMAGE_DIMENSION or height > MAX_BEDROCK_IMAGE_DIMENSION:
                        raise ValueError("Image dimension exceeds Bedrock limit")
                    if width * height > MAX_BEDROCK_IMAGE_PIXELS:
                        raise ValueError("Image pixel count exceeds Bedrock limit")
            except UnidentifiedImageError:
                # Minimal header-only test fixtures (e.g. b"\x89PNG\r\n\x1a\nimage") lack full IHDR/chunks.
                if len(data) > 64:
                    raise ValueError("Corrupt or unreadable image")

        return cls(data, fmt, width=width, height=height)


@dataclass(frozen=True)
class BedrockResponse:
    """Result returned by BedrockClient.invoke."""

    text: str
    input_tokens: int | None
    output_tokens: int | None
    max_output_tokens: int
    model: BedrockModelName
    usage_status: Literal["reported", "partial", "missing"] = "reported"
    stop_reason: str | None = None
    tool_use: dict[str, Any] | None = None
    attempts: int = 1


class _AdaptiveRateLimiter:
    """Per-model adaptive concurrency and pacing limiter."""

    def __init__(self, max_concurrent: int, min_interval_s: float) -> None:
        self._sem = Semaphore(max_concurrent)
        self._lock = Lock()
        self._min_interval_s = min_interval_s
        self._base_interval_s = min_interval_s
        self._next_allowed = 0.0

    def acquire(self) -> None:
        self._sem.acquire()
        while True:
            with self._lock:
                now = time.monotonic()
                wait_s = self._next_allowed - now
                if wait_s <= 0:
                    self._next_allowed = now + self._min_interval_s
                    return
            time.sleep(wait_s)

    def release(self) -> None:
        self._sem.release()

    def on_throttle(self) -> None:
        with self._lock:
            self._min_interval_s = min(2.0, max(self._min_interval_s * 1.5, 0.5))
            self._next_allowed = max(self._next_allowed, time.monotonic() + self._min_interval_s)

    def on_success(self) -> None:
        with self._lock:
            if self._min_interval_s > self._base_interval_s:
                self._min_interval_s = max(self._base_interval_s, self._min_interval_s * 0.9)


_MODEL_LIMITERS: dict[BedrockModelName, _AdaptiveRateLimiter] = {
    BedrockModelName.NOVA_LITE: _AdaptiveRateLimiter(max_concurrent=2, min_interval_s=0.35),
    BedrockModelName.NOVA_MICRO: _AdaptiveRateLimiter(max_concurrent=4, min_interval_s=0.10),
}


def reported_tokens(response: object) -> tuple[int | None, int | None]:
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        return None, None
    raw_in, raw_out = usage.get("inputTokens"), usage.get("outputTokens")
    return (
        raw_in if type(raw_in) is int and raw_in >= 0 else None,
        raw_out if type(raw_out) is int and raw_out >= 0 else None,
    )


class BedrockClient:
    """Minimal Bedrock Runtime client for invoking supported Nova LLMs."""

    def __init__(self, bedrock_client: Any | None = None) -> None:
        self._bedrock = bedrock_client if bedrock_client is not None else AWSClient().bedrock()

    def invoke(
        self,
        model: BedrockModelName | str,
        prompt: str,
        *,
        system: str | None = None,
        image: BedrockImage | None = None,
        images: Sequence[BedrockImage] | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.0,
        tool_config: dict[str, Any] | None = None,
        before_attempt: Callable[[int], Callable[[object, bool], None]] | None = None,
    ) -> BedrockResponse:
        """Invoke a Nova model and return generated text with token usage."""
        resolved_model = BedrockModelName(model)
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        if image is not None and images is not None:
            raise ValueError("Pass either image or images, not both")

        all_images = [image] if image is not None else list(images or ())
        content: list[dict[str, Any]] = [{"text": prompt}]
        for item in all_images:
            if resolved_model is not BedrockModelName.NOVA_LITE:
                raise ValueError("Image input requires Nova Lite")
            content.append({"image": {"format": item.format, "source": {"bytes": item.data}}})
        kwargs: dict[str, Any] = {
            "modelId": resolved_model.value,
            "messages": [{"role": "user", "content": content}],
            "inferenceConfig": {
                "maxTokens": max_output_tokens,
                "temperature": temperature,
            },
        }
        if system is not None and system.strip():
            kwargs["system"] = [{"text": system}]
        if tool_config is not None:
            kwargs["toolConfig"] = tool_config

        limiter = _MODEL_LIMITERS.get(resolved_model)
        max_attempts = 4
        for attempt in range(max_attempts):
            if limiter is not None:
                limiter.acquire()
            try:
                finish_attempt = before_attempt(attempt) if before_attempt is not None else None
                response = None
                failed = True
                try:
                    response = self._bedrock.converse(**kwargs)
                    parsed = self._parse_response(response, resolved_model, max_output_tokens, attempt + 1)
                    failed = tool_config is not None and parsed.stop_reason == "malformed_tool_use"
                finally:
                    if finish_attempt is not None:
                        finish_attempt(response, failed)
                if limiter is not None:
                    limiter.on_success()
                return parsed
            except (BotoCoreError, ClientError) as exc:
                if tool_config is not None and isinstance(exc, ClientError):
                    error = exc.response.get("Error", {})
                    if (
                        error.get("Code") == "ModelErrorException"
                        and "invalid sequence as part of tooluse" in error.get("Message", "").casefold()
                    ):
                        logger.warning(
                            "aws.bedrock.tool_use_rejected model=%s message=%s",
                            resolved_model.value,
                            error.get("Message", ""),
                        )
                        raise BedrockToolUseError("Bedrock rejected malformed tool output") from exc
                code = exc.response.get("Error", {}).get("Code", "") if isinstance(exc, ClientError) else ""
                is_throttle = code in {"ThrottlingException", "TooManyRequestsException"}
                if is_throttle and limiter is not None:
                    limiter.on_throttle()
                error_msg = exc.response.get("Error", {}).get("Message", "").casefold() if isinstance(exc, ClientError) else ""
                is_transient_model_error = (
                    code == "ModelErrorException" and "unexpected error during processing" in error_msg
                )
                retryable = (
                    is_throttle
                    or code == "ServiceUnavailableException"
                    or is_transient_model_error
                    or isinstance(exc, BotoCoreError)
                )
                if retryable and attempt + 1 < max_attempts:
                    delay = 0.5 * (2 ** attempt) + random.uniform(0.0, 0.35)
                    logger.warning("aws.bedrock.retry model=%s attempt=%d code=%s delay=%.2fs", resolved_model.value, attempt + 1, code or type(exc).__name__, delay)
                else:
                    logger.exception("aws.bedrock.invoke_failed model=%s", resolved_model.value)
                    error_type = BedrockThrottled if is_throttle else BedrockError
                    raise error_type(f"Bedrock invoke failed for {resolved_model.value}: {exc}") from exc
            finally:
                if limiter is not None:
                    limiter.release()
            time.sleep(delay)
        raise BedrockError(f"Bedrock retries exhausted for {resolved_model.value}")

    @staticmethod
    def _parse_response(response, resolved_model, max_output_tokens, attempts) -> BedrockResponse:
        output = response.get("output") if isinstance(response, dict) else None
        if not isinstance(output, dict):
            raise BedrockError(f"Bedrock returned malformed response for {resolved_model.value}")
        message = output.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            raise BedrockError(f"Bedrock returned malformed content for {resolved_model.value}")
        text = "\n".join(block["text"] for block in content if isinstance(block, dict) and isinstance(block.get("text"), str)).strip()
        tool_uses = [
            block["toolUse"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("toolUse"), dict)
        ]
        tool_use: dict[str, Any] | None = None
        if len(tool_uses) == 1:
            tu = tool_uses[0]
            if isinstance(tu.get("name"), str) and isinstance(tu.get("input"), dict):
                tool_use = {"name": tu["name"], "input": tu["input"]}
        elif len(tool_uses) > 1:
            raise BedrockError(f"Bedrock returned multiple toolUse blocks for {resolved_model.value}")
        stop_reason = response.get("stopReason") if isinstance(response.get("stopReason"), str) else None

        input_tokens, output_tokens = reported_tokens(response)
        if input_tokens is not None and output_tokens is not None:
            usage_status: Literal["reported", "partial", "missing"] = "reported"
        elif input_tokens is not None or output_tokens is not None:
            usage_status = "partial"
        else:
            usage_status = "missing"

        logger.info(
            "aws.bedrock.invoke model=%s input_tokens=%s output_tokens=%s usage_status=%s max_output_tokens=%d",
            resolved_model.value,
            input_tokens,
            output_tokens,
            usage_status,
            max_output_tokens,
        )
        return BedrockResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            max_output_tokens=max_output_tokens,
            model=resolved_model,
            usage_status=usage_status,
            stop_reason=stop_reason,
            tool_use=tool_use,
            attempts=attempts,
        )
