"""Typed configuration for optional LAYA decision provider and Nova Micro fallback."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import AliasChoices, Field

from src.kre_core.aws.config import BaseConfig

__all__ = [
    "DECISION_PROTOCOL_VERSION",
    "LayaConfig",
    "get_laya_config",
    "validate_laya_config",
]

DECISION_PROTOCOL_VERSION = "laya-decision-v1"
_SUPPORTED_PROTOCOLS = frozenset({DECISION_PROTOCOL_VERSION})


class LayaConfig(BaseConfig):
    """Environment-backed LAYA routing configuration (disabled by default until live qualification)."""

    enable_laya: bool = False
    enable_laya_fallback: bool = True
    decision_mode: Literal["deterministic_only", "nova_micro_escalation", "laya_with_fallback"] = "deterministic_only"
    laya_fallback_provider: Literal["nova_micro", "none"] = "nova_micro"

    laya_server_url: str = Field(
        default="",
        validation_alias=AliasChoices("LAYA_ENDPOINT", "LAYA_SERVER_URL", "laya_endpoint", "laya_server_url"),
    )
    laya_auth_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LAYA_API_KEY", "LAYA_AUTH_TOKEN", "laya_api_key", "laya_auth_token"),
    )
    laya_connect_timeout_s: float = 2.0
    laya_response_timeout_s: float = 5.0
    laya_max_request_bytes: int = 32768
    laya_max_response_bytes: int = 16384
    laya_max_input_tokens: int = 512
    laya_protocol_version: str = DECISION_PROTOCOL_VERSION

    laya_fallback_model_id: str = "apac.amazon.nova-micro-v1:0"
    laya_fallback_region: str | None = None
    laya_max_calls_per_query: int = 1
    laya_max_fallback_calls_per_query: int = 1


def validate_laya_config(cfg: LayaConfig) -> tuple[bool, str]:
    """Fail-fast validation when LAYA is enabled; returns (ok, reason)."""
    if cfg.laya_protocol_version not in _SUPPORTED_PROTOCOLS:
        return False, f"unsupported_protocol_version:{cfg.laya_protocol_version}"
    if cfg.laya_connect_timeout_s <= 0 or cfg.laya_response_timeout_s <= 0:
        return False, "invalid_timeout_must_be_positive"
    if cfg.laya_max_request_bytes < 512 or cfg.laya_max_response_bytes < 512:
        return False, "invalid_payload_size_limit"
    if cfg.laya_max_input_tokens < 64 or cfg.laya_max_input_tokens > 4096:
        return False, "invalid_laya_max_input_tokens"
    if cfg.laya_max_calls_per_query < 0 or cfg.laya_max_calls_per_query > 1:
        return False, "mvp_max_laya_calls_per_query_must_be_0_or_1"
    if cfg.laya_max_fallback_calls_per_query < 0 or cfg.laya_max_fallback_calls_per_query > 1:
        return False, "mvp_max_fallback_calls_per_query_must_be_0_or_1"
    if cfg.enable_laya and cfg.laya_server_url:
        parsed = urlparse(cfg.laya_server_url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return False, f"invalid_laya_server_url:{parsed.scheme or 'missing_scheme'}"
    return True, ""


@lru_cache
def get_laya_config() -> LayaConfig:
    """Return a cached instance of LayaConfig loaded from environment / .env."""
    return LayaConfig()
