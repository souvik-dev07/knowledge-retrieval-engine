from functools import lru_cache
from typing import Any

import boto3
from botocore.config import Config

from .config import get_aws_config


@lru_cache
def get_aws_session() -> boto3.Session:
    """Create and cache a boto3 Session using explicit keys or the configured AWS profile."""
    cfg = get_aws_config()

    if cfg.aws_access_key_id and cfg.aws_secret_access_key:
        return boto3.Session(
            aws_access_key_id=cfg.aws_access_key_id,
            aws_secret_access_key=cfg.aws_secret_access_key,
            aws_session_token=cfg.aws_session_token,
            region_name=cfg.aws_region,
        )

    return boto3.Session(
        profile_name=cfg.aws_profile,
        region_name=cfg.aws_region,
    )


def get_aws_client(
    service_name: str,
    *,
    region_name: str | None = None,
    endpoint_url: str | None = None,
    config: Config | None = None,
    **kwargs: Any,
) -> Any:
    """Return a boto3 client for any AWS service (e.g., 's3', 'bedrock-runtime', 'lambda')."""
    session = get_aws_session()
    return session.client(
        service_name,
        region_name=region_name or session.region_name,
        endpoint_url=endpoint_url,
        config=config,
        **kwargs,
    )


def get_aws_resource(
    service_name: str,
    *,
    region_name: str | None = None,
    endpoint_url: str | None = None,
    config: Config | None = None,
    **kwargs: Any,
) -> Any:
    """Return a boto3 resource for any AWS service that supports it (e.g., 's3', 'dynamodb')."""
    session = get_aws_session()
    return session.resource(
        service_name,
        region_name=region_name or session.region_name,
        endpoint_url=endpoint_url,
        config=config,
        **kwargs,
    )
