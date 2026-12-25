"""AWS client factory with unified AWS SDK credential chain."""

from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
import logging
import os
from threading import RLock
from typing import Any, ClassVar

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from config import settings

logger = logging.getLogger(__name__)


class AWSService(StrEnum):
    """Supported AWS service identifiers."""

    DYNAMODB = "dynamodb"
    S3 = "s3"
    BEDROCK_RUNTIME = "bedrock-runtime"
    LAMBDA = "lambda"
    ELASTICACHE = "elasticache"


@dataclass
class AWSClient:
    """Single source of truth for DynamoDB, S3, Bedrock, and Lambda boto3 clients."""

    DEFAULT_RETRY_CONFIG: ClassVar[Config] = Config(
        connect_timeout=15,
        read_timeout=30,
        retries={"max_attempts": 5, "mode": "adaptive"},
    )
    DEFAULT_S3_CONFIG: ClassVar[Config] = Config(
        connect_timeout=15,
        read_timeout=30,
        retries={"max_attempts": 5, "mode": "adaptive"},
        signature_version="s3v4",
        s3={"addressing_style": "virtual"},
    )

    region_name: str | None = None
    config: Config | None = None
    _clients: dict[AWSService, Any] = field(default_factory=dict, init=False, repr=False)
    _session: boto3.Session | None = field(default=None, init=False, repr=False)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.config is None:
            self.config = self.DEFAULT_RETRY_CONFIG

    @property
    def region(self) -> str:
        """Resolved AWS region from instance override, settings, env, or default."""
        return (
            self.region_name
            or getattr(settings, "AWS_REGION", None)
            or os.getenv("AWS_REGION")
            or "ap-south-1"
        )

    @property
    def profile(self) -> str | None:
        """Resolved AWS profile from env or settings, if configured."""
        return os.getenv("AWS_PROFILE") or getattr(settings, "AWS_PROFILE", None) or None
    
    @property
    def endpoint_url(self) -> str | None:
        """Explicit endpoint URL override used in test environments."""
        return os.getenv("AWS_ENDPOINT_URL") if settings.ENVIRONMENT == "test" else None

    @property
    def session(self) -> boto3.Session:
        """Return a cached boto3 Session using the resolved profile and region."""
        with self._lock:
            if self._session is None:
                if self.profile:
                    self._session = boto3.Session(profile_name=self.profile, region_name=self.region)
                else:
                    self._session = boto3.Session(region_name=self.region)
            return self._session

    def _config_for(self, service: AWSService) -> Config:
        base = self.config or self.DEFAULT_RETRY_CONFIG
        if service is AWSService.S3 and base is self.DEFAULT_RETRY_CONFIG:
            return self.DEFAULT_S3_CONFIG
        if service is AWSService.LAMBDA:
            return base.merge(
                Config(
                    read_timeout=settings.ODL_LAMBDA_TIMEOUT_S,
                    retries={"total_max_attempts": 1},
                )
            )
        if service is AWSService.BEDROCK_RUNTIME:
            return base.merge(Config(retries={"total_max_attempts": 1}))
        return base

    def _get_client(self, service: AWSService) -> Any:
        with self._lock:
            if service in self._clients:
                return self._clients[service]

            try:
                session = self.session
                endpoint = self.endpoint_url
                logger.info(
                    "aws.client.init service=%s env=%s region=%s",
                    service.value,
                    settings.ENVIRONMENT,
                    session.region_name,
                )
                cfg = self._config_for(service)
                client = (
                    session.client(service.value, endpoint_url=endpoint, config=cfg)
                    if endpoint
                    else session.client(service.value, config=cfg)
                )
                self._clients[service] = client
                return client
            except (BotoCoreError, ClientError) as exc:
                logger.exception("aws.client.init_failed service=%s", service.value)
                raise RuntimeError(f"Failed to initialize AWS {service.value} client: {exc}") from exc

    def dynamodb(self) -> Any:
        """Return a cached DynamoDB client."""
        return self._get_client(AWSService.DYNAMODB)

    def s3(self) -> Any:
        """Return a cached S3 client."""
        return self._get_client(AWSService.S3)

    def bedrock(self) -> Any:
        """Return a cached Bedrock Runtime client."""
        return self._get_client(AWSService.BEDROCK_RUNTIME)

    def lambda_client(self) -> Any:
        """Return a cached AWS Lambda client."""
        return self._get_client(AWSService.LAMBDA)


    def dynamodb_resource(self) -> Any:
        """Return a DynamoDB resource using this factory's configured session."""
        kwargs = {"config": self._config_for(AWSService.DYNAMODB)}
        if self.endpoint_url:
            kwargs["endpoint_url"] = self.endpoint_url
        return self.session.resource(AWSService.DYNAMODB.value, **kwargs)


@lru_cache(maxsize=32)
def _legacy_factory(region_name: str | None, config: Config | None) -> AWSClient:
    return AWSClient(region_name=region_name, config=config)


def get_client(service: str, region_name: str | None = None, config: Config | None = None) -> Any:
    """Compatibility entry point for legacy callers; use the unified factory."""
    return _legacy_factory(region_name, config)._get_client(AWSService(service))


def get_resource(service: str) -> Any:
    """Compatibility entry point for legacy DynamoDB repositories."""
    if service != AWSService.DYNAMODB:
        raise ValueError(f"Unsupported AWS resource: {service}")
    return _legacy_factory(None, None).dynamodb_resource()


AWSClinet = AWSClient
