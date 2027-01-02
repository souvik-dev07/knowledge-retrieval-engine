from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


class BaseConfig(BaseSettings):
    """Base configuration class loading settings from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


class AWSConfig(BaseConfig):
    """AWS credentials and service configuration."""

    aws_region: str = ""
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None
    aws_profile: str | None = None

    # S3
    s3_bucket_name: str | None = None

    # Lambda functions
    odl_parser_lambda_name: str | None = None
    bge_embedding_lambda_name: str | None = None

    # Bedrock models
    bedrock_region: str | None = None
    qna_model: str | None = None
    embedding_model: str | None = None
    repair_model: str | None = None
    formula_repair_model: str | None = None

    # SQS
    sqs_queue_url: str | None = None


class QdrantConfig(BaseConfig):
    """Qdrant vector database configuration."""

    qdrant_url: str | None = None
    qdrant_key: str | None = None


class RedisConfig(BaseConfig):
    """Redis configuration."""

    redis_url: str | None = None


@lru_cache
def get_aws_config() -> AWSConfig:
    """Return a cached instance of AWSConfig."""
    return AWSConfig()


@lru_cache
def get_qdrant_config() -> QdrantConfig:
    """Return a cached instance of QdrantConfig."""
    return QdrantConfig()


@lru_cache
def get_redis_config() -> RedisConfig:
    """Return a cached instance of RedisConfig."""
    return RedisConfig()
