import logging
from dataclasses import dataclass
from typing import Any, BinaryIO

from botocore.exceptions import ClientError

from .client import get_aws_client
from .config import get_aws_config

__all__ = [
    "PresignedUpload",
    "S3ObjectData",
    "S3Storage",
    "S3StorageError",
]

logger = logging.getLogger(__name__)

_MAX_PRESIGNED_TTL_SECONDS = 604_800  # AWS SigV4 maximum (7 days)
_DEFAULT_PRESIGNED_TTL_SECONDS = 900
_MISSING_BUCKET_CODES = frozenset({"404", "NoSuchBucket"})
_MISSING_OBJECT_CODES = frozenset({"404", "NoSuchKey"})


class S3StorageError(RuntimeError):
    """Raised when an S3 operation fails."""


@dataclass(frozen=True)
class PresignedUpload:
    """Typed result for a presigned S3 upload URL."""

    key: str
    url: str
    expires_in: int


@dataclass(frozen=True)
class S3ObjectData:
    """Typed result for an object downloaded from S3."""

    key: str
    body: bytes
    content_type: str | None
    content_length: int


def _error_code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))


def _validate_key(key: str) -> str:
    if not key or not key.strip():
        raise ValueError("S3 object key must not be empty.")
    if key.startswith("/") or "\\" in key or ".." in key.split("/"):
        raise ValueError(f"Invalid S3 object key: {key!r}")
    return key


def _validate_ttl(expires_in: int) -> int:
    if not isinstance(expires_in, int) or isinstance(expires_in, bool):
        raise ValueError("expires_in must be an integer number of seconds.")
    if expires_in < 1 or expires_in > _MAX_PRESIGNED_TTL_SECONDS:
        raise ValueError(
            f"expires_in must be between 1 and {_MAX_PRESIGNED_TTL_SECONDS} seconds."
        )
    return expires_in


class S3Storage:
    """S3 storage adapter bound to a single configured bucket."""

    def __init__(
        self,
        *,
        bucket_name: str | None = None,
        region_name: str | None = None,
        client: Any | None = None,
    ) -> None:
        if bucket_name is None or region_name is None:
            cfg = get_aws_config()
            bucket_name = cfg.s3_bucket_name if bucket_name is None else bucket_name
            region_name = cfg.aws_region if region_name is None else region_name

        if not bucket_name or not bucket_name.strip():
            raise ValueError("S3_BUCKET_NAME is required.")
        if not region_name or not region_name.strip():
            raise ValueError("AWS_REGION is required.")

        self.bucket_name: str = bucket_name.strip()
        self.region_name: str = region_name.strip()
        self._client: Any | None = client
        self._bucket_verified: bool = False

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = get_aws_client("s3", region_name=self.region_name)
        return self._client

    def _ensure_bucket_once(self) -> None:
        if not self._bucket_verified:
            self.ensure_bucket()

    def ensure_bucket(self) -> bool:
        """Verify the configured bucket exists, creating it if missing.

        Returns True if the bucket was created, False if it already existed.
        """
        client = self._get_client()
        try:
            client.head_bucket(Bucket=self.bucket_name)
        except ClientError as exc:
            if _error_code(exc) not in _MISSING_BUCKET_CODES:
                raise S3StorageError(
                    f"Failed to access S3 bucket {self.bucket_name!r}."
                ) from exc
        else:
            self._bucket_verified = True
            return False

        create_params: dict[str, Any] = {"Bucket": self.bucket_name}
        # AWS forbids LocationConstraint when creating a bucket in us-east-1.
        if self.region_name != "us-east-1":
            create_params["CreateBucketConfiguration"] = {
                "LocationConstraint": self.region_name,
            }

        try:
            client.create_bucket(**create_params)
        except ClientError as exc:
            if _error_code(exc) == "BucketAlreadyOwnedByYou":
                self._bucket_verified = True
                return False
            raise S3StorageError(
                f"Failed to create S3 bucket {self.bucket_name!r}."
            ) from exc

        logger.info("Created S3 bucket %r in region %r", self.bucket_name, self.region_name)
        self._bucket_verified = True
        return True

    def create_upload_url(
        self,
        key: str,
        *,
        content_type: str | None = None,
        expires_in: int = _DEFAULT_PRESIGNED_TTL_SECONDS,
    ) -> PresignedUpload:
        """Generate a presigned PUT URL for uploading an object with a fixed TTL."""
        validated_key = _validate_key(key)
        validated_ttl = _validate_ttl(expires_in)
        self._ensure_bucket_once()

        params: dict[str, Any] = {
            "Bucket": self.bucket_name,
            "Key": validated_key,
        }
        if content_type:
            params["ContentType"] = content_type

        try:
            url = self._get_client().generate_presigned_url(
                ClientMethod="put_object",
                Params=params,
                ExpiresIn=validated_ttl,
            )
        except ClientError as exc:
            raise S3StorageError(
                f"Failed to generate upload URL for {validated_key!r}."
            ) from exc

        return PresignedUpload(key=validated_key, url=url, expires_in=validated_ttl)

    def upload_file(
        self,
        key: str,
        data: bytes | BinaryIO,
        *,
        content_type: str | None = None,
    ) -> str:
        """Upload raw bytes or a readable binary stream directly to S3."""
        validated_key = _validate_key(key)
        self._ensure_bucket_once()

        put_params: dict[str, Any] = {
            "Bucket": self.bucket_name,
            "Key": validated_key,
            "Body": data,
        }
        if content_type:
            put_params["ContentType"] = content_type

        try:
            self._get_client().put_object(**put_params)
        except ClientError as exc:
            raise S3StorageError(
                f"Failed to upload object {validated_key!r} to {self.bucket_name!r}."
            ) from exc

        return validated_key

    def get_file(self, key: str) -> S3ObjectData:
        """Download an object from S3 and return its bytes and metadata."""
        validated_key = _validate_key(key)
        self._ensure_bucket_once()

        try:
            response = self._get_client().get_object(
                Bucket=self.bucket_name,
                Key=validated_key,
            )
        except ClientError as exc:
            if _error_code(exc) in _MISSING_OBJECT_CODES:
                raise FileNotFoundError(
                    f"S3 object not found: s3://{self.bucket_name}/{validated_key}"
                ) from exc
            raise S3StorageError(
                f"Failed to fetch object {validated_key!r} from {self.bucket_name!r}."
            ) from exc

        body_stream = response["Body"]
        try:
            payload = body_stream.read()
        finally:
            body_stream.close()

        return S3ObjectData(
            key=validated_key,
            body=payload,
            content_type=response.get("ContentType"),
            content_length=int(response.get("ContentLength", len(payload))),
        )
