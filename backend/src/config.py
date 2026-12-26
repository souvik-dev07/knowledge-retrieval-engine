from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_ENV_FILES = (
    str(_BACKEND_DIR / ".env"),
    str(_BACKEND_DIR.parent / ".env"),
    ".env",
    "../.env",
)


class Settings(BaseSettings):
    ENVIRONMENT: Literal["dev", "prod", "test"] = "dev"

    AWS_REGION: str = "ap-south-1"
    AWS_PROFILE: str | None = None
    S3_BUCKET_NAME: str = "kre-documents-prod"
    DYNAMODB_TABLE_NAME: str = "kre-table"
    ODL_PARSER_LAMBDA_NAME: str = "odl-parser-lambda-prod"
    ODL_LAMBDA_TIMEOUT_S: int = 120
    ODL_HYBRID_ENABLED: bool = True
    ODL_SAVE_IMAGES: bool = False
    ODL_ATTEMPT_JOURNAL: Path | None = None
    ODL_MAX_ATTEMPTS: int | None = None
    ODL_CUMULATIVE_JOURNAL: Path | None = None
    ODL_CUMULATIVE_MAX_ATTEMPTS: int | None = None
    ODL_REQUIRE_BOUNDED_JOURNAL: bool = False
    PHASE1_REPAIR_BUDGET_STATE: Path | None = None
    PHASE3_STORE_DIR: Path | None = None
    
    PDF_MAX_SIZE_BYTES: int = 50 * 1024 * 1024

    # Bedrock Nova models
    PROD_LLM_MODEL: str = "apac.amazon.nova-lite-v1:0"
    PROD_CONCEPT_MODEL: str = "apac.amazon.nova-micro-v1:0"

    @model_validator(mode="after")
    def _apply_dev_defaults(self) -> "Settings":
        # ponytail: only S3_BUCKET_NAME and DYNAMODB_TABLE_NAME get dev suffixes; restore others if re-added
        if self.ENVIRONMENT != "prod":
            for field_name, dev_val in (
                ("S3_BUCKET_NAME", "kre-documents-dev"),
                ("DYNAMODB_TABLE_NAME", "kre-table-dev"),
            ):
                if field_name not in self.model_fields_set:
                    setattr(self, field_name, dev_val)
        return self

    model_config = {"env_file": _ENV_FILES, "extra": "ignore"}


settings = Settings()

CACHE_MIN_CONFIDENCE: float = 0.5
CACHE_TTL_SECONDS: int = 3600
