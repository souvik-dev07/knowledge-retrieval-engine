"""KRE Phase 5: grounded answer generation and fail-closed citation delivery."""

from .bedrock_generator import (
    ANSWER_GENERATOR_PROMPT_VERSION,
    ANSWER_GENERATOR_SYSTEM_PROMPT,
    BedrockAnswerGenerator,
    parse_generator_output,
)
from .citation_validator import (
    check_magnitude_unit_consistency,
    extract_inline_citation_ids,
    format_deterministic_structured_answer,
    validate_answer_citations,
)
from .contracts import (
    ANSWER_RESPONSE_VERSION,
    AnswerCitation,
    AnswerDeliveryState,
    AnswerGenerationRequest,
    AnswerGenerationResponse,
    AnswerGeneratorProvider,
    AnswerMode,
    AnswerRequest,
    AnswerResponse,
    AnswerStatus,
    BoundedRecoveryConfig,
    BoundedRecoveryProvider,
    BoundedRecoveryRequest,
    BoundedRecoveryResponse,
    SourceGuidanceEntry,
)
from .degradation_metrics import compute_degradation_metrics
from .engine import Phase5AnswerEngine
from .recovery_provider import (
    BOUNDED_RECOVERY_PROMPT_VERSION,
    BedrockBoundedRecoveryProvider,
)
from .source_guidance import (
    build_source_guidance,
    collect_recovery_pages,
    format_source_guidance_text,
)

__all__ = [
    "ANSWER_GENERATOR_PROMPT_VERSION",
    "ANSWER_GENERATOR_SYSTEM_PROMPT",
    "ANSWER_RESPONSE_VERSION",
    "BOUNDED_RECOVERY_PROMPT_VERSION",
    "AnswerCitation",
    "AnswerDeliveryState",
    "AnswerGenerationRequest",
    "AnswerGenerationResponse",
    "AnswerGeneratorProvider",
    "AnswerMode",
    "AnswerRequest",
    "AnswerResponse",
    "AnswerStatus",
    "BedrockAnswerGenerator",
    "BedrockBoundedRecoveryProvider",
    "BoundedRecoveryConfig",
    "BoundedRecoveryProvider",
    "BoundedRecoveryRequest",
    "BoundedRecoveryResponse",
    "Phase5AnswerEngine",
    "SourceGuidanceEntry",
    "build_source_guidance",
    "collect_recovery_pages",
    "compute_degradation_metrics",
    "extract_inline_citation_ids",
    "format_deterministic_structured_answer",
    "format_source_guidance_text",
    "parse_generator_output",
    "validate_answer_citations",
]
