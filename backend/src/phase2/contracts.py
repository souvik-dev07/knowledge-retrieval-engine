"""Stable contracts shared by canonical chunking and embedding preparation."""

from collections.abc import Sequence
from enum import StrEnum
from typing import Literal, NotRequired

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict

SourceId = str | int


class BlockStatus(StrEnum):
    EVIDENCE = "evidence"
    CONTAINER = "container"
    UNRESOLVED = "unresolved"
    EXCLUDED = "excluded"


class RelationshipKind(StrEnum):
    SECTION = "section"
    PREVIOUS_CHUNK = "previous_chunk_id"
    NEXT_CHUNK = "next_chunk_id"
    PARENT = "parent_id"
    CHILD = "child"
    CAPTION = "caption_id"
    CONTINUATION = "continues_block_id"
    EXPLICIT_REFERENCE = "explicit_reference"
    REFERRED_TO_BY = "referred_to_by"


class EvidenceType(StrEnum):
    NARRATIVE = "narrative"
    TABLE = "table"
    FIGURE = "figure"
    FORMULA = "formula"
    CODE = "code"
    CAPTION = "caption"
    DATASET_SCHEMA = "dataset_schema"


class SourceSpan(TypedDict):
    block_id: SourceId
    start: int
    end: int


class CanonicalIssue(TypedDict):
    kind: str | None
    reason: str | None
    target_id: NotRequired[SourceId | None]
    page: NotRequired[int | None]


class DocumentIdentity(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow")
    document_id: SourceId
    source_version: SourceId
    published_version: SourceId
    filename: str


class CanonicalBlock(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow")
    id: SourceId
    type: str
    status: BlockStatus = Field(strict=False)
    page: int | None
    content: str | None = None


class Section(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow")
    id: SourceId
    level: int
    parent_id: SourceId | None
    block_ids: list[SourceId]
    child_ids: list[SourceId]
    page_refs: list[int]


class NarrativeChunk(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow")
    id: str
    type: Literal["narrative"]
    source_version: SourceId
    published_version: SourceId
    heading_ids: list[SourceId]
    heading_path: list[str]
    page_refs: list[int]
    source_block_ids: list[SourceId]
    spans: list[SourceSpan]
    previous_chunk_id: str | None
    next_chunk_id: str | None


class CanonicalArtifact(DocumentIdentity):
    schema_version: Literal["2.0"]
    blocks: dict[str, CanonicalBlock]
    sections: list[Section]
    chunks: list[NarrativeChunk]
    typed_evidence_ids: list[SourceId]


class Relationship(TypedDict):
    kind: str
    target_id: str
    strength: Literal["explicit", "proximity"]


class InputTokenBudget(TypedDict):
    utf8_bytes: int
    estimated_tokens: int | None
    provider_tokens: int | None
    limit: int


class EmbeddingDocument(TypedDict):
    document_id: SourceId
    source_version: SourceId
    published_version: SourceId
    filename: SourceId


class EmbeddingSource(EmbeddingDocument):
    title: SourceId | None
    anchor_id: SourceId
    part: int
    heading_ids: list[SourceId]
    heading_path: list[str | None]
    page_refs: Sequence[object]
    block_ids: list[SourceId]
    source_lineage_ids: list[object]
    spans: list[SourceSpan]
    asset_refs: list[str]


class EmbeddingInput(TypedDict):
    id: str
    type: str
    status: Literal["eligible", "excluded"]
    reason: str | None
    text: str | None
    content_sha256: str | None
    source: EmbeddingSource
    relationships: list[Relationship]
    token_budget: InputTokenBudget


class EmbeddingManifest(TypedDict):
    schema_version: Literal["1.0"]
    document: EmbeddingDocument
    document_status: str
    canonical_artifact: dict[str, str]
    token_budget: dict[str, object]
    coverage: dict[str, int | float]
    canonical_issues: list[dict[str, object]]
    missing_pages: list[int]
    inputs: list[EmbeddingInput]
