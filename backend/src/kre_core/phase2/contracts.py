"""Typed Phase 2 data contracts for canonical evidence, provenance, trust, and budgets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "CHUNKER_VERSION",
    "SCHEMA_VERSION",
    "CanonicalDocument",
    "CanonicalRegion",
    "EvidenceChunk",
    "EvidenceKind",
    "RegionDisposition",
    "SourceLocator",
    "TrustLevel",
    "compute_chunk_id",
    "compute_evidence_id",
    "compute_source_doc_id",
]

SCHEMA_VERSION = "phase2-v1"
CHUNKER_VERSION = "struct-chunker-v1"


class TrustLevel(StrEnum):
    """Region-level trust propagated from Phase 1 verification (never whole-doc collapse)."""

    VERIFIED = "verified"      # Authoritative evidence eligible for Phase 3 grounding.
    UNCERTAIN = "uncertain"    # Discoverable with explicit restrictions & source link.
    REJECTED = "rejected"      # Corrupted extraction; must NOT supply factual claims or vectors.


class RegionDisposition(StrEnum):
    """Explicit accounting outcome for every Phase 1 source region (no silent drops)."""

    INDEXED = "indexed"          # Chunked and indexed (BM25 and/or dense when eligible).
    PRESERVED = "preserved"      # Kept in canonical store/records (e.g. schema, figure meta, raw table).
    EXCLUDED = "excluded"        # Intentionally excluded with a recorded reason (e.g. empty/stamp/noise).
    QUARANTINED = "quarantined"  # Held out of active retrieval due to rejected/corrupted content.


class EvidenceKind(StrEnum):
    """Typed semantic category for canonical source regions and evidence chunks."""

    NARRATIVE = "narrative"
    HEADING = "heading"
    TABLE = "table"
    TABLE_ROW = "table_row"
    EQUATION = "equation"
    ALGORITHM = "algorithm"
    FIGURE = "figure"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    LIST = "list"
    DATASET_SCHEMA = "dataset_schema"
    KEY_VALUE = "key_value"


@dataclass(frozen=True)
class SourceLocator:
    """Format-appropriate immutable source pointer (never invents PDF coords for CSV/TXT)."""

    kind: str  # "pdf_region" | "tabular_cell" | "text_line" | "document"
    # PDF fields (physical 1-indexed file page number, never printed page label)
    pdf_page_number: int | None = None
    printed_page_label: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    coord_convention: str | None = None  # "pdf_bottom_left_pt" when bbox present, else None
    region_ids: tuple[str, ...] = ()
    # Tabular fields
    sheet_id: str | None = None
    sheet_name: str | None = None
    row_number: int | None = None
    column_id: str | None = None
    # Text fields
    line_start: int | None = None
    line_end: int | None = None
    # Immutable source storage ref
    s3_url: str | None = None
    local_artifact_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "pdf_page_number": self.pdf_page_number,
            "printed_page_label": self.printed_page_label,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "coord_convention": self.coord_convention,
            "region_ids": list(self.region_ids),
            "sheet_id": self.sheet_id,
            "sheet_name": self.sheet_name,
            "row_number": self.row_number,
            "column_id": self.column_id,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "s3_url": self.s3_url,
            "local_artifact_path": self.local_artifact_path,
        }


@dataclass(frozen=True)
class CanonicalRegion:
    """Single source-grounded unit normalized from Phase 1 (raw and repaired kept distinct)."""

    evidence_id: str
    workspace_id: str
    source_id: str
    source_version: str
    content_hash: str
    kind: EvidenceKind
    order_index: int
    raw_text: str
    repaired_text: str | None
    heading_path: tuple[str, ...]
    locator: SourceLocator
    trust_level: TrustLevel
    disposition: RegionDisposition
    trust_reasons: tuple[str, ...] = ()
    disposition_reason: str = ""
    image_urls: tuple[str, ...] = ()
    structured_data: dict[str, Any] = field(default_factory=dict)
    embed_eligible: bool = False

    @property
    def active_text(self) -> str:
        """Return authoritative text for indexing (repaired only when not rejected)."""
        if self.trust_level is TrustLevel.REJECTED:
            return ""
        if self.repaired_text is not None and self.repaired_text.strip():
            return self.repaired_text
        return self.raw_text

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "workspace_id": self.workspace_id,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "content_hash": self.content_hash,
            "kind": str(self.kind),
            "order_index": self.order_index,
            "raw_text": self.raw_text,
            "repaired_text": self.repaired_text,
            "heading_path": list(self.heading_path),
            "locator": self.locator.to_dict(),
            "trust_level": str(self.trust_level),
            "disposition": str(self.disposition),
            "trust_reasons": list(self.trust_reasons),
            "disposition_reason": self.disposition_reason,
            "image_urls": list(self.image_urls),
            "structured_data": self.structured_data,
            "embed_eligible": self.embed_eligible,
        }


@dataclass(frozen=True)
class CanonicalDocument:
    """Normalized Phase 1 document ready for chunking, indexing, and Knowledge Map staging."""

    workspace_id: str
    source_id: str
    source_version: str
    content_hash: str
    source_format: str
    title: str
    total_pages: int | None
    doc_publication_gate_pass: bool
    doc_authoritative_for_phase2: bool
    doc_defects: tuple[str, ...]
    regions: tuple[CanonicalRegion, ...]
    source_artifacts: dict[str, str]
    dataset_manifest: dict[str, Any] | None = None
    phase1_pipeline_version: str = "phase1-v1"
    schema_version: str = SCHEMA_VERSION

    @property
    def document_key(self) -> str:
        return f"{self.workspace_id}:{self.source_id}:{self.source_version}"

    def region_counts(self) -> dict[str, dict[str, int]]:
        trust_counts: dict[str, int] = {t.value: 0 for t in TrustLevel}
        disp_counts: dict[str, int] = {d.value: 0 for d in RegionDisposition}
        kind_counts: dict[str, int] = {}
        for r in self.regions:
            trust_counts[r.trust_level.value] += 1
            disp_counts[r.disposition.value] += 1
            kind_counts[r.kind.value] = kind_counts.get(r.kind.value, 0) + 1
        return {"trust": trust_counts, "disposition": disp_counts, "kind": kind_counts}


@dataclass(frozen=True)
class EvidenceChunk:
    """Context-preserving retrieval unit with stable identity, neighbors, and trust."""

    chunk_id: str
    workspace_id: str
    source_id: str
    source_version: str
    content_hash: str
    chunk_index: int
    kind: EvidenceKind
    text: str
    text_hash: str
    token_estimate: int
    heading_path: tuple[str, ...]
    source_evidence_ids: tuple[str, ...]
    locator: SourceLocator
    trust_level: TrustLevel
    trust_reasons: tuple[str, ...]
    parent_chunk_id: str | None = None
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None
    embed_slot: str | None = None  # "narrative_dense" | "discovery_dense" | None
    structured_data: dict[str, Any] = field(default_factory=dict)
    chunker_version: str = CHUNKER_VERSION

    @property
    def contextual_text(self) -> str:
        """Deterministic header-prefixed text for BM25/dense indexing (no LLM call)."""
        prefix_parts = [p for p in self.heading_path if p.strip()]
        if prefix_parts:
            return f"{' > '.join(prefix_parts)}\n{self.text}"
        return self.text

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "workspace_id": self.workspace_id,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "content_hash": self.content_hash,
            "chunk_index": self.chunk_index,
            "kind": str(self.kind),
            "text": self.text,
            "text_hash": self.text_hash,
            "token_estimate": self.token_estimate,
            "heading_path": list(self.heading_path),
            "source_evidence_ids": list(self.source_evidence_ids),
            "locator": self.locator.to_dict(),
            "trust_level": str(self.trust_level),
            "trust_reasons": list(self.trust_reasons),
            "parent_chunk_id": self.parent_chunk_id,
            "prev_chunk_id": self.prev_chunk_id,
            "next_chunk_id": self.next_chunk_id,
            "embed_slot": self.embed_slot,
            "structured_data": self.structured_data,
            "chunker_version": self.chunker_version,
        }


def compute_source_doc_id(workspace_id: str, stem: str, content_hash: str) -> str:
    """Stable document identity scoped to workspace and content hash."""
    slug = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in stem).strip("-") or "doc"
    return f"{slug}-{content_hash[:12]}"


def compute_evidence_id(
    workspace_id: str,
    source_id: str,
    source_version: str,
    raw_ref: str,
    order_index: int,
) -> str:
    """Deterministic evidence ID stable across replays."""
    digest = hashlib.sha256(
        f"{SCHEMA_VERSION}|{workspace_id}|{source_id}|{source_version}|{raw_ref}|{order_index}".encode("utf-8")
    ).hexdigest()[:16]
    return f"ev_{digest}"


def compute_chunk_id(
    workspace_id: str,
    source_id: str,
    source_version: str,
    chunker_version: str,
    chunk_index: int,
    text_hash: str,
) -> str:
    """Deterministic chunk ID stable across replays and version-bound."""
    digest = hashlib.sha256(
        f"{chunker_version}|{workspace_id}|{source_id}|{source_version}|{chunk_index}|{text_hash}".encode("utf-8")
    ).hexdigest()[:16]
    return f"ck_{digest}"
