"""Bounded canonical evidence and section context hydration."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from time import monotonic
import json

from pydantic import TypeAdapter

from phase2.contracts import CanonicalArtifact, EmbeddingManifest, EvidenceType
from phase2.embedding.sanitization import sanitize_admitted_record
from phase2.indexing.lexical_contracts import LexicalSearchHit
from phase2.knowledge_map.contracts import DocumentMap, EvidenceRef
from phase2.pipeline.canonical import CanonicalPublication
from phase2.pipeline.contracts import CommitPointer, CorruptedArtifactError

from .contracts import HydratedEvidence, Requirement
from .exact_evidence import CitationRef, _physical_ranges
from .support import (
    literal_present, measurement, normalized, reference_description, requested_phrase, requested_reference,
)

_manifest_adapter = TypeAdapter(EmbeddingManifest)


@dataclass(slots=True)
class HydrationBudget:
    deadline: float
    limit: int = 24
    anchors: set[tuple[str, str, str]] = field(default_factory=set)

    @property
    def exhausted(self) -> bool:
        return monotonic() >= self.deadline or len(self.anchors) >= self.limit

    def claim(self, pointer: CommitPointer, anchor: str) -> bool:
        key = (pointer.document_id, pointer.publication_id, anchor)
        if monotonic() >= self.deadline or (key not in self.anchors and len(self.anchors) >= self.limit):
            return False
        self.anchors.add(key)
        return True


def _mint_citation(
    pointer: CommitPointer,
    digest: str,
    page: int,
    block_id: str,
    left: int,
    right: int,
    text: str,
) -> CitationRef:
    loc = {
        "document_id": pointer.document_id,
        "publication_id": pointer.publication_id,
        "source_version": pointer.source_version,
        "published_version": pointer.published_version,
        "artifact_sha256": digest,
        "page": page,
        "block_id": str(block_id),
        "start": left,
        "end": right,
        "passage_sha256": sha256(text.encode()).hexdigest(),
    }
    citation_id = sha256(json.dumps([pointer.workspace_id, loc], sort_keys=True).encode()).hexdigest()
    return CitationRef(citation_id=citation_id, **loc)


class CanonicalDocumentReader:
    """Verified canonical artifact reader supporting progressive bounded hydration."""

    def __init__(self, pointer: CommitPointer, doc_map: DocumentMap, retained: CanonicalPublication) -> None:
        self.pointer = pointer
        self.doc_map = doc_map
        identity = (pointer.document_id, pointer.source_version, pointer.published_version)
        if retained.digest != pointer.canonical_digest or not retained.matches(identity):
            raise CorruptedArtifactError("Canonical publication identity mismatch")
        self.digest = retained.digest
        self.artifact = CanonicalArtifact.model_validate_json(retained.chunked)
        manifest = _manifest_adapter.validate_json(retained.manifest)
        self.inputs = {item["id"]: item for item in manifest["inputs"]}
        self.chunks = {chunk.id: chunk for chunk in self.artifact.chunks}
        self.sections_by_id = {sec.id: sec for sec in doc_map.sections}

    def hydrate_hit(
        self,
        hit: LexicalSearchHit,
        evidence: EvidenceRef,
        requirement: Requirement,
        budget: HydrationBudget,
        *,
        hydrate_context: bool,
    ) -> HydratedEvidence | None:
        """Verify a hit and bind a supported claim to exact canonical spans."""
        pointer = self.pointer
        item = self.inputs.get(hit.input_id)
        if item is None or item["status"] != "eligible":
            return None
        source = item["source"]
        _, payload_digest, _, _ = sanitize_admitted_record(item)
        if (
            str(source["anchor_id"]) != evidence.id
            or (source["document_id"], source["source_version"], source["published_version"])
            != (pointer.document_id, pointer.source_version, pointer.published_version)
            or item["content_sha256"] != hit.original_content_sha256
            or payload_digest != hit.payload_sha256
            or sha256(hit.text.encode()).hexdigest() != payload_digest
        ):
            raise CorruptedArtifactError("Lexical hit does not bind to canonical input")

        phrase = requested_phrase(requirement)
        target = requested_reference(phrase)
        operand = measurement(phrase)
        chunk = self.chunks.get(evidence.id)
        if target and evidence.type != target[0]:
            return None
        if operand and evidence.type != EvidenceType.NARRATIVE:
            return None
        spans = source["spans"]
        anchor_spans = {str(span["block_id"]): span for span in chunk.spans} if chunk else {}
        if item["type"] == EvidenceType.NARRATIVE and (
            not chunk or (chunk.source_version, chunk.published_version)
            != (pointer.source_version, pointer.published_version)
        ):
            raise CorruptedArtifactError("Narrative input has no committed anchor")
        if chunk is None:
            block = self.artifact.blocks.get(evidence.id)
            if not block or block.status != "evidence" or not block.content:
                return None
            spans = [{"block_id": evidence.id, "start": 0, "end": len(block.content)}]
            anchor_spans = {evidence.id: spans[0]}

        section_path = tuple(self.sections_by_id[hid].title for hid in evidence.heading_ids
                             if hid in self.sections_by_id)
        for span in spans:
            block_id = str(span["block_id"])
            block = self.artifact.blocks.get(block_id)
            parent_span = anchor_spans.get(block_id)
            left, right = span["start"], span["end"]
            if (
                not block or block.status != "evidence" or block_id not in evidence.source_ids
                or not block.content or parent_span is None
                or not parent_span["start"] <= left < right <= parent_span["end"] <= len(block.content)
            ):
                raise CorruptedArtifactError("Canonical input span differs from its anchor")
            for page, start, end in _physical_ranges(block, left, right):
                if page not in evidence.page_refs or page not in source["page_refs"]:
                    raise CorruptedArtifactError("Canonical input span differs from its physical page")
                text = block.content[start:end]
                if target and requested_reference(normalized(text)) != target:
                    continue
                if target and target[0] == "table" and not (block.model_extra or {}).get("grid_verified"):
                    continue
                if operand:
                    value = measurement(text)
                    supported = value is not None and value.identity == operand.identity
                elif target:
                    description = reference_description(phrase)
                    supported = not description or literal_present(description, reference_description(text))
                else:
                    supported = literal_present(phrase, text)
                context = None
                if not supported and hydrate_context and not (target or operand) and evidence.heading_ids:
                    context = self._section_context(evidence.heading_ids[-1], phrase, text, page, budget)
                if not supported and context is None:
                    continue
                citation = _mint_citation(pointer, self.digest, page, block_id, start, end, text)
                return HydratedEvidence(
                    requirement_id=requirement.id, document_id=pointer.document_id,
                    evidence_id=evidence.id, input_id=hit.input_id, evidence_type=evidence.type,
                    pages=(page,), section_path=section_path,
                    text=f"{context[0]}\n{text}" if context else text,
                    citations=(context[1], citation) if context else (citation,),
                    hydrated_from=("canonical_hit", "parent_section") if context else ("canonical_hit",),
                )
        return None

    def _section_context(
        self, heading_id: str, phrase: str, text: str, page: int, budget: HydrationBudget,
    ) -> tuple[str, CitationRef] | None:
        section = self.sections_by_id.get(heading_id)
        if not section or not normalized(phrase).startswith(normalized(section.title) + " "):
            return None
        heading = self.artifact.blocks.get(heading_id)
        if not heading or heading.page != page or heading.status != "evidence":
            return None
        if not heading.content or normalized(heading.content) != normalized(section.title):
            return None
        remainder = normalized(phrase)[len(normalized(section.title)):].strip()
        if not literal_present(remainder, text) or not budget.claim(self.pointer, heading_id):
            return None
        return heading.content, _mint_citation(
            self.pointer, self.digest, page, heading_id, 0, len(heading.content), heading.content,
        )
