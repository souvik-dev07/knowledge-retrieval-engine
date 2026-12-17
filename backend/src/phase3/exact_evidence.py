"""Bind a lexical candidate to one verified PDF span."""

from collections.abc import Iterator
from hashlib import sha256
import json
import re

from pydantic import BaseModel, TypeAdapter

from phase2.contracts import CanonicalArtifact, CanonicalBlock, EmbeddingManifest, EvidenceType
from phase2.embedding.sanitization import sanitize_admitted_record
from phase2.indexing.lexical_contracts import LexicalSearchHit
from phase2.knowledge_map.contracts import EvidenceRef
from phase2.pipeline.canonical import CanonicalPublication
from phase2.pipeline.contracts import CommitPointer, CorruptedArtifactError


class CitationRef(BaseModel, frozen=True):
    citation_id: str
    document_id: str
    publication_id: str
    source_version: str
    published_version: str
    artifact_sha256: str
    page: int | None = None
    block_id: str
    start: int | None = None
    end: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    offset_start: int | None = None
    offset_end: int | None = None
    row_index: int | None = None
    col_index: int | None = None
    cell_coordinates: tuple[tuple[int, int, int], ...] = ()
    passage_sha256: str


_manifest_adapter = TypeAdapter(EmbeddingManifest)


def _physical_ranges(block: CanonicalBlock, start: int, end: int) -> Iterator[tuple[int | None, int, int]]:
    """Intersect a canonical input span with its individual physical pages or line ranges."""
    sources = (block.model_extra or {}).get("source_spans")
    if sources is None:
        if block.page is not None and block.page > 0:
            yield block.page, start, end
        elif (block.model_extra or {}).get("line_start") is not None:
            yield None, start, end
        return
    if not isinstance(sources, list) or not sources or block.content is None:
        raise CorruptedArtifactError("Missing physical page provenance for canonical block")
    previous_end = 0
    ranges = []
    for source in sources:
        page, left, right = source["page"], source["start"], source["end"]
        if (type(page) is not int or page < 1 or type(left) is not int or type(right) is not int
                or not previous_end <= left < right <= len(block.content)):
            raise CorruptedArtifactError("Invalid physical page provenance for canonical block")
        previous_end = right
        if left < end and start < right:
            ranges.append((page, max(start, left), min(end, right)))
    yield from ranges


class CanonicalPdf:
    def __init__(self, pointer: CommitPointer, retained: CanonicalPublication) -> None:
        self.pointer = pointer
        identity = (pointer.document_id, pointer.source_version, pointer.published_version)
        if retained.digest != pointer.canonical_digest or not retained.matches(identity):
            raise CorruptedArtifactError("Canonical PDF identity mismatch")
        self.digest = retained.digest
        self.artifact = CanonicalArtifact.model_validate_json(retained.chunked)
        if not self.artifact.filename or not self.artifact.filename.lower().endswith(".pdf"):
            raise CorruptedArtifactError("Artifact is not a PDF publication")
        manifest = _manifest_adapter.validate_json(retained.manifest)
        self.inputs = {item["id"]: item for item in manifest["inputs"]}
        self.chunks = {chunk.id: chunk for chunk in self.artifact.chunks}

    def resolve(
        self, hit: LexicalSearchHit, evidence: EvidenceRef, phrase: re.Pattern[str],
    ) -> tuple[str, CitationRef] | None:
        pointer = self.pointer
        item = self.inputs.get(hit.input_id)
        if item is None or item["status"] != "eligible" or item["type"] != EvidenceType.NARRATIVE:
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
        chunk = self.chunks.get(evidence.id)
        if chunk is None or (chunk.source_version, chunk.published_version) != (
            pointer.source_version, pointer.published_version,
        ):
            raise CorruptedArtifactError("Canonical input has no matching narrative anchor")
        anchor_spans = {str(span["block_id"]): span for span in chunk.spans}
        for span in source["spans"]:
            block_id = str(span["block_id"])
            block = self.artifact.blocks.get(block_id)
            if not block or block_id not in evidence.source_ids or block.status != "evidence":
                continue
            anchor_span = anchor_spans.get(block_id)
            start, end = span["start"], span["end"]
            if (
                not block.content or anchor_span is None
                or not anchor_span["start"] <= start < end <= anchor_span["end"] <= len(block.content)
            ):
                raise CorruptedArtifactError("Canonical input span differs from its narrative anchor")
            for page, left, right in _physical_ranges(block, start, end):
                if page not in evidence.page_refs or page not in source["page_refs"]:
                    raise CorruptedArtifactError("Canonical input span differs from its physical page")
                text = block.content[left:right]
                if not phrase.search(text):
                    continue
                loc = {
                    "document_id": pointer.document_id, "publication_id": pointer.publication_id,
                    "source_version": pointer.source_version, "published_version": pointer.published_version,
                    "artifact_sha256": self.digest, "page": page, "block_id": block_id,
                    "start": left, "end": right, "passage_sha256": sha256(text.encode()).hexdigest(),
                }
                citation_id = sha256(json.dumps([pointer.workspace_id, loc], sort_keys=True).encode()).hexdigest()
                return text, CitationRef(citation_id=citation_id, **loc)
        return None
