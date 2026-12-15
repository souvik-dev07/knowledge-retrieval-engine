"""Bind a lexical candidate to one verified PDF span."""

from hashlib import sha256
import json
import re

from pydantic import BaseModel, TypeAdapter

from phase2.contracts import CanonicalArtifact, EmbeddingManifest, EvidenceType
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
    page: int
    block_id: str
    start: int
    end: int
    passage_sha256: str


_manifest_adapter = TypeAdapter(EmbeddingManifest)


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
        for span in source["spans"]:
            block_id = str(span["block_id"])
            block = self.artifact.blocks.get(block_id)
            if not block or block_id not in evidence.source_ids or block.status != "evidence":
                continue
            if block.page is None or block.page not in evidence.page_refs or block.page not in source["page_refs"]:
                continue
            if not block.content or not 0 <= span["start"] < span["end"] <= len(block.content):
                continue
            start, end = span["start"], span["end"]
            text = block.content[start:end]
            if not phrase.search(text):
                continue
            loc = {
                "document_id": pointer.document_id, "publication_id": pointer.publication_id,
                "source_version": pointer.source_version, "published_version": pointer.published_version,
                "artifact_sha256": self.digest, "page": block.page, "block_id": block_id,
                "start": start, "end": end, "passage_sha256": sha256(text.encode()).hexdigest(),
            }
            citation_id = sha256(json.dumps([pointer.workspace_id, loc], sort_keys=True).encode()).hexdigest()
            return text, CitationRef(citation_id=citation_id, **loc)
        return None
