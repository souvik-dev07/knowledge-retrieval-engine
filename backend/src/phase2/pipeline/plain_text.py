"""Deterministic canonical publisher boundary for raw .txt and .log files."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from phase1.extraction.plain_text import extract_plain_text_or_log
from phase1.publication.identity import publication_version
from phase2.chunking.service import ContextAwareChunker
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.pipeline.contracts import PipelineResult
from phase2.pipeline.service import CombinedBaselinePipeline


def prepare_plain_text_document_dir(
    doc_dir: Path,
    *,
    document_id: str,
    filename: str,
    text: str | None = None,
    raw_bytes: bytes | None = None,
    source_version: str | None = None,
    published_version: str | None = None,
) -> Path:
    """Materialize a raw .txt or .log payload into Phase 2 canonical document artifacts."""
    if raw_bytes is None:
        if text is None:
            raise ValueError("Either raw_bytes or text must be supplied")
        raw_bytes = text.encode("utf-8")

    source_sha = sha256(raw_bytes).hexdigest()
    source_version = source_version or source_sha
    ext = Path(filename).suffix.lower()
    if ext not in {".txt", ".log", ".md"}:
        ext = ".txt"

    _decoded, _structure, extracted_blocks = extract_plain_text_or_log(raw_bytes, extension=ext)
    doc_dir.mkdir(parents=True, exist_ok=True)

    blocks: list[dict[str, object]] = [
        {
            "id": "h1",
            "type": "heading",
            "level": 1,
            "page": None,
            "line_start": 1,
            "line_end": 1,
            "content": filename,
            "status": "evidence",
        }
    ]
    md_parts = [f"# {filename}"]
    for blk in extracted_blocks:
        canonical_blk = {
            **blk,
            "type": "heading" if blk["type"] == "heading" else "paragraph",
            "source_type": blk["type"],
            "page": None,
            "status": "evidence",
        }
        blocks.append(canonical_blk)
        md_parts.append(f"{'#' * blk['level']} {blk['content']}" if blk["type"] == "heading" else str(blk["content"]))
    md = "\n\n".join(md_parts) + "\n"
    published_version = published_version or publication_version(document_id, source_version, md, blocks, {})
    (doc_dir / "repaired.md").write_text(md, encoding="utf-8")
    blocks_payload = {
        "schema_version": "2.0",
        "document_id": document_id,
        "filename": filename,
        "source_version": source_version,
        "source_sha256": source_sha,
        "published_version": published_version,
        "status": "COMPLETE",
        "blocks": blocks,
        "unresolved": [],
    }
    (doc_dir / "blocks.json").write_text(json.dumps(blocks_payload, indent=2), encoding="utf-8")
    chunks = ContextAwareChunker().chunk(md, blocks_payload)
    chunked_bytes = (json.dumps(chunks, indent=2) + "\n").encode("utf-8")
    (doc_dir / "chunked.json").write_bytes(chunked_bytes)
    manifest = build_embedding_inputs(
        chunks,
        artifact_sha256=sha256(chunked_bytes).hexdigest(),
        integrity="chunked.json",
    )
    (doc_dir / "embedding_inputs.json").write_bytes(encode_manifest(manifest))
    return doc_dir


def publish_plain_text_document(
    pipeline: CombinedBaselinePipeline,
    work_dir: Path,
    *,
    workspace_id: str,
    document_id: str,
    filename: str,
    text: str | None = None,
    raw_bytes: bytes | None = None,
    source_version: str | None = None,
    published_version: str | None = None,
) -> PipelineResult:
    """Publish raw .txt or .log content through the standard Phase 2 baseline pipeline."""
    doc_dir = prepare_plain_text_document_dir(
        work_dir / document_id,
        document_id=document_id,
        filename=filename,
        text=text,
        raw_bytes=raw_bytes,
        source_version=source_version,
        published_version=published_version,
    )
    return pipeline.publish_document(
        doc_dir,
        workspace_id=workspace_id,
    )
