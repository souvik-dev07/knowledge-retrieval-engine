"""Deterministic canonical publisher boundary for raw .txt and .log files."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from phase2.chunking.service import ContextAwareChunker
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.pipeline.contracts import PipelineResult
from phase2.pipeline.service import CombinedBaselinePipeline


def prepare_plain_text_document_dir(
    doc_dir: Path,
    *,
    document_id: str,
    filename: str,
    text: str,
    source_version: str = "sv-1",
    published_version: str = "pv-1",
) -> Path:
    """Materialize a raw .txt or .log payload into Phase 2 canonical document artifacts."""
    doc_dir.mkdir(parents=True, exist_ok=True)
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    blocks: list[dict[str, object]] = [
        {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": filename, "status": "evidence"}
    ]
    md_parts = [f"# {filename}"]
    for idx, line in enumerate(lines, start=1):
        blocks.append(
            {
                "id": f"line-{idx}",
                "type": "paragraph",
                "page": 1,
                "content": line,
                "status": "evidence",
            }
        )
        md_parts.append(line)
    md = "\n\n".join(md_parts) + "\n"
    (doc_dir / "repaired.md").write_text(md, encoding="utf-8")
    blocks_payload = {
        "schema_version": "2.0",
        "document_id": document_id,
        "filename": filename,
        "source_version": source_version,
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
    text: str,
    source_version: str = "sv-1",
    published_version: str = "pv-1",
) -> PipelineResult:
    """Publish raw .txt or .log content through the standard Phase 2 baseline pipeline."""
    doc_dir = prepare_plain_text_document_dir(
        work_dir / document_id,
        document_id=document_id,
        filename=filename,
        text=text,
        source_version=source_version,
        published_version=published_version,
    )
    return pipeline.publish_document(
        doc_dir,
        workspace_id=workspace_id,
    )
