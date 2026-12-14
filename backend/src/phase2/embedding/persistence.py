"""Atomic persistence for embedding cache and readiness artifacts."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from aws.payroll_persistence import PersistentUsageLedger as PersistentUsageLedger, atomic_write_json
from phase2.embedding.cache import EmbeddingCache
from phase2.embedding.contracts import DocumentEmbeddingResult


def persist_cache_for_execution(
    active_cache: EmbeddingCache,
    cache_path: Path | None,
    *,
    readiness_dir: Path | None,
    embedded_count: int,
    cached_count: int,
) -> None:
    """Persist validated vectors before publishing document readiness."""
    if readiness_dir is not None and (embedded_count + cached_count) > 0:
        if cache_path is None:
            raise ValueError("cache_path is required to publish embedding readiness")
        active_cache.save(cache_path)
    elif cache_path is not None and embedded_count > 0:
        active_cache.save(cache_path)


def publish_document_artifacts(
    readiness_dir: Path,
    doc_name: str,
    admitted_pairs: list[tuple[dict[str, Any], str]],
    result: DocumentEmbeddingResult,
) -> None:
    """Atomically write exact sanitized embedding payloads and document readiness metadata."""
    payloads = [
        {
            "input_id": rec["id"],
            "type": rec["type"],
            "admission_tier": tier,
            "original_content_sha256": rec.get("original_content_sha256", rec["content_sha256"]),
            "payload_sha256": rec["content_sha256"],
            "sanitized": bool(rec.get("sanitized", False)),
            "source_version": rec.get("source", {}).get("source_version"),
            "published_version": rec.get("source", {}).get("published_version"),
            "heading_path": rec.get("source", {}).get("heading_path", []),
            "page_refs": rec.get("source", {}).get("page_refs", []),
            "text": rec["text"],
        }
        for rec, tier in admitted_pairs
    ]
    atomic_write_json(readiness_dir / doc_name / "embedding_payloads.json", payloads)
    atomic_write_json(readiness_dir / doc_name / "embedding_readiness.json", asdict(result))
