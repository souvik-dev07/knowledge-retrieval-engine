"""Atomic local-JSON Phase 2 ingestion pipeline, PublicationCommitStore, and CommittedSnapshotReader."""

from __future__ import annotations

import hashlib
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .bm25 import BM25Hit, BM25IndexStore
from .chunker import chunk_document
from .contracts import (
    CHUNKER_VERSION,
    SCHEMA_VERSION,
    CanonicalDocument,
    EvidenceChunk,
    EvidenceKind,
    SourceLocator,
    TrustLevel,
)
from .embeddings import (
    BudgetLedger,
    EmbeddingCache,
    EmbeddingProvider,
    EmbeddingSpec,
    default_titan_v2_spec,
    embed_eligible_chunks,
)
from .graph import (
    GraphExpansionResult,
    ResolvedContext,
    expand_evidence_graph,
    resolve_evidence_context,
)
from .knowledge_map import (
    KnowledgeMapStore,
    audit_knowledge_map,
    build_map_projection,
    score_map_boost,
)
from .local_store import (
    atomic_write_json,
    cleanup_orphaned_staged_dirs,
    read_json,
    workspace_lock,
)
from .snapshot_cache import CacheStats, SnapshotArtifactCache
from .normalizer import normalize_phase1_dir
from .phase3_contract import (
    CandidateAssemblyResult,
    CandidateHit,
    RRFHit,
    RetrievalStrategyPolicy,
    assemble_primary_with_context,
    evidence_type_aware_fusion,
)
from .structured import TabularDataset, pdf_table_to_dataset
from .vector_store import JsonVectorStore, VectorHit, VectorStore

__all__ = [
    "CommittedSnapshot",
    "CommittedSnapshotReader",
    "Phase2IngestResult",
    "Phase2Pipeline",
    "PublicationCommitStore",
]


@dataclass(frozen=True)
class CommittedSnapshot:
    workspace_id: str
    generation: str
    km_revision: int
    capabilities: dict[str, Any]
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class Phase2IngestResult:
    workspace_id: str
    generation: str
    source_id: str
    source_version: str
    content_hash: str
    skipped_unchanged: bool
    doc_publication_gate_pass: bool
    doc_authoritative_for_phase2: bool
    region_counts: dict[str, dict[str, int]]
    chunk_count: int
    bm25_docs_indexed: int
    dense_status: dict[str, dict[str, Any]]
    km_revision: int
    elapsed_ms: float
    metrics: dict[str, Any]


def _make_generation_id(workspace_id: str, seed: str) -> str:
    digest = hashlib.sha256(f"{workspace_id}|{seed}|{time.time_ns()}".encode("utf-8")).hexdigest()[:12]
    return f"gen_{digest}"


def _chunk_from_dict(cd: dict[str, Any]) -> EvidenceChunk:
    loc_raw = cd.get("locator") or {}
    bbox_raw = loc_raw.get("bbox")
    bbox = tuple(float(v) for v in bbox_raw) if isinstance(bbox_raw, list) and len(bbox_raw) == 4 else None
    return EvidenceChunk(
        chunk_id=str(cd["chunk_id"]),
        workspace_id=str(cd["workspace_id"]),
        source_id=str(cd["source_id"]),
        source_version=str(cd["source_version"]),
        content_hash=str(cd["content_hash"]),
        chunk_index=int(cd["chunk_index"]),
        kind=EvidenceKind(cd["kind"]),
        text=str(cd["text"]),
        text_hash=str(cd["text_hash"]),
        token_estimate=int(cd["token_estimate"]),
        heading_path=tuple(str(h) for h in cd.get("heading_path", ())),
        source_evidence_ids=tuple(str(e) for e in cd.get("source_evidence_ids", ())),
        locator=SourceLocator(
            kind=str(loc_raw.get("kind", "document")),
            pdf_page_number=loc_raw.get("pdf_page_number"),
            printed_page_label=loc_raw.get("printed_page_label"),
            bbox=bbox,  # type: ignore[arg-type]
            coord_convention=loc_raw.get("coord_convention"),
            region_ids=tuple(str(r) for r in loc_raw.get("region_ids", ())),
            sheet_id=loc_raw.get("sheet_id"),
            sheet_name=loc_raw.get("sheet_name"),
            row_number=loc_raw.get("row_number"),
            column_id=loc_raw.get("column_id"),
            line_start=loc_raw.get("line_start"),
            line_end=loc_raw.get("line_end"),
            s3_url=loc_raw.get("s3_url"),
            local_artifact_path=loc_raw.get("local_artifact_path"),
        ),
        trust_level=TrustLevel(cd["trust_level"]),
        trust_reasons=tuple(str(r) for r in cd.get("trust_reasons", ())),
        parent_chunk_id=cd.get("parent_chunk_id"),
        prev_chunk_id=cd.get("prev_chunk_id"),
        next_chunk_id=cd.get("next_chunk_id"),
        embed_slot=cd.get("embed_slot"),
        structured_data=dict(cd.get("structured_data", {})),
        chunker_version=str(cd.get("chunker_version", CHUNKER_VERSION)),
    )


class PublicationCommitStore:
    """Atomic local JSON generation store coordinated by a single active_commit.json pointer."""

    def __init__(self, store_dir: Path, *, artifact_cache: SnapshotArtifactCache | None = None) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._cache = artifact_cache if artifact_cache is not None else SnapshotArtifactCache()

    def cache_stats(self) -> CacheStats:
        return self._cache.stats()

    def _ws_dir(self, workspace_id: str) -> Path:
        return self.store_dir / "workspaces" / workspace_id

    def _commit_path(self, workspace_id: str) -> Path:
        return self._ws_dir(workspace_id) / "active_commit.json"

    def _gen_dir(self, workspace_id: str, generation: str) -> Path:
        return self._ws_dir(workspace_id) / "generations" / generation

    def _lock_path(self, workspace_id: str) -> Path:
        return self._ws_dir(workspace_id) / ".commit.lock"

    def get_active(self, workspace_id: str) -> CommittedSnapshot | None:
        data = read_json(self._commit_path(workspace_id), None)
        if not isinstance(data, dict) or not data.get("generation"):
            return None
        return CommittedSnapshot(
            workspace_id=workspace_id,
            generation=str(data["generation"]),
            km_revision=int(data["km_revision"]),
            capabilities=dict(data.get("capabilities", {})),
            source_ids=tuple(str(s) for s in data.get("source_ids", ())),
        )

    def recover_orphans(self, workspace_id: str) -> int:
        """Clean up abandoned staged generations/KM candidates without touching active_commit.json."""
        snap = self.get_active(workspace_id)
        keep = snap.generation if snap is not None else None
        return cleanup_orphaned_staged_dirs(self._ws_dir(workspace_id), keep_generation=keep)

    def _serialize_doc_meta(self, doc: CanonicalDocument) -> dict[str, Any]:
        return {
            "workspace_id": doc.workspace_id,
            "source_id": doc.source_id,
            "source_version": doc.source_version,
            "content_hash": doc.content_hash,
            "source_format": doc.source_format,
            "title": doc.title,
            "total_pages": doc.total_pages,
            "doc_publication_gate_pass": doc.doc_publication_gate_pass,
            "doc_authoritative_for_phase2": doc.doc_authoritative_for_phase2,
            "doc_defects": list(doc.doc_defects),
            "source_artifacts": doc.source_artifacts,
            "dataset_manifest": doc.dataset_manifest,
            "phase1_pipeline_version": doc.phase1_pipeline_version,
            "schema_version": doc.schema_version,
            "chunker_version": CHUNKER_VERSION,
        }

    def stage_generation_data(
        self,
        *,
        workspace_id: str,
        src_generation: str | None,
        dst_generation: str,
        new_doc: CanonicalDocument | None,
        new_chunks: Sequence[EvidenceChunk],
        exclude_source_id: str | None = None,
    ) -> list[str]:
        """Stage a complete immutable generation snapshot in JSON before swapping active_commit.json."""
        dst_dir = self._gen_dir(workspace_id, dst_generation)
        if dst_dir.exists():
            shutil.rmtree(dst_dir, ignore_errors=True)
        dst_dir.mkdir(parents=True, exist_ok=True)

        docs: list[dict[str, Any]] = []
        regions: list[dict[str, Any]] = []
        chunks: list[dict[str, Any]] = []

        if src_generation is not None:
            src_dir = self._gen_dir(workspace_id, src_generation)
            for item in read_json(src_dir / "documents.json", []):
                if exclude_source_id is None or item.get("source_id") != exclude_source_id:
                    docs.append(item)
            for item in read_json(src_dir / "regions.json", []):
                if exclude_source_id is None or item.get("source_id") != exclude_source_id:
                    regions.append(item)
            for item in read_json(src_dir / "chunks.json", []):
                if exclude_source_id is None or item.get("source_id") != exclude_source_id:
                    chunks.append(item)

        if new_doc is not None:
            if new_doc.workspace_id != workspace_id:
                raise ValueError("Cross-workspace document rejected.")
            docs = [d for d in docs if d.get("source_id") != new_doc.source_id]
            docs.append(self._serialize_doc_meta(new_doc))
            regions = [r for r in regions if r.get("source_id") != new_doc.source_id]
            regions.extend(r.to_dict() for r in new_doc.regions)
            chunks = [c for c in chunks if c.get("source_id") != new_doc.source_id]
            chunks.extend(c.to_dict() for c in new_chunks)

        docs.sort(key=lambda d: str(d.get("source_id", "")))
        atomic_write_json(dst_dir / "documents.json", docs, indent=2)
        atomic_write_json(dst_dir / "regions.json", regions)
        atomic_write_json(dst_dir / "chunks.json", chunks)
        return [str(d["source_id"]) for d in docs]

    def commit_pointer(
        self,
        *,
        workspace_id: str,
        generation: str,
        km_revision: int,
        capabilities: dict[str, Any],
        source_ids: Sequence[str],
    ) -> None:
        with workspace_lock(self._lock_path(workspace_id)):
            atomic_write_json(
                self._commit_path(workspace_id),
                {
                    "workspace_id": workspace_id,
                    "generation": generation,
                    "km_revision": km_revision,
                    "capabilities": capabilities,
                    "source_ids": list(source_ids),
                    "updated_at_ns": time.time_ns(),
                },
                indent=2,
            )

    def cleanup_generation(self, *, workspace_id: str, generation: str) -> None:
        gen_dir = self._gen_dir(workspace_id, generation)
        if gen_dir.is_dir():
            shutil.rmtree(gen_dir, ignore_errors=True)

    @staticmethod
    def _sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def write_artifact_manifest(
        self,
        *,
        workspace_id: str,
        generation: str,
        source_ids: Sequence[str],
        km_revision: int,
        counts: dict[str, int],
        capabilities: dict[str, Any],
    ) -> dict[str, Any]:
        """Write immutable artifact_manifest.json mapping roles to relative paths, hashes, and versions."""
        gen_dir = self._gen_dir(workspace_id, generation)
        roles = (
            ("documents", "documents.json", "phase3_authoritative"),
            ("regions", "regions.json", "phase3_authoritative"),
            ("chunks", "chunks.json", "phase3_authoritative"),
            ("bm25_index", "bm25_index.json", "phase3_authoritative"),
            ("knowledge_map", "knowledge_map.json", "phase3_navigation_only"),
        )
        artifacts: dict[str, Any] = {}
        for role, rel_name, authority in roles:
            p = gen_dir / rel_name
            if p.is_file():
                artifacts[role] = {
                    "path": f"generations/{generation}/{rel_name}",
                    "sha256": self._sha256_file(p),
                    "bytes": p.stat().st_size,
                    "authority": authority,
                    "count": counts.get(role),
                }
        for vec_file in sorted(gen_dir.glob("vectors_*.json")):
            artifacts[vec_file.stem] = {
                "path": f"generations/{generation}/{vec_file.name}",
                "sha256": self._sha256_file(vec_file),
                "bytes": vec_file.stat().st_size,
                "authority": "phase3_vector_fallback",
            }
        manifest = {
            "manifest_version": "kre-artifact-manifest-v1",
            "schema_version": SCHEMA_VERSION,
            "chunker_version": CHUNKER_VERSION,
            "workspace_id": workspace_id,
            "generation": generation,
            "km_revision": km_revision,
            "source_ids": list(source_ids),
            "storage_backend": "local_json",
            "artifacts": artifacts,
            "capabilities_summary": {
                "bm25": capabilities.get("bm25", {}).get("status"),
                "narrative_dense": capabilities.get("dense", {}).get("narrative_dense", {}).get("status"),
                "discovery_dense": capabilities.get("dense", {}).get("discovery_dense", {}).get("status"),
                "qdrant_status": capabilities.get("qdrant_status"),
            },
            "non_authoritative_paths": {
                "knowledge_map_mirror": "knowledge_map.json",
                "km_head": "km_head.json",
                "staged_km": "staged_km/",
                "phase2_report": "phase2_report.json",
                "budget_ledger": "budget_ledger.json",
                "embedding_cache": "../../embedding_cache/",
            },
        }
        atomic_write_json(gen_dir / "artifact_manifest.json", manifest, indent=2)
        return manifest

    def find_unchanged(
        self,
        *,
        workspace_id: str,
        generation: str,
        source_id: str,
        content_hash: str,
    ) -> bool:
        for meta in self.load_generation_doc_metas(workspace_id=workspace_id, generation=generation):
            if (
                meta.get("source_id") == source_id
                and meta.get("content_hash") == content_hash
                and meta.get("schema_version") == SCHEMA_VERSION
                and meta.get("chunker_version") == CHUNKER_VERSION
            ):
                return True
        return False

    def load_generation_doc_metas(self, *, workspace_id: str, generation: str) -> list[dict[str, Any]]:
        p = self._gen_dir(workspace_id, generation) / "documents.json"
        return list(
            self._cache.get_or_load(
                workspace_id=workspace_id,
                generation=generation,
                artifact_name="documents.json",
                path=p,
                loader=lambda: list(read_json(p, [])),
            )
        )

    def load_generation_regions(self, *, workspace_id: str, generation: str) -> list[dict[str, Any]]:
        p = self._gen_dir(workspace_id, generation) / "regions.json"
        return list(
            self._cache.get_or_load(
                workspace_id=workspace_id,
                generation=generation,
                artifact_name="regions.json",
                path=p,
                loader=lambda: list(read_json(p, [])),
            )
        )

    def load_generation_chunks(self, *, workspace_id: str, generation: str) -> list[dict[str, Any]]:
        p = self._gen_dir(workspace_id, generation) / "chunks.json"
        return list(
            self._cache.get_or_load(
                workspace_id=workspace_id,
                generation=generation,
                artifact_name="chunks.json",
                path=p,
                loader=lambda: list(read_json(p, [])),
            )
        )


class CommittedSnapshotReader:
    """Read-only workspace-isolated view pinned to one committed generation (Phase 3 boundary)."""

    def __init__(
        self,
        *,
        workspace_id: str,
        commit_store: PublicationCommitStore,
        bm25_store: BM25IndexStore,
        vector_store: VectorStore,
        km_store: KnowledgeMapStore,
    ) -> None:
        if not workspace_id or not workspace_id.strip():
            raise ValueError("workspace_id is required.")
        self.workspace_id = workspace_id
        self._commit_store = commit_store
        self._bm25 = bm25_store
        self._vectors = vector_store
        self._km = km_store
        self.snapshot = commit_store.get_active(workspace_id)

    def _require_snapshot(self) -> CommittedSnapshot:
        if self.snapshot is None:
            raise LookupError(f"No committed Phase 2 snapshot for workspace {self.workspace_id!r}.")
        return self.snapshot

    def capabilities(self) -> dict[str, Any]:
        return dict(self._require_snapshot().capabilities)

    def retrieval_policy(self) -> RetrievalStrategyPolicy:
        """Return pinned retrieval strategy policy (defaults to BM25 baseline, equal-weight RRF off)."""
        caps = self.capabilities()
        rp = caps.get("retrieval_policy") or {}
        dense_slots = caps.get("dense") or {}
        narrative_ready = (dense_slots.get("narrative_dense") or {}).get("status") == "ready"
        return RetrievalStrategyPolicy(
            default_baseline="bm25",
            universal_equal_weight_rrf=bool(rp.get("universal_equal_weight_rrf", False)),
            knowledge_map_enabled=(caps.get("knowledge_map") or {}).get("status", "available") == "available",
            dense_retrieval_enabled=bool(rp.get("dense_retrieval_enabled", False)) and narrative_ready,
            graph_resolution_enabled=(caps.get("graph_resolution") or {}).get("status", "available") == "available",
            typed_evidence_enabled=(caps.get("typed_evidence") or {}).get("status", "available") == "available",
            evidence_type_aware_fusion_enabled=rp.get("evidence_type_aware_fusion") == "enabled",
        )

    def fuse_bm25_and_dense(
        self,
        bm25_hits: Sequence[BM25Hit],
        dense_hits: Sequence[VectorHit],
        *,
        spec: EmbeddingSpec,
        top_k: int = 10,
        policy: RetrievalStrategyPolicy | None = None,
    ) -> list[RRFHit]:
        """Production fusion boundary enforcing retrieval policy (never uses equal-weight RRF by default)."""
        pol = policy if policy is not None else self.retrieval_policy()
        bcands = [
            CandidateHit(h.chunk_id, h.source_id, h.source_version, "bm25", idx, h.score, str(h.trust_level))
            for idx, h in enumerate(bm25_hits, start=1)
        ]
        if not pol.evidence_type_aware_fusion_enabled:
            return [
                RRFHit(
                    chunk_id=c.chunk_id,
                    source_id=c.source_id,
                    source_version=c.source_version,
                    rrf_score=round(1.0 / (60 + c.rank), 6),
                    contributing_retrievers=("bm25",),
                    best_rank=c.rank,
                    trust_level=c.trust_level,
                )
                for c in bcands[:top_k]
            ]
        dcands = [
            CandidateHit(h.chunk_id, h.source_id, h.source_version, "dense", idx, h.score, str(h.trust_level))
            for idx, h in enumerate(dense_hits, start=1)
        ]
        dense_eligible_ids = frozenset(
            str(c["chunk_id"])
            for c in self.get_chunks()
            if c.get("embed_slot") == spec.slot and c.get("trust_level") != str(TrustLevel.REJECTED)
        )
        return evidence_type_aware_fusion(
            bcands, dcands, dense_eligible_ids=dense_eligible_ids, k=60, top_k=top_k
        )

    def resolve_context_preserved(
        self,
        primary_ranked: Sequence[dict[str, Any]],
        *,
        max_seeds: int = 5,
        max_primary: int = 10,
        max_dependencies: int = 5,
        max_hops: int = 1,
        max_nodes: int = 10,
        max_tokens: int = 4000,
        max_examined_edges: int = 200,
        max_fanout: int = 12,
        max_seconds: float = 0.5,
        allowed_edge_types: set[str] | frozenset[str] | None = None,
        source_ids: Sequence[str] | None = None,
        include_uncertain: bool = True,
        include_rejected: bool = False,
    ) -> tuple[CandidateAssemblyResult, ResolvedContext]:
        """Production candidate assembly: resolves graph context while preserving all primary hits."""
        seed_ids = [str(c["chunk_id"]) for c in primary_ranked[:max_seeds] if c.get("chunk_id")]
        resolved = self.resolve_context(
            seed_ids,
            max_hops=max_hops,
            max_nodes=max_nodes,
            max_tokens=max_tokens,
            max_examined_edges=max_examined_edges,
            max_fanout=max_fanout,
            max_seconds=max_seconds,
            allowed_edge_types=allowed_edge_types,
            source_ids=source_ids,
            include_uncertain=include_uncertain,
            include_rejected=include_rejected,
        )
        assembly = assemble_primary_with_context(
            primary_ranked,
            resolved.dependency_chunks,
            max_primary=max_primary,
            max_dependencies=max_dependencies,
        )
        return assembly, resolved

    def list_sources(self) -> list[dict[str, Any]]:
        snap = self._require_snapshot()
        return self._commit_store.load_generation_doc_metas(workspace_id=self.workspace_id, generation=snap.generation)

    def get_regions(self, *, source_id: str | None = None, trust_level: TrustLevel | None = None) -> list[dict[str, Any]]:
        snap = self._require_snapshot()
        rows = self._commit_store.load_generation_regions(workspace_id=self.workspace_id, generation=snap.generation)
        if source_id is not None:
            rows = [r for r in rows if r.get("source_id") == source_id]
        if trust_level is not None:
            rows = [r for r in rows if r.get("trust_level") == str(trust_level)]
        return rows

    def get_chunks(self, *, source_id: str | None = None, chunk_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        snap = self._require_snapshot()
        rows = self._commit_store.load_generation_chunks(workspace_id=self.workspace_id, generation=snap.generation)
        if source_id is not None:
            rows = [r for r in rows if r.get("source_id") == source_id]
        if chunk_ids is not None:
            wanted = set(chunk_ids)
            rows = [r for r in rows if r.get("chunk_id") in wanted]
        return rows

    def search_bm25(
        self,
        query: str,
        *,
        top_k: int = 10,
        source_ids: Sequence[str] | None = None,
        include_uncertain: bool = True,
    ) -> list[BM25Hit]:
        snap = self._require_snapshot()
        return self._bm25.search(
            workspace_id=self.workspace_id,
            generation=snap.generation,
            query=query,
            top_k=top_k,
            source_ids=source_ids,
            include_uncertain=include_uncertain,
        )

    def assert_active_and_authorized(self, *, source_ids: Sequence[str] | None = None) -> CommittedSnapshot:
        """Verify pinned snapshot is still the live generation and requested sources are active."""
        snap = self._require_snapshot()
        live = self._commit_store.get_active(self.workspace_id)
        if live is None or live.generation != snap.generation:
            raise RuntimeError(
                f"Stale snapshot for workspace {self.workspace_id!r}: pinned={snap.generation}, live={live.generation if live else None}"
            )
        if source_ids is not None:
            active_set = set(live.source_ids)
            revoked = [sid for sid in source_ids if sid not in active_set]
            if revoked:
                raise PermissionError(f"Source(s) revoked or deleted in active snapshot: {revoked}")
        return live

    def get_artifact_manifest(self) -> dict[str, Any]:
        snap = self._require_snapshot()
        return dict(read_json(self._commit_store._gen_dir(self.workspace_id, snap.generation) / "artifact_manifest.json", {}))

    def get_table_dataset(self, evidence_id: str) -> TabularDataset:
        """Adapt a verified PDF TABLE region into TabularDataset for deterministic execution."""
        for r in self.get_regions():
            if r.get("evidence_id") == evidence_id:
                return pdf_table_to_dataset(r)
        raise LookupError(f"Table region {evidence_id!r} not found in workspace {self.workspace_id!r}.")

    def lookup_exact(
        self,
        *,
        evidence_id: str | None = None,
        chunk_id: str | None = None,
        equation_tag: str | None = None,
        source_id: str | None = None,
        kind: str | None = None,
        pdf_page_number: int | None = None,
    ) -> list[dict[str, Any]]:
        """Deterministic exact lookup with source disambiguation (no cosine/LLM guess)."""
        if evidence_id is not None:
            return [r for r in self.get_regions(source_id=source_id) if r.get("evidence_id") == evidence_id]
        if chunk_id is not None:
            return self.get_chunks(source_id=source_id, chunk_ids=[chunk_id])
        proj = self.get_knowledge_map()
        if equation_tag is not None:
            clean_tag = str(equation_tag).strip().lower().removeprefix("eq:")
            ev_ids = {
                str(e["evidence_id"])
                for e in proj.get("equations", [])
                if (source_id is None or e.get("source_id") == source_id)
                and (pdf_page_number is None or e.get("pdf_page_number") == pdf_page_number)
                and any(str(t).lower() == clean_tag for t in e.get("eq_tags", []))
            }
            return [r for r in self.get_regions(source_id=source_id) if r.get("evidence_id") in ev_ids]
        rows = self.get_regions(source_id=source_id)
        if kind is not None:
            rows = [r for r in rows if r.get("kind") == kind]
        if pdf_page_number is not None:
            rows = [r for r in rows if (r.get("locator") or {}).get("pdf_page_number") == pdf_page_number]
        return rows

    def search_dense(
        self,
        *,
        spec: EmbeddingSpec,
        query_vector: Sequence[float],
        top_k: int = 10,
        source_ids: Sequence[str] | None = None,
        include_uncertain: bool = True,
    ) -> list[VectorHit]:
        snap = self._require_snapshot()
        return self._vectors.search(
            workspace_id=self.workspace_id,
            generation=snap.generation,
            spec=spec,
            query_vector=query_vector,
            top_k=top_k,
            source_ids=source_ids,
            include_uncertain=include_uncertain,
        )

    def get_knowledge_map(self) -> dict[str, Any]:
        self._require_snapshot()
        return self._km._load_projection(self.workspace_id)

    def score_map_boost(self, query: str) -> dict[str, float]:
        return score_map_boost(query, self.get_knowledge_map())

    def resolve_context(
        self,
        seed_chunk_ids: Sequence[str],
        *,
        max_hops: int = 1,
        max_nodes: int = 10,
        max_tokens: int = 4000,
        max_examined_edges: int = 200,
        max_fanout: int = 12,
        max_seconds: float = 0.5,
        allowed_edge_types: set[str] | frozenset[str] | None = None,
        source_ids: Sequence[str] | None = None,
        include_uncertain: bool = True,
        include_rejected: bool = False,
    ) -> ResolvedContext:
        """Two-phase bounded dependency resolution preserving primary ranking order."""
        proj = self.get_knowledge_map()
        lookup = {c["chunk_id"]: c for c in self.get_chunks()}
        return resolve_evidence_context(
            workspace_id=self.workspace_id,
            seed_chunk_ids=seed_chunk_ids,
            edges=proj.get("links", []),
            chunk_lookup=lookup,
            max_hops=max_hops,
            max_nodes=max_nodes,
            max_tokens=max_tokens,
            max_examined_edges=max_examined_edges,
            max_fanout=max_fanout,
            max_seconds=max_seconds,
            allowed_edge_types=allowed_edge_types,
            source_ids=source_ids,
            include_uncertain=include_uncertain,
            include_rejected=include_rejected,
        )

    def expand_graph(
        self,
        seed_chunk_ids: Sequence[str],
        *,
        max_hops: int = 1,
        max_nodes: int = 8,
        allowed_edge_types: set[str] | frozenset[str] | None = None,
        include_uncertain: bool = True,
        include_rejected: bool = False,
    ) -> GraphExpansionResult:
        proj = self.get_knowledge_map()
        lookup = {c["chunk_id"]: c for c in self.get_chunks()}
        return expand_evidence_graph(
            seed_chunk_ids=seed_chunk_ids,
            edges=proj.get("links", []),
            chunk_lookup=lookup,
            max_hops=max_hops,
            max_nodes=max_nodes,
            allowed_edge_types=allowed_edge_types,
            include_uncertain=include_uncertain,
            include_rejected=include_rejected,
        )


def _collect_source_map_targets(proj: dict[str, Any], source_id: str) -> set[str]:
    """Return all Knowledge Map posting target IDs belonging to `source_id`."""
    dead: set[str] = {f"source:{source_id}"}
    for s in proj.get("sections", []):
        if s.get("source_id") == source_id and s.get("chunk_id"):
            dead.add(f"section:{s['chunk_id']}")
    for t in proj.get("tables", []):
        if t.get("source_id") == source_id and t.get("evidence_id"):
            dead.add(f"table:{t['evidence_id']}")
    for e in proj.get("equations", []):
        if e.get("source_id") == source_id and e.get("evidence_id"):
            dead.add(f"equation:{e['evidence_id']}")
    for sh in proj.get("schemas", []):
        if sh.get("source_id") == source_id:
            dead.add(f"schema:{source_id}:{sh.get('sheet_id')}")
    return dead


def _compute_metrics(
    doc: CanonicalDocument,
    chunks: Sequence[EvidenceChunk],
    bm25_indexed: int,
    dense_status: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    counts = doc.region_counts()
    total_regions = len(doc.regions)
    accounted = sum(counts["disposition"].values())
    rejected_in_chunks = sum(1 for c in chunks if c.trust_level is TrustLevel.REJECTED)
    dup_chunk_ids = len(chunks) - len({c.chunk_id for c in chunks})
    bad_pdf_locs = sum(1 for r in doc.regions if doc.source_format == "pdf" and r.locator.kind != "pdf_region")
    bad_tab_locs = sum(
        1 for r in doc.regions
        if doc.source_format in {"csv", "xlsx", "xlsm", "xls"} and r.locator.pdf_page_number is not None
    )
    return {
        "source_regions_total": total_regions,
        "source_regions_accounted": accounted,
        "region_accounting_complete": accounted == total_regions,
        "trust_counts": counts["trust"],
        "disposition_counts": counts["disposition"],
        "kind_counts": counts["kind"],
        "chunks_total": len(chunks),
        "bm25_docs_indexed": bm25_indexed,
        "rejected_regions_in_active_chunks": rejected_in_chunks,
        "duplicate_chunk_ids": dup_chunk_ids,
        "invalid_locators": bad_pdf_locs + bad_tab_locs,
        "table_row_regions": counts["kind"].get(EvidenceKind.TABLE_ROW.value, 0),
        "dense_capabilities": dense_status,
    }


class Phase2Pipeline:
    """Zero-SQLite, local-JSON crash-safe Phase 2 pipeline (Qdrant pluggable for vectors)."""

    def __init__(
        self,
        store_dir: Path,
        *,
        narrative_provider: EmbeddingProvider | None = None,
        discovery_provider: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
        max_tokens_per_chunk: int = 380,
        max_budget_tokens: int = 200_000,
        max_budget_calls: int = 500,
        qdrant_status: str = "not_configured",
    ) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.commit_store = PublicationCommitStore(store_dir)
        self.bm25_store = BM25IndexStore(store_dir)
        self.km_store = KnowledgeMapStore(store_dir)
        self.embedding_cache = EmbeddingCache(store_dir)
        self.budget_ledger = BudgetLedger(
            store_dir,
            max_tokens_per_workspace=max_budget_tokens,
            max_calls_per_workspace=max_budget_calls,
        )
        self.vector_store: VectorStore = vector_store or JsonVectorStore(store_dir)
        self.narrative_provider = narrative_provider
        self.discovery_provider = discovery_provider
        self.max_tokens_per_chunk = max_tokens_per_chunk
        self.qdrant_status = qdrant_status

    def reader(self, workspace_id: str) -> CommittedSnapshotReader:
        return CommittedSnapshotReader(
            workspace_id=workspace_id,
            commit_store=self.commit_store,
            bm25_store=self.bm25_store,
            vector_store=self.vector_store,
            km_store=self.km_store,
        )

    def _carry_forward_cached_vectors(
        self,
        *,
        workspace_id: str,
        new_gen: str,
        slot: str,
        spec: EmbeddingSpec,
        all_gen_chunks: Sequence[EvidenceChunk],
        already_upserted_ids: set[str],
    ) -> int:
        """Populate compatible cached vectors from EmbeddingCache into `new_gen` (0 paid calls)."""
        carry_chunks: list[EvidenceChunk] = []
        carry_vecs: dict[str, tuple[float, ...]] = {}
        for ch in all_gen_chunks:
            if ch.chunk_id in already_upserted_ids or ch.embed_slot != slot or ch.trust_level is TrustLevel.REJECTED:
                continue
            cached = self.embedding_cache.get(spec, ch.text_hash, ch.chunker_version)
            if cached is not None:
                carry_chunks.append(ch)
                carry_vecs[ch.chunk_id] = cached
        if not carry_vecs:
            return 0
        return self.vector_store.upsert_vectors(
            workspace_id=workspace_id,
            generation=new_gen,
            spec=spec,
            chunks=carry_chunks,
            vectors=carry_vecs,
        )

    def ingest_phase1_dir(
        self,
        doc_dir: Path,
        *,
        workspace_id: str,
        source_version: str | None = None,
        s3_url: str | None = None,
        pdf_path: Path | None = None,
        force: bool = False,
    ) -> Phase2IngestResult:
        if not workspace_id or not workspace_id.strip():
            raise ValueError("workspace_id is required.")
        t0 = time.perf_counter()
        doc = normalize_phase1_dir(
            doc_dir,
            workspace_id=workspace_id,
            source_version=source_version,
            s3_url=s3_url,
            pdf_path=pdf_path,
        )
        return self.ingest_document(doc, force=force, _t0=t0)

    def ingest_document(
        self,
        doc: CanonicalDocument,
        *,
        force: bool = False,
        _t0: float | None = None,
    ) -> Phase2IngestResult:
        t0 = _t0 if _t0 is not None else time.perf_counter()
        ws = doc.workspace_id
        self.commit_store.recover_orphans(ws)
        prev_snap = self.commit_store.get_active(ws)

        if (
            not force
            and prev_snap is not None
            and self.commit_store.find_unchanged(
                workspace_id=ws,
                generation=prev_snap.generation,
                source_id=doc.source_id,
                content_hash=doc.content_hash,
            )
        ):
            elapsed = (time.perf_counter() - t0) * 1000.0
            return Phase2IngestResult(
                workspace_id=ws,
                generation=prev_snap.generation,
                source_id=doc.source_id,
                source_version=doc.source_version,
                content_hash=doc.content_hash,
                skipped_unchanged=True,
                doc_publication_gate_pass=doc.doc_publication_gate_pass,
                doc_authoritative_for_phase2=doc.doc_authoritative_for_phase2,
                region_counts=doc.region_counts(),
                chunk_count=0,
                bm25_docs_indexed=self.bm25_store.count_docs(workspace_id=ws, generation=prev_snap.generation),
                dense_status=prev_snap.capabilities.get("dense", {}),
                km_revision=prev_snap.km_revision,
                elapsed_ms=round(elapsed, 2),
                metrics={"skipped_unchanged": True},
            )

        chunks = chunk_document(doc, max_tokens=self.max_tokens_per_chunk)
        new_gen = _make_generation_id(ws, f"{doc.source_id}:{doc.content_hash}")
        prev_gen = prev_snap.generation if prev_snap is not None else None

        try:
            source_ids = self.commit_store.stage_generation_data(
                workspace_id=ws,
                src_generation=prev_gen,
                dst_generation=new_gen,
                new_doc=doc,
                new_chunks=chunks,
                exclude_source_id=doc.source_id if prev_gen else None,
            )
            if prev_gen is not None:
                self.bm25_store.copy_generation(
                    workspace_id=ws,
                    src_generation=prev_gen,
                    dst_generation=new_gen,
                    exclude_source_id=doc.source_id,
                )
            self.bm25_store.index_chunks(
                workspace_id=ws,
                generation=new_gen,
                chunks=chunks,
                replace_source_id=doc.source_id,
            )
            bm25_total = self.bm25_store.count_docs(workspace_id=ws, generation=new_gen)

            all_gen_chunk_dicts = self.commit_store.load_generation_chunks(workspace_id=ws, generation=new_gen)
            all_gen_chunks = [_chunk_from_dict(cd) for cd in all_gen_chunk_dicts]

            dense_status: dict[str, dict[str, Any]] = {}
            for slot, provider in (
                ("narrative_dense", self.narrative_provider),
                ("discovery_dense", self.discovery_provider),
            ):
                if provider is not None:
                    res = embed_eligible_chunks(
                        workspace_id=ws,
                        chunks=chunks,
                        slot=slot,
                        provider=provider,
                        cache=self.embedding_cache,
                        ledger=self.budget_ledger,
                    )
                    upserted = 0
                    if res.vectors:
                        upserted = self.vector_store.upsert_vectors(
                            workspace_id=ws,
                            generation=new_gen,
                            spec=provider.spec,
                            chunks=chunks,
                            vectors=res.vectors,
                        )
                    carried = self._carry_forward_cached_vectors(
                        workspace_id=ws,
                        new_gen=new_gen,
                        slot=slot,
                        spec=provider.spec,
                        all_gen_chunks=all_gen_chunks,
                        already_upserted_ids=set(res.vectors.keys()),
                    )
                    validation = self.vector_store.validate_compatibility(
                        workspace_id=ws,
                        generation=new_gen,
                        spec=provider.spec,
                        expected_chunks=all_gen_chunks,
                    )
                    status_label = "ready" if validation.ready else (res.status if res.status != "complete" else "partial")
                    dense_status[slot] = {
                        "status": status_label,
                        "model_id": provider.spec.model_id,
                        "dimension": provider.spec.dimension,
                        "vectors_upserted": upserted,
                        "vectors_carried_forward": carried,
                        "total_generation_vectors": upserted + carried,
                        "cache_hits": res.cache_hits,
                        "provider_calls": res.provider_calls,
                        "validation": validation.to_dict(),
                        "error": res.error or validation.error,
                    }
                elif slot == "narrative_dense":
                    # Offline cache-only reuse: carry forward compatible cached Titan v2 vectors with 0 API calls
                    # and validate strictly before ever marking dense ready.
                    spec = default_titan_v2_spec()
                    carried = self._carry_forward_cached_vectors(
                        workspace_id=ws,
                        new_gen=new_gen,
                        slot=slot,
                        spec=spec,
                        all_gen_chunks=all_gen_chunks,
                        already_upserted_ids=set(),
                    )
                    validation = self.vector_store.validate_compatibility(
                        workspace_id=ws,
                        generation=new_gen,
                        spec=spec,
                        expected_chunks=all_gen_chunks,
                    )
                    dense_status[slot] = {
                        "status": "ready" if validation.ready else ("partial_cached" if carried > 0 else "unavailable"),
                        "model_id": spec.model_id,
                        "dimension": spec.dimension,
                        "vectors_upserted": 0,
                        "vectors_carried_forward": carried,
                        "total_generation_vectors": carried,
                        "cache_hits": carried,
                        "provider_calls": 0,
                        "validation": validation.to_dict(),
                        "error": None if validation.ready else (validation.error or "provider_not_configured_or_offline"),
                    }
                else:
                    dense_status[slot] = {
                        "status": "unavailable",
                        "model_id": None,
                        "dimension": None,
                        "vectors_upserted": 0,
                        "vectors_carried_forward": 0,
                        "total_generation_vectors": 0,
                        "cache_hits": 0,
                        "provider_calls": 0,
                        "error": "provider_not_configured_or_offline",
                    }

            capabilities = {
                "generation": new_gen,
                "storage_backend": "local_json",
                "bm25": {"status": "available", "docs": bm25_total},
                "knowledge_map": {"status": "available", "role": "navigation_and_soft_boost"},
                "dense": dense_status,
                "vector_backend": type(self.vector_store).__name__,
                "qdrant_status": self.qdrant_status,
                "graph_resolution": {"status": "available", "max_hops": 2, "max_nodes": 16, "primary_order_preserved": True, "dependencies_separate": True},
                "typed_evidence": {"status": "available"},
                "structured_records": {"status": "available"},
                "retrieval_policy": {
                    "default_baseline": "bm25",
                    "universal_equal_weight_rrf": False,
                    "evidence_type_aware_fusion": "optional",
                },
            }
            projection = build_map_projection(
                documents=[doc],
                chunks=chunks,
                index_capabilities=capabilities,
            )
            if prev_snap is not None:
                prev_proj = self.km_store._load_projection(ws)
                removed_targets = _collect_source_map_targets(prev_proj, doc.source_id)
                for key in ("sources", "sections", "tables", "equations", "figures", "algorithms", "schemas"):
                    kept = [x for x in prev_proj.get(key, []) if x.get("source_id") != doc.source_id]
                    projection[key] = kept + projection.get(key, [])
                for dict_key in ("routing_terms", "routing_phrases"):
                    merged_map: dict[str, list[str]] = {}
                    for term, targets in prev_proj.get(dict_key, {}).items():
                        valid = [t for t in targets if t not in removed_targets and doc.source_id not in t]
                        if valid:
                            merged_map[term] = valid
                    for term, targets in projection.get(dict_key, {}).items():
                        bucket = merged_map.setdefault(term, [])
                        for t in targets:
                            if t not in bucket:
                                bucket.append(t)
                    projection[dict_key] = dict(sorted(merged_map.items()))
                active_cids = {str(c["chunk_id"]) for c in all_gen_chunk_dicts}
                kept_other_cids = {str(c["chunk_id"]) for c in all_gen_chunk_dicts if c.get("source_id") != doc.source_id}
                kept_links = [
                    lnk for lnk in prev_proj.get("links", [])
                    if lnk.get("src_chunk_id") in kept_other_cids and lnk.get("dst_chunk_id") in kept_other_cids
                ]
                seen_edges = {(str(l.get("link_type", "")), l["src_chunk_id"], l["dst_chunk_id"]) for l in kept_links}
                for lnk in projection.get("links", []):
                    edge = (str(lnk.get("link_type", "")), lnk["src_chunk_id"], lnk["dst_chunk_id"])
                    if edge not in seen_edges:
                        kept_links.append(lnk)
                        seen_edges.add(edge)
                projection["links"] = kept_links
            else:
                active_cids = {c.chunk_id for c in chunks}

            km_quality = audit_knowledge_map(projection, active_chunk_ids=active_cids)
            projection["quality_audit"] = km_quality
            atomic_write_json(
                self.commit_store._gen_dir(ws, new_gen) / "knowledge_map.json",
                projection,
                indent=2,
            )
            staged_km = self.km_store.stage(
                workspace_id=ws,
                stage_id=new_gen,
                generation=new_gen,
                projection=projection,
            )
            new_km_rev = self.km_store.publish(staged_km)
            self.commit_store.write_artifact_manifest(
                workspace_id=ws,
                generation=new_gen,
                source_ids=source_ids,
                km_revision=new_km_rev,
                counts={
                    "documents": len(source_ids),
                    "regions": len(self.commit_store.load_generation_regions(workspace_id=ws, generation=new_gen)),
                    "chunks": len(all_gen_chunk_dicts),
                    "bm25_index": bm25_total,
                    "knowledge_map": len(projection.get("sections", [])),
                },
                capabilities=capabilities,
            )
            self.commit_store.commit_pointer(
                workspace_id=ws,
                generation=new_gen,
                km_revision=new_km_rev,
                capabilities=capabilities,
                source_ids=source_ids,
            )

            # Mirror readable JSON views at workspace root (no SQLite anywhere).
            ws_dir = self.store_dir / "workspaces" / ws
            doc_out = ws_dir / "documents" / doc.source_id
            doc_out.mkdir(parents=True, exist_ok=True)
            atomic_write_json(doc_out / "regions.json", [r.to_dict() for r in doc.regions], indent=2)
            atomic_write_json(doc_out / "chunks.json", [c.to_dict() for c in chunks], indent=2)
            atomic_write_json(ws_dir / "knowledge_map.json", projection, indent=2)
            atomic_write_json(
                ws_dir / "phase2_report.json",
                {
                    "workspace_id": ws,
                    "generation": new_gen,
                    "km_revision": new_km_rev,
                    "source_ids": source_ids,
                    "capabilities": capabilities,
                    "knowledge_map_quality": km_quality,
                    "budget_usage": self.budget_ledger.usage(ws),
                },
                indent=2,
            )
        except Exception:
            self.commit_store.cleanup_generation(workspace_id=ws, generation=new_gen)
            for prov in (self.narrative_provider, self.discovery_provider):
                if prov is not None:
                    try:
                        self.vector_store.delete_generation(workspace_id=ws, generation=new_gen, spec=prov.spec)
                    except Exception:
                        pass
            raise

        if prev_gen is not None:
            self.commit_store.cleanup_generation(workspace_id=ws, generation=prev_gen)
            for prov in (self.narrative_provider, self.discovery_provider):
                if prov is not None:
                    try:
                        self.vector_store.delete_generation(workspace_id=ws, generation=prev_gen, spec=prov.spec)
                    except Exception:
                        pass

        elapsed = (time.perf_counter() - t0) * 1000.0
        metrics = _compute_metrics(doc, chunks, bm25_total, dense_status)
        metrics["knowledge_map_quality"] = km_quality
        return Phase2IngestResult(
            workspace_id=ws,
            generation=new_gen,
            source_id=doc.source_id,
            source_version=doc.source_version,
            content_hash=doc.content_hash,
            skipped_unchanged=False,
            doc_publication_gate_pass=doc.doc_publication_gate_pass,
            doc_authoritative_for_phase2=doc.doc_authoritative_for_phase2,
            region_counts=doc.region_counts(),
            chunk_count=len(chunks),
            bm25_docs_indexed=bm25_total,
            dense_status=dense_status,
            km_revision=new_km_rev,
            elapsed_ms=round(elapsed, 2),
            metrics=metrics,
        )

    def delete_document(self, *, workspace_id: str, source_id: str) -> str:
        """Atomically publish a new generation excluding `source_id` and purge stale indexes."""
        prev_snap = self.commit_store.get_active(workspace_id)
        if prev_snap is None:
            raise LookupError(f"No committed snapshot for workspace {workspace_id!r}.")
        new_gen = _make_generation_id(workspace_id, f"delete:{source_id}")
        source_ids = self.commit_store.stage_generation_data(
            workspace_id=workspace_id,
            src_generation=prev_snap.generation,
            dst_generation=new_gen,
            new_doc=None,
            new_chunks=(),
            exclude_source_id=source_id,
        )
        self.bm25_store.copy_generation(
            workspace_id=workspace_id,
            src_generation=prev_snap.generation,
            dst_generation=new_gen,
            exclude_source_id=source_id,
        )
        self.km_store.remove_source_links(workspace_id=workspace_id, source_id=source_id)
        prev_proj = self.km_store._load_projection(workspace_id)
        rem_chunk_dicts = self.commit_store.load_generation_chunks(workspace_id=workspace_id, generation=new_gen)
        rem_chunks = [_chunk_from_dict(cd) for cd in rem_chunk_dicts]
        active_cids = {c.chunk_id for c in rem_chunks}
        dense_status: dict[str, dict[str, Any]] = {}
        for slot, prov in (("narrative_dense", self.narrative_provider), ("discovery_dense", self.discovery_provider)):
            spec = prov.spec if prov is not None else (default_titan_v2_spec() if slot == "narrative_dense" else None)
            if spec is None:
                dense_status[slot] = {"status": "unavailable", "total_generation_vectors": 0, "error": "provider_not_configured_or_offline"}
                continue
            carried = self._carry_forward_cached_vectors(
                workspace_id=workspace_id,
                new_gen=new_gen,
                slot=slot,
                spec=spec,
                all_gen_chunks=rem_chunks,
                already_upserted_ids=set(),
            )
            validation = self.vector_store.validate_compatibility(
                workspace_id=workspace_id,
                generation=new_gen,
                spec=spec,
                expected_chunks=rem_chunks,
            )
            dense_status[slot] = {
                "status": "ready" if validation.ready else ("partial_cached" if carried > 0 else "unavailable"),
                "model_id": spec.model_id,
                "dimension": spec.dimension,
                "total_generation_vectors": carried,
                "validation": validation.to_dict(),
                "error": None if validation.ready else validation.error,
            }
        capabilities = {
            "generation": new_gen,
            "storage_backend": "local_json",
            "bm25": {"status": "available", "docs": self.bm25_store.count_docs(workspace_id=workspace_id, generation=new_gen)},
            "knowledge_map": {"status": "available", "role": "navigation_and_soft_boost"},
            "dense": dense_status,
            "vector_backend": type(self.vector_store).__name__,
            "qdrant_status": self.qdrant_status,
            "graph_resolution": {"status": "available", "max_hops": 2, "max_nodes": 16, "primary_order_preserved": True, "dependencies_separate": True},
            "typed_evidence": {"status": "available"},
            "structured_records": {"status": "available"},
            "retrieval_policy": {
                "default_baseline": "bm25",
                "universal_equal_weight_rrf": False,
                "evidence_type_aware_fusion": "optional",
            },
        }
        new_proj: dict[str, Any] = {"capabilities": capabilities}
        for key in ("sources", "sections", "tables", "equations", "figures", "algorithms", "schemas"):
            new_proj[key] = [x for x in prev_proj.get(key, []) if x.get("source_id") != source_id]
        removed_targets = _collect_source_map_targets(prev_proj, source_id)
        for dict_key in ("routing_terms", "routing_phrases"):
            filtered_map: dict[str, list[str]] = {}
            for term, targets in prev_proj.get(dict_key, {}).items():
                valid = [t for t in targets if t not in removed_targets and source_id not in t]
                if valid:
                    filtered_map[term] = valid
            new_proj[dict_key] = dict(sorted(filtered_map.items()))
        new_proj["links"] = [
            lnk for lnk in prev_proj.get("links", [])
            if lnk.get("src_chunk_id") in active_cids and lnk.get("dst_chunk_id") in active_cids
        ]
        new_proj["quality_audit"] = audit_knowledge_map(new_proj, active_chunk_ids=active_cids)
        atomic_write_json(
            self.commit_store._gen_dir(workspace_id, new_gen) / "knowledge_map.json",
            new_proj,
            indent=2,
        )
        staged_km = self.km_store.stage(
            workspace_id=workspace_id,
            stage_id=new_gen,
            generation=new_gen,
            projection=new_proj,
        )
        new_km_rev = self.km_store.publish(staged_km)
        self.commit_store.write_artifact_manifest(
            workspace_id=workspace_id,
            generation=new_gen,
            source_ids=source_ids,
            km_revision=new_km_rev,
            counts={
                "documents": len(source_ids),
                "regions": len(self.commit_store.load_generation_regions(workspace_id=workspace_id, generation=new_gen)),
                "chunks": len(rem_chunks),
                "bm25_index": capabilities["bm25"]["docs"],
                "knowledge_map": len(new_proj.get("sections", [])),
            },
            capabilities=capabilities,
        )
        self.commit_store.commit_pointer(
            workspace_id=workspace_id,
            generation=new_gen,
            km_revision=new_km_rev,
            capabilities=capabilities,
            source_ids=source_ids,
        )
        ws_dir = self.store_dir / "workspaces" / workspace_id
        doc_out = ws_dir / "documents" / source_id
        if doc_out.is_dir():
            shutil.rmtree(doc_out, ignore_errors=True)
        atomic_write_json(ws_dir / "knowledge_map.json", new_proj, indent=2)
        self.commit_store.cleanup_generation(workspace_id=workspace_id, generation=prev_snap.generation)
        for prov in (self.narrative_provider, self.discovery_provider):
            if prov is not None:
                try:
                    self.vector_store.delete_generation(workspace_id=workspace_id, generation=prev_snap.generation, spec=prov.spec)
                except Exception:
                    pass
        return new_gen
