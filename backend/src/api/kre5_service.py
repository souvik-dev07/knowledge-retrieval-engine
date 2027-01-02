"""Server-side bridge from legacy workspace identity to the migrated five-phase core.

The KRE5 store is separate from legacy stores. No legacy retrieval fallback is
permitted in KRE5 mode, and no unregistered/stale source can reach the engine.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.kre_core.phase1.extractor import Phase1Extractor, QualityStatus
from src.kre_core.phase1.upload import SourceFormat, UploadService
from src.kre_core.phase2 import JsonVectorStore, Phase2Pipeline, normalize_phase1_dir
from src.kre_core.phase3.router import load_registered_datasets_from_reader
from src.kre_core.phase5 import AnswerRequest, Phase5AnswerEngine
from src.kre_core.phase5.contracts import AnswerResponse
from src.schemas.contracts.boundary import DocumentSnapshot, StorageUnavailableError, WorkspaceAccessDeniedError
from src.schemas.contracts.envelope import TrustedAuthContext


from src.api.kre5_mode import configured_store


def _safe_identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) or value in {".", ".."}:
        raise ValueError("Invalid workspace or source identifier")
    return value


def _safe_filename(value: str) -> str:
    if not value or len(value) > 255 or value in {".", ".."} or Path(value).name != value or "\\" in value or any(ord(c) < 32 for c in value):
        raise ValueError("Invalid source filename")
    return value


@dataclass(frozen=True)
class PublishedSource:
    source_id: str
    source_version: str
    generation: str
    chunk_count: int
    quality_status: str
    content_hash: str


@dataclass(frozen=True)
class ScopedAnswer:
    response: AnswerResponse
    source_metadata: dict[str, dict[str, Any]]


class Kre5Service:
    """Owns one configured storage boundary; auth is injected by the old server."""

    def __init__(self, root: Path, repository: Any, *, allow_cloud_pdf: bool = False,
                 pipeline_factory: Callable[..., Phase2Pipeline] = Phase2Pipeline,
                 answer_factory: Callable[..., Phase5AnswerEngine] = Phase5AnswerEngine,
                 upload_service: UploadService | None = None, extractor: Phase1Extractor | None = None):
        self.root = root.resolve()
        self.repository = repository
        self.allow_cloud_pdf = allow_cloud_pdf
        self._pipeline_factory = pipeline_factory
        self._answer_factory = answer_factory
        self._upload_service = upload_service or UploadService()
        self._extractor = extractor or Phase1Extractor(upload_service=self._upload_service)

    def _pipeline(self) -> Phase2Pipeline:
        index = self.root / "index"
        return self._pipeline_factory(index, vector_store=JsonVectorStore(index), qdrant_status="local_json")

    def _workspace(self, auth: TrustedAuthContext, workspace_id: str):
        _safe_identifier(workspace_id)
        if not isinstance(auth, TrustedAuthContext) or auth.authorized_workspace_id != workspace_id:
            raise WorkspaceAccessDeniedError("Authenticated workspace context required")
        ws = self.repository.get_workspace(workspace_id)
        if ws is None or ws.status != "active" or ws.owner_principal_id != auth.principal_id:
            raise WorkspaceAccessDeniedError("Workspace is not accessible")
        if self.repository.has_tombstone(workspace_id, "workspace", workspace_id):
            raise WorkspaceAccessDeniedError("Workspace is not accessible")
        return ws

    def _source_current(self, auth: TrustedAuthContext, source_id: str) -> None:
        self._workspace(auth, auth.authorized_workspace_id)
        if self.repository.has_tombstone(auth.authorized_workspace_id, "source", source_id):
            raise WorkspaceAccessDeniedError("Source is not accessible")

    def publish_bytes(self, auth: TrustedAuthContext, source_id: str, filename: str, content: bytes) -> PublishedSource:
        ws_id = auth.authorized_workspace_id
        _safe_identifier(source_id)
        _safe_filename(filename)
        self._source_current(auth, source_id)
        if len(content) > self._upload_service.max_size_bytes or not content:
            raise ValueError("Invalid source size")
        if Path(filename).suffix.lower() == ".pdf" and not self.allow_cloud_pdf:
            raise ValueError("PDF ingestion requires explicitly configured ODL access")
        digest = hashlib.sha256(content).hexdigest()
        version = digest[:32]  # Preserve existing server document-version contract.
        raw_dir = self.root / "sources" / ws_id / source_id / digest
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / filename
        # Exclusive staging prevents concurrent readers from seeing partial bytes.
        if not raw_path.exists():
            with tempfile.NamedTemporaryFile(dir=raw_dir, delete=False) as handle:
                stage = Path(handle.name)
                handle.write(content)
            try:
                os.replace(stage, raw_path)
            finally:
                stage.unlink(missing_ok=True)
        if hashlib.sha256(raw_path.read_bytes()).hexdigest() != digest:
            raise StorageUnavailableError("Immutable source bytes differ")
        upload = self._upload_service.validate_and_upload(raw_path, workspace_id=ws_id, source_id=source_id,
                                                          source_version=version, upload_to_s3=False)
        if upload.source_format is SourceFormat.PDF:
            if not self.allow_cloud_pdf:
                raise ValueError("PDF ingestion requires explicitly configured ODL access")
            upload = self._upload_service.validate_and_upload(raw_path, workspace_id=ws_id, source_id=source_id,
                                                              source_version=version, upload_to_s3=True)
        artifacts = self.root / "extractions" / ws_id / source_id / digest / raw_path.stem
        if upload.source_format in {SourceFormat.DOCX, SourceFormat.PPTX}:
            # The new core's Office adapters emit canonical source evidence directly.
            from src.kre_core.phase2.office_xml_reader import extract_docx_to_canonical, extract_pptx_to_canonical
            parser = extract_docx_to_canonical if upload.source_format is SourceFormat.DOCX else extract_pptx_to_canonical
            doc = parser(raw_path, workspace_id=ws_id, source_id=source_id, source_version=version)
            quality = QualityStatus.COMPLETE if doc.doc_publication_gate_pass else QualityStatus.PARTIAL
            exclusions = tuple(doc.doc_defects)
            total = len(doc.regions)
        else:
            envelope = self._extractor.extract(upload, artifacts, use_llm=self.allow_cloud_pdf,
                                               use_textract=self.allow_cloud_pdf, reuse_existing=True)
            if envelope.quality_status is QualityStatus.FAILED:
                raise ValueError("Phase 1 extraction failed")
            doc = normalize_phase1_dir(artifacts, workspace_id=ws_id, source_version=version,
                                      s3_url=upload.s3_url, pdf_path=raw_path if upload.source_format is SourceFormat.PDF else None,
                                      expected_pdf_sha256=digest, allowed_pdf_roots=(raw_dir,), display_name=filename,
                                      prefer_pdf_hash=True)
            quality = envelope.quality_status
            exclusions = tuple(envelope.exclusions)
            total = int(envelope.coverage.get("total_data_rows", envelope.coverage.get("non_empty_lines", len(doc.regions))))
        if (doc.workspace_id, doc.source_id, doc.source_version, doc.content_hash) != (ws_id, source_id, version, digest):
            raise StorageUnavailableError("Phase 1/2 source identity mismatch")
        # Phase 3 registers datasets using the original hash-bound local path;
        # a Phase 1 envelope alone previously published only schema sidecars.
        if upload.source_format in {SourceFormat.CSV, SourceFormat.XLSX, SourceFormat.XLSM}:
            key = "local_csv" if upload.source_format is SourceFormat.CSV else "local_xlsx"
            doc = replace(doc, source_artifacts={**doc.source_artifacts, key: str(raw_path)})
        elif upload.source_format is SourceFormat.XLS:
            from src.kre_core.phase2.xls_converter import convert_xls_to_xlsx_controlled
            conversion = convert_xls_to_xlsx_controlled(raw_path, artifacts / "converted", workspace_id=ws_id, source_id=source_id, allowed_roots=(raw_dir,))
            if conversion.original_sha256 != digest:
                raise StorageUnavailableError("XLS conversion source hash mismatch")
            doc = replace(doc, source_artifacts={**doc.source_artifacts,"converted_xlsx":conversion.converted_xlsx_path,"provenance":str(artifacts / "converted" / "conversion_provenance.json")})
        self._source_current(auth, source_id)
        result = self._pipeline().ingest_document(doc)
        self._source_current(auth, source_id)
        if self.repository.get_source(ws_id, source_id) is None:
            self.repository.create_source(workspace_id=ws_id, title=filename, source_id=source_id)
        persisted = total if doc.dataset_manifest is not None and quality is QualityStatus.COMPLETE else result.chunk_count
        self.repository.save_document_snapshot(DocumentSnapshot(
            workspace_id=ws_id, document_id=source_id, source=filename, version=version,
            format=doc.source_format, incomplete_coverage_flag=(quality is not QualityStatus.COMPLETE or not result.doc_authoritative_for_phase2),
            exclusions=exclusions, persisted_rows=persisted, total_rows=max(total, persisted),
            created_at=datetime.now(timezone.utc).isoformat(),
        ))
        self._source_current(auth, source_id)
        return PublishedSource(source_id, version, result.generation, result.chunk_count, str(quality), digest)

    def _verify_committed_artifacts(self, reader) -> None:
        snapshot = reader.assert_active_and_authorized()
        generation = _safe_identifier(snapshot.generation)
        ws_dir = (self.root / "index" / "workspaces" / _safe_identifier(reader.workspace_id)).resolve()
        gen_dir = (ws_dir / "generations" / generation).resolve()
        if not gen_dir.is_relative_to(ws_dir):
            raise StorageUnavailableError("KRE5 generation path escaped workspace")
        manifest = reader.get_artifact_manifest()
        if manifest.get("workspace_id") != reader.workspace_id or manifest.get("generation") != generation or set(manifest.get("source_ids", ())) != set(snapshot.source_ids):
            raise StorageUnavailableError("KRE5 artifact manifest identity mismatch")
        artifacts = manifest.get("artifacts") or {}
        if not {"documents","regions","chunks","bm25_index","knowledge_map"}.issubset(artifacts):
            raise StorageUnavailableError("KRE5 committed artifacts are missing")
        for meta in artifacts.values():
            file = (ws_dir / str(meta.get("path", ""))).resolve()
            if not file.is_relative_to(gen_dir) or not file.is_file() or file.stat().st_size != meta.get("bytes"):
                raise StorageUnavailableError("KRE5 artifact path or byte length mismatch")
            with file.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != meta.get("sha256"):
                    raise StorageUnavailableError("KRE5 artifact digest mismatch")

    def reconcile_deleted_source(self, auth: TrustedAuthContext, source_id: str) -> None:
        ws = auth.authorized_workspace_id
        _safe_identifier(source_id)
        self._workspace(auth, ws)
        if not self.repository.has_tombstone(ws,"source",source_id):
            raise WorkspaceAccessDeniedError("Authoritative tombstone required before index reconciliation")
        pipeline = self._pipeline()
        reader = pipeline.reader(ws)
        if reader.snapshot is not None and source_id in reader.snapshot.source_ids:
            pipeline.delete_document(workspace_id=ws,source_id=source_id)

    def _authorized_sources(self, auth: TrustedAuthContext, reader, requested_ids: tuple[str, ...] | None):
        ws = self._workspace(auth, auth.authorized_workspace_id)
        meta = {str(d["source_id"]): d for d in reader.list_sources()}
        registry = {s.source_id: s for s in self.repository.list_sources(ws.workspace_id)}
        allowed: dict[str, dict[str, Any]] = {}
        # Reject an inconsistent workspace instead of letting an old index disclose
        # deleted or mismatched-version material through model context or guidance.
        for sid, m in meta.items():
            if sid not in registry or self.repository.has_tombstone(ws.workspace_id, "source", sid):
                raise StorageUnavailableError("KRE5 index contains a non-current source; reconcile publication")
            snapshot = self.repository.get_document_snapshot(ws.workspace_id, sid)
            version = str(m.get("source_version", ""))
            content_hash = str(m.get("content_hash", ""))
            if snapshot is None or snapshot.version != version or not re.fullmatch(r"[0-9a-f]{64}", content_hash) or content_hash[:32] != version:
                raise StorageUnavailableError("KRE5 source version does not match authoritative snapshot")
            allowed[sid] = m
        if requested_ids is None:
            if set(registry) != set(allowed):
                raise StorageUnavailableError("Workspace migration incomplete; not all registered sources are indexed")
            selected = tuple(sorted(allowed))
        else:
            selected = tuple(dict.fromkeys(requested_ids))
            if not selected or any(sid not in allowed for sid in selected):
                raise WorkspaceAccessDeniedError("Requested source unavailable in authorized workspace")
        if not selected:
            raise StorageUnavailableError("Workspace has no published KRE5 sources")
        reader.assert_active_and_authorized(source_ids=selected)
        return ws, selected, {sid: allowed[sid] for sid in selected}

    def answer(self, auth: TrustedAuthContext, query: str, *, source_ids: tuple[str, ...] | None = None, expected_generation: str | None = None) -> ScopedAnswer:
        ws_id = auth.authorized_workspace_id
        self._workspace(auth, ws_id)
        if not query.strip():
            raise ValueError("Query required")
        pipeline = self._pipeline()
        reader = pipeline.reader(ws_id)
        if reader.snapshot is None:
            raise StorageUnavailableError("Workspace has no KRE5 snapshot; ingest or migrate sources first")
        if expected_generation is not None and reader.snapshot.generation != expected_generation:
            raise StorageUnavailableError("Requested KRE5 snapshot is stale or not migrated")
        self._verify_committed_artifacts(reader)
        ws, selected, metadata = self._authorized_sources(auth, reader, source_ids)
        datasets, values = load_registered_datasets_from_reader(reader, explicit_source_ids=selected)
        def pinned_reader(request_workspace: str):
            if request_workspace != ws_id:
                raise WorkspaceAccessDeniedError("Foreign workspace")
            return reader
        engine = self._answer_factory(pinned_reader, registered_datasets=datasets, value_index=values)
        response = engine.answer(AnswerRequest(workspace_id=ws_id, query=query.strip(), explicit_source_ids=selected,
                                               enable_answer_generation=False, enable_semantic_verifier=False,
                                               allow_llm_structured_planner=False, allow_llm_scalar_planner=False,
                                               enable_bounded_recovery=False, enable_laya=False))
        self._verify_committed_artifacts(reader)
        current, current_ids, current_meta = self._authorized_sources(auth, reader, source_ids)
        if current.manifest_generation != ws.manifest_generation or current_ids != selected or current_meta != metadata:
            raise StorageUnavailableError("Workspace publication changed during request")
        if response.workspace_id != ws_id or response.pinned_generation != reader.snapshot.generation or response.live_generation != reader.snapshot.generation:
            raise StorageUnavailableError("Answer generation changed during request")
        if any(c.source_id not in selected or c.source_version != str(metadata[c.source_id]["source_version"]) for c in response.citations):
            raise StorageUnavailableError("Answer contained an invalid source scope")
        return ScopedAnswer(response, metadata)
