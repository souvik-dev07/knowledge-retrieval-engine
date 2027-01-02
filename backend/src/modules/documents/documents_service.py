from src.api.kre5_mode import kre5_enabled
import hashlib
import logging
import tempfile
import uuid
import mimetypes
from pathlib import Path
from typing import Any
from fastapi import BackgroundTasks, HTTPException, Response, UploadFile

from config import settings
from modules.documents.documents_repository import DocumentsRepository
from ingestion.format_router import SUPPORTED_FORMATS
from ingestion.parse_service import ingest_document, generate_deterministic_doc_id

logger = logging.getLogger(__name__)


def _resolve_media_type(filename: str) -> str:
    """Resolve media type using standard library mimetypes with utf-8 charset defaults for text."""
    guessed, _ = mimetypes.guess_type(filename)
    if guessed:
        if guessed.startswith("text/") or guessed in ("application/json", "application/javascript"):
            return f"{guessed}; charset=utf-8"
        return guessed
    suffix = Path(filename).suffix.lower()
    if suffix in (".md", ".markdown"):
        return "text/markdown; charset=utf-8"
    if suffix == ".tsv":
        return "text/tab-separated-values; charset=utf-8"
    return "application/octet-stream"


class DocumentsService:
    """Service handling multi-format document ingestion, storage, and file streaming."""

    def __init__(
        self,
        repo: DocumentsRepository | None = None,
        bedrock_client: Any | None = None,
        odl_extractor: Any | None = None,
        titan_client: Any | None = None,
        s3_client: Any | None = None,
        s3_bucket: str | None = None,
        aws_client: Any | None = None,
    ):
        self.repo = repo or DocumentsRepository()
        self.bedrock_client = bedrock_client
        self.odl_extractor = odl_extractor
        self.titan_client = titan_client
        self.s3_client = s3_client
        self.s3_bucket = s3_bucket
        self.aws_client = aws_client

    @staticmethod
    def _enrich_page_index_snapshot_metadata(
        workspace_id: str,
        doc_id: str,
        doc_ver: str,
        filename: str,
        temp_path: Path | None,
        chunks: Any,
        boundary_repo: Any,
    ) -> tuple[str | None, int]:
        """Resolve or extract PageIndex summary and return (status, elements_count)."""
        if Path(filename).suffix.lower() != ".pdf":
            return None, 0
        try:
            pi_summary = boundary_repo.get_page_index_summary(workspace_id, doc_id, doc_ver)
            if not pi_summary:
                from ingestion.page_index_service import extract_and_persist_page_index
                pi_summary = extract_and_persist_page_index(
                    path=temp_path,
                    document_id=doc_id,
                    workspace_id=workspace_id,
                    document_version=doc_ver,
                    chunks=chunks,
                    boundary_repo=boundary_repo,
                )
            if pi_summary:
                return pi_summary.layout_status, pi_summary.structural_elements_count
            return "failed", 0
        except Exception as pi_err:
            logger.warning("Could not persist PageIndex for %s: %s", doc_id, pi_err)
            return "failed", 0

    @staticmethod
    def _enrich_okf_snapshot_metadata(
        workspace_id: str,
        doc_id: str,
        doc_ver: str,
        filename: str,
        chunks: Any,
        table_name: str | None = None,
        table_store: Any | None = None,
    ) -> tuple[str | None, int, int]:
        """Resolve or extract OKF facts and return (status, entities_count, properties_count)."""
        suffix = Path(filename).suffix.lower()
        if suffix not in (".pdf", ".csv"):
            return None, 0, 0
        if not getattr(settings, "OKF_ENABLED", False):
            return None, 0, 0
        try:
            from ingestion.okf_builder import extract_and_persist_okf
            manifest = extract_and_persist_okf(
                workspace_id=workspace_id,
                document_id=doc_id,
                document_version=doc_ver,
                format=suffix.replace(".", ""),
                chunks=chunks,
                table_name=table_name,
                table_store=table_store,
            )
            if manifest:
                return manifest.status, len(manifest.entities), len(manifest.assertions)
            return "failed", 0, 0
        except Exception as okf_err:
            logger.warning("Could not persist OKF for %s: %s", doc_id, okf_err)
            return "failed", 0, 0

    @staticmethod
    def _enrich_graph_snapshot_metadata(
        workspace_id: str,
        doc_id: str,
        doc_ver: str,
        filename: str,
        chunks: Any,
        table_name: str | None = None,
        table_store: Any | None = None,
        client: Any | None = None,
        schema_relations: Any | None = None,
    ) -> tuple[str | None, int, int]:
        """Resolve or extract Knowledge Graph relationships and return (status, entities_count, relations_count)."""
        suffix = Path(filename).suffix.lower()
        if suffix not in (".pdf", ".csv"):
            return None, 0, 0
        if not getattr(settings, "GRAPH_ENABLED", False):
            return None, 0, 0
        try:
            from ingestion.graph_builder import extract_and_persist_graph
            manifest = extract_and_persist_graph(
                workspace_id=workspace_id,
                document_id=doc_id,
                document_version=doc_ver,
                format=suffix.replace(".", ""),
                chunks=chunks,
                table_name=table_name,
                table_store=table_store,
                client=client,
                schema_relations=schema_relations,
            )
            if manifest:
                stat = getattr(manifest, "status", None) or (manifest.get("status") if isinstance(manifest, dict) else None)
                ecnt = getattr(manifest, "entity_count", None) or (manifest.get("entities_count") if isinstance(manifest, dict) else 0) or 0
                rcnt = getattr(manifest, "relationship_count", None) or (manifest.get("relations_count") if isinstance(manifest, dict) else 0) or 0
                if stat not in ("pending", "processing", "ready", "empty", "failed", "unavailable"):
                    stat = "ready" if (int(ecnt) > 0 or int(rcnt) > 0) else "empty"
                return stat, int(ecnt), int(rcnt)
            return "failed", 0, 0
        except Exception as kg_err:
            logger.warning("Could not persist Knowledge Graph for %s: %s", doc_id, kg_err)
            return "failed", 0, 0

    def _publish_to_phase3_store(
        self,
        *,
        temp_path: Path,
        workspace_id: str,
        doc_id: str,
        filename: str,
        content: bytes,
        incoming_version: str,
        confidential: bool = False,
    ) -> None:
        import os
        configured = os.getenv("PHASE3_STORE_DIR") or os.getenv("KRE_PHASE3_STORE_DIR")
        if not configured:
            return
        from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
        from phase2.indexing import BM25LexicalIndexStore, QdrantDenseIndexStore
        from phase2.knowledge_map import KnowledgeMapStore
        from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
        from phase2.pipeline.plain_text import publish_plain_text_document

        root = Path(configured)
        root.mkdir(parents=True, exist_ok=True)
        commits_path = root / "commits.db" if (root / "commits.db").exists() and not (root / "commits.sqlite").exists() else root / "commits.sqlite"
        kmap_path = root / "knowledge_map.sqlite" if (root / "knowledge_map.sqlite").exists() and not (root / "kmap.sqlite").exists() else root / "kmap.sqlite"
        commits = PublicationCommitStore(commits_path)
        knowledge = KnowledgeMapStore(kmap_path)
        lexical = BM25LexicalIndexStore(path=root / "bm25")
        dense = QdrantDenseIndexStore(path=root / "qdrant")
        cache_path = root / "titan_cache.json"
        datasets = DatasetRegistry(root / "datasets.sqlite")
        provider = JsonlDatasetProvider(datasets)
        pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=knowledge,
            lexical_store=lexical,
            dense_store=dense,
            embedding_cache_path=cache_path,
            dataset_registry=datasets,
            dataset_provider=provider,
        )
        source_sha256 = hashlib.sha256(content).hexdigest()
        from phase3.provider_budget import DEFAULT_GLOBAL_QUALIFICATION_BUDGET, shared_provider_ledger
        shared_ledger = shared_provider_ledger(root)

        def _maybe_embed_doc(doc_dir_path: Path, input_count: int) -> None:
            titan_override = self.titan_client
            live_flag = str(os.environ.get("PHASE3_ENABLE_LIVE_TITAN", "")).strip().lower() in {"1", "true", "yes"}
            if not live_flag and titan_override is None:
                return
            from decimal import Decimal
            from aws.payroll import Usage
            from phase2.embedding.batch import embed_document
            from phase2.embedding.cache import EmbeddingCache
            from phase2.embedding.titan import TitanEmbeddingClient, TitanEmbeddingConfig

            doc_budget = Usage(
                calls=max(1, input_count + 2),
                input_tokens=max(4096, input_count * 4096),
                output_tokens=0,
                cost_usd=Decimal("0.05"),
            )
            cfg = TitanEmbeddingConfig(max_attempts=1)
            client = (
                TitanEmbeddingClient(config=cfg, bedrock_client=titan_override)
                if titan_override is not None
                else TitanEmbeddingClient(config=cfg)
            )
            embed_document(
                doc_dir_path,
                workspace_id=workspace_id,
                cache=EmbeddingCache.load(cache_path),
                cache_path=cache_path,
                execute=True,
                client=client,
                ledger=shared_ledger,
                doc_budget=doc_budget,
                global_budget=DEFAULT_GLOBAL_QUALIFICATION_BUDGET,
                readiness_dir=doc_dir_path.parent,
            )

        suffix = Path(filename).suffix.lower()
        try:
            if suffix in {".txt", ".log", ".md"}:
                from phase2.pipeline.plain_text import prepare_plain_text_document_dir
                import json as _json

                doc_dir = prepare_plain_text_document_dir(
                    root / "artifacts" / workspace_id / doc_id,
                    document_id=doc_id,
                    filename=filename,
                    raw_bytes=content,
                    source_version=incoming_version,
                    published_version=f"pv-{incoming_version[:12]}",
                )
                man_data = _json.loads((doc_dir / "embedding_inputs.json").read_text(encoding="utf-8"))
                _maybe_embed_doc(doc_dir, len(man_data.get("inputs") or []))
                res = pipeline.publish_document(doc_dir, workspace_id=workspace_id, allow_degraded_lexical=True)
            elif suffix in {".csv", ".xlsx", ".xlsm", ".xls"}:
                res = pipeline.publish_dataset(
                    workspace_id=workspace_id,
                    document_id=doc_id,
                    source_path=temp_path,
                    artifact_output_root=root / "datasets" / workspace_id,
                    header_policy="first_row",
                )
            elif suffix == ".pdf":
                import json as _json
                from phase1.extraction.odl import PDFExtractor
                from phase1.extraction.offline_pdf import extract_positioned_pdf
                from phase1.publication.identity import publication_version
                from phase1.repair.service import PDFRepair
                from phase2.chunking.service import ContextAwareChunker
                from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest

                odl_extractor = self.odl_extractor
                s3_client = self.s3_client
                use_odl = str(os.environ.get("PHASE3_USE_ODL", "")).strip().lower() in {"1", "true", "yes"}
                if odl_extractor is None and use_odl:
                    from aws.infra import AWSClient
                    aws = self.aws_client or AWSClient()
                    odl_extractor = PDFExtractor(aws_client=aws)
                    if s3_client is None:
                        s3_client = aws.s3()
                if odl_extractor is not None:
                    bucket = self.s3_bucket or settings.S3_BUCKET_NAME
                    s3_key = f"workspaces/{workspace_id}/documents/{doc_id}/{incoming_version}/{Path(filename).name}"
                    if s3_client is None and self.aws_client is not None:
                        s3_client = self.aws_client.s3()
                    if s3_client is not None:
                        s3_client.put_object(Bucket=bucket, Key=s3_key, Body=content)
                    extraction = odl_extractor.extract_pdf(
                        bucket, s3_key, doc_id, confidential=confidential, source_version=incoming_version,
                    )
                    from decimal import Decimal
                    from aws.payroll import Usage

                    deterministic_only = str(os.environ.get("PHASE1_DETERMINISTIC_ONLY", "false")).strip().lower() in {
                        "1", "true", "yes",
                    }
                    repair_budget = Usage(
                        calls=50,
                        input_tokens=200000,
                        output_tokens=50000,
                        cost_usd=Decimal("0.05"),
                        image_requests=50,
                    )
                    repair_res = PDFRepair().repair(
                        extraction,
                        source_pdf=temp_path,
                        workspace_id=workspace_id,
                        job_id=f"phase1_repair:{doc_id}",
                        source_version=incoming_version,
                        ledger=shared_ledger,
                        budget=repair_budget,
                        deterministic_only=deterministic_only,
                        stubbed=False,
                    )
                    markdown = repair_res.markdown
                    canonical = repair_res.blocks_payload(filename=filename)
                    canonical["document_id"] = doc_id
                    canonical["source_version"] = incoming_version
                    canonical["source_sha256"] = source_sha256
                    blocks = [dict(b) for b in (canonical.get("blocks") or ())]
                    pub_ver = canonical.get("published_version") or publication_version(
                        doc_id, incoming_version, markdown, blocks, {}
                    )
                    canonical["published_version"] = pub_ver
                    for blk in blocks:
                        blk["document_id"] = doc_id
                        blk["source_version"] = incoming_version
                        blk["published_version"] = pub_ver
                    canonical["blocks"] = blocks
                else:
                    markdown, canonical = extract_positioned_pdf(temp_path)
                    blocks = list(canonical.get("blocks") or [])
                    if not blocks:
                        raise RuntimeError(f"PDF has no extractable text layer: {filename}")
                    canonical["document_id"] = doc_id
                    canonical["filename"] = filename
                    canonical["source_version"] = incoming_version
                    canonical["source_sha256"] = source_sha256
                    pub_ver = publication_version(doc_id, incoming_version, markdown, blocks, canonical.get("figures") or {})
                    canonical["published_version"] = pub_ver
                    for blk in blocks:
                        blk["document_id"] = doc_id
                        blk["source_version"] = incoming_version
                        blk["published_version"] = pub_ver
                doc_dir = root / "artifacts" / workspace_id / doc_id
                doc_dir.mkdir(parents=True, exist_ok=True)
                (doc_dir / "repaired.md").write_text(markdown, encoding="utf-8")
                (doc_dir / "blocks.json").write_text(_json.dumps(canonical), encoding="utf-8")
                chunks = ContextAwareChunker().chunk(markdown, canonical)
                chunked_bytes = (_json.dumps(chunks) + "\n").encode("utf-8")
                (doc_dir / "chunked.json").write_bytes(chunked_bytes)
                manifest = build_embedding_inputs(
                    chunks,
                    artifact_sha256=hashlib.sha256(chunked_bytes).hexdigest(),
                    integrity="chunked.json",
                )
                (doc_dir / "embedding_inputs.json").write_bytes(encode_manifest(manifest))
                _maybe_embed_doc(doc_dir, len(manifest.get("inputs") or []))
                res = pipeline.publish_document(doc_dir, workspace_id=workspace_id, allow_degraded_lexical=True)
            else:
                return
            if res.status == "FAILED":
                raise RuntimeError(f"Canonical publication failed: {res.failure_reason}")
        finally:
            commits.close()
            knowledge.close()
            if hasattr(dense, "close"):
                dense.close()
            elif hasattr(dense, "_client") and hasattr(dense._client, "close"):
                dense._client.close()

    def background_ingest(
        self,
        temp_path_str: str,
        workspace_id: str,
        doc_id: str,
        filename: str,
        content: bytes,
        size_str: str,
        auth_context: Any = None,
    ):
        temp_path = Path(temp_path_str)
        try:
            import os
            if kre5_enabled():
                from src.api.kre5_adapter import build_kre5_service
                from src.schemas.contracts.envelope import TrustedAuthContext
                if not isinstance(auth_context, TrustedAuthContext) or auth_context.authorized_workspace_id != workspace_id:
                    raise PermissionError("Authenticated KRE5 ingestion context required")
                published = build_kre5_service().publish_bytes(auth_context, doc_id, filename, content)
                self.repo.update_document_status(workspace_id=workspace_id, doc_id=doc_id, status="Ready", chunk_count=published.chunk_count)
                return
            import api.routes as _api_routes

            ingest_fn = getattr(_api_routes, "ingest_document", ingest_document)

            # Reingestion guard: if the workspace scoped doc_id already has a
            # persisted document (same workspace + same filename → same ID) with the
            # exact same content hash version, skip the expensive pipeline.
            # If the content hash differs (file content changed), proceed with reingestion
            # and replace the document, table records, and snapshot.
            incoming_version = hashlib.sha256(content).hexdigest()[:32]
            existing = self.repo.get(doc_id)
            if existing is not None:
                existing_ver = None
                try:
                    from src.db.workspace_boundary_repo import get_workspace_boundary_repo
                    boundary_repo = get_workspace_boundary_repo()
                    if boundary_repo:
                        snap = boundary_repo.get_document_snapshot(workspace_id, doc_id)
                        if snap and snap.version:
                            existing_ver = snap.version
                except Exception:
                    pass

                if not existing_ver:
                    try:
                        from db.table_store import get_shared_table_store
                        store = get_shared_table_store()
                        manifest = store.get_ingestion_manifest(doc_id, workspace_id)
                        if manifest and manifest.get("document_version"):
                            existing_ver = manifest["document_version"]
                    except Exception:
                        pass

                if existing_ver and existing_ver == incoming_version:
                    self.repo.update_document_status(
                        workspace_id=workspace_id,
                        doc_id=doc_id,
                        status="Ready",
                        chunk_count=len(existing.chunks),
                    )
                    logger.info(
                        "background_ingest.skipped_duplicate ws=%s doc_id=%s filename=%s ver=%s",
                        workspace_id,
                        doc_id,
                        filename,
                        incoming_version,
                    )
                    return

            from concurrent.futures import ThreadPoolExecutor

            ingest_timeout_s = float(getattr(self, "_ingest_timeout_s", 240.0))
            ingest_pool = ThreadPoolExecutor(max_workers=1)
            try:
                ingest_future = ingest_pool.submit(
                    ingest_fn,
                    temp_path,
                    document_id=doc_id,
                    filename=filename,
                    provider=settings.MODEL_PROVIDER,
                    workspace_id=workspace_id,
                )
                try:
                    document = ingest_future.result(timeout=ingest_timeout_s)
                except TimeoutError as exc:
                    raise TimeoutError(
                        f"Ingestion timed out after {ingest_timeout_s:.1f}s for {filename}"
                    ) from exc
            finally:
                ingest_pool.shutdown(wait=False, cancel_futures=True)
            if incoming_version and getattr(document, "chunks", None):
                from dataclasses import replace
                new_chunks = [
                    replace(
                        c,
                        metadata={
                            **(c.metadata or {}),
                            "version": incoming_version,
                            "document_version": incoming_version,
                        },
                    )
                    for c in document.chunks
                ]
                document = replace(document, chunks=tuple(new_chunks))
            self.repo.save(document)
            self.repo.add_document_to_workspace(
                workspace_id=workspace_id,
                document=document,
                raw_bytes=content,
                size_str=size_str,
            )

            self._publish_to_phase3_store(
                temp_path=temp_path,
                workspace_id=workspace_id,
                doc_id=doc_id,
                filename=filename,
                content=content,
                incoming_version=incoming_version,
            )

            # Record DocumentSnapshot and register source in boundary repo for 0004
            try:
                from datetime import datetime, timezone
                from src.schemas.contracts.boundary import DocumentSnapshot
                from src.db.workspace_boundary_repo import get_workspace_boundary_repo
                from db.table_store import get_shared_table_store

                boundary_repo = get_workspace_boundary_repo()
                boundary_repo.create_source(workspace_id=workspace_id, title=filename, source_id=doc_id)

                if getattr(document, "source_format", "").lower() in ("csv", "xls", "xlsx"):
                    store = get_shared_table_store()
                    manifest = store.get_ingestion_manifest(doc_id, workspace_id) or {}
                    if manifest:
                        doc_ver = manifest.get("document_version") or hashlib.sha256(content).hexdigest()[:32]
                        incomplete_cov = not bool(manifest.get("coverage_complete", False))
                        exclusions = tuple(manifest.get("rejection_reasons", []))
                        persisted = int(manifest.get("persisted_rows", 0))
                        total = int(manifest.get("source_rows", 0))
                    else:
                        doc_ver = hashlib.sha256(content).hexdigest()[:32]
                        incomplete_cov = bool(getattr(document, "incomplete_coverage_flag", False))
                        exclusions = tuple(getattr(document, "exclusions", ()))
                        persisted = len(document.chunks)
                        total = len(document.chunks) + len(exclusions)
                else:
                    doc_ver = hashlib.sha256(content).hexdigest()[:32]
                    incomplete_cov = bool(getattr(document, "incomplete_coverage_flag", False))
                    exclusions = tuple(getattr(document, "exclusions", ()))
                    # For unstructured documents, persisted tracks indexed chunks and total tracks chunks plus excluded units
                    persisted = len(document.chunks)
                    total = len(document.chunks) + len(exclusions)

                raw_inv = getattr(document, "sheet_inventory", None)
                snap_sheet_inv = (
                    {**raw_inv, "version": doc_ver, "complete": bool(raw_inv.get("complete", True)) and not incomplete_cov}
                    if isinstance(raw_inv, dict)
                    else None
                )

                # 1. Publish baseline DocumentSnapshot and Ready status immediately (ADR-001)
                baseline_snapshot = DocumentSnapshot(
                    workspace_id=workspace_id,
                    document_id=doc_id,
                    source=filename,
                    version=doc_ver,
                    format=Path(filename).suffix.lower().replace(".", ""),
                    incomplete_coverage_flag=incomplete_cov,
                    exclusions=exclusions,
                    persisted_rows=persisted,
                    total_rows=total,
                    created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    sheet_inventory=snap_sheet_inv,
                    page_index_status=None,
                    page_index_elements_count=0,
                    okf_status=None,
                    okf_entities_count=0,
                    okf_properties_count=0,
                )
                try:
                    boundary_repo.save_document_snapshot(baseline_snapshot)
                except Exception as snap_err:
                    logger.warning("Could not persist initial DocumentSnapshot for %s: %s", doc_id, snap_err)

                if incomplete_cov or (total > 0 and persisted < total):
                    err_msg = (
                        f"Incomplete ingestion coverage: {persisted}/{total} rows persisted"
                        + (f" ({'; '.join(exclusions)})" if exclusions else "")
                    )
                    self.repo.update_document_status(
                        workspace_id=workspace_id,
                        doc_id=doc_id,
                        status="Failed",
                        chunk_count=len(document.chunks),
                        error=err_msg,
                    )
                    logger.warning(
                        "baseline_publication.incomplete_failed ws=%s doc_id=%s filename=%s persisted=%d total=%d",
                        workspace_id,
                        doc_id,
                        filename,
                        persisted,
                        total,
                    )
                    return

                self.repo.update_document_status(
                    workspace_id=workspace_id,
                    doc_id=doc_id,
                    status="Ready",
                    chunk_count=len(document.chunks),
                )
                logger.info("baseline_publication.ready ws=%s doc_id=%s filename=%s", workspace_id, doc_id, filename)

                # 2. Decoupled enrichment pass for PageIndex (ADR-001)
                try:
                    pi_status, pi_count = self._enrich_page_index_snapshot_metadata(
                        workspace_id=workspace_id,
                        doc_id=doc_id,
                        doc_ver=doc_ver,
                        filename=filename,
                        temp_path=temp_path,
                        chunks=document.chunks,
                        boundary_repo=boundary_repo,
                    )
                except Exception as pi_err:
                    logger.warning("PageIndex enrichment failed for %s: %s", doc_id, pi_err)
                    pi_status, pi_count = "failed", 0

                # 3. Decoupled enrichment pass for OKF (ADR-001)
                t_name = Path(filename).stem if getattr(document, "source_format", "").lower() == "csv" else None
                store_ref = store if getattr(document, "source_format", "").lower() == "csv" else None
                try:
                    okf_stat, okf_e_count, okf_p_count = self._enrich_okf_snapshot_metadata(
                        workspace_id=workspace_id,
                        doc_id=doc_id,
                        doc_ver=doc_ver,
                        filename=filename,
                        chunks=document.chunks,
                        table_name=t_name,
                        table_store=store_ref,
                    )
                except Exception as okf_err:
                    logger.warning("OKF enrichment failed for %s: %s", doc_id, okf_err)
                    okf_stat, okf_e_count, okf_p_count = "failed", 0, 0

                # 4. Decoupled enrichment pass for Knowledge Graph (ADR-001)
                graph_stat, graph_e_count, graph_r_count = None, 0, 0
                try:
                    graph_stat, graph_e_count, graph_r_count = self._enrich_graph_snapshot_metadata(
                        workspace_id=workspace_id,
                        doc_id=doc_id,
                        doc_ver=doc_ver,
                        filename=filename,
                        chunks=document.chunks,
                        table_name=t_name,
                        table_store=store_ref,
                        client=getattr(self, "bedrock_client", None),
                    )
                except Exception as kg_err:
                    logger.warning("Knowledge Graph enrichment failed for %s: %s", doc_id, kg_err)
                    graph_stat, graph_e_count, graph_r_count = "failed", 0, 0

                # 5. Update DocumentSnapshot with enrichment outcomes while preserving Ready status
                enriched_snapshot = DocumentSnapshot(
                    workspace_id=workspace_id,
                    document_id=doc_id,
                    source=filename,
                    version=doc_ver,
                    format=Path(filename).suffix.lower().replace(".", ""),
                    incomplete_coverage_flag=incomplete_cov,
                    exclusions=exclusions,
                    persisted_rows=persisted,
                    total_rows=total,
                    created_at=baseline_snapshot.created_at,
                    sheet_inventory=baseline_snapshot.sheet_inventory,
                    page_index_status=pi_status,
                    page_index_elements_count=pi_count,
                    okf_status=okf_stat,
                    okf_entities_count=okf_e_count,
                    okf_properties_count=okf_p_count,
                    graph_status=graph_stat,
                    graph_entities_count=graph_e_count,
                    graph_relations_count=graph_r_count,
                )
                try:
                    boundary_repo.save_document_snapshot(enriched_snapshot)
                except Exception as snap_up_err:
                    logger.warning("Could not update DocumentSnapshot enrichment for %s: %s", doc_id, snap_up_err)
            except Exception as outer_err:
                logger.warning("Unexpected error during document ingestion for %s: %s", doc_id, outer_err)
                raise

            self.repo.update_document_status(
                workspace_id=workspace_id,
                doc_id=doc_id,
                status="Ready",
                chunk_count=len(document.chunks),
            )
            logger.info(
                "background_ingest.success ws=%s doc_id=%s filename=%s",
                workspace_id,
                doc_id,
                filename,
            )

        except Exception as exc:
            logger.exception(
                "background_ingest.failed ws=%s doc_id=%s filename=%s error=%s",
                workspace_id,
                doc_id,
                filename,
                exc,
            )
            self.repo.update_document_status(
                workspace_id=workspace_id,
                doc_id=doc_id,
                status="Failed",
                error=str(exc),
            )
        finally:
            temp_path.unlink(missing_ok=True)

    async def upload_workspace_documents(
        self,
        workspace_id: str,
        background_tasks: BackgroundTasks,
        files: list[UploadFile],
        auth_context: Any = None,
    ) -> dict:
        import os
        kre5_mode = bool(kre5_enabled())
        if kre5_mode:
            from src.schemas.contracts.envelope import TrustedAuthContext
            if not isinstance(auth_context, TrustedAuthContext) or auth_context.authorized_workspace_id != workspace_id:
                raise HTTPException(404, "Resource not found")
        uploaded = []

        for file in files:
            filename = file.filename or "unknown.pdf"
            suffix = Path(filename).suffix.lower()
            if suffix not in SUPPORTED_FORMATS:
                raise HTTPException(
                    415,
                    f"File '{filename}' format not supported. Supported: {', '.join(sorted(SUPPORTED_FORMATS))}",
                )

            content = await file.read()
            if len(content) > 50 * 1024 * 1024:
                raise HTTPException(413, "Payload Too Large: File exceeds 50MB limit")
            if not kre5_mode and suffix in {".txt", ".log"}:
                from phase1.ingestion.validation import validate_file_bytes
                try:
                    validate_file_bytes(content, filename)
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
            size_kb = len(content) / 1024.0
            size_str = (
                f"{size_kb / 1024.0:.1f} MB" if size_kb >= 1024 else f"{size_kb:.0f} KB"
            )
            doc_id = generate_deterministic_doc_id(filename, workspace_id=workspace_id)

            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
                temporary.write(content)
                temp_path = Path(temporary.name)

            self.repo.add_placeholder_document(
                workspace_id=workspace_id,
                doc_id=doc_id,
                filename=filename,
                format_str=suffix.replace(".", ""),
                size_str=size_str,
                raw_bytes=content,
            )

            background_tasks.add_task(
                self.background_ingest,
                str(temp_path),
                workspace_id,
                doc_id,
                filename,
                content,
                size_str,
                **({"auth_context":auth_context} if kre5_mode else {}),
            )

            doc_ver = hashlib.sha256(content).hexdigest()[:32]
            item_info = {
                "id": doc_id,
                "document_id": doc_id,
                "filename": filename,
                "format": suffix.replace(".", ""),
                "version": doc_ver,
                "status": "processing",
            }
            uploaded.append(item_info)

        return {"uploaded_documents": uploaded, "items": uploaded}

    async def ingest_direct(self, file: UploadFile, workspace_id: str = "ws_001") -> dict:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in SUPPORTED_FORMATS:
            raise HTTPException(
                415, f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
            )
        content = await file.read()
        if len(content) > 50 * 1024 * 1024:
            raise HTTPException(413, "Payload Too Large: File exceeds 50MB limit")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary.write(content)
            path = Path(temporary.name)
        try:
            import asyncio
            import api.routes as _api_routes

            ingest_fn = getattr(_api_routes, "ingest_document", ingest_document)


            def _sync_ingest_and_save():
                doc = ingest_fn(
                    path,
                    filename=file.filename,
                    provider=settings.MODEL_PROVIDER,
                    workspace_id=workspace_id,
                )
                self.repo.save(doc)
                self.repo.add_document_to_workspace(workspace_id, doc, raw_bytes=content)

                # Record DocumentSnapshot and register source in boundary repo
                incomplete_cov = False
                doc_ver = hashlib.sha256(content).hexdigest()[:32]
                try:
                    from datetime import datetime, timezone
                    from src.schemas.contracts.boundary import DocumentSnapshot
                    from src.db.workspace_boundary_repo import get_workspace_boundary_repo
                    from db.table_store import get_shared_table_store

                    boundary_repo = get_workspace_boundary_repo()
                    boundary_repo.create_source(workspace_id=workspace_id, title=file.filename or "unknown", source_id=doc.id)

                    if suffix.replace(".", "").lower() in ("csv", "xls", "xlsx"):
                        store = get_shared_table_store()
                        manifest = store.get_ingestion_manifest(doc.id, workspace_id) or {}
                        if manifest:
                            doc_ver = manifest.get("document_version") or doc_ver
                            incomplete_cov = not bool(manifest.get("coverage_complete", False))
                            exclusions = tuple(manifest.get("rejection_reasons", []))
                            persisted = int(manifest.get("persisted_rows", 0))
                            total = int(manifest.get("source_rows", 0))
                        else:
                            incomplete_cov = bool(getattr(doc, "incomplete_coverage_flag", False))
                            exclusions = tuple(getattr(doc, "exclusions", ()))
                            persisted = len(doc.chunks)
                            total = len(doc.chunks) + len(exclusions)
                    else:
                        incomplete_cov = bool(getattr(doc, "incomplete_coverage_flag", False))
                        exclusions = tuple(getattr(doc, "exclusions", ()))
                        persisted = len(doc.chunks)
                        total = len(doc.chunks) + len(exclusions)

                    raw_inv = getattr(doc, "sheet_inventory", None)
                    snap_sheet_inv = (
                        {**raw_inv, "version": doc_ver, "complete": bool(raw_inv.get("complete", True)) and not incomplete_cov}
                        if isinstance(raw_inv, dict)
                        else None
                    )

                    # 1. Publish baseline DocumentSnapshot and Ready status immediately (ADR-001)
                    baseline_snapshot = DocumentSnapshot(
                        workspace_id=workspace_id,
                        document_id=doc.id,
                        source=file.filename or "unknown",
                        version=doc_ver,
                        format=suffix.replace(".", ""),
                        incomplete_coverage_flag=incomplete_cov,
                        exclusions=exclusions,
                        persisted_rows=persisted,
                        total_rows=total,
                        created_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                        sheet_inventory=snap_sheet_inv,
                        page_index_status=None,
                        page_index_elements_count=0,
                        okf_status=None,
                        okf_entities_count=0,
                        okf_properties_count=0,
                    )
                    try:
                        boundary_repo.save_document_snapshot(baseline_snapshot)
                        self.repo.update_document_status(
                            workspace_id=workspace_id,
                            doc_id=doc.id,
                            status="Ready",
                            chunk_count=len(doc.chunks),
                        )
                    except Exception as init_err:
                        logger.warning("Could not persist initial DocumentSnapshot in direct ingest for %s: %s", doc.id, init_err)

                    # 2. Decoupled enrichment pass for PageIndex
                    try:
                        pi_status, pi_count = self._enrich_page_index_snapshot_metadata(
                            workspace_id=workspace_id,
                            doc_id=doc.id,
                            doc_ver=doc_ver,
                            filename=file.filename or "unknown",
                            temp_path=path,
                            chunks=doc.chunks,
                            boundary_repo=boundary_repo,
                        )
                    except Exception as pi_err:
                        logger.warning("PageIndex enrichment failed for %s: %s", doc.id, pi_err)
                        pi_status, pi_count = "failed", 0

                    # 3. Decoupled enrichment pass for OKF
                    is_csv = getattr(doc, "source_format", "").lower() == "csv" or (file.filename or "").lower().endswith(".csv")
                    t_name = Path(file.filename or "unknown").stem if is_csv else None
                    store_ref = store if is_csv else None
                    try:
                        okf_stat, okf_e_count, okf_p_count = self._enrich_okf_snapshot_metadata(
                            workspace_id=workspace_id,
                            doc_id=doc.id,
                            doc_ver=doc_ver,
                            filename=file.filename or "unknown",
                            chunks=doc.chunks,
                            table_name=t_name,
                            table_store=store_ref,
                        )
                    except Exception as okf_err:
                        logger.warning("OKF enrichment failed for %s: %s", doc.id, okf_err)
                        okf_stat, okf_e_count, okf_p_count = "failed", 0, 0

                    # 4. Decoupled enrichment pass for Knowledge Graph (ADR-001)
                    graph_stat, graph_e_count, graph_r_count = None, 0, 0
                    try:
                        graph_stat, graph_e_count, graph_r_count = self._enrich_graph_snapshot_metadata(
                            workspace_id=workspace_id,
                            doc_id=doc.id,
                            doc_ver=doc_ver,
                            filename=file.filename or "unknown",
                            chunks=doc.chunks,
                            table_name=t_name,
                            table_store=store_ref,
                            client=getattr(self, "bedrock_client", None),
                        )
                    except Exception as kg_err:
                        logger.warning("Knowledge Graph enrichment failed for %s: %s", doc.id, kg_err)
                        graph_stat, graph_e_count, graph_r_count = "failed", 0, 0

                    # 5. Update DocumentSnapshot with enrichment outcomes while preserving Ready status
                    enriched_snapshot = DocumentSnapshot(
                        workspace_id=workspace_id,
                        document_id=doc.id,
                        source=file.filename or "unknown",
                        version=doc_ver,
                        format=suffix.replace(".", ""),
                        incomplete_coverage_flag=incomplete_cov,
                        exclusions=exclusions,
                        persisted_rows=persisted,
                        total_rows=total,
                        created_at=baseline_snapshot.created_at,
                        sheet_inventory=baseline_snapshot.sheet_inventory,
                        page_index_status=pi_status,
                        page_index_elements_count=pi_count,
                        okf_status=okf_stat,
                        okf_entities_count=okf_e_count,
                        okf_properties_count=okf_p_count,
                        graph_status=graph_stat,
                        graph_entities_count=graph_e_count,
                        graph_relations_count=graph_r_count,
                    )
                    try:
                        boundary_repo.save_document_snapshot(enriched_snapshot)
                    except Exception as snap_up_err:
                        logger.warning("Could not persist updated DocumentSnapshot in direct ingest for %s: %s", doc.id, snap_up_err)
                except Exception as snap_err:
                    logger.warning("Could not persist DocumentSnapshot in direct ingest for %s: %s", doc.id, snap_err)

                return doc, doc_ver, incomplete_cov

            loop = asyncio.get_running_loop()
            document, version, incomplete_flag = await loop.run_in_executor(None, _sync_ingest_and_save)
            return {
                "id": document.id,
                "document_id": document.id,
                "filename": document.filename,
                "source_format": document.source_format,
                "chunk_count": len(document.chunks),
                "version": version,
                "incomplete_coverage_flag": incomplete_flag,
            }
        finally:
            path.unlink(missing_ok=True)

    def get_document(self, document_id: str) -> dict:
        document = self.repo.get(document_id)
        if document is not None:
            return document.to_dict()

        # Check in memory and fallback workspace documents
        from db.database import _WORKSPACE_DOCS

        for ws_id, docs in _WORKSPACE_DOCS.items():
            for d in docs:
                if str(d.get("id")) == str(document_id):
                    return {
                        "id": str(document_id),
                        "filename": d.get("filename", "document"),
                        "source_format": d.get("format", ""),
                        "chunks": [],
                        "workspace_id": ws_id,
                        "status": d.get("status", "Ready"),
                        "size": d.get("size", ""),
                    }
        raise HTTPException(404, "Document not found")

    def get_document_file(self, document_id: str) -> Response:
        file_info = self.repo.get_document_file(document_id)
        if not file_info:
            target_filename = "document.pdf"
            fallback_text = ""
            doc = self.repo.get(document_id)
            if doc:
                target_filename = doc.filename
                fallback_text = "\n\n".join(c.text for c in doc.chunks)
            else:
                from db.database import _WORKSPACE_DOCS

                for ws_docs in _WORKSPACE_DOCS.values():
                    for d in ws_docs:
                        if str(d.get("id")) == str(document_id):
                            target_filename = d.get("filename", "document.pdf")
                            break

            suffix = Path(target_filename).suffix.lower()
            media_type = _resolve_media_type(target_filename)

            if suffix in [".csv", ".tsv"]:
                if not fallback_text:
                    fallback_text = "Column 1,Column 2,Column 3\nValue A,Value B,Value C\n"
                dummy_content = fallback_text.encode("utf-8")
            elif suffix in [".md", ".markdown", ".txt", ".log", ".json", ".py", ".ts", ".js"]:
                if not fallback_text:
                    fallback_text = f"# {target_filename}\nNo raw binary file cached."
                dummy_content = fallback_text.encode("utf-8")
            else:
                dummy_content = b"%PDF-1.4 ... KRE Document File"
                media_type = "application/pdf"

            return Response(
                content=dummy_content,
                media_type=media_type,
                headers={
                    "Content-Disposition": f'inline; filename="{target_filename}"',
                    "Content-Length": str(len(dummy_content)),
                    "Access-Control-Expose-Headers": "Content-Length, Content-Disposition",
                },
            )

        content, filename, media_type = file_info
        if not media_type or media_type == "application/octet-stream":
            media_type = _resolve_media_type(filename)

        return Response(
            content=content,
            media_type=media_type,
            headers={
                "Content-Disposition": f'inline; filename="{filename}"',
                "Content-Length": str(len(content)),
                "Access-Control-Expose-Headers": "Content-Length, Content-Disposition",
            },
        )


documents_service = DocumentsService()
