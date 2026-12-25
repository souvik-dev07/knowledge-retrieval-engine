"""Publish committed Phase 2 artifacts for Phase 3 retrieval."""

import hashlib
from pathlib import Path
from typing import Any

from config import settings


class Phase3DocumentPublisher:
    def __init__(
        self,
        *,
        odl_extractor: Any = None,
        titan_client: Any = None,
        s3_client: Any = None,
        s3_bucket: str | None = None,
        aws_client: Any = None,
    ) -> None:
        self.odl_extractor = odl_extractor
        self.titan_client = titan_client
        self.s3_client = s3_client
        self.s3_bucket = s3_bucket
        self.aws_client = aws_client

    def publish(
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
                    repair_res = PDFRepair().repair(
                        extraction,
                        source_pdf=temp_path,
                        workspace_id=workspace_id,
                        source_version=incoming_version,
                        ledger=shared_ledger,
                        deterministic_only=True,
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
