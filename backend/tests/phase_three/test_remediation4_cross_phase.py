"""Cross-phase Remediation 4 regression suite covering Phase 1, 2, 3, and API wiring."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from phase1.extraction.plain_text import extract_plain_text_or_log
from phase1.extraction.service import DocumentExtractor
from phase1.ingestion.upload import DocumentUploadService
from phase1.ingestion.validation import validate_file_bytes
from phase2.chunking.service import ContextAwareChunker
from phase2.contracts import EvidenceType
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.embedding.admission import evaluate_evidence_admission
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.indexing import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.knowledge_map.contracts import ColumnRef, SheetRef
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase2.pipeline.plain_text import publish_plain_text_document
from phase3.contracts import Requirement
from phase3.slice5_retrieval import Slice5Retriever
from phase3.structured_binding import bind_structured_requirement
from phase3.synthesis_contracts import Slice5QueryRequest
from src.api.boundary_adapters import build_production_execution_engine
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext


class _FakeUploadS3:
    def __init__(self, payloads: dict[str, bytes] | None = None) -> None:
        self.bucket_name = "test-bucket"
        self.payloads = payloads or {}

    def generate_presigned_upload_url(self, key: str, *, content_type: str, expires_in: int, bucket_name: str):
        return SimpleNamespace(bucket=bucket_name, key=key, url=f"https://s3.local/{bucket_name}/{key}", expires_in=expires_in)

    def get_bounded(self, key: str, *, max_bytes: int, bucket_name: str):
        body = self.payloads[key]
        if len(body) > max_bytes:
            raise ValueError("too large")
        return SimpleNamespace(bucket=bucket_name, key=key, body=body, content_type="text/plain", content_length=len(body))


def test_real_upload_extraction_to_publication_for_log_and_txt_with_collisions(tmp_path: Path):
    log_text = (
        "2026-12-17T09:00:01Z ERROR auth-svc: For ERR-4012, the operator must flush the token cache.\n"
        "  Traceback (most recent call last):\n"
        "    at token_guard.verify(line 42)\n"
        "2026-12-17T09:00:05Z ERROR billing-svc: For ERR-4021, the operator must rotate the webhook secret.\n"
        "2026-12-17T09:00:09Z WARN edge-proxy: For ERR-40121, the operator must drain the edge pool.\n"
    )
    txt_text = (
        "Deployment runbook notes.\n\n"
        "For ERR-9918, the operator must restart the queue worker.\n"
    )

    s3 = _FakeUploadS3()
    fake_aws = SimpleNamespace(dynamodb=lambda: SimpleNamespace(put_item=lambda **_kw: {}), s3=lambda: None)
    uploader = DocumentUploadService(s3_client=s3, bucket_name="test-bucket", aws_client=fake_aws)
    log_presigned = uploader.create_presigned_upload_url("ws_1", "service.log", content_type="text/plain")
    txt_presigned = uploader.create_presigned_upload_url("ws_1", "runbook.txt", content_type="text/plain")
    s3.payloads[log_presigned["s3_key"]] = log_text.encode("utf-8")
    s3.payloads[txt_presigned["s3_key"]] = txt_text.encode("utf-8")

    # Binary and invalid UTF-8 payloads must be rejected safely
    with pytest.raises(ValueError, match="Binary content"):
        validate_file_bytes(b"ok\x00bad", "bad.log")
    with pytest.raises(ValueError, match="Invalid UTF-8"):
        validate_file_bytes(b"\xff\xfe\xfd", "bad.txt")

    log_doc = DocumentExtractor(
        s3_bucket="test-bucket",
        s3_key=log_presigned["s3_key"],
        document_id=log_presigned["document_id"],
        s3_client=s3,
    ).extract()
    txt_doc = DocumentExtractor(
        s3_bucket="test-bucket",
        s3_key=txt_presigned["s3_key"],
        document_id=txt_presigned["document_id"],
        s3_client=s3,
    ).extract()

    assert log_doc.extraction_status == "complete"
    assert len(log_doc.ordered_blocks) == 3
    assert log_doc.ordered_blocks[0]["line_start"] == 1
    assert log_doc.ordered_blocks[0]["line_end"] == 3
    assert log_doc.ordered_blocks[0]["timestamp"] == "2026-12-17T09:00:01Z"
    assert log_doc.ordered_blocks[0]["severity"] == "ERROR"
    assert log_doc.ordered_blocks[0]["service"] == "auth-svc"
    assert log_doc.ordered_blocks[0]["error_codes"] == ["ERR-4012"]
    assert "Traceback" in log_doc.ordered_blocks[0]["content"]
    assert txt_doc.ordered_blocks[1]["line_start"] == 3

    commits = PublicationCommitStore(tmp_path / "commits.sqlite")
    knowledge = KnowledgeMapStore(tmp_path / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=tmp_path / "bm25")
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("WS 1", "u1", workspace_id="ws_1")
    pipeline = CombinedBaselinePipeline(commit_store=commits, knowledge_map=knowledge, lexical_store=lexical)
    try:
        publish_plain_text_document(
            pipeline,
            tmp_path / "pub",
            workspace_id="ws_1",
            document_id=log_doc.document_id,
            filename="service.log",
            raw_bytes=log_text.encode("utf-8"),
        )
        publish_plain_text_document(
            pipeline,
            tmp_path / "pub",
            workspace_id="ws_1",
            document_id=txt_doc.document_id,
            filename="runbook.txt",
            raw_bytes=txt_text.encode("utf-8"),
        )
        retriever = Slice5Retriever(commits, knowledge, lexical, boundary)
        auth = TrustedAuthContext(authorized_workspace_id="ws_1", principal_id="u1", access_policy_version="1")

        # Exact identifier collision checks: ERR-4012 vs ERR-4021 vs ERR-40121
        r1 = retriever.execute(auth, Slice5QueryRequest(query="What should the operator do for ERR-4012?"))
        assert r1.status == "answered"
        assert "flush the token cache" in r1.rendered_answer
        assert "ERR-4021" not in r1.rendered_answer and "ERR-40121" not in r1.rendered_answer
        assert r1.claim_evidence[0].citations[0].page is None
        assert r1.claim_evidence[0].citations[0].line_start == 1
        assert r1.claim_evidence[0].citations[0].line_end == 3

        r2 = retriever.execute(auth, Slice5QueryRequest(query="What should the operator do for ERR-40121?"))
        assert r2.status == "answered"
        assert "drain the edge pool" in r2.rendered_answer
        assert "ERR-4012:" not in r2.rendered_answer and "flush the token cache" not in r2.rendered_answer

        r3 = retriever.execute(auth, Slice5QueryRequest(query="What should the operator do for ERR-9918?"))
        assert r3.status == "answered"
        assert "restart the queue worker" in r3.rendered_answer
    finally:
        commits.close()
        knowledge.close()


def test_standalone_caption_full_lifecycle_admission_to_citation(tmp_path: Path):
    commits = PublicationCommitStore(tmp_path / "commits.sqlite")
    knowledge = KnowledgeMapStore(tmp_path / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=tmp_path / "bm25")
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("WS 1", "u1", workspace_id="ws_1")
    pipeline = CombinedBaselinePipeline(commit_store=commits, knowledge_map=knowledge, lexical_store=lexical)
    try:
        doc_dir = tmp_path / "cap_doc"
        doc_dir.mkdir(parents=True, exist_ok=True)
        cap_text = "Figure 9: Circuit breaker transitions from CLOSED to OPEN after 5 timeouts."
        md = f"# Architecture\n\n{cap_text}\n"
        blocks = [
            {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Architecture", "status": "evidence"},
            {"id": "fig9", "type": "caption", "page": 1, "content": cap_text, "status": "evidence"},
        ]
        payload = {
            "schema_version": "2.0",
            "document_id": "cap_doc",
            "filename": "cap_doc.pdf",
            "source_version": "sv-cap",
            "published_version": "pv-cap",
            "status": "COMPLETE",
            "blocks": blocks,
            "unresolved": [],
        }
        (doc_dir / "repaired.md").write_text(md, encoding="utf-8")
        (doc_dir / "blocks.json").write_text(json.dumps(payload), encoding="utf-8")
        chunks = ContextAwareChunker().chunk(md, payload)
        chunked_bytes = (json.dumps(chunks) + "\n").encode("utf-8")
        (doc_dir / "chunked.json").write_bytes(chunked_bytes)
        manifest = build_embedding_inputs(
            chunks, artifact_sha256=sha256(chunked_bytes).hexdigest(), integrity="chunked.json",
        )
        (doc_dir / "embedding_inputs.json").write_bytes(encode_manifest(manifest))

        cap_inputs = [rec for rec in manifest["inputs"] if rec["type"] == EvidenceType.CAPTION.value]
        assert len(cap_inputs) == 1
        admitted, reason = evaluate_evidence_admission(cap_inputs[0])
        assert admitted is True and reason == "auto_admitted_caption"

        pipeline.publish_document(doc_dir, workspace_id="ws_1")
        with commits.pinned_workspace_pointers("ws_1") as ptrs:
            dmap = knowledge.get_snapshot_document(
                "ws_1", "cap_doc", ptrs[0].source_version, ptrs[0].published_version,
                digest=ptrs[0].knowledge_map_digest,
            )
            assert dmap is not None
            assert any(ev.type == EvidenceType.CAPTION.value for ev in dmap.evidence)

        retriever = Slice5Retriever(commits, knowledge, lexical, boundary)
        res = retriever.execute(
            TrustedAuthContext(authorized_workspace_id="ws_1", principal_id="u1", access_policy_version="1"),
            Slice5QueryRequest(query="Figure 9: Circuit breaker transitions from CLOSED to OPEN"),
        )
        assert res.status == "answered"
        assert res.claim_evidence[0].citations[0].block_id == "fig9"
    finally:
        commits.close()
        knowledge.close()


def test_q29_q32_plus_or_minus_not_misrouted_and_q48_schema_zero_row_scan(tmp_path: Path):
    commits = PublicationCommitStore(tmp_path / "commits.sqlite")
    knowledge = KnowledgeMapStore(tmp_path / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=tmp_path / "bm25")
    datasets = DatasetRegistry(tmp_path / "datasets.sqlite")
    provider = JsonlDatasetProvider(datasets)
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("WS 1", "u1", workspace_id="ws_1")
    pipeline = CombinedBaselinePipeline(
        commit_store=commits,
        knowledge_map=knowledge,
        lexical_store=lexical,
        dataset_registry=datasets,
        dataset_provider=provider,
    )
    try:
        csv_path = tmp_path / "unseen_gdp.csv"
        csv_path.write_text("Country Name,Country Code,Year,Value\nAruba,ABW,1986,405586592\n", encoding="utf-8")
        res = pipeline.publish_dataset(
            workspace_id="ws_1",
            document_id="unseen_gdp",
            source_path=csv_path,
            artifact_output_root=tmp_path / "ds",
            header_policy="first_row",
        )
        assert res.commit_pointer is not None
        with commits.pinned_workspace_pointers("ws_1") as ptrs:
            ptr = ptrs[0]
            dmap = knowledge.get_snapshot_document(
                "ws_1", "unseen_gdp", ptr.source_version, ptr.published_version, digest=ptr.knowledge_map_digest,
            )
            assert dmap is not None
            # Q29-Q32 narrative "plus or minus" must NOT route to arithmetic
            for q in (
                "What is the accuracy of radon measurements plus or minus 25 percent?",
                "How reliable are short term tests plus or minus 10 percent?",
            ):
                req = Requirement(id="req-1", text=q, kind="narrative", offset_start=0, offset_end=len(q), terms=("radon",))
                plan, err = bind_structured_requirement(req, ((ptr, dmap),), commits, hard_scoped=False)
                assert plan is None and err is None

        # Q48 schema discovery answers from metadata with 0 rows scanned
        retriever = Slice5Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider)
        schema_res = retriever.execute(
            TrustedAuthContext(authorized_workspace_id="ws_1", principal_id="u1", access_policy_version="1"),
            Slice5QueryRequest(query="Which columns are in unseen_gdp?"),
        )
        assert schema_res.status == "answered"
        assert schema_res.structured_results[0].operation == "schema"
        assert schema_res.structured_results[0].scanned_rows == 0
        assert schema_res.structured_results[0].selected_columns == ("Country Name", "Country Code", "Year", "Value")
        assert "Country Name, Country Code, Year, Value" in schema_res.rendered_answer
        assert "Aruba" not in schema_res.rendered_answer
    finally:
        commits.close()
        knowledge.close()


def test_production_api_factory_and_fail_closed_no_silent_legacy_fallback(tmp_path: Path):
    commits = PublicationCommitStore(tmp_path / "commits.sqlite")
    knowledge = KnowledgeMapStore(tmp_path / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=tmp_path / "bm25")
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("WS 1", "api_boundary", workspace_id="ws_1")
    pipeline = CombinedBaselinePipeline(commit_store=commits, knowledge_map=knowledge, lexical_store=lexical)
    try:
        publish_plain_text_document(
            pipeline,
            tmp_path / "raw",
            workspace_id="ws_1",
            document_id="ops_log",
            filename="ops.log",
            raw_bytes=b"2026-12-17T12:00:00Z ERROR worker: For ERR-8812, the operator must reset the worker pool.\n",
        )
    finally:
        commits.close()
        knowledge.close()

    # Engine built from store_root routes through real Phase 3 Slice5Retriever
    auth = TrustedAuthContext(authorized_workspace_id="ws_1", principal_id="api_boundary", access_policy_version="v1")
    engine = build_production_execution_engine(store_root=tmp_path, boundary_repo=boundary)
    ok = engine.execute_query("ws_1", "What should the operator do for ERR-8812?", auth_context=auth)
    assert ok.status == "SUCCESS"
    assert "reset the worker pool" in ok.answer

    # Unanswerable query returns INSUFFICIENT_COVERAGE without silently falling back to legacy query_service
    miss = engine.execute_query("ws_1", "What is the secret password for admin?", auth_context=auth)
    assert miss.status == "INSUFFICIENT_COVERAGE"
