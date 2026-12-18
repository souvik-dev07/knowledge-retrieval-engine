# Production Integration Verification

This document verifies the real production upload, embedding, and retrieval contracts tested offline with AWS and Bedrock transport spies.

## 1. Real ODL PDF Pipeline (`PDFExtractor` + `PDFRepair` + `blocks_payload()`)
* **Location**: [documents_service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/modules/documents/documents_service.py)
* **Contract verified**: Authenticated PDF uploads upload source bytes to S3 under `bucket` and `key`, invoke `PDFExtractor.extract_pdf(bucket, key, doc_id, source_version=...)` (verified against the real `PDFExtractor` class enforcing non empty `bucket`, `key`, and `document_id`), run `PDFRepair().repair(..., deterministic_only=True)`, and call `repair_res.blocks_payload(filename=filename)`.
* **Degraded fallback**: When ODL is not configured, `extract_positioned_pdf` runs strictly as a degraded offline capability and never strips `structural_unresolved_reason`.
* **Test**: `test_http_pdf_upload_reaches_phase2_commit_and_phase3_query` in [test_remediation6_architecture.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/tests/phase_three/test_remediation6_architecture.py).

## 2. Plain Text and Log Live Embedding Pipeline
* **Contract verified**: `.txt`, `.log`, and `.md` uploads call `prepare_plain_text_document_dir(...)` from [plain_text.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/pipeline/plain_text.py), preserving line numbers, Unicode character offsets, multiline stack traces, timestamps, and colliding error codes (`ERR-8821` vs `ERR-88210`).
* **Test**: `test_http_txt_and_log_live_titan_embedding_and_shared_budget` verifies `POST /documents` commits both `bm25_generation` and `dense_generation` to `commits.sqlite` and `qdrant/`.

## 3. Shared Durable Global Provider Budget
* **Location**: [provider_budget.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/provider_budget.py)
* **Contract verified**: Document embeddings (`documents_service.py`) and query embeddings (`boundary_adapters.py`) both share `PersistentUsageLedger` persisted at `provider_budget.json` under `DEFAULT_GLOBAL_QUALIFICATION_BUDGET` (`$0.10` USD ceiling), reserving before dispatch and settling confirmed or uncertain usage across requests and restarts.
