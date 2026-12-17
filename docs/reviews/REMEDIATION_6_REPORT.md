# Phase 3 Remediation 6 Report

This report summarizes the architectural defects diagnosed across Phases 1 to 3, the production repairs implemented, regression tests added, and measured offline results.

## 1. Defects Fixed

### A. Production PDF Upload Never Reached Phase 2/3 Stores
* **Symptom**: PDFs uploaded through the authenticated HTTP API succeeded at legacy ingestion but were invisible to Phase 3 retrieval (`commits.sqlite`, `kmap.sqlite`, `bm25/`).
* **Root cause**: `documents_service.py` ran `_publish_to_phase3_store` only for plain text, CSV, and spreadsheets, skipping PDFs.
* **Fix location**: [documents_service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/modules/documents/documents_service.py#L206-L258). Added deterministic PDF block extraction (`pypdf.PdfReader`), chunk serialization, and `pipeline.publish_document(...)` commit, plus aligned default store filenames (`commits.sqlite`, `kmap.sqlite`).
* **Verification**: `test_http_pdf_upload_reaches_phase2_commit_and_phase3_query` in [test_remediation6_architecture.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/tests/phase_three/test_remediation6_architecture.py#L46-L95) passes end to end from `POST /documents` to `POST /query` with page citation `page=1`.

### B. Production Titan V2 Query Embedding Adapter Not Wired
* **Symptom**: `build_phase3_retriever` only wired `SavedVectorQueryEmbedder`, leaving production unable to embed unseen queries with `amazon.titan-embed-text-v2:0`.
* **Root cause**: Live `TitanQueryEmbedder` was never composed in [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py#L12-L75).
* **Fix location**: [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py#L12-L75). Wired `TitanQueryEmbedder` with `TitanEmbeddingClient(max_attempts=1)`, `UsageLedger`, and `DEFAULT_SHARED_QUERY_BUDGET` behind `enable_live_titan` or `PHASE3_ENABLE_LIVE_TITAN=true`, preserving `SavedVectorQueryEmbedder` offline and BM25 lexical fallback.
* **Verification**: `test_production_titan_v2_query_embedder_wiring_and_cache` in [test_remediation6_architecture.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/tests/phase_three/test_remediation6_architecture.py#L97-L185) verifies `bedrock.calls == 1`, `embedding_status == "ok"`, `input_tokens == 7`, and grounded answer delivery.

### C. Over Strict Deterministic Sentence Rejection
* **Symptom**: Retrieved natural language passages that directly answered a question were rejected as `no_verified_passage`.
* **Root cause**: `verify_claim` in [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py) lacked bounded sentence level alignment for ordinary descriptive questions.
* **Fix location**: [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py#L309-L380). Added `_sentence_level_support` requiring strict entity and identifier isolation, compound hyphenated term matching, qualifier and negation checks, at least 80% content stem alignment, and at least 2 informative non query words.
* **Impact**: Frozen complete grounded answers rose from `1` (`Q44`) to `2` (`Q02` and `Q44`) with `0` incorrect asserted answers, `0` false positives, and `1.0` abstention accuracy across all three corpora.

## 2. Architecture Alternatives Evaluated (Not Enabled by Default)

* **Knowledge Map assisted LLM planner**: Remains disabled by default. Recommended only behind strict schema and authorization validation for multi step natural language queries after deterministic discovery narrows candidates (already proven to reduce scope to 2.32 docs with zero Recall@5 loss).
* **Cross encoder reranking**: Remains disabled. Evidence ranking (`evidence_ir.Recall@5 = 0.302083` vs `document_ir.Recall@5 = 0.758065` on frozen PDFs) shows reranking within the top retrieved documents is the next highest leverage retrieval experiment once bounded live evaluation is approved.
* **Evidence grounded LLM semantic verification**: Needed to resolve the `13` frozen and `5` blind multi sentence / paraphrased PDF cases (`B03`, `B04`, `B05`, `B09`, `B10`) without weakening deterministic identifier or numeric verification.

## 3. Offline Test Verification

* `cd backend && AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false uv run pytest tests/phase_three/test_remediation6_architecture.py -q`: `2 passed`.
* `cd backend && AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false uv run pytest tests/phase_three/ -q`: `117 passed`.
* `cd backend && AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false uv run pytest -q`: `536 passed, 1 skipped` (full offline backend suite).
* Spec 0009 remains `Proposed`. Final holdout remains untouched.
