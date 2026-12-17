# KRE Architecture Diagnostic (Phases 1 to 3)

This diagnostic traces your complete retrieval and execution path from upload to grounded answer delivery using observed code paths and controlled offline ablations.

## End to End Execution Trace

### 1. PDF Upload to Canonical Publication
* **Intended architecture**: Authenticated HTTP upload validates the file, runs Phase 1 extraction and repair, produces canonical artifacts, runs Phase 2 chunking and admission, updates the Document Map and Workspace Knowledge Map, and commits lexical and dense generations atomically.
* **What was broken**: Before Remediation 6, PDF uploads in [documents_service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/modules/documents/documents_service.py) ran legacy baseline indexing and skipped `_publish_to_phase3_store`. Uploaded PDFs never reached `commits.sqlite`, `kmap.sqlite`, or `bm25/`.
* **Implemented fix**: [documents_service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/modules/documents/documents_service.py#L206-L258) now extracts deterministic page blocks with `pypdf.PdfReader`, builds `blocks.json`, `repaired.md`, `chunked.json`, and `embedding_inputs.json`, and commits them via `pipeline.publish_document(...)` with truthful lexical readiness.

### 2. CSV, Excel, TXT, and LOG Ingestion
* **CSV and Excel**: Committed dataset descriptors and JSONL row stores feed `KnowledgeMapStore` and `JsonlDatasetProvider`. Schema questions answer directly from committed metadata without scanning rows.
* **TXT and LOG**: Plain text and log files share deterministic ingestion preserving line numbers, byte offsets, event boundaries, and exact identifiers without PDF page fabrication.

### 3. Knowledge Map Discovery
* **Measured behavior**: In the 8 arm ablation saved in [RETRIEVAL_ABLATION.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/RETRIEVAL_ABLATION.json), Knowledge Map discovery across the 64 frozen cases narrowed 56 queries (average 2.32 documents per query) and fell back to full workspace scope on 8 queries. It included the expected document on 60 cases and excluded it on 2 cases.
* **Conclusion**: Knowledge Map scoping preserves the same `document_ir.Recall@5` (`0.758065`) as workspace wide BM25 (`0.758065`) while cutting candidate documents down to 2.32 on average.

### 4. Production Titan V2 Query Embedding and Routing
* **What was broken**: [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py#L12-L75) only wired `SavedVectorQueryEmbedder`, so production queries could not embed previously unseen text with Titan V2.
* **Implemented fix**: `build_phase3_retriever` now wires `TitanQueryEmbedder` (from [embedding_seam.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/embedding_seam.py#L55-L175)) with `TitanEmbeddingClient(max_attempts=1)`, `UsageLedger`, and `DEFAULT_SHARED_QUERY_BUDGET` when `enable_live_titan=True` or `PHASE3_ENABLE_LIVE_TITAN=true`. In [slice3_retrieval.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/slice3_retrieval.py#L254-L299), Dense requires committed `dense_generation` vectors (`dense_infra_available`), and unavailable embeddings fall back cleanly to BM25 (`lexical_fallback`).

### 5. Retrieval, Hydration, and Semantic Verification
* **Ablation proof**: Even when supplying oracle document scope (`H_oracle_doc_bm25` in [RETRIEVAL_ABLATION.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/RETRIEVAL_ABLATION.json)), frozen grounded accuracy remained `1/13` complete and `2` partial, proving that `verify_claim` in [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py) was rejecting valid natural language passages.
* **Implemented fix**: Added bounded `_sentence_level_support` in [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py#L309-L380) requiring valid sentence length, strict entity and code isolation, compound hyphenated term preservation, qualifier and negation checks, at least 80% content stem alignment, and at least 2 informative non query words.

## Remaining Bottleneck Breakdown

From [ROOT_CAUSE_MATRIX.csv](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/ROOT_CAUSE_MATRIX.csv) (`65` failed answerable cases across all three corpora on the `adaptive` route):

| Corpus | Stage | Count | Primary Cause |
| :--- | :--- | ---: | :--- |
| `frozen_original_questions` | `chunking_or_evidence_ranking` | 31 | Right document retrieved, target block outside top 5 evidence anchors |
| `frozen_original_questions` | `semantic_verification` | 13 | Target passage retrieved, deterministic verifier still abstains |
| `frozen_original_questions` | `knowledge_map_or_retrieval_ranking` | 12 | Target document outside top 5 retrieved documents |
| `frozen_original_questions` | `semantic_verification_partial` | 2 | Partial requirement coverage (`Q06`, `Q48`) |
| `blind_original_ingestion` | `semantic_verification` | 5 | Multi sentence or paraphrased PDF answers rejected (`B03`, `B04`, `B05`, `B09`, `B10`) |
| `synthetic_fixtures` | `knowledge_map_or_retrieval_ranking` | 2 | Unretrieved synthetic targets |
