# Phase 3 Architecture Audit

This audit records the production repairs made at HEAD `bf54085922ae62ea162a2907f916c833bdfab9b6` and verified offline without paid provider calls.

## 1. Phase 1 PDF Pipeline Restored in HTTP Upload
* **Defect**: `documents_service.py` previously used a parallel `pypdf` loop that flattened pages into plain paragraphs and skipped canonical Phase 1 extraction.
* **Repair**: [documents_service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/modules/documents/documents_service.py#L206-L275) now calls `phase1.extraction.offline_pdf.extract_positioned_pdf` (`pdftotext -bbox-layout`), preserving reading order, source positioned headings, `document_status = "PARTIAL"`, `extraction_provenance = "poppler_pdftotext_bbox_layout"`, and unresolved missing page tracking, followed by `ContextAwareChunker` and `build_embedding_inputs`.
* **Degraded safety**: Scanned PDFs with zero extractable text raise an explicit error instead of publishing empty chunks, and PDFs with text keep `PARTIAL` status rather than claiming `COMPLETE`.

## 2. Titan V2 Document and Query Integration
* **Document side**: [documents_service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/modules/documents/documents_service.py#L175-L270) now wires `QdrantDenseIndexStore` and `titan_cache.json` into `CombinedBaselinePipeline`. When `PHASE3_ENABLE_LIVE_TITAN=true`, it invokes `embed_document` with `TitanEmbeddingClient` and `UsageLedger` before commit; offline uploads publish lexical BM25 cleanly with `allow_degraded_lexical=True`.
* **Query side**: [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py#L12-L75) wires `TitanQueryEmbedder` with `UsageLedger` and `DEFAULT_SHARED_QUERY_BUDGET` behind `enable_live_titan` or `PHASE3_ENABLE_LIVE_TITAN=true`, preserving `SavedVectorQueryEmbedder` offline and BM25 lexical fallback.

## 3. Claim Verification and Intent Grounding
* **Defects fixed**:
  1. Modal possibility (`"may occur"`) rejected as a causal explanation in [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py#L364-L420).
  2. Cross references (`"see the operations manual"`, `"refer to Appendix B"`) rejected by `_CROSS_REF_RE`.
  3. Inflectional differences (`"fail"` vs `"fails"`, `"retry"` vs `"retries"`) handled in `_stem_match` ([support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py#L237-L253)).
  4. Causal questions (`"What caused ERR-4012?"`) classified as `cause` in [planner.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/planner.py#L91-L106), and hyphenated proper names (`"Service Svc-Alpha"`) preserved in `_PROPER_PHRASE_RE` ([planner.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/planner.py#L24-L26)).
