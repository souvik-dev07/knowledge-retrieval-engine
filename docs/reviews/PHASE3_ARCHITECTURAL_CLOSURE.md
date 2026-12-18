# Phase 3 Architectural Closure Report

This report records the closure of the P0 ingestion, semantic verification, coordinator wiring, and diagnostic ablation defects on `rebuild`. **Phase 3 remains blocked on live provider qualification approval**, `Spec 0009` remains `Proposed`, `LAYA` stays OFF, and the final holdout remains untouched.

## 1. P0 Production Ingestion (`documents_service.py`)
* **Defect**: `PHASE3_USE_ODL=true` previously initialized `PDFExtractor()` without an `AWSClient`, and `s3_client` was not resolved from the same `AWSClient`.
* **Fix**: [documents_service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/modules/documents/documents_service.py#L278-L315) resolves `aws = self.aws_client or AWSClient()` once to supply both `s3_client` and `PDFExtractor(aws_client=aws)`, passes `confidential`, sets `stubbed=False`, preserves full `source_sha256`, and enforces the shared `$0.10` `PersistentUsageLedger`.
* **Verification**: `test_http_pdf_upload_reaches_phase2_commit_and_phase3_query` passes through the normal authenticated HTTP upload factory with `PHASE3_USE_ODL=true` and `aws_client=fake_aws` without injecting `odl_extractor` or `s3_client`.

## 2. P0 Semantic Verification and Coordinator Integration
* **Defect 1**: Weak effect predicate and metric checks allowed `"The worker starts because of its schedule"` (`Why does the worker fail?`), `"The retry interval is 500ms"` (`What is the default timeout?`), and `"four concurrent tasks"` (`How many retries are permitted?`).
* **Defect 2**: `Slice5Retriever` recorded `v_ev.evidence_id` instead of `f"{v_ev.document_id}:{v_ev.evidence_id}"`, preventing `build_claim_atoms` from minting grounded claims.
* **Fix**: Tightened `_non_circular_causal_explanation` in [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py#L364-L390) and requirement/metric binding in [semantic_verifier.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/semantic_verifier.py), fixed `f"{v_ev.document_id}:{v_ev.evidence_id}"` in [slice5_retrieval.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/slice5_retrieval.py#L201-L235), added `BedrockSemanticVerifierClient` behind `PHASE3_ENABLE_SEMANTIC_VERIFIER=false` in [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py#L74-L95), and added semantic usage telemetry fields to [synthesis_contracts.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/synthesis_contracts.py#L91-L100).
* **Verification**: `9/9` adversarial controls pass in [SEMANTIC_ADVERSARIAL_RESULTS.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/SEMANTIC_ADVERSARIAL_RESULTS.json), and `test_coordinator_semantic_verifier_end_to_end_answer_and_telemetry` proves valid semantic support becomes a grounded answer with canonical citation and recorded telemetry.

## 3. Deliverables and Measurements
* [EVIDENCE_SURVIVAL_PER_TARGET.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/EVIDENCE_SURVIVAL_PER_TARGET.json)
* [EXECUTED_RETRIEVAL_ABLATION.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/EXECUTED_RETRIEVAL_ABLATION.json)
* [SEMANTIC_ADVERSARIAL_RESULTS.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/SEMANTIC_ADVERSARIAL_RESULTS.json)
* [CROSS_PHASE_REGRESSION_MATRIX.csv](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/CROSS_PHASE_REGRESSION_MATRIX.csv)
* [PHASE3_ACCEPTANCE_MATRIX.csv](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/PHASE3_ACCEPTANCE_MATRIX.csv)
* [LIVE_QUALIFICATION_PLAN.md](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/LIVE_QUALIFICATION_PLAN.md)
