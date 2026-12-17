# Bounded Live Qualification Plan

This plan defines a bounded live qualification run on fresh mixed format documents after Remediation 6. Do not execute paid calls until you approve this budget. Keep the final untouched holdout separate from this qualification set.

## 1. Scope and Inputs

* **Document formats**: 2 narrative/table/formula PDFs (new development copies, not the final holdout), 1 CSV dataset, 1 multi sheet Excel workbook, 1 raw `.txt` spec, and 1 raw `.log` file with colliding error codes and multiline stack traces.
* **Queries**: 15 unseen queries covering exact identifiers, conceptual paraphrases, schema discovery, structured aggregation, cross document lookup, contradictory facts, and unanswerable negative controls.
* **Execution path**: Authenticated HTTP `POST /api/v1/workspaces/{id}/documents` followed by `POST /api/v1/workspaces/{id}/query` with `PHASE3_ENABLE_LIVE_TITAN=true` and `LAYA_ENABLED=false`.

## 2. Hard Budgets and Stop Conditions

* **Titan V2 document embeddings**: Maximum 120 chunks (`<= 60,000` input tokens). Estimated cost at `$0.00002` per 1K tokens: `~$0.0012` USD.
* **Titan V2 query embeddings**: 15 queries * 1 call per unseen query (cached across repeated arms, `<= 1,500` total input tokens). Estimated cost: `< $0.0001` USD.
* **Optional Phase 3 LLM synthesis / verification**: Capped at 15 calls (`<= 30,000` input tokens, `<= 4,500` output tokens). Estimated upper bound with Haiku class model: `<= $0.05` USD.
* **Total maximum budget cap**: `$0.10` USD hard ceiling (`UsageLedger` + `DEFAULT_SHARED_QUERY_BUDGET` enforced).
* **Stop conditions**:
  1. Abort immediately if any unauthenticated or cross workspace source is returned.
  2. Abort if `incorrect_asserted_answers > 0` on negative controls.
  3. Abort if Bedrock embedding or LLM token budget exceeds the hard cap.

## 3. Measurements to Record

* Per document format ingestion status and `commits.sqlite` / `kmap.sqlite` / `bm25/` / `qdrant/` parity.
* BM25 vs Dense vs Hybrid RRF vs Adaptive retrieval `Recall@5`, `MRR`, and `nDCG@5`.
* Grounded answer accuracy, partial coverage, citation offset verification, p50/p95 latency, and confirmed Bedrock USD cost.
