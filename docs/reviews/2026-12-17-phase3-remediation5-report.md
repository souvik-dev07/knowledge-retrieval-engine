# Cross Phase Remediation 5 Report

This report covers the production authorization, HTTP upload to answer integration, citation provenance, Titan V2 wiring, independent scorer v2 (`SCORER_VERSION = "2.0"`), benchmark comparison, and bounded live qualification plan on `rebuild` starting from `16fc60521f7eb6269313b58ba6c2d104d07f689a`. All work ran with LAYA off, zero paid calls, no reembedding, Spec 0009 kept `Proposed`, and the final untouched holdout isolated.

## 1. Summary of verified changes

1. **P0 Production authorization (`boundary_adapters.py`, `cache_delivery.py`, `workspace_boundary_routes.py`)**:
   - Removed the fabricated `principal_id="api_boundary"` and hardcoded `access_policy_version="v1"` from [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py). `ProductionExecutionEngine._execute_phase3` now requires a real `TrustedAuthContext` matching the target workspace and fails closed with `WorkspaceAccessDeniedError` when missing or mismatched.
   - Propagated `auth_context` and `route` from [workspace_boundary_routes.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/workspace_boundary_routes.py) through [cache_delivery.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/services/cache_delivery.py) into `ProductionExecutionEngine.recompute_query`.
   - Added `ProductionExecutionEngine.validate_cached_result` so cached responses in Redis cannot bypass Phase 3 `access_revision`, source tombstones, or committed `source_version` and `published_version` checks.
2. **P0 Authenticated HTTP upload integration (`format_router.py`, `documents_service.py`)**:
   - Added `.txt` and `.log` to `SUPPORTED_FORMATS` and `_parse_plain_text` in [format_router.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/ingestion/format_router.py).
   - Validated `.txt` and `.log` uploads synchronously in [documents_service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/modules/documents/documents_service.py) using `validate_file_bytes` so binary or invalid UTF 8 payloads return HTTP 400 before registration.
   - Added `_publish_to_phase3_store` in `background_ingest` so uploaded `.txt`, `.log`, `.csv`, and Excel files publish directly into the shared Phase 2/3 stores (`commits.sqlite`, `kmap.sqlite`, `bm25/`, `datasets.sqlite`) and fail cleanly on incomplete or failed publication.
3. **P0 Citation and source provenance (`location.py`, `boundary.py`, `plain_text.py`, `boundary_adapters.py`)**:
   - Added `TextLineLocation` (`type="text"`, `line_start`, `line_end`, `offset_start`, `offset_end`, `block_id`) to [location.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/schemas/contracts/location.py) so plain text and log citations never fabricate PDF page numbers.
   - Explicitly defined `offset_unit = "unicode_chars"` in [plain_text.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase1/extraction/plain_text.py) alongside `raw_sha256` on original uploaded bytes, handling CRLF, LF, blank lines, trailing newlines, Unicode, and multiline stack traces.
   - Added `publication_id`, `source_version_digest`, `published_version`, and `canonical_digest` to `CitationItem` in [boundary.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/schemas/contracts/boundary.py) and populated them for both passage citations and structured schema, row, cell, and calculation results in [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py).
4. **P1 Titan V2 query embedder and independent scorer v2 (`boundary_adapters.py`, `slice6_scoring.py`)**:
   - Wired `SavedVectorQueryEmbedder` (when `titan_query_cache.json` is present) and `DEFAULT_SHARED_QUERY_BUDGET` into `build_phase3_retriever` in [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py), preserving lexical fallback when Dense is unavailable.
   - Upgraded [slice6_scoring.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/scripts/slice6_scoring.py) to `SCORER_VERSION = "2.0"`, adding `audit_schema` to independently verify `Q48` zero row scan `operation="schema"` results against original CSV headers and pointer lineage, and requiring requirement relevance for valid partial answers.

## 2. Remediation 4 versus Remediation 5 benchmark comparison

Both runs used `adaptive` routing, zero paid calls, zero LLM calls, and zero Titan V2 calls (`docs/reviews/2026-12-17-phase3-remediation5-matrix.csv`, `docs/reviews/2026-12-17-phase3-remediation5-qual.json`).

| Corpus | Stage | Grounded / Oracles | Valid Partial | Incorrect Asserted | FP | Abstention Acc | Doc MRR | Doc Recall@5 | Ev MRR | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_original_questions` (`64` cases) | R4 (Scorer v1) | `1 / 13` | `1` | `1` | `0` | `100.0%` | `0.7581` | `0.7581` | `0.2882` | `161.57` |
| `frozen_original_questions` (`64` cases) | **R5 (Scorer v2)** | `1 / 13` | **`2`** | **`0`** | `0` | `100.0%` | `0.7581` | `0.7581` | `0.2882` | `153.30` |
| `synthetic_fixtures` (`27` cases) | R4 | `18 / 18` | `0` | `0` | `0` | `100.0%` | `0.6364` | `0.6136` | `0.9286` | `1.45` |
| `synthetic_fixtures` (`27` cases) | **R5** | **`18 / 18`** | `0` | `0` | `0` | `100.0%` | `0.6364` | `0.6136` | `0.9286` | `1.45` |
| `blind_original_ingestion` (`10` cases) | R4 | `2 / 7` | `0` | `0` | `0` | `100.0%` | `0.6875` | `0.7500` | `0.8056` | `4.34` |
| `blind_original_ingestion` (`10` cases) | **R5** | `2 / 7` | `0` | `0` | `0` | `100.0%` | `0.6875` | `0.7500` | `0.8056` | `4.22` |

Under `SCORER_VERSION = "2.0"`, `Q48` (`operation="schema"`, `scanned_rows=0`) passed independent CSV header and lineage verification (`valid_partial_answer=True`, `incorrect_asserted_answer=False`, `errors=[]`), reducing `incorrect_asserted_answers` across all three corpora to `0`.

## 3. Offline verification

- **Full offline backend suite**: `uv run pytest -q` passed `534 passed, 1 skipped` in `159.35s`.
- **Production HTTP integration suite**: [test_remediation5_production_integration.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/tests/phase_three/test_remediation5_production_integration.py) passed `3 passed` covering missing auth fail closed checks, cross workspace 404 isolation, deletion tombstone invalidating cached answers, binary `.log` rejection, CRLF/LF/Unicode character offset reconstruction from original bytes, CSV zero row scan schema citations, and document replacement.

## 4. Bounded live qualification plan (unexecuted)

1. **Phase 1 visual repair batch**: `7` pinned requests in [2026-12-09-pdf-qualification-batch.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/2026-12-09-pdf-qualification-batch.json), estimated `24,668` input tokens, `2,176` max output tokens, `$0.002369412` estimated USD (`apac.amazon.nova-lite-v1:0`).
2. **Phase 3 Titan V2 query probe**: Up to `15` uncached conceptual queries at `amazon.titan-embed-text-v2:0` (`$0.02 / 1M` input tokens), estimated `~300` tokens (`<$0.00001` USD), expected `p50 ~170ms` and `p95 ~5.8s`.
3. **Hard ceiling**: Keep combined live qualification cap under `$0.01` USD with `LAYA_ENABLED=false` and Spec 0009 `Proposed` until independent review completes.
