# Cross Phase Remediation 4 Report

This report records the cross phase baseline comparison, Phase 1, Phase 2, Phase 3, and API repairs, qualification matrices, failure attribution, and remaining paid provider requirements on `rebuild` starting from `4c66e208ef48c31e31c57c12f380c1f0f23b0e21`. All work ran with LAYA off, zero paid calls, no reembedding, Spec 0009 kept `Proposed`, and the final untouched holdout isolated.

## 1. Baseline and defect reproduction

Comparing Remediation 2 (`2026-12-17-phase3-remediation2-results.json`) against Remediation 3 (`2026-12-17-phase3-remediation3-qual.json`) on `frozen_original_questions` (`adaptive`) isolated three regressions:

1. **Q29 to Q32 arithmetic misrouting**: In Remediation 3, adding `(r"(.+?)\s+minus\s+(.+)", "delta")` in [structured_binding.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/structured_binding.py) matched narrative phrases containing `plus or minus` in Q29 through Q32. Each failed operand binding with `ambiguous_arithmetic_operands`, turning `insufficient_evidence` into `clarification_required`, skipping PDF retrieval (`doc_r5` dropped from `1.0` to `0.0`), and dropping overall frozen `document_ir.Recall@5` from `0.758065` to `0.693548` and `document_ir.MRR` from `0.7661` to `0.6720`.
2. **Q48 full table scan for schema discovery**: Q48 (`Which columns are in unseen_gdp?`) ran `operation="select"` with `limit=1`, scanning all `14,811` rows and emitting a data row (`Aruba`) instead of answering from committed dataset metadata.
3. **Standalone caption admission gap**: While [evidence.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/embedding/preparation/serializers/evidence.py) serialized `caption` blocks, `EvidenceType` in [contracts.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/contracts.py) lacked `CAPTION`, [admission.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/embedding/admission.py) rejected `caption` with `policy_unsupported_type`, and [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py) rejected `caption` evidence for `Figure N` references.

## 2. Implemented repairs across phases

1. **Phase 1 deterministic `.txt` and `.log` ingestion**:
   - Added `.log` to `PLAIN_TEXT_EXTENSIONS` and strengthened full payload null byte checks in [validation.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase1/ingestion/validation.py).
   - Added [plain_text.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase1/extraction/plain_text.py) (`extract_plain_text_or_log`) to decode `.txt` and `.log` bytes deterministically with `max_lines=100_000`, preserving `raw_sha256`, encoding, exact `line_start`, `line_end`, `offset_start`, `offset_end`, multiline stack traces, and recognizable `timestamp`, `severity`, `service`, and `error_codes` without inventing missing fields.
   - Wired `extract_plain_text_or_log` into [service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase1/extraction/service.py) and added `.log` to [documents_service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/modules/documents/documents_service.py).
   - Updated Phase 2 [plain_text.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/pipeline/plain_text.py), [exact_evidence.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/exact_evidence.py), [hydration.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/hydration.py), [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py), and [synthesis.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/synthesis.py) so plain text and log citations carry `page=None` with exact `line_start`, `line_end`, `offset_start`, and `offset_end`.
2. **Phase 1 extraction and repair reconciliation**:
   - Reconciled historical Phase 1 closeout artifacts ([2026-12-14-phase1-requalification-closeout.md](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/2026-12-14-phase1-requalification-closeout.md)): `table-p3-last` (`40` rows), `table-p4-first` (`60` rows), and `table-sample` (`4` rows) remain verified; `finance-chart-7` (`figure-309`) remains rejected (`visual_description_unverified`); `math-5` and `math-7` remain withheld (`formula_structure_unverified`); and `scan-opening` and `scan-close` remain withheld (`independent_transcription_required`).
   - Phase 1 and Phase 2 test suites passed `419 passed, 1 skipped` with zero regressions.
3. **Phase 2 standalone caption admission and preservation**:
   - Added `EvidenceType.CAPTION = "caption"` in [contracts.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/contracts.py), admitted `caption` in `evaluate_evidence_admission` in [admission.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/embedding/admission.py), preserved `EvidenceType.CAPTION` in [builder.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/knowledge_map/builder.py), and excluded bound captions referenced by `caption_id` (`bound_caption`) in [builder.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/embedding/preparation/builder.py) so standalone captions index while bound captions remain attached to their parent blocks.
4. **Phase 3 routing, schema discovery, and strict identifier support**:
   - Excluded `plus or minus` and non structured infix `minus` or `divided by` phrases from arithmetic binding in [structured_binding.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/structured_binding.py).
   - Added `operation="schema"` in [structured_contracts.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/structured_contracts.py), [structured_executor.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/structured_executor.py), and [synthesis.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/synthesis.py) so column and schema questions answer directly from committed dataset metadata with `scanned_rows=0` and version bound lineage.
   - Required at least one digit in `_STRICT_CODE_RE` in [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py) so hyphenated service names like `auth-svc` do not collide with error codes like `ERR-4012`, and allowed `EvidenceType.CAPTION` for `figure` reference verification.
5. **Production API integration**:
   - Added `build_phase3_retriever` and `build_production_execution_engine` in [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py) and wired `get_execution_engine` in [workspace_boundary_routes.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/workspace_boundary_routes.py) when `PHASE3_STORE_DIR` or `KRE_PHASE3_STORE_DIR` is set, failing closed without legacy fallback.

## 3. Benchmark comparison (Remediation 2 vs Remediation 3 vs Remediation 4)

All runs below used `adaptive` routing, zero paid calls, zero LLM calls, and zero Titan V2 calls (`docs/reviews/2026-12-17-phase3-remediation4-matrix.csv`, `docs/reviews/2026-12-17-phase3-remediation4-qual.json`).

| Corpus | Stage | Grounded / Oracles | Complete Acc | Abstention Acc | FP | Incorrect Asserted | Doc MRR | Doc Recall@5 | Ev MRR | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_original_questions` (`64` cases) | R2 close | `1 / 13` | `7.69%` | `100.0%` | `0` | `0` | `0.7661` | `0.7581` | `0.2882` | `~131` |
| `frozen_original_questions` (`64` cases) | R3 | `1 / 13` | `7.69%` | `100.0%` | `0` | `1` | `0.6720` | `0.6935` | `0.2882` | `144.27` |
| `frozen_original_questions` (`64` cases) | **R4** | `1 / 13` | `7.69%` | `100.0%` | `0` | `1` | **`0.7581`** | **`0.7581`** | `0.2882` | `161.57` |
| `synthetic_fixtures` (`27` cases) | R2 close | `16 / 18` | `88.89%` | `100.0%` | `0` | `0` | `0.6136` | `0.6136` | `0.9286` | `~1.4` |
| `synthetic_fixtures` (`27` cases) | R3 | `17 / 18` | `94.44%` | `100.0%` | `0` | `0` | `0.6136` | `0.6136` | `0.9286` | `1.37` |
| `synthetic_fixtures` (`27` cases) | **R4** | **`18 / 18`** | **`100.0%`** | `100.0%` | `0` | `0` | **`0.6364`** | `0.6136` | `0.9286` | `1.45` |
| `blind_original_ingestion` (`10` cases) | R4 | `2 / 7` | `28.57%` | `100.0%` | `0` | `0` | `0.6875` | `0.7500` | `0.8056` | `4.34` |

## 4. Remaining paid provider requirements and blockers

- **Offline test suite**: `531 passed, 1 skipped` in `159.17s` (including `4` new cross phase tests in [test_remediation4_cross_phase.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/tests/phase_three/test_remediation4_cross_phase.py)).
- **Frozen `Q48` citation note**: In `frozen_original_questions`, `Q48` now answers via `operation="schema"` with `scanned_rows=0`, while `slice6_scoring.py` still records `incorrect_asserted_answers=1` on `Q48` until the frozen scorer recognizes `operation="schema"` zero row scans; `Q29` through `Q32` all recovered `doc_r5=1.0`.
- **Remaining paid qualification**: Phase 1 vision batch (`7` pinned regions in [2026-12-09-pdf-qualification-batch.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/2026-12-09-pdf-qualification-batch.json), `24,668` est. input tokens, `$0.002369412` est. USD), Titan V2 live query embeddings for unseen conceptual queries, and optional `kmap_planner.py` evaluation remain gated on explicit paid approval. Spec 0009 remains `Proposed`.
