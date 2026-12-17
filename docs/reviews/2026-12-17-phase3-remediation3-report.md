# Phase 3 Remediation 3 Report

This report documents the architecture diagnosis, targeted repairs, offline qualification results, and remaining capability boundaries for Phase 3 Remediation 3 on `rebuild` (starting from commit `62c96c05d056c2117af2e7539e514b01123a297`). All work ran with LAYA off, zero paid provider calls, no re-embedding, Spec 0009 kept `Proposed`, and the final untouched holdout isolated.

## 1. Architecture diagnosis and root causes

Tracing the end to end pipeline identified five structural mismatches between the intended design and the implementation:

1. **Knowledge Map discovery truncation and redundant wider fallback**:
   - In [discovery.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/discovery.py), weak metadata matches (`+5` evidence type hints) narrowed soft candidates, and zero matches truncated `all_keys` to `max_soft_candidates` (`8`), dropping eligible documents when metadata lacked signal.
   - In [slice3_retrieval.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/slice3_retrieval.py#L502-L508), the wider fallback loop re-searched every requirement whose scoped set differed from `all_keys`, even when the initial pass already verified a claim. That caused Knowledge Map scoped BM25 (`126.9 ms` median) to run slower than workspace wide BM25 (`110.8 ms` median).
2. **Adaptive routing digit heuristic**:
   - In [routing.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/routing.py#L19-L26), `_has_exact_anchor` routed every requirement containing any digit (`any(ch.isdigit() for ch in req.text)`) directly to BM25, and `len(req.terms) >= 5` bypassed Dense for long conceptual paraphrases.
3. **Standalone caption exclusion and structured binding gaps**:
   - In [evidence.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/embedding/preparation/serializers/evidence.py#L101), non-empty standalone `caption` blocks were returned as `standalone_caption` exclusions, blocking future ingestion of figure captions such as `S07`.
   - In [structured_binding.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/structured_binding.py#L130-L165), leading `group by <cols> <agg> ...` phrasing, schema/column questions (`Which columns are in <ds>?`), leading source clauses (`In <ds>, ...`), and infix `minus` / `divided by` arithmetic were unbound.
4. **Raw `.log` and `.txt` ingestion boundary gap**:
   - Phase 1 upload validation in [validation.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase1/ingestion/validation.py) accepts `.txt` in `PLAIN_TEXT_EXTENSIONS` and rejects raw `.log`.
   - Phase 2 [service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/pipeline/service.py#L593-L594) only captured `CanonicalPublication` when the filename ended in `.pdf`, leaving plain text and log documents with `canonical_digest=None` and causing `canonical_artifact_unavailable` during Phase 3 hydration.
5. **Production API execution wiring**:
   - [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py) routed `/workspaces/{workspace_id}/query` exclusively to legacy `query_service.execute_query`.

## 2. Implemented repairs

1. **Knowledge Map discovery and trace (`discovery.py`, `slice3_retrieval.py`)**:
   - Added `DiscoveryTrace` and `discover_candidates_with_trace` recording candidate scores, matched metadata, exclusion reasons, and fallback reasons.
   - Incorporated section `heading_path`, column `unit`, and generalizable evidence hints; enforced `_MIN_SOFT_CONFIDENCE = 20` so weak matches retain the full authorized `all_keys` scope (`full_authorized_scope`) rather than truncating to 8 documents.
   - Updated [slice3_retrieval.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/slice3_retrieval.py#L502-L517) so wider fallback only re-runs requirements that lack a verified claim after the initial scoped pass.
2. **Capability aware routing (`routing.py`)**:
   - Replaced `any(ch.isdigit() ...)` with `_STRICT_CODE_RE` (error codes and alphanumeric identifiers) and `entity_constraints` checks, and removed `len(req.terms) >= 5` so conceptual paraphrases route to `dense` (falling back to `bm25` when `dense_available=False`), strict identifiers route to `bm25`, and mixed acronym/conceptual queries route to `hybrid_rrf`. Cross-encoder reranking remains absent and disabled.
3. **Structured binding and caption serialization (`structured_binding.py`, `evidence.py`)**:
   - Enabled serialization of non-empty `caption` blocks in [evidence.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/embedding/preparation/serializers/evidence.py#L101-L103) for newly ingested documents while preserving frozen corpus hashes.
   - Added leading `group by`, schema/column queries (with fail-closed ambiguity rejection), leading source phrasing, and infix arithmetic patterns in [structured_binding.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/structured_binding.py).
4. **Raw `.log` and `.txt` readiness boundary (`plain_text.py`, `service.py`)**:
   - Added [plain_text.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/pipeline/plain_text.py) (`prepare_plain_text_document_dir`, `publish_plain_text_document`) as the smallest deterministic Phase 2 canonical publisher for `.txt` and `.log` content.
   - Extended `CanonicalPublication.capture` in [service.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase2/pipeline/service.py#L593-L594) to `{".pdf", ".txt", ".log", ".md"}`. Phase 1 raw upload validation intentionally continues rejecting `.log` until upload policy is separately approved.
5. **Feature-flagged Knowledge Map LLM planner (`kmap_planner.py`)**:
   - Added [kmap_planner.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/kmap_planner.py) (`KMapPlannerConfig(enabled=False)` by default), projecting only authorized non-tombstoned KMap metadata, enforcing `<= 1` attempt through `UsageLedger.invoke`, and validating all operations, sources, columns, and DAG dependencies before any execution.
6. **Production API execution reconciliation (`boundary_adapters.py`)**:
   - Updated `ProductionExecutionEngine` in [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py) to accept an optional `slice5_retriever` and execute through `Slice5Retriever.execute` when configured while preserving boundary tombstones, delivery status, citations, and legacy fallback when unconfigured.

## 3. Qualification and benchmark matrices

Full qualification replay (`qualify_phase3_slice6.py`) produced [the full CSV matrix](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/2026-12-17-phase3-remediation3-matrix.md) and [qualification JSON](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/2026-12-17-phase3-remediation3-qual.json) with zero paid calls, zero LLM calls, and zero Titan V2 calls.

### Adaptive overall metrics across all three development corpora

| Corpus | Cases | Answerable | Oracles | Grounded | Partial | Complete Oracle Acc | Abstention Acc | False Positives | Doc MRR | Ev MRR | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_original_questions` | 64 | 60 | 13 | 1 | 1 | 7.69% (`1/13`) | 100.0% | 0 | 0.6720 | 0.2882 | 144.27 |
| `synthetic_fixtures` | 27 | 20 | 18 | 17 | 0 | 94.44% (`17/18`) | 100.0% | 0 | 0.6136 | 0.9286 | 1.37 |
| `blind_original_ingestion` | 10 | 7 | 7 | 2 | 0 | 28.57% (`2/7`) | 100.0% | 0 | 0.6875 | 0.8056 | 3.97 |

### Frozen corpus route comparison (pre-change vs post-change)

- **Effective routing on `frozen_original_questions` (`adaptive`)**: Post-change adaptive routing dispatched `bm25: 49`, `dense_with_bm25_fallback: 9`, `hybrid_rrf: 4`, `dense: 1` (compared to digit-heavy BM25 lock-in prior to Remediation 3), while preserving `0` false positives, `0` foreign hits, and `100%` abstention accuracy.
- **Dense availability constraint**: `61` of `63` `dense` route requests fell back cleanly to `bm25` (`dense_with_bm25_fallback`) because no live Titan V2 query calls or re-embedding ran under the zero paid calls boundary.

## 4. Remaining capability boundaries

- **Frozen corpus re-indexing**: Because frozen artifacts were preserved without re-embedding, newly enabled standalone caption indexing (`evidence.py`) applies to freshly ingested documents rather than frozen archive `S07`.
- **Phase 1 raw `.log` upload gate**: `PLAIN_TEXT_EXTENSIONS` in [validation.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase1/ingestion/validation.py) still rejects `.log` uploads at ingestion entry; `publish_plain_text_document` covers the Phase 2 canonicalization and Phase 3 retrieval boundary.
- **Live Dense and KMap LLM planner qualification**: Both Titan V2 query embedding for unseen conceptual queries and the disabled-by-default `kmap_planner.py` arm require separate live execution approval before enabling in production.
