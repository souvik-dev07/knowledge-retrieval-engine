# Phase 3 Slice 6 Full System Offline Qualification Report

> **Historical report. The claimed end-to-end metrics and gates are invalid for comparison.**
> The 20-case matrices mix direct executor controls with query results, assign synthetic latency, give manually selected sources ranking credit, and treat substrings and partial answers as correct. The PDFs in that arm are synthetic canonical fixtures. The cited revocation result was measured after a tombstone had already been applied, and the synthesis spy did not implement claim-atom presentation. The 64-case table came from the Slice 3 retriever and measures historical retrieval alone. The cost estimate omits document embeddings and native extraction. The original JSON is retained byte for byte. See the [corrected Slice 6 qualification](2026-12-16-phase3-slice6-corrected-report.md).

**Date:** 2026-12-16  
**Repository:** `souvik-dev07/knowledge-retrieval-engine` (`rebuild` at `ac9cc439dc8db16ba8b15b1b42865427716e0095`)  
**Spec:** [0009-phase3-grounded-retrieval.md](../specs/0009-phase3-grounded-retrieval.md) (remains **Proposed**)  
**Execution Mode:** Offline only (`LAYA OFF`, `0` real paid provider calls, `0` re-embeddings)  
**Evidence JSON:** [2026-12-16-phase3-slice6-qualification.json](2026-12-16-phase3-slice6-qualification.json)  
**Runner:** [qualify_phase3_slice6.py](../../backend/scripts/qualify_phase3_slice6.py)

## 1. Executive Summary

Slice 6 offline qualification exercised the ingestion-to-answer pipeline across both:
1. **Preserved 64-case frozen benchmark** (`cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`, `~/kre-pre-phase3-qual-ccea806`) comparing `bm25`, `dense`, `hybrid_rrf`, and `adaptive` using genuinely saved Titan V2 query and document vectors.
2. **Separate 20-case unseen multi-format qualification corpus** covering application logs and error-code collisions (`4012` vs `4021`), similar identifiers (`SVC-ALPHA-1` vs `SVC-ALPHA-2`), negation, contradictory statements, formulas, figures, verified and unverified PDF tables, CSV `SELECT`/`FILTER`/`SORT`/`COUNT`/`AVG`/`GROUP BY`, cross-source arithmetic, mixed queries, ambiguous queries, unanswerable queries, and zero-row selections.

**Offline Gates Met:**
- `0` unsupported claims across all 64 frozen cases and all 20 unseen cases.
- `4/4` unanswerable/ambiguous/unverified unseen cases truthfully withheld.
- `7/7` reliability and security checks passed (unsupported format rejection, workspace isolation, explicit `dense_unavailable` lexical fallback, deadline timeout enforcement, scan row cap enforcement, post-synthesis revocation fence, deterministic replay).

**Remaining Blockers Before Accepting Spec 0009:**
- **Live provider qualification** (Titan V2 + Bedrock Nova) has not been executed (`LAYA OFF`, `$0` live spend).
- **3 unseen false abstentions** (`S07` figure/caption admission mismatch, `S09` multi-page table continuation identity metadata requirement, `S16` missing explicit cell-level unit metadata on CSV cross-source `delta`).
- **Unsupported raw document/log formats** (`.log`, `.txt`, `.md`, `.docx`): Phase 1 `extract_dataset` rejects non-tabular extensions (`TABULAR_EXTENSIONS = {".csv", ".xls", ".xlsx", ".xlsm"}`), and `CombinedBaselinePipeline.publish_document` requires pre-extracted `.pdf` canonical bundles (`blocks.json`, `chunked.json`, `repaired.md`, `embedding_inputs.json`).

---

## 2. Preserved 64-Case Frozen Benchmark Matrix (Saved Titan V2 Vectors)

72 total frozen targets, 54 index-eligible PDF targets, `0` unsupported claims across all routes, `0` real paid calls.

| Route | Strict Canonical Recall (PDF) | Content-Grounded Recall (PDF) | Strict Canonical MRR | Content Canonical MRR | Mean Context Bytes | p50 / p95 (ms) | Lexical Fallbacks |
|---|---|---|---|---|---|---|---|
| `bm25` | `18/54` (`0.3333`) | `37/54` (`0.6852`) | `0.2901` | `0.6001` | `21244.9` | `114.915` / `209.375` | `0` |
| `dense` | `17/54` (`0.3148`) | `38/54` (`0.7037`) | `0.1484` | `0.3688` | `34621.1` | `123.955` / `234.530` | `45` (`dense_insufficient`) |
| `hybrid_rrf` | `18/54` (`0.3333`) | `39/54` (`0.7222`) | `0.2465` | `0.5250` | `24701.7` | `115.745` / `225.986` | `0` |
| `adaptive` | `18/54` (`0.3333`) | `37/54` (`0.6852`) | `0.2778` | `0.5880` | `23849.3` | `104.791` / `217.490` | `0` (`6` clause fallbacks) |

---

## 3. Unseen 20-Case Qualification Matrices

On the unseen corpus, Dense vectors are **not fabricated**; Dense and Hybrid RRF explicitly report `dense_unavailable` and fall back to BM25. Synthesis uses an offline `Model` spy priced with the `ap-south-1` `apac.amazon.nova-micro-v1:0` rate card.

### 3.1 By Retrieval Route

| Route | Cases | Answerable | Correct | Accuracy | Unanswerable Withheld | Unsupported Claims | P@1 | R@1 | R@5 | MRR | nDCG@10 | p50 / p95 (ms) | LLM Calls | Cost / Correct Answer (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `bm25` | `20` | `16` | `13` | `0.8125` | `4/4` | `0` | `0.9412` | `0.8824` | `1.0000` | `0.9706` | `0.9736` | `1.234` / `2.133` | `4` | `0.00001634` |
| `adaptive` | `20` | `16` | `13` | `0.8125` | `4/4` | `0` | `0.9412` | `0.8824` | `1.0000` | `0.9706` | `0.9736` | `1.052` / `1.962` | `4` | `0.00001634` |

### 3.2 By Document Type (`adaptive`)

| Doc Type | Cases | Answerable | Correct | Accuracy | False Abstentions | P@1 | R@1 | R@5 | MRR | nDCG@10 | p50 / p95 (ms) | Mean Context Bytes | LLM Calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `csv` | `6` | `6` | `5` | `0.8333` | `1` | `1.0000` | `0.9167` | `1.0000` | `1.0000` | `1.0000` | `0.500` / `1.962` | `0.0` | `0` |
| `mixed` | `1` | `1` | `1` | `1.0000` | `0` | `1.0000` | `0.5000` | `1.0000` | `1.0000` | `0.9197` | `2.195` / `2.195` | `292.0` | `1` |
| `pdf` | `13` | `9` | `7` | `0.7778` | `2` | `0.9000` | `0.9000` | `1.0000` | `0.9500` | `0.9631` | `1.228` / `1.503` | `253.8` | `3` |

---

## 4. Stage-Wise Failure Attribution (Unseen Corpus)

| Case ID | Category | Stage | Failure Code | Root Cause |
|---|---|---|---|---|
| `S07` | `formula_figure` | `retrieval` / `mapping` | `no_verified_passage` | Standalone `caption` block (`fig2`) lacks an admitted `figure` block pairing required by `verify_claim` for `"Figure 2: ..."` queries. |
| `S09` | `pdf_table` | `execution` | `table_continuation_identity_or_coverage_mismatch` | Multi-page table continuation (`t_sla_p1` -> `t_sla_p2`) requires explicit `continues_block_id` / table continuation identity metadata in canonical `blocks.json`. |
| `S16` | `cross_source_math` | `execution` | `unknown_operand_unit` | `DurationMs` and `BudgetMs` encode units in column names rather than cell-level `unit` metadata; arithmetic `delta` conservatively refuses without verified matching units. |

---

## 5. Reliability & Security Matrix

| Check | Result | Verified Behavior |
|---|---|---|
| Unsupported format rejection | `PASS` | `extract_dataset` rejects `.log` with `ValueError: Unsupported dataset extension: .log` |
| Workspace isolation | `PASS` | `0` hits or citations from `ws_foreign` (`foreign_decoy`) across all 20 unseen cases |
| Unavailable Dense fallback | `PASS` | `route="dense"` with no Dense index emits `lexical_fallback_used=True` and executes via BM25 |
| Timeout / finishing reserve | `PASS` | `query_deadline_s=0.0001` enforces deadline / `time_budget_exceeded` cleanly |
| Resource scan limit | `PASS` | `max_scanned_rows=2` on 4-row `incidents` returns `status="over_budget"` |
| Post-synthesis revocation fence | `PASS` | Recording a source tombstone blocks delivery with `0` leaked claims/citations |
| Deterministic replay | `PASS` | Repeated `adaptive` execution yields byte-identical statuses and rendered answers |

---

## 6. Bounded Live Qualification Plan (Not Executed)

- **Scope:** 20 unseen queries with live `TitanEmbeddingClient` (`amazon.titan-embed-text-v2:0`) + 12 narrative/mixed queries with `BedrockSynthesisModel` (`apac.amazon.nova-micro-v1:0`) in `ap-south-1`. `LAYA OFF`.
- **Estimated Cost:**
  - Titan V2 (`20` queries * `150` tokens): `$0.000060`
  - Nova Micro (`12` queries * `2,000` input + `250` output tokens): `$0.001260`
  - **Recommended Hard Ceiling:** `$0.01` USD
