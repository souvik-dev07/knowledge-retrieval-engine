# Cross Phase Benchmark Matrix

This report compares Remediation 5 and Remediation 6 using identical frozen corpora, offline saved vectors, `LAYA_ENABLED=false`, and zero paid provider calls. Historical Phase 1 and Phase 2 qualification artifacts are preserved untouched in `docs/reviews/`.

## 1. End to End Adaptive Route: Remediation 5 vs Remediation 6

| Corpus | Metric | Remediation 5 | Remediation 6 | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `frozen_original_questions` (64 cases, 60 answerable, 13 complete oracles) | `grounded_answers` | 1 | 2 | +1 |
| `frozen_original_questions` | `valid_partial_answers` | 2 | 2 | 0 |
| `frozen_original_questions` | `complete_oracle_grounded_accuracy` | 0.076923 | 0.153846 | +0.076923 |
| `frozen_original_questions` | `grounded_accuracy` | 0.016667 | 0.033333 | +0.016666 |
| `frozen_original_questions` | `incorrect_asserted_answers` | 0 | 0 | 0 |
| `frozen_original_questions` | `false_positives` | 0 | 0 | 0 |
| `frozen_original_questions` | `abstention_accuracy` | 1.0 | 1.0 | 0.0 |
| `frozen_original_questions` | `document_ir.Recall@5` | 0.758065 | 0.758065 | 0.0 |
| `frozen_original_questions` | `document_ir.MRR` | 0.758065 | 0.758065 | 0.0 |
| `frozen_original_questions` | `evidence_ir.Recall@5` | 0.302083 | 0.302083 | 0.0 |
| `frozen_original_questions` | `evidence_ir.MRR` | 0.288194 | 0.288194 | 0.0 |
| `frozen_original_questions` | `monotonic_latency_ms.p50` | 153.304 | 135.882 | -17.422 ms |
| `frozen_original_questions` | `monotonic_latency_ms.p95` | 281.458 | 277.230 | -4.228 ms |
| `blind_original_ingestion` (10 cases, 7 answerable) | `grounded_answers` | 2 | 2 | 0 |
| `blind_original_ingestion` | `grounded_accuracy` | 0.285714 | 0.285714 | 0.0 |
| `blind_original_ingestion` | `incorrect_asserted_answers` | 0 | 0 | 0 |
| `blind_original_ingestion` | `abstention_accuracy` | 1.0 | 1.0 | 0.0 |
| `blind_original_ingestion` | `document_ir.Recall@5` | 0.75 | 0.75 | 0.0 |
| `blind_original_ingestion` | `evidence_ir.Recall@5` | 0.75 | 0.75 | 0.0 |
| `synthetic_fixtures` (27 cases, 20 answerable, 18 complete oracles) | `grounded_answers` | 18 | 18 | 0 |
| `synthetic_fixtures` | `complete_oracle_grounded_accuracy` | 1.0 | 1.0 | 0.0 |
| `synthetic_fixtures` | `grounded_accuracy` | 0.9 | 0.9 | 0.0 |
| `synthetic_fixtures` | `incorrect_asserted_answers` | 0 | 0 | 0 |
| `synthetic_fixtures` | `abstention_accuracy` | 1.0 | 1.0 | 0.0 |

## 2. Controlled 8 Arm Retrieval Ablation (Frozen 64 Cases)

Source: [RETRIEVAL_ABLATION.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/RETRIEVAL_ABLATION.json)

| Arm | Document Recall@5 | Document MRR | Grounded Complete | Partial | p50 Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `A_workspace_bm25` | 0.758065 | 0.758065 | 1 | 2 | 126.288 |
| `B_workspace_dense` | 0.741935 | 0.758065 | 1 | 2 | 166.391 |
| `C_workspace_hybrid` | 0.758065 | 0.763441 | 1 | 2 | 157.369 |
| `D_kmap_bm25` | 0.758065 | 0.758065 | 1 | 2 | 146.022 |
| `E_kmap_dense` | 0.741935 | 0.758065 | 1 | 2 | 180.503 |
| `F_kmap_hybrid` | 0.758065 | 0.763441 | 1 | 2 | 163.327 |
| `G_adaptive` | 0.758065 | 0.758065 | 1 | 2 | 158.642 |
| `H_oracle_doc_bm25` | 0.758065 | 0.774194 | 1 | 2 | 22.917 |

Note: The ablation ran before the final `support.py` sentence support tightening; the post change `adaptive` run raised `frozen_original_questions` complete grounded answers to `2` (`Q02` and `Q44`) with `0` incorrect assertions.

## 3. Cost and Provider Accounting

* Confirmed live provider calls during offline qualification: `0` calls, `$0.00` USD.
* `LAYA_ENABLED`: `false`.
* Simulated synthesis calls on `frozen_original_questions`: `1` call (`120` input tokens, `40` output tokens, simulated cost `$0.0000098` USD).
* Full CSV matrix: [2026-12-17-phase3-remediation6-matrix.csv](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/2026-12-17-phase3-remediation6-matrix.csv).
