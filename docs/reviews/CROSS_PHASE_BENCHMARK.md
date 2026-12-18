# Cross Phase Benchmark Matrix

This report compares Remediation 5 and the latest Phase 3 repair pass using identical frozen corpora, offline saved vectors, `LAYA_ENABLED=false`, and zero paid provider calls.

## 1. End to End Adaptive Route: Remediation 5 vs Current Build

| Corpus | Metric | Remediation 5 | Current Build | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `frozen_original_questions` (64 cases, 60 answerable, 13 complete oracles) | `grounded_answers` | 1 | 2 | +1 |
| `frozen_original_questions` | `valid_partial_answers` | 2 | 3 | +1 |
| `frozen_original_questions` | `complete_oracle_grounded_accuracy` | 0.076923 | 0.153846 | +0.076923 |
| `frozen_original_questions` | `incorrect_asserted_answers` | 0 | 0 | 0 |
| `frozen_original_questions` | `false_positives` | 0 | 0 | 0 |
| `frozen_original_questions` | `abstention_accuracy` | 1.0 | 1.0 | 0.0 |
| `frozen_original_questions` | `document_ir.Recall@5` | 0.758065 | 0.758065 | 0.0 |
| `frozen_original_questions` | `document_ir.MRR` | 0.758065 | 0.758065 | 0.0 |
| `frozen_original_questions` | `evidence_ir.Recall@5` | 0.302083 | 0.302083 | 0.0 |
| `frozen_original_questions` | `evidence_ir.MRR` | 0.288194 | 0.288194 | 0.0 |
| `synthetic_fixtures` (27 cases, 20 answerable, 18 complete oracles) | `grounded_answers` | 18 | 18 | 0 |
| `synthetic_fixtures` | `complete_oracle_grounded_accuracy` | 1.0 | 1.0 | 0.0 |
| `synthetic_fixtures` | `incorrect_asserted_answers` | 0 | 0 | 0 |
| `synthetic_fixtures` | `abstention_accuracy` | 1.0 | 1.0 | 0.0 |
| `blind_original_ingestion` (10 cases, 7 answerable) | `status` | `2/7` | `BLOCKED (missing /tmp sources)` | Reprovide `/tmp/kre-s6-blind/sources` |

## 2. Repaired Frozen Retrieval Ablation (With Non Zero `evidence_ir`)

Source: [RETRIEVAL_ABLATION.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/RETRIEVAL_ABLATION.json)

| Route | Document Recall@5 | Document MRR | Evidence Recall@5 | Evidence MRR | Effective Routes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `bm25` | 0.758065 | 0.758065 | 0.302083 | 0.291667 | `bm25: 68` |
| `dense` (saved cache only) | 0.741935 | 0.758065 | 0.1875 | 0.158298 | `dense: 5`, `dense_with_bm25_fallback: 63` |
| `hybrid_rrf` | 0.758065 | 0.763441 | 0.28125 | 0.239087 | `hybrid_rrf: 67`, `dense: 1` |
| `adaptive` | 0.758065 | 0.758065 | 0.302083 | 0.288194 | `bm25: 54`, `dense: 3`, `dense_with_bm25_fallback: 7`, `hybrid_rrf: 4` |

## 3. Cost and Provider Accounting

* Confirmed live provider calls: `0` calls, `$0.00` USD.
* `LAYA_ENABLED`: `false`.
* Full CSV matrix: [2026-12-18-phase3-matrix.csv](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/2026-12-18-phase3-matrix.csv).
