# Cross Phase Benchmark Matrix

This report compares Remediation 5 and the latest Phase 3 blocker closure build across all three corpora with zero paid provider calls and `LAYA_ENABLED=false`.

| Corpus | Metric | Remediation 5 | Current Build | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `frozen_original_questions` (64 cases, 60 answerable, 13 complete oracles) | `grounded_answers` | 1 | 2 | +1 |
| `frozen_original_questions` | `valid_partial_answers` | 2 | 3 | +1 |
| `frozen_original_questions` | `complete_oracle_grounded_accuracy` | 0.076923 | 0.153846 | +0.076923 |
| `frozen_original_questions` | `incorrect_asserted_answers` | 0 | 0 | 0 |
| `frozen_original_questions` | `false_positives` | 0 | 0 | 0 |
| `frozen_original_questions` | `abstention_accuracy` | 1.0 | 1.0 | 0.0 |
| `frozen_original_questions` | `document_ir.Recall@5` | 0.758065 | 0.758065 | 0.0 |
| `frozen_original_questions` | `evidence_ir.Recall@5` | 0.302083 | 0.302083 | 0.0 |
| `blind_original_ingestion` (10 cases, 7 answerable) | `grounded_answers` | 2 | 2 | 0 |
| `blind_original_ingestion` | `grounded_accuracy` | 0.285714 | 0.285714 | 0.0 |
| `blind_original_ingestion` | `incorrect_asserted_answers` | 0 | 0 | 0 |
| `blind_original_ingestion` | `abstention_accuracy` | 1.0 | 1.0 | 0.0 |
| `synthetic_fixtures` (27 cases, 20 answerable, 18 complete oracles) | `grounded_answers` | 18 | 18 | 0 |
| `synthetic_fixtures` | `complete_oracle_grounded_accuracy` | 1.0 | 1.0 | 0.0 |
| `synthetic_fixtures` | `incorrect_asserted_answers` | 0 | 0 | 0 |
| `synthetic_fixtures` | `abstention_accuracy` | 1.0 | 1.0 | 0.0 |
