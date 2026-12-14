# Final Clean Start Phase 1 and Phase 2 Mixed Format Live Qualification

## 1. Execution Scope and Regression Gate

- **Repository HEAD**: `2dfc7cddf3135c057d0d8d5971500acc3b1bb8ec` (`cc1ce65b413d47292724ed7f4e56af0f2a63627a` plus restored `>1000` `pending_review_inputs` assertion in `test_batch_embeddings.py`) on `rebuild`
- **Regression suite**: `409 passed, 1 skipped` in `151.50s` (`AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PHASE1_LIVE_TEST=0 uv run pytest`).
- **Frozen six document manifest**: `docs/reviews/2026-12-14-mixed-format-holdout.json`
- **Clean start environment**: Fresh isolated workspace `final-live-cc1ce65`, original source bytes only, completely empty `titan_cache.sqlite`, fresh `commits.sqlite`, `kmap.sqlite`, `datasets.sqlite`, `qdrant/`, `bm25/`, and persistent budget journals (`odl_attempts.sqlite`, `repair_budget_state.json`, `titan_budget_state.json`).
- **LAYA**: OFF. No production code changes. Preexisting edits (`M backend/REFACTOR.md`, `M backend/src/phase1/README.md`) and intentional `D backend/output/` deletions preserved untouched.
- **Evidence artifact**: `docs/reviews/2026-12-14-final-mixed-format-live-evidence.json`

## 2. Live Provider Spend vs Approved Budget ($0.095 USD)

| Stage | Ceiling | Actual Calls / Invocations | Actual Tokens | Actual Cost (USD) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Native ODL (`odl-parser-lambda-prod`, `hybrid=True`, `save_images=False`) | $0.075 (`3` attempts) | `3` journaled invocations (`ODL_ATTEMPT_JOURNAL`, `ODL_MAX_ATTEMPTS=3`) | n/a | $0.000838 (`14,267` ms billed, `41.9093` GB-s) | PASS |
| Selective LLM Repair (`PersistentUsageLedger`) | $0.010 (`16` calls, `10` images) | `12` confirmed, `10` images (`irs` 0, `mistral` 5, `fomc` 5), `0` uncertain | `23,424` input / `2,200` output | $0.00185679 | PASS |
| Titan V2 Embeddings (`PersistentUsageLedger`, `1024` dims) | $0.010 (`350` calls, `450,000` tokens) | `183` confirmed (`177` doc payloads + `6` PDF eval queries), `0` retries, `0` uncertain | `153,633` input | $0.00307266 | PASS |
| **Total** | **$0.095** | **198** | **177,057 input / 2,200 output** | **$0.00576745** (`6.1%` of ceiling) | **PASS** |

## 3. Per Document Extraction, Fidelity, and Publication Metrics

### 3.1 Three PDFs (Uncached ODL, Selective Repair, Titan V2, Dense and BM25)

| Document | Pages Covered | ODL ms | Repair Calls / Images | Render ms | Repair Wall ms | Unresolved | Titan V2 Embedded / Tokens / Cost / ms | Pipeline Status / Wall ms |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| `irs_tax_tables` (`27` pp) | `26 / 27` (`p27` verified page furniture) | `11041.4` | `1 / 0` | `0.0` | `6470.88` | `1` (`image:figure_not_aligned_to_markdown`) | `128 / 128`, `138,629` tok, `$0.00277258`, `127388.89` ms | `PUBLISHED` / `615.87` ms |
| `unseen_mistral_7b` (`9` pp) | `9 / 9` | `2330.9` | `6 / 5` (`5` figures) | `2123.21` | `5816.74` | `4` (`1` `image_budget_deferred`, `3` `insufficient_source_table_grid`) | `18 / 18`, `6,231` tok, `$0.00012462`, `17941.11` ms | `PUBLISHED` / `88.51` ms |
| `unseen_fomc_sep_20241218` (`17` pp) | `17 / 17` | `3330.5` | `5 / 5` (`0` figures) | `1141.1` | `9447.13` | `19` (`1` `ungrounded_text_rewrite`, `5` `ungrounded_numeric_value`, `13` `image_budget_deferred`) | `31` unique + `7` cached (`38/38`), `8,656` tok, `$0.00017312`, `31203.93` ms | `PUBLISHED` / `153.74` ms |

Source fidelity verification:
- `unseen_mistral_7b`: Title (`Mistral 7B`, `2310.06825`), `Rolling buffer cache` (`W = 4`), benchmark metrics (`44.4%`, `77.1%`, `55.6%`, `80.7%`), and `5` figure descriptions verified present; `3` complex tables without verified source grid stayed `insufficient_source_table_grid` rather than hallucinated.
- `unseen_fomc_sep_20241218`: `Table 1` real GDP medians (`2.5`, `2.1`, `2.0`, `1.9`, `1.8`) and `Figure 1` labels (`PCE inflation`, `Unemployment rate`) verified present; `5` ungrounded numeric chart proposals and `1` ungrounded rewrite were rejected by independent verification and kept in `unresolved`.
- Vector integrity: All `177` unique vectors in `titan_cache.sqlite` verified at `1024` finite dimensions with unit L2 norm (`|L2 - 1.0| <= 1e-4`) and `0` invalid vectors.

### 3.2 Three CSV Datasets (Offline Deterministic Execution, `header_policy="first_row"`)

| Dataset | Columns | Streamed / Expected Rows | First Row Verified | Last Row Verified | Pipeline Status / Wall ms |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `world_bank_population` | `['Country Name', 'Country Code', 'Year', 'Value']` | `17,460 / 17,460` | `['Aruba', 'ABW', '1960', '54922']` | `['Zimbabwe', 'ZWE', '2025', '16950795']` | `DEGRADED` / `427.11` ms |
| `unseen_gdp` | `['Country Name', 'Country Code', 'Year', 'Value']` | `14,811 / 14,811` | `['Aruba', 'ABW', '1986', '405586592.178771']` | `['Zimbabwe', 'ZWE', '2025', '51215643905.5886']` | `DEGRADED` / `380.61` ms |
| `unseen_sp500` (incremental CoW add) | `10` columns (`Date`..`PE10`) | `1,872 / 1,872` | `['1871-01-01', '4.44', ..., '']` | `['2026-12-01', '7405.98', '', '', ..., '38.33']` | `DEGRADED` / `114.91` ms |

## 4. CoW Isolation, Retrieval Accuracy, and Footprint

- **Copy on Write and workspace isolation**: Adding `unseen_sp500` preserved all five prior documents' `source_version`, `published_version`, `dense_generation`, and `bm25_generation` (`cow_preserved=True`). Foreign workspace queries (`"other-ws"`) returned `0` BM25 hits and `0` Dense hits.
- **Standalone retrieval on frozen queries**:
  - `BM25` across all `6` mixed format documents (`12` queries): `Recall@1 = 1.000`, `Recall@3 = 1.000`, `Precision@1 = 1.000`, `MRR = 1.000`, `nDCG@3 = 1.000`, `p50 = 2.11` ms, `p95 = 9.24` ms.
  - `BM25` across the `3` PDFs (`6` queries): `Recall@1 = 1.000`, `Recall@3 = 1.000`, `Precision@1 = 1.000`, `MRR = 1.000`, `nDCG@3 = 1.000`, `p50 = 3.18` ms, `p95 = 9.24` ms.
  - `Dense` across the `3` PDFs (`6` live Titan V2 query vectors): `Recall@1 = 1.000`, `Recall@3 = 1.000`, `Precision@1 = 1.000`, `MRR = 1.000`, `nDCG@3 = 1.000`, `p50 = 5.09` ms, `p95 = 6.27` ms.
  - Note: CSV datasets remain `DEGRADED` in `CombinedBaselinePipeline.publish_dataset` because dataset dense schema descriptor embedding is separate from `publish_dataset`.
- **Resource footprint**: Peak RSS `216,364` KB (`resource.getrusage`), isolated store size `31,599,907` bytes (`30.14` MiB).

## 5. Final Closure Verdicts

- **Phase 1 Closure Verdict**: **PASS (with documented partial extraction boundaries)**.
  - All `409` offline regression tests pass, file validation passes on all `6` documents, uncached live ODL (`3/3` PDFs) and persistent-budget selective repair (`12` calls, `0` ungrounded hallucinations accepted) succeeded cleanly, and all `3` CSV datasets extracted with `100%` exact row, column, decimal, and null fidelity. Known Phase 1 boundaries (`math` complex multi line displays and handwritten archival OCR without independent attestations, as documented in prior holdouts, plus budget-deferred image crops) remain truthfully marked `PARTIAL` or `unresolved`.
- **Phase 2 Closure Verdict**: **PASS (with documented dataset dense deferral)**.
  - All `7` previously failing Phase 2 test suites now pass (`409 passed, 1 skipped`), fresh uncached Titan V2 embeddings (`183/183` confirmed, `0` retries, `0` invalid vectors) succeeded under `PersistentUsageLedger`, `CombinedBaselinePipeline` published all `6` mixed-format documents atomically with CoW preservation (`cow_preserved=True`) and workspace isolation (`0` foreign hits), and both Dense (`6/6`) and BM25 (`12/12`) achieved `1.000` `Recall@1`, `MRR`, and `nDCG@3`. Dataset dense schema descriptor publication inside `publish_dataset` remains `DEGRADED` by current design.
