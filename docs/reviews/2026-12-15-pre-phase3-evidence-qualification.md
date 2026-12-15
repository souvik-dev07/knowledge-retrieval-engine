# Pre Phase 3 Evidence Integrity and Retrieval Qualification

## 1. Execution Scope and Provenance

* **Repository HEAD**: `ccea806ccc349c809a52102f0b7f33ca56718614` on `rebuild`
* **Persistent qualification directory**: `~/kre-pre-phase3-qual-ccea806` (`workspace_id`: `pre-phase3-qual-ccea806`)
* **Frozen benchmark**: [2026-12-15-pre-phase3-benchmark-64.json](2026-12-15-pre-phase3-benchmark-64.json) (`64` cases, SHA-256 `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`, frozen before PDF indexing)
* **Evidence JSON**: [2026-12-15-pre-phase3-evidence-qualification.json](2026-12-15-pre-phase3-evidence-qualification.json)
* **Controls**: `LAYA_ENABLED=false`, zero LLM answer generation calls, zero production code changes, and all six original sources verified by exact SHA-256 against [the holdout manifest](2026-12-14-mixed-format-holdout.json).

## 2. Live Spend vs Approved Budget ($0.095 USD Ceiling)

| Stage | Ceiling | Actual Calls / Attempts | Tokens / Images | Confirmed Cost (USD) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Native ODL (`odl-parser-lambda-prod`) | $0.075 (`3` per run) | `5` journaled attempts across runs | `3` PDFs (`53` pages) | Within ceiling (~$0.0014) | PASS |
| Selective LLM Repair (`PersistentUsageLedger`) | $0.010 (`16` calls) | `12` confirmed, `0` uncertain | `23,439` in / `2,133` out, `10` images | `$0.00184161` | PASS |
| Titan V2 Document + Query Embeddings | $0.010 (`350` calls) | `248` (`184` doc + `64` queries) | `154,825` input tokens | `$0.00309650` | PASS |

## 3. Source to Index Chain Integrity

* **CSV cell by cell verification (`34,143` rows)**: `world_bank_population` (`17,460` rows, `4` cols), `unseen_gdp` (`14,811` rows, `4` cols), and `unseen_sp500` (`1,872` rows, `10` cols) all matched `100%` of original headers, row counts, and cell values via `JsonlDatasetProvider.stream_records` (`0` mismatches).
* **CSV structured execution (`6 / 6`)**: `Q42`, `Q43`, `Q46`, `Q47`, `Q50`, and `Q51` all resolved to the exact expected `row_index`, exact cell values, and verified `dataset_id`, `artifact_id`, `source_version`, and `published_version`.
* **PDF vector and index integrity**: `181` unique vectors in `titan_cache.sqlite` (`0` invalid vectors; `1024` finite dimensions, unit L2 norm). Qdrant and BM25 counts matched admitted inputs (`irs_tax_tables`: `128 / 128`, `unseen_mistral_7b`: `18 / 18`, `unseen_fomc_sep_20241218`: `42 / 42`), with `0` numeric headings, `0` orphaned index inputs, `0` duplicate inputs, and `0` foreign workspace hits (`"other-ws"`).
* **Knowledge Map and CoW**: All `6` committed pointers match their `DocumentMap` versions, generations, and dataset/index references (`kmap_consistent=True`, `cow_preserved=True`).

## 4. Benchmark Results (64 Frozen Cases, Exact Evidence Scoring)

Document ID matches are reported separately and never counted as exact evidence matches. Duplicate chunks matching the same target are deduplicated before calculating `Recall` and `nDCG`.

| Slice | Cases | Mode | Doc R@1 | Ev R@1 | Ev R@3 | Ev R@5 | Ev R@10 | Ev MRR | Ev nDCG@10 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All Answerable | 60 | Hybrid RRF | `0.7417` | `0.3917` | `0.5750` | `0.6833` | `0.7833` | `0.5337` | `0.5765` |
| Index Eligible (no CSV rows) | 54 | Hybrid RRF | `0.8241` | `0.4352` | `0.6389` | `0.7593` | `0.8704` | `0.5930` | `0.6406` |
| PDF Only | 40 | BM25 | `1.0000` | `0.7500` | `0.8250` | `0.8250` | `0.8250` | `0.7875` | `0.7886` |
| PDF Only | 40 | Dense | `1.0000` | `0.3250` | `0.5250` | `0.6250` | `0.7250` | `0.4562` | `0.5169` |
| PDF Only | 40 | Hybrid RRF | `1.0000` | `0.5250` | `0.7000` | `0.7750` | `0.8250` | `0.6390` | `0.6763` |
| CSV Structured Row Lookups | 6 | `JsonlDatasetProvider` | n/a | `1.0000` | n/a | n/a | n/a | `1.0000` | `1.0000` |

## 5. Root Cause Breakdown of Misses and Phase 3 Verdict

1. **CSV row lookups (`Q42`, `Q43`, `Q46`, `Q47`, `Q50`, `Q51`)**: `0 / 6` on BM25/Dense (`indexing_by_design`), `6 / 6` exact on `JsonlDatasetProvider`. Phase 3 must route row and aggregate queries to `JsonlDatasetProvider`, never text search.
2. **PDF boundary splits (`Q08`, `Q10`, `Q26`, `Q34`, `Q37`, `Q39`, `Q40`)**: All `7` targets exist verbatim in `repaired.md` (`missing_in_repaired=[]`), so none are extraction failures. Instead, `ContextAwareChunker` split headings or figure/table captions from their adjacent body or table blocks across separate `embedding_inputs.json` entries. Phase 3 needs selective neighbor/section hydration around matched chunks.
3. **Unweighted RRF vs BM25**: On PDF exact table and numeric queries, BM25 achieved `0.7500` `Ev R@1` while Dense achieved `0.3250`, pulling unweighted Hybrid RRF down to `0.5250` `Ev R@1`. Phase 3 route selection (choosing BM25 for exact identifiers/tables and Dense for paraphrases, as designed in Spec `0009`) directly addresses this.
4. **Unanswerable and source excluded queries (`Q61`–`Q64`)**: `Q61` returned `3` spurious BM25 hits on stopwords, confirming that Phase 3 must enforce relevance/evidence verification and explicit abstention.

**Definitive Phase 3 Readiness Verdict: READY (CONDITIONAL ON PHASE 3 ROUTING AND HYDRATION).**
Phase 1 and Phase 2 stores, provenance, CSV cell fidelity, vector integrity, Knowledge Map links, and workspace isolation are verified sound. Phase 3 implementation may proceed, provided it implements the planned route separation (structured `JsonlDatasetProvider` for CSV data, BM25 for exact numeric/table lookups, selective neighbor/section hydration for split captions/headings, and strict evidence verification before answering).
