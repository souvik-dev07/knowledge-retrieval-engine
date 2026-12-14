# Clean Start Phase 1 and Phase 2 Qualification (Pre Live Approval Gate)

## 1. Scope and Clean Start Rules

- **Repository HEAD**: `0b8a0af5895e56948b9efb34ba94dfc7f8e0c350` on `rebuild`
- **Frozen six document manifest**: `docs/reviews/2026-12-14-mixed-format-holdout.json`
- **Clean start rules**: Started strictly from original PDF and CSV bytes in a fresh isolated workspace (`clean-qual-0b8a0af`), empty caches, and fresh databases/indexes. Zero historical extraction, repair, chunking, embedding, or Knowledge Map artifacts were reused.
- **LAYA**: OFF. No production code changes. Preexisting edits (`M backend/REFACTOR.md`, `M backend/src/phase1/README.md`) and intentional `D backend/output/` deletions preserved untouched.
- **Paid execution**: `0` paid calls executed. Stopped at the revised uncached approval gate.

## 2. Offline Clean Start Execution (CSV Pipeline and PDF Validation)

### 2.1 File Validation (`validate_file_bytes` on Original Bytes)

| Document | Format | Size (bytes) | Pages / Rows | SHA-256 |
| :--- | :--- | ---: | :--- | :--- |
| `irs_tax_tables.pdf` | PDF | 2,967,636 | 27 pages | `fb82d748af260815c65e50591ec69cfb566e9c71ea7589abee06ac7de9a7be09` |
| `unseen_mistral_7b.pdf` | PDF | 3,749,788 | 9 pages | `dfbac4e7035344b305c947481f2e7e8a02f7a24a563917eb6e47f6591d14c5ae` |
| `unseen_fomc_sep_20241218.pdf` | PDF | 1,284,987 | 17 pages | `c7db16b2c52b18048bde11ff09721273f542b9344a40aaf3931139c35918448e` |
| `world_bank_population.csv` | CSV | 561,541 | 17,460 rows | `6d7c008acfdb28e920e268b10a15e64839d4308c3e24d767e84635e5a5e895f6` |
| `unseen_gdp.csv` | CSV | 581,509 | 14,811 rows | `163b0b60d993566b2ab6266e527c0f66d9215660de457d1794c06d0e9fae1c61` |
| `unseen_sp500.csv` | CSV | 125,488 | 1,872 rows | `fbc16004c823bea62372940ca733ead0a84a1f24d8a55862ef059f63551ecf1d` |

### 2.2 Clean Start CSV Pipeline, CoW Publication, and Retrieval (`clean-qual-0b8a0af`)

- **Publication (`header_policy="first_row"`, `schema_authorized=True`)**:
  - `world_bank_population`: `DEGRADED` in `442.68` ms (`dataset_registration=82.28`, `bm25_indexing=84.46`, `knowledge_map=1.83`, `commit=86.04`).
  - `unseen_gdp`: `DEGRADED` in `386.64` ms (`dataset_registration=68.58`, `bm25_indexing=72.64`, `knowledge_map=1.60`, `commit=77.99`).
  - `unseen_sp500` (incremental CoW add): `DEGRADED` in `119.50` ms (`dataset_registration=20.90`, `bm25_indexing=22.48`, `knowledge_map=1.20`, `commit=23.58`).
- **CoW preservation and isolation**: Existing `world_bank_population` and `unseen_gdp` generation references remained identical (`cow_preserved=True`). Workspace isolation (`"other-ws"`) returned `0` hits.
- **CSV row, column, and value accuracy**:
  - `world_bank_population`: `columns_match=True`, `17,460 / 17,460` rows, first `['Aruba', 'ABW', '1960', '54922']`, last `['Zimbabwe', 'ZWE', '2025', '16950795']`.
  - `unseen_gdp`: `columns_match=True`, `14,811 / 14,811` rows, first `['Aruba', 'ABW', '1986', '405586592.178771']`, last `['Zimbabwe', 'ZWE', '2025', '51215643905.5886']`.
  - `unseen_sp500`: `columns_match=True`, `1,872 / 1,872` rows, first `['1871-01-01', '4.44', ..., '']`, last `['2026-12-01', '7405.98', '', '', ..., '38.33']`.
- **BM25 CSV only retrieval (`5` queries)**: `Recall@1 = 1.000`, `Recall@3 = 1.000`, `MRR = 1.000`, `nDCG@3 = 1.000`, `p50 = 1.07` ms, `p95 = 4.03` ms.
- **Footprint**: Peak RSS `174,292` KB, isolated store size `12,159,475` bytes (`11.60` MiB).

### 2.3 Frozen 12 Query Retrieval Benchmark (For Live Dense and BM25 Evaluation)

1. `irs_tax_tables`: `"Tax Table 2,975 3,000 299 filing status"`
2. `irs_tax_tables`: `"25,300 25,350 2,807 2,575 married filing jointly"`
3. `unseen_mistral_7b`: `"Rolling buffer cache fixed size W equals 4 i mod W"`
4. `unseen_mistral_7b`: `"Mistral 7B outperforms LLaMA 2 13B MMLU HellaSwag"`
5. `unseen_fomc_sep_20241218`: `"Table 1 Change in real GDP Median 2024 2.5 2025 2.1 Longer run 1.8"`
6. `unseen_fomc_sep_20241218`: `"Figure 1 Medians central tendencies ranges PCE inflation Unemployment rate"`
7. `world_bank_population`: `"population Country Code Year Value"`
8. `world_bank_population`: `"world_bank_population Country Name"`
9. `unseen_gdp`: `"gdp Country Code Year Value"`
10. `unseen_gdp`: `"unseen_gdp Country Name"`
11. `unseen_sp500`: `"Consumer Price Index Long Interest Rate PE10"`
12. `unseen_sp500`: `"SP500 Real Dividend Real Earnings"`

## 3. Regression Investigation (`26 failed, 4 errors` in 409 Test Baseline)

All `26` failures and `4` errors (`379 passed, 1 skipped` in `123.33s`) are caused solely by hardcoded references to the intentionally deleted `backend/output/` directory:

| Test File | Failures / Errors | Hardcoded `backend/output/` Dependency | Proposed Isolated Fixture Replacement |
| :--- | :--- | :--- | :--- |
| `backend/tests/phase_two/test_batch_embeddings.py` | 7 failed | `OUTPUT_DIR` (`line 23`), `titan_v2_verified_cache.json` (`line 25`), `survay` (`lines 119, 132, 204`), `1706.03762v7` (`line 164`) | Build `tmp_path` synthetic PDF/CSV doc dirs via `ContextAwareChunker`, `build_embedding_inputs`, and `EmbeddingCache` |
| `backend/tests/phase_two/test_dense_indexing.py` | 6 failed | `OUTPUT_DIR` (`line 21`), `titan_v2_verified_cache.json` (`line 22`), `survay` (`line 80`) | Generate synthetic doc dirs + unit vectors in `tmp_path` (matching `test_combined_pipeline.py`) |
| `backend/tests/phase_two/test_knowledge_map_builder.py` | 2 failed | `OUTPUT` (`line 12`) | Construct in `tmp_path` `chunked.json` / `blocks.json` fixtures for `build_document_map` |
| `backend/tests/phase_two/test_knowledge_map_store.py` | 4 errors | `CORPUS` (`line 9`), `1706.03762v7` (`line 14`) | Build minimal `chunked.json` in `tmp_path` fixture for `build_document_map` |
| `backend/tests/phase_two/test_lexical_indexing.py` | 2 failed | `OUTPUT_DIR` (`line 24`), `NFHS_5_India_Districts_Factsheet_Data` (`line 98`), `1706.03762v7` (`line 100`), `survay` (`line 120`) | Use `tmp_path` synthetic multi document corpus + `extract_dataset` for dataset discovery |
| `backend/tests/phase_two/test_titan_embeddings.py` | 4 failed | `OUTPUT_DIR` (`line 30`), `survay.csv` (`lines 130, 167`) | Use `tmp_path` synthetic `embedding_inputs.json` + mocked/stubbed `TitanEmbeddingClient` |
| `backend/tests/phase_two/test_titan_resilience.py` | 5 failed | `OUTPUT_DIR` (`line 30`), `survay` (`lines 121, 157, 202, 221, 262`) | Copy synthetic `tmp_path` doc dir across resilience tests |

## 4. Revised Live Budget for Complete Uncached Processing (Awaiting Approval)

Because no historical extraction, repair, or cached IRS vectors may be reused in the clean start run, all three PDFs (`53` total pages: `irs_tax_tables` `27`, `unseen_mistral_7b` `9`, `unseen_fomc_sep_20241218` `17`), all three CSV descriptors, and all `12` evaluation queries must be processed from scratch:

| Stage | Uncached Scope and Persistent Limits | Estimated Cost | Hard Ceiling |
| :--- | :--- | :--- | :--- |
| Native ODL (`odl-parser-lambda-prod`, `hybrid=True`, `save_images=False`) | `3` synchronous journaled calls (`53` pages total, `ODL_ATTEMPT_JOURNAL`, `ODL_MAX_ATTEMPTS=3`, `3008` MiB, `$0.000020/GB-s`) | ~$0.002 | **$0.075** |
| Selective LLM Repair (`apac.amazon.nova-lite-v1:0` / `micro`) | At most `16` calls, `10` images (`irs` 0, `mistral` 5, `fomc` 5), `64,000` input / `8,000` output tokens | ~$0.002 | **$0.010** |
| Titan V2 Embeddings (`amazon.titan-embed-text-v2:0`, `1024` dims) | At most `350` calls, `450,000` input tokens (`~127` IRS + `~100-150` unseen PDFs + `3` CSV descriptors + `12` eval queries) | ~$0.005 | **$0.010** |
| **Total Uncached Live Budget** | **Independent per stage ceilings** | **~$0.009** | **$0.095 USD** |

## 5. Closure Verdicts (Pre Live Approval)

- **Phase 1**: **PARTIAL** (clean start file validation and all 3 CSV datasets verified; live uncached ODL and selective repair for all 3 PDFs awaiting approval).
- **Phase 2**: **BLOCKED (Regression Suite) / PARTIAL (Clean Start)** (`26` failed and `4` errored tests due to deleted `backend/output/` fixtures; clean start CSV CoW publication and BM25 verified, while uncached PDF/descriptor/query Titan V2 embeddings and Dense retrieval await approval of the **$0.095 USD** budget).
