# Mixed Format Phase 1 and Phase 2 Qualification (Offline Gate and Live Estimate)

## 1. Scope and Repository State

- **Repository HEAD**: `0b8a0af5895e56948b9efb34ba94dfc7f8e0c350` on `rebuild`
- **Frozen six document manifest**: `docs/reviews/2026-12-14-mixed-format-holdout.json`
- **LAYA**: OFF. No production code modifications. Zero paid calls executed in this pass.
- **Preexisting working tree state**: `backend/REFACTOR.md` and `backend/src/phase1/README.md` are modified (`M`), and `backend/output/` is deleted (`D`) in the uncommitted working tree.

## 2. Historical Regression Suite (409 Test Baseline)

Command run:
`cd backend && AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PHASE1_LIVE_TEST=0 uv run pytest`

- **Observed result**: `379 passed, 26 failed, 4 errors, 1 skipped` out of `410` collected items in `123.33s` (`0:02:03`).
- **Phase 1 tests (`tests/phase_one/`)**: All executed tests passed (`1` live AWS test skipped).
- **Phase 2 failures (`26 failed, 4 errors`)**: All failures occurred in `test_batch_embeddings.py` (`7`), `test_dense_indexing.py` (`6`), `test_knowledge_map_builder.py` (`2`), `test_knowledge_map_store.py` (`4` errors), `test_lexical_indexing.py` (`2`), `test_titan_embeddings.py` (`4`), and `test_titan_resilience.py` (`5`) with `FileNotFoundError` because `backend/output/` is deleted (`D`) in the uncommitted working tree.

## 3. Six Document Validation and Offline / Cached Execution

All six source files passed `validate_file_bytes`:

| Document | Format | Size (bytes) | Pages / Rows | SHA-256 (prefix) | Execution Mode in This Pass |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `irs_tax_tables.pdf` | PDF | 2,967,636 | 27 pages | `fb82d748af260815` | Cached ODL + cached Titan V2 (`127` vectors), live CoW pipeline (`PUBLISHED`) |
| `world_bank_population.csv` | CSV | 561,541 | 17,460 rows | `6d7c008acfdb28e9` | Offline deterministic Phase 1 + CoW Phase 2 (`DEGRADED`, dense pending) |
| `unseen_gdp.csv` | CSV | 581,509 | 14,811 rows | `163b0b60d993566b` | Offline deterministic Phase 1 + CoW Phase 2 (`DEGRADED`, dense pending) |
| `unseen_sp500.csv` | CSV | 125,488 | 1,872 rows | `fbc16004c823bea6` | Offline deterministic Phase 1 + CoW Phase 2 incremental add (`DEGRADED`) |
| `unseen_mistral_7b.pdf` | PDF | 3,749,788 | 9 pages | `dfbac4e7035344b3` | File validation + source inspection only (live ODL/repair/Titan pending approval) |
| `unseen_fomc_sep_20241218.pdf` | PDF | 1,284,987 | 17 pages | `c7db16b2c52b1804` | File validation + source inspection only (live ODL/repair/Titan pending approval) |

### 3.1 Combined Pipeline, CoW Snapshot, and Isolation Metrics (4 Offline/Cached Documents)

- **Publication wall times and status**:
  - `irs_tax_tables` (`table`): `PUBLISHED` in `572.82` ms (`chunking=0.01`, `embedding_preparation=11.47`, `embedding_generation=0.0`, `dense_indexing=245.38`, `bm25_indexing=54.64`, `knowledge_map=177.28`, `commit=55.67`).
  - `world_bank_population`: `DEGRADED` in `454.73` ms (`dataset_registration=80.61`, `bm25_indexing=91.79`, `knowledge_map=1.85`, `commit=94.59`).
  - `unseen_gdp`: `DEGRADED` in `393.36` ms (`dataset_registration=73.83`, `bm25_indexing=73.43`, `knowledge_map=1.10`, `commit=76.19`).
  - `unseen_sp500` (incremental add): `DEGRADED` in `126.41` ms (`dataset_registration=22.18`, `bm25_indexing=23.63`, `knowledge_map=1.11`, `commit=26.40`).
- **Copy-on-Write preservation**: Adding `unseen_sp500` advanced the workspace snapshot from `wsnap:ee10c942b3f84791` (`3` docs) to `wsnap:ace5e9b963364371` (`4` docs) with `unchanged_preserved=True` (identical `source_version`, `published_version`, `dense_generation`, and `bm25_generation` for all 3 prior documents).
- **Workspace isolation**: Querying `"other-ws"` via `CommittedSnapshotReader.search_lexical` returned `0` hits.
- **Process footprint**: Peak RSS `190,680` KB (`resource.getrusage`), isolated store footprint `34,501,922` bytes (`32.90` MiB) under `scratch/mixed_qual_0b8a0af/stores/`.

### 3.2 CSV Header Policy, Row, Column, and Value Accuracy

- Under conservative default `header_policy="auto"`, all 3 CSVs kept row 1 inside physical records (`17461`, `14812`, `1873` streamed rows) with synthetic column names (`Column 1`, `Column 2`, ...), never silently confirming an inferred header.
- Under explicit `header_policy="first_row"` in `unseen-qual-first-row`:
  - `world_bank_population`: exact `4` columns `['Country Name', 'Country Code', 'Year', 'Value']`, `17,460` streamed rows, first row `Aruba, ABW, 1960, 54922` and last row `Zimbabwe, ZWE, 2025, 16950795` matched.
  - `unseen_gdp`: exact `4` columns `['Country Name', 'Country Code', 'Year', 'Value']`, `14,811` streamed rows, first row `Aruba, ABW, 1986, 405586592.178771` and last row `Zimbabwe, ZWE, 2025, 51215643905.5886` matched.
  - `unseen_sp500`: exact `10` columns (`Date`, `SP500`, `Dividend`, `Earnings`, `Consumer Price Index`, `Long Interest Rate`, `Real Price`, `Real Dividend`, `Real Earnings`, `PE10`), `1,872` streamed rows, empty/null cells preserved (`PE10=''` on `1871-01-01`; `Dividend=''`, `Earnings=''`, `PE10='38.33'` on `2026-12-01`).

### 3.3 Standalone Retrieval Metrics

- **BM25 Lexical (`10` source grounded queries across the 4 offline/cached documents)**:
  - `Recall@1`: `1.000`, `Recall@3`: `1.000`, `Precision@1`: `1.000`, `MRR`: `1.000`, `nDCG@3`: `1.000`, `p50` latency `1.45` ms, `p95` latency `10.49` ms.
  - Under `header_policy="first_row"`, a column only query (`"Consumer Price Index Long Interest Rate PE10"`) ranked `unseen_sp500` at rank 1 (`score=18.4452`).
- **Dense Vector Retrieval**: `UNMEASURED` in this offline pass (requires approved Titan V2 query embeddings and unseen PDF document embeddings).

## 4. Bounded Live Cost Estimate (Pending Approval)

To complete live qualification for the two genuinely unseen PDFs (`unseen_mistral_7b.pdf`, 9 pages; `unseen_fomc_sep_20241218.pdf`, 17 pages), Titan V2 schema descriptor embeddings for the 3 CSVs, and Titan V2 query embeddings for Dense retrieval:

| Stage | Proposed Scope and Persistent Journal Limits | Estimated Cost | Proposed Hard Ceiling |
| :--- | :--- | :--- | :--- |
| Native ODL Extraction | `2` synchronous journaled calls (`ODL_ATTEMPT_JOURNAL`, `ODL_MAX_ATTEMPTS=2`, `hybrid=True`, `save_images=False`, `irs_tax_tables` reused) | ~$0.001 | **$0.050** |
| Selective LLM Repair | At most `12` calls, `8` images, `48,000` input / `6,000` output tokens (`apac.amazon.nova-lite-v1:0` / `micro`) | ~$0.0015 | **$0.008** |
| Titan V2 Embeddings | At most `120` calls, `120,000` input tokens (`2` unseen PDFs + `3` CSV schema descriptors + `12` eval queries; `127` IRS vectors reused from cache) | ~$0.002 | **$0.004** |
| **Total Proposed Live Budget** | **Independent per stage ceilings** | **~$0.0045** | **$0.062 USD** |

## 5. Closure Verdicts (Pre Live Approval)

- **Phase 1 Closure Verdict**: **PARTIAL**.
  - All Phase 1 unit/regression tests pass, file validation passes on all 6 documents, and CSV extraction (`auto` conservative safety and `first_row` exact row/column/value accuracy) is verified on all 3 CSVs. Live ODL and selective repair on the 2 genuinely unseen PDFs remain pending live budget approval, and previously observed PDF formula/handwritten OCR gaps remain documented.
- **Phase 2 Closure Verdict**: **BLOCKED (Offline Gate) / PARTIAL (Pipeline)**.
  - **Blocker 1 (Repository Regression Gate)**: `26` Phase 2 tests failed and `4` errored in the 409-test suite because `backend/output/` is deleted (`D`) in the uncommitted working tree.
  - **Blocker 2 (Live Unseen & Dense Retrieval Gate)**: Live Titan V2 embeddings for the 2 unseen PDFs, 3 CSV schema descriptors, and Dense retrieval queries remain unmeasured pending approval of the `$0.062 USD` live budget.
  - Integrated CoW workspace publication, incremental addition, workspace isolation, DatasetRegistry + JsonlDatasetProvider, Knowledge Map, and BM25 lexical retrieval all passed on the 4 offline/cached documents.
