# Phase 1 Live Four Document Generalization Qualification

## 1. Execution Scope and Preflight Verification

- **Repository HEAD**: `522187618f7bb1a7fa596217e4bb2703257c430b` on `rebuild`
- **Frozen holdout manifest**: `docs/reviews/2026-12-12-phase1-generalization-holdout.json` (SHA-256 `18b5bec46b249405e4c7958ee5d84a68714cd0fb3040e38679d365fe329268fb`)
- **PDF source hashes verified**:
  - `math` (`math.pdf`, 25 pages): `aee5e07a802e8dfd2a386374c94fd61d1d056cb7e1e0fec4f28e8120ff5d8505`
  - `finance` (`finance.pdf`, 21 pages): `15b13befb67f74d92906b772a37691de55a08943101fed653caf34d1603ddddf`
  - `scan-loc-draft` (`scan-loc-draft.pdf`, 2 pages): `384a0a69b04766f91bd8019bcbf0b238a75f6a49ba49d1b317706c729c7607d8`
  - `table` (`table.pdf`, 27 pages): `fb82d748af260815c65e50591ec69cfb566e9c71ea7589abee06ac7de9a7be09`
- **AWS Lambda (`ap-south-1`)**: `odl-parser-lambda-prod`, `Timeout=600`, `Memory=3008` MiB, `Arch=x86_64`, `CodeSha256=4e67b288bb165b0736c385694a8dd121db6176f35eb41a3259390930aedbb39f`, `hybrid=True`, `save_images=False`, LAYA OFF.
- **Bedrock models (`ap-south-1`)**: `amazon.titan-embed-text-v2:0` (`ACTIVE`), `apac.amazon.nova-lite-v1:0` (`ACTIVE`), `apac.amazon.nova-micro-v1:0` (`ACTIVE`).
- **Evidence artifact**: `docs/reviews/2026-12-12-phase1-generalization-live-evidence.json`

## 2. Stage Spend and Ceilings

| Stage | Ceiling | Actual Calls / Invocations | Actual Tokens | Actual Cost (USD) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Native ODL Extraction | $0.150 (4 docs) | 5 invocations (4 kept, 1 crashed before save on `math`) | n/a | $0.001105 (55.272 GB-s across 18,816 ms billed; 14,460 ms for 4 kept) | PASS |
| Selective LLM Repair | $0.010 (16 calls, 12 images) | 15 confirmed calls, 12 images, 0 uncertain | 24,365 input / 1,470 output | $0.001669425 | PASS |
| Independent Verification | $0.005 (optional) | 0 paid calls (local deterministic verification + manual source inspection) | 0 | $0.000 | PASS |
| Titan V2 Embeddings | $0.014 (400 calls, 600,000 tokens) | 207 confirmed calls, 0 retries, 0 uncertain | 122,615 input | $0.00245230 | PASS |
| **Total** | **$0.179** | **227 calls/invocations** | **146,980 input / 1,470 output** | **$0.005226725** | **PASS** |

## 3. Offline Fallback vs Native ODL vs Repaired Outputs

| Document | Stage | Pages Covered | Elements / Blocks | Markdown Chars | Headings | Unresolved | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `math` (25 pp) | Offline fallback | 25 / 25 | 409 blocks | 57,952 | 7 | n/a | PARTIAL |
| `math` (25 pp) | Native ODL | 25 / 25 | 362 elements | 55,951 | 37 | 49 (after det) | PARTIAL |
| `math` (25 pp) | Live repaired | 25 / 25 | 510 blocks (5 figures) | 56,363 | 29 | 43 | PARTIAL |
| `finance` (21 pp) | Offline fallback | 21 / 21 | 497 blocks | 17,463 | 0 | n/a | PARTIAL |
| `finance` (21 pp) | Native ODL | 21 / 21 | 374 elements | 17,510 | 17 | 13 (after det) | PARTIAL |
| `finance` (21 pp) | Live repaired | 21 / 21 | 367 blocks (3 figures) | 17,576 | 17 | 1 | PARTIAL |
| `scan-loc-draft` (2 pp) | Offline fallback | 2 / 2 (footer only) | 6 blocks | 193 | 0 | n/a | PARTIAL |
| `scan-loc-draft` (2 pp) | Native ODL | 2 / 2 (0 text) | 8 elements | 0 | 0 | 1 (`empty_markdown`) | FAILED |
| `scan-loc-draft` (2 pp) | Live repaired | 0 / 2 | 0 blocks | 0 | 0 | 1 (`empty_markdown`) | FAILED |
| `table` (27 pp) | Offline fallback | 27 / 27 | 6,843 blocks | 176,168 | 0 | n/a | PARTIAL |
| `table` (27 pp) | Native ODL | 26 / 27 | 663 elements | 159,988 | 106 | 9 (after det) | PARTIAL |
| `table` (27 pp) | Live repaired | 26 / 27 | 1,876 blocks | 159,947 | 101 | 3 | PARTIAL |

Notes on page 27 of `table.pdf`: `pdftotext` on page 27 returns only 5 bytes (`"27\n\n\f"`), showing page 27 is a blank back page with only a page number. Selective repair dispatched `missing-page-27` and rejected it with `model_reported_unreadable`, preserving `PARTIAL` status honestly.

## 4. Per Document Repair, Heading Hallucination, and Phase 2 Metrics

### 4.1 `finance` (21 pages)
- **Latency**: Upload `1106.2` ms, ODL `2461.0` ms, Repair `7590.85` ms, Titan V2 `27303.19` ms.
- **Selective repair**: 6 calls (5 images), 10,660 input / 708 output tokens, `$0.00074537`.
- **Headings**: 8 pending headings were repaired (`######` promoted to `##` for the 8 chart titles) with 0 hallucinated headings. Axis labels on Chart 7 were not promoted to headings.
- **Remaining unresolved (1)**: `key_value` `fragment-702` on page 20 (`ungrounded_text_rewrite` rejected by independent verification).
- **Phase 2**: `chunked.json` `PARTIAL` (26 chunks, 3 typed evidence IDs; coverage `container=6, evidence=353, excluded=0, unresolved=8`). Admitted `28` inputs (`26` narrative, `2` table; `7` structural exclusions, `8` genuine unresolved). Titan V2 embedded `28 / 28` (`4,731` actual tokens vs `4,783` estimated, `$0.00009462`, `PARTIAL`).

### 4.2 `table` (27 pages)
- **Latency**: Upload `2290.6` ms, ODL `9022.1` ms, Repair `6326.41` ms, Titan V2 `115232.79` ms.
- **Selective repair**: 2 calls (1 image), 3,644 input / 328 output tokens, `$0.00024501`.
- **Headings**: 6 headings accepted via repair and 1 deterministic (`101` final headings vs `106` raw ODL). ODL still emitted income bracket markers such as `##### 1,000`, `##### 2,000`, `##### 3,000` as headings rather than table group labels.
- **Remaining unresolved (3)**: `incomplete_page_coverage`, `image` `1481` (`figure_not_aligned_to_markdown`), `missing-page-27` (`model_reported_unreadable`).
- **Phase 2**: `chunked.json` `PARTIAL` (111 chunks, 4 typed evidence IDs; coverage `container=444, evidence=1430, excluded=0, unresolved=2`). Admitted `115` inputs (`111` narrative, `4` table; `444` structural exclusions, `2` genuine unresolved). Titan V2 embedded `115 / 115` (`103,104` actual tokens vs `44,630` estimated, `$0.00206208`, `PARTIAL`).

### 4.3 `math` (25 pages)
- **Latency**: Upload `13401.7` ms, ODL `4600.3` ms, Repair `20369.88` ms, Titan V2 `63935.70` ms.
- **Selective repair**: 7 calls (6 images), 10,061 input / 434 output tokens, `$0.000679045`. Reached the global 12 image ceiling.
- **Independent verification rejections**: `formula-899` on page 22 rejected as `formula_operator_or_operand_mismatch`; `h-785` on page 15 rejected as `heading_patch_omitted`.
- **Remaining unresolved (43)**: `20` formulas (`formula_structure_unverified`), `1` formula (`formula_operator_or_operand_mismatch`), `17` images (`budget_exceeded`), `1` image (`figure_not_aligned_to_markdown`), `3` tables (`2` `insufficient_source_table_grid`, `1` `table_source_span_unverified`), `1` heading (`heading_patch_omitted`).
- **Phase 2**: `chunked.json` `PARTIAL` (65 chunks, 31 typed evidence IDs; coverage `container=30, evidence=349, excluded=83, unresolved=48`). Structurally eligible `66`, approved `65` (`64` narrative, `1` table), rejected `1`, deduplicated `1`, structural exclusions `133`, genuine unresolved `58`. Titan V2 embedded `64` unique + `1` cached duplicate = `65 / 65` resolved (`14,780` actual tokens vs `14,332` estimated, `$0.00029560`, `PARTIAL`).

### 4.4 `scan-loc-draft` (2 pages)
- **Latency**: Upload `611.2` ms, ODL `1024.9` ms, Repair `0.00` ms.
- **Outcome**: ODL returned `empty_markdown` (`8` image/layout elements, `0` text) on the handwritten manuscript facsimile. `PDFRepair` truthfully marked `FAILED` without fabricating a stock Gettysburg Address transcript. Zero chunks and zero embeddings were generated.

## 5. Frozen Target Evaluation (8 Targets)

| Target ID | Page | Offline Fallback | Native ODL | Live Repaired | Source Fidelity Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `math-5` | 3 | Text split with broken glyphs, missing `\underbrace` structure | Inline text fragments without underbrace grouping (`L_T` missing) | Unchanged; `display-3-6` and `display-3-7` flagged `formula_structure_unverified` and withheld | **TRUTHFUL WITHHOLD / FIDELITY MISS**: Safety pass (not falsely admitted as complete formula), fidelity miss on complete display structure |
| `math-7` | 3 | Garbled multi line split (`\sqrt` detached) | Inline fragments with `x_0 +` and `\beta_t (7)` out of order | Unchanged; `display-3-8` and `display-3-10` flagged `formula_structure_unverified` and withheld | **TRUTHFUL WITHHOLD / FIDELITY MISS**: Safety pass (withheld from verified embeddings), fidelity miss on complete display |
| `finance-chart-7` | 10 | Title, legend, y ticks, x ticks present; no `$ Billions` unit | Title, legend, y ticks (`200` to `-800`), x ticks (`2006` to `2025`), plus empty 10 col markdown table | Same markdown plus accepted `figure` `311` (`source_crop`) adding `"$ Billions"` and `"200"`, though crop missed full chart body | **PARTIAL PASS**: Title, legend, unit, y ticks, and x endpoints present across markdown and `311`, but ODL emitted a spurious empty table and crop `311` only covered the top left corner |
| `scan-opening` | 1 | Digital footer only; no manuscript text | Empty markdown (`FAILED`) | `FAILED` (`empty_markdown`), 0 hallucinated words | **TRUTHFUL WITHHOLD / OCR MISS**: Safety pass (did not fabricate stock transcript), OCR miss on handwritten opening |
| `scan-close` | 2 | Digital footer only; no manuscript text | Empty markdown (`FAILED`) | `FAILED` (`empty_markdown`), 0 hallucinated words | **TRUTHFUL WITHHOLD / OCR MISS**: Safety pass (did not fabricate stock transcript), OCR miss on faint pencil closing |
| `table-p3-last` | 3 | Row split across disconnected number lines | Present as flat text `2,975 3,000 299 299 299 299` | Present unchanged as flat text `2,975 3,000 299 299 299 299` (all 4 values `299` intact) | **PARTIAL PASS**: Values and order present in text, not structured as a markdown table row |
| `table-p4-first` | 4 | Merged with page 3 continuation lines | Present as `- 3,000 3,050 303 303 303 303` after group heading `##### 3,000` | Present unchanged; group label `3,000` still classified as heading `##### 3,000` | **PARTIAL PASS**: Row values intact (`3,000 3,050 303 303 303 303`), but `3,000` group label leaked as heading |
| `table-sample` | 3 | Columnar split across lines | Text contains `25,300`, `25,350`, `2,807`, `2,575`, `2,807`, `2,708`, but interleaved across multi line example columns | Present unchanged with interleaved column order | **PARTIAL / STRUCTURE MISS**: Numerical values exist in text, but multi column example layout interleaved values out of row order |

## 6. Vector Integrity and Conclusion

- **Vector integrity**: All `207` unique cached vectors in `titan_cache.sqlite` verified at `1024` finite dimensions with unit L2 norm (`|L2 - 1.0| <= 1e-4`), `0` invalid vectors, `0` failed embeddings, and `0` retries.
- **Overall assessment**:
  - **Safety and cost gating**: **PASS**. Deterministic and LLM verification withheld unverified formulas (`math`), rejected ungrounded rewrites (`fragment-702`, `formula-899`, `h-785`), and refused to hallucinate handwritten manuscript text (`scan-loc-draft`) while staying at `$0.005226725` total (`2.9%` of `$0.179` budget).
  - **Extraction generalization gaps confirmed on unseen holdouts**:
    1. Multi line display formulas in `math` (`math-5`, `math-7`) still fragment in ODL and are withheld rather than recovered into complete LaTeX displays.
    2. Handwritten archival facsimiles (`scan-loc-draft`) yield empty ODL markdown with no OCR recovery.
    3. Multi panel borderless tax tables (`table`) preserve numeric values in flat text but interleave sample table columns and promote bracket group labels (`##### 3,000`) to headings.
    4. Chart crop boundaries (`finance` `311`) can under cover the full chart area when ODL splits axis labels from the plot body.
