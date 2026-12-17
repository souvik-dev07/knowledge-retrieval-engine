# Phase 3 Remediation 1: Full 3 arm qualification and gap closure

Baseline `62da3b202dccca809670a4f50039dd2f7cf4e086` on `rebuild`. Spec 0009 remains `Proposed`. LAYA stayed off, zero paid calls ran, no re-embedding ran, and all historical reports (`2026-12-16-phase3-slice6-corrected-*`) and frozen benchmark hashes (`FROZEN_BENCHMARK_SHA256`, `BLIND_SHA256`, `LEGACY_FIXTURE_SHA256`) were preserved.

## Recovered inputs and hash verification

- **Frozen benchmark archive**: `/home/swyra/kre-pre-phase3-qual-ccea806` (verified against `FROZEN_BENCHMARK_SHA256` and per source `source_version` SHA-256).
- **Blind sources**: Downloaded from manifest URLs to `/tmp/kre-s6-blind/sources` and verified byte for byte against `2026-12-16-phase3-slice6-blind.json`:
  - `epa_radon.pdf`: `493859bb884729c1b294ded31713b8668893eb6d31bfae7767c262e09853ff2a`
  - `epa_guides.pdf`: `0592218d81089c7168490d04a7321fe82b140027f7c91fc650f54c159d1cb84d`
  - `penguins.csv`: `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93`
  - `status_codes.csv`: `7a5903999df297c90c8ea68c56ea36125c1409e41b21351f4ae6a3cbc004cb3e`
- **Separately frozen answer oracles**: [2026-12-17-phase3-frozen-answer-oracles.json](fixtures/2026-12-17-phase3-frozen-answer-oracles.json) (`SHA-256: fdb04e8a66e62cf03651c693fe59eb3a2e460ec6fe44d99f35fc0f9a77f09b5d`), independently authored from raw archive CSVs (`Q42`, `Q43`, `Q44`, `Q46`, `Q47`, `Q50`, `Q51`) and raw archive PDFs (`Q02`, `Q03`, `Q04`, `Q05`, `Q07`, `Q08`).

## Requirement specific claim scoring

- `score_answer` in [slice6_scoring.py](../../backend/scripts/slice6_scoring.py) now tracks `expected_by_req`, `excluded_by_req`, and `found_by_req` per `requirement_id`.
- Swapped `ERR-4012` / `ERR-4021` attributions and mixed chunk attributions matching an excluded requirement sentence are rejected with `swapped_or_wrong_requirement_attribution`, even when both passages originate from the same chunk (`app_logs`).
- Unscored answerable cases (`unscored_answerable = positive and not full_oracle`) are reported separately from `incorrect_asserted_answers`.

## Citation audit reconciliation (768 historical + 6 synthetic)

- **Synthetic (6 failures -> 0 / 92)**: All 6 `original_grid_row_unverified` failures (`S05`, `S06`, `C05`) were scorer limitations caused by `independent_pages` omitting table `headers`/`rows` on `ops_runbook` page 2.
- **Frozen (84 distinct failed citations across 768 historical occurrences)**:
  - **Actual extraction defects (3 distinct / 28 occurrences)**: Missing ligatures / double space defects in canonical text (e.g., `to  le` instead of `to file` in `irs_tax_tables` block `1488`).
  - **Incomplete page or provenance discrepancy (1 distinct / 14 occurrences)**: `unseen_fomc_sep_20241218` rotated text page where `pypdf` output was incomplete.
  - **Scorer `audit_passage` formatting limitations (80 distinct)**:
    - `28` `scorer_table_cell_join_spacing` (every cell value is present on the page, but `" ".join(cells)` differs from `pypdf` layout spacing).
    - `22` `scorer_hyphenation_mismatch` (line break hyphenation).
    - `18` `scorer_whitespace_or_kerning_mismatch` (`7–billion-parameter`, `$100,000`).
    - `12` `scorer_pypdf_column_or_reading_order` (all substantive words present on page, reordered by `pypdf`).

## Full 3 arm adaptive results (engine vs scorer improvements)

| Arm | Grounded / Answerable | Full Oracle / Unscored | Complete Oracle Accuracy | Abstention Accuracy | False Positives | Incorrect Asserted | Engine vs Scorer Attribution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Frozen (64) | 1 / 60 | 13 / 47 | 0.076923 (`1/13`) | 1.0 (`4/4`) | 0 | 0 | Scorer only: 12 new independent oracles (`Q02`–`Q05`, `Q07`–`Q08`, `Q42`–`Q43`, `Q46`–`Q47`, `Q50`–`Q51`), `unscored_answerable=47` |
| Synthetic (27) | 12 / 20 | 18 / 2 | 0.666667 (`12/18`) | 1.0 (`7/7`) | 0 | 0 | Engine: `S15` binds `sorted by` (`+1`), `S10` abstains (`6/7 -> 7/7`), `S09` -> `clarification_required`. Scorer: `S13` unit aligned (`+1`, `incorrect 1->0`), `S14`/`S15` oracles, `0/92` cite fails |
| Blind (10) | 2 / 7 | 7 / 0 | 0.285714 (`2/7`) | 1.0 (`3/3`) | 0 | 0 | Engine only: `B03`/`B04` route to PDF BM25 (`Doc MRR 0.0 -> 1.0`), `B08` abstains (`2/3 -> 3/3`, `foreign_hits=0`) |

## Deliverables and verification

- [Full 3 arm results JSON](2026-12-17-phase3-remediation1-full-results.json)
- [Full 3 arm measurement matrices CSV](2026-12-17-phase3-remediation1-full-matrices.csv)
- [Live qualification cost estimate](2026-12-17-phase3-remediation1-live-cost-estimate.json)
- Focused Phase 3 suite: `96 passed in 3.57s`.
- Full offline backend suite: `513 passed, 3 skipped in 158.46s`.
