# Phase 3 Remediation 1: Query routing and qualification integrity

Baseline `a72ff1a23068027af8b5e0d5e37cf3d462c448ac` on `rebuild`. Spec 0009 remains `Proposed`. LAYA stayed off, zero paid calls ran, no re-embedding ran, and all historical reports and frozen benchmark hashes were preserved.

## Changes implemented

1. **Structured intent detection and safe narrative fallback** ([structured_binding.py](../../backend/src/phase3/structured_binding.py))
   - Added `sorted by` and `sort by` to `_TAIL` and handled them identically to `order by` so `Select ... sorted by ...` binds deterministically (`S15`).
   - Allowed trailing `table` in `_columns` (`r"\s+table(?:\s+(.+))?$"`).
   - Prevented ordinary narrative questions containing aggregation words (such as `"What is the average outdoor radon level in the United States?"`) from failing structured binding when no committed source matches and no explicit structured syntax (`select`, `count`, `from`, `table`, `sheet`, or `where`/`group by`/`order by`) is present, permitting safe fallback to PDF retrieval.

2. **Separated structured binding failures from authorization, storage, and publication failures** ([slice4_retrieval.py](../../backend/src/phase3/slice4_retrieval.py))
   - Mapped structured binding misses (`structured_source_unavailable`, `structured_table_unavailable`, `structured_sheet_unavailable`) to `unsupported` (`insufficient_evidence`) rather than `unavailable` (`authority_unavailable`).
   - Preserved fail-closed `unavailable` when a query references a tombstoned source in `pointers` or when `canonical_artifact_unavailable` occurs.

3. **Independent qualification oracle repairs** ([slice6_scoring.py](../../backend/scripts/slice6_scoring.py), [qualify_phase3_slice6.py](../../backend/scripts/qualify_phase3_slice6.py))
   - Added `audit_selection` (handling both empty and non-empty `SELECT` with `select_columns`, `sort_keys`, `limit`, `has_more`, and scan-order `selection_sha256`) and `audit_groups` (handling `GROUP BY` with `group_by_columns`, `target_column`, `groups`, and `selection_sha256`).
   - Updated `_structured_display` to format `select` and `group_by` outputs identically to `_structured_text`.
   - Aligned `S13` expected scalar unit to `None` (consistent with `incidents.csv` and `_direct_executor`), added `S14` (`expected_groups`) and `S15` (`expected_selection`) oracles, and aligned `C01`/`C02` `expected_claims` to `["req-1", "req-2"]`.
   - Fixed `score_answer` multi-requirement excerpt check (`claim.text not in result.rendered_answer` rather than `count != 1`, preserving exact `rendered_answer` validation).
   - Fixed `independent_pages` in `qualify_fixture` to extract `headers` and `rows` text from PDF table blocks so page 2 of `ops_runbook` is independently represented.
   - Added per-stage p50/p95 latency, effective route counts, LLM/Titan V2 call and token counters, and separated `confirmed_cost_usd`, `uncertain_cost_usd`, and `simulated_cost_usd` to `summarize` and `_score_runs`.

## Citation audit reconciliation

- **Synthetic (6 failures -> 0 failures)**: All 6 `original_grid_row_unverified` failures (`S05`, `S06`, `C05`, 2 each) were scorer limitations caused by `independent_pages` omitting table `headers`/`rows` on `ops_runbook` page 2. After fixing `independent_pages`, `0` of `92` candidate citations fail.
- **Frozen (768 of 16,686 failures)**: Preserved in [corrected results](2026-12-16-phase3-slice6-corrected-results.json) (`700 original_passage_missing`, `68 original_grid_row_unverified` across 61 cases). All canonical publication, citation identity, block digest, and `source_spans` checks passed (`0` `publication_mismatch`, `0` `citation_identity_mismatch`, `0` `canonical_digest_or_block_mismatch`, `0` `canonical_span_mismatch`). These 768 failures reflect conservative substring comparison between ODL/Poppler canonical blocks and `pypdf` text/layout extraction.

## Synthetic qualification results (`adaptive` route)

- **Grounded answers**: `12 / 20` (`0.60`), `complete_oracle_grounded_accuracy`: `12 / 18` (`0.666667`) vs `10 / 16` (`0.625`) baseline.
- **Strict abstention accuracy**: `7 / 7` (`1.0`) vs `6 / 7` (`0.857143`) baseline.
- **False positives**: `0 / 7` (`0.0%`); **incorrect asserted answers**: `0` (down from `1`).
- **Citation audit failures**: `0 / 92` (down from `6 / 92`).
- **Usage**: `llm_calls=4` (`llm_simulated_calls=4`, `480` input / `160` output tokens, `simulated_cost_usd=$0.0000392`), `titan_calls=0`, `confirmed_cost_usd=$0`, `uncertain_cost_usd=$0`.
- **Evidence and matrices**: [Synthetic results](2026-12-17-phase3-remediation1-synthetic-results.json), [Measurement matrices](2026-12-17-phase3-remediation1-matrices.csv).

## Unexercised in this environment

- Frozen 64-case archive (`~/kre-pre-phase3-qual-ccea806`) and blind sources (`/tmp/kre-s6-blind/sources`) are not present on this host; `B03`, `B04`, and `B08` behavior is verified via independent regression tests in [test_slice6_qualification.py](../../backend/tests/phase_three/test_slice6_qualification.py).

## Verification

- Focused Phase 3 suite: `95 passed in 3.47s` (`AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false uv run pytest tests/phase_three/ -q`).
- Full offline backend suite: `512 passed, 3 skipped in 157.08s` (`AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false uv run pytest -q`).
