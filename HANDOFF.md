# HANDOFF

## Current Checkpoint

- **Repository:** `souvik-dev07/knowledge-retrieval-engine`
- **Branch:** `rebuild`
- **Latest checkpoint:** `c747885` (followed by semantic reservation + sanitized validation fix in this slice)
- **LAYA:** `OFF` (`LAYA_ENABLED=false`)

## Latest Verified Qualification State

- **Offline suites (`c747885`):**
  - Phase 1 (`tests/phase_one/`): `393 passed, 1 skipped, 0 failed`
  - Phase 2 (`tests/phase_two/`): `99 passed, 2 skipped, 0 failed`
  - Phase 3 (`tests/phase_three/`): `147 passed, 0 failed`
- **Latest live canary (`phase3_live_canary_698c0df`, Scorer `v3.0`, `--skip-ingest`):**
  - **Semantic OFF:** `6/12` passed (`LC01`, `LC08`, `LC09`, `LC10`, `LC11`, `LC12`; `0` crashes, `0` false acceptances).
  - **Semantic ON:** `6/12` passed (zero new uncertain calls; `$0.00639363` confirmed, `8` historical uncertain calls from pre-`18cc95d` `$0.00058698`).
- **Two-call live semantic smoke test (`c747885`, unrelated synthetic evidence):**
  - Call 1 (`supported`, `P-402`): `verdict="supported"`, `confirmed=1` (`115` in / `85` out, `$0.00002730`), **`0` uncertain**, `last_error=null`.
  - Call 2 (`insufficient`, `T-7`): `verdict="insufficient"`, `confirmed=1` (`112` in / `80` out, `$0.00002592`), **`0` uncertain**, `1` schema error (`ValidationError`, `end_turn`).
- **Proven root cause of `global.blocked=true`:**
  - Account `phase3_query:81bb8ab640ce49aaaeaea3e029d881a9:semantic_verifier` settled `confirmed: input_tokens=217, output_tokens=86` which exceeded the old `// 4` byte-to-token input estimate, flipping `blocked=true` on child, parent, and global ledger (`payroll.py:204`) and causing `21/22` subsequent checks to fail with `budget_exceeded`.
- **Frozen 64-case benchmark:**
  - Path: `docs/reviews/2026-12-15-pre-phase3-benchmark-64.json`
  - SHA-256: `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`
  - Status: Not yet run on the qualified baseline (awaiting semantic-ON canary execution without infrastructure defects).

## STAIR Research — Deferred Enhancement

- **Reference:** https://arxiv.org/abs/2609.03874
- **Status:** **`DEFERRED`** until baseline Phase 3 qualification (with `LAYA_ENABLED=false`) is frozen and measured.
- **Existing foundation:** KRE already maintains a hierarchical Knowledge Map (`kmap.sqlite` / `DocumentMap` with sections, blocks, and explicit edges).
- **Proposed experiment (post-baseline only):**
  - Reuse the existing Knowledge Map section hierarchy.
  - Add semantic section ranking as a **soft retrieval signal** (never a hard filter).
  - Preserve workspace-wide fallback and strict canonical verification.
  - Compare against the frozen 64-case baseline and fresh untouched blind questions.
  - Integrate only if measurable improvement is shown with zero safety, accuracy, or resource-budget regressions.

## Phase 2 & Phase 3 Forensic Audit (`6f025d4`, zero paid calls)

### Phase 2 Integrity (committed `phase3_live_canary_6f025d4` store)

- `unseen_mistral_7b`: `130` blocks (`ev=114`, `tbl=5/5`, `cap=7`, `unres=0`), `50` embedding inputs, `28` BM25 records.
- `unseen_fomc_sep_20241218`: `794` blocks (`ev=700`, `tbl=0`, `cap=14`, `unres=7`), `180` embedding inputs, `61` BM25 records.
- `irs_tax_tables`: `1,912` blocks (`ev=900`, `tbl=40`, `unres=0`), `1,140` embedding inputs, `128` BM25 records.
- `unseen_gdp`: dataset ready (`14,786` rows, 4 cols, upstream drift noted separately).
- `canary_notes` / `canary_app`: indexed (`INDEXED`, 1 chunk each).
- `kmap.sqlite`: `5` sources, `3,081` nodes, `3,524` links, `6` snapshots.

### Exact `LC02`–`LC07` Candidate #1–#3 Trace

| Case | In Top 3? | Exact Rank in Hydrated | First Failing Stage |
| --- | --- | --- | --- |
| `LC02` | Yes (`#1`) | `[1, 4]` | Verifier (`cand #1` `chunk-49505b81` has both GQA & SWA, p1) |
| `LC03` | No | `NONE` | Phase 2 retrieval / Phase 1 FOMC table flattening (`tbl=0`) |
| `LC04` | No (`#4`) | `[4]` | Retrieval rank + `calls=2` / top-3 verifier cap |
| `LC05` | Yes (`#1`) | `[1]` | Verifier / truncation (`cand #1` `chunk-532e557f` has `W = 4` & `i mod W`, p2) |
| `LC06` | Yes (`#2`) | `[2]` | Per-query `calls=2` cap (`cand #2` is `table-158`: `6.84 ± 0.07`, p5) |
| `LC07` | No (`#8`) | `[8]` | Retrieval rank / chunking (`blk-48` Figure 3 ranked `#1`; `blk-15` Figure 1 at `#8`) |

## Frozen Pre-Remediation 64-Case Baseline (`4e5364c`, diagnostic budget)

- **Manifest:** `docs/reviews/2026-12-15-pre-phase3-benchmark-64.json`
- **SHA-256:** `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`
- **Raw results:** `scratch/phase3_bench64_4e5364c/bench64_results.json`
- **Config:** `LAYA_ENABLED=false`, semantic verifier ON (`maxTokens=512`), diagnostic budget `calls=5`, `output_tokens=2048` (distinct from production default `calls=2`).
- **Sources:** `irs_tax_tables`, `unseen_fomc_sep_20241218`, `unseen_mistral_7b`, `unseen_gdp` (upstream drift `14,786` rows), `unseen_sp500` (exact SHA `fbc16004...`), `world_bank_population` (exact SHA `6d7c008a...`).
- **Overall:** **`12 / 64` passed** (`8 / 60` answerable grounded, **`4 / 4` unanswerable abstained**, **`0` false acceptances**).
- **PDF retrieval (`n=48`):** Recall@1 `0.6875`, Recall@3 `0.7500`, Recall@5 `0.7708`, Recall@10 `0.7917`, MRR `0.7248`, nDCG@10 `0.7406`.
- **Latency:** P50 `1,144.2 ms`, P95 `3,016.1 ms`.
- **Ledger:** Delta `94` confirmed (`$0.00175514`) + `93` uncertain (`ThrottlingException`, no retry/backoff). Global cumulative: `399` confirmed (`$0.00938959`) + `101` uncertain (`$0.01678476`) = `500 / 500` calls (`$0.02617435 / $0.10`, `blocked: false`).
- **Prioritized Phase 2/3 Blockers (52 failed cases):**
  1. `deterministic_or_semantic_verification`: **`30`** (includes `^how does` → `cause` over-rejection, table `±` uncertainty / row-label `"no"` polarity over-rejection, plus `ThrottlingException` / `budget_exceeded_global` on later queries).
  2. `structured_binding_or_execution`: **`10`** (`csv_schema_or_row` natural-language queries).
  3. `passage_ranking_or_chunking`: **`7`** (expected passage/anchor absent from hydrated set).
  4. `ranking_outside_verifier_top3`: **`3`** (expected passage ranked `#4`–`#10`).
  5. `retrieval_miss`: **`2`**.
- **STAIR:** Remains **`DEFERRED`** until post-remediation baseline is qualified.

## Post-Baseline Blocker Fixes (after `2068d2e`)

- Preserved the `12/64` baseline (`4e5364c`) as the infrastructure-degraded pre-remediation reference.
- `semantic_verifier.py`: separated `error_kind="throttled"` (`ThrottlingException` / `TooManyRequestsException` / `ServiceUnavailableException` / `429`), added bounded request pacing (`min_interval_s`) and throttle-only exponential backoff (`max_throttle_retries`, every retry separately metered in the ledger with zero hidden SDK retries), added table-row `±` uncertainty symbol matching and generic value-word relaxation on verified `table` rows, and distinguished clause-level negation (`not`, `never`, `without`, `cannot`, ...) from noun-label qualifiers (`no coolant`, `no system prompt`) on table evidence.
- `planner.py`: reclassified `^how does\b` / `^how do\b` mechanism questions as `intent="definition"` while keeping `why` / `what happened` / `what causes` / `what caused` as `intent="cause"`.
- Offline suites: Phase 2 `99 passed, 2 skipped, 0 failed` (`42.68s`); Phase 3 `153 passed, 0 failed` (`4.90s`). Zero paid calls made.
- Next step: Obtain approval for a call-ceiling extension (cumulative global currently at `500 / 500` calls, `$0.02617435 / $0.10`) before executing the paced 12-query canary and 64-case rerun.

## Post-`3321df8` Hardening (Zero Paid Calls)

- **Factory pacing & throttle wiring:** `build_phase3_retriever` (`backend/src/api/boundary_adapters.py`) now wires `PHASE3_SEMANTIC_MIN_INTERVAL_S` (default `0.4s` live, `0.0s` injected doubles) and `PHASE3_SEMANTIC_MAX_THROTTLE_RETRIES` (default `2` live, `0` injected doubles) into `BoundedSemanticVerifier`, keeping Bedrock SDK `retries={"max_attempts": 1}`.
- **Header-only table context & row-label `"no <noun>"` guard:** Fixed whole-table `match_ctx` leakage by extracting only the markdown table header row (`_table_header_text`) plus the candidate `span_low`, and enforced explicit `"no <label>"` presence in `span_low` on table evidence (rejecting wrong-row proposals like `| Full coolant | 18.0 ± 0.4 |` for a `"no coolant"` query and wrong-column `"voltage"` proposals against a `"Thermal"` header).
- **Schema-aware dataset keyword lookup:** `backend/src/phase3/structured_binding.py` now dynamically binds `"<dataset_id> <col1> <col2> ..."` against committed dataset schemas without hardcoding any dataset or column names.
- **Offline tests:** Phase 3 **`154 passed, 0 failed`** (`4.85s`).
- **Authorized ceiling extension proposal (awaiting approval):** Keep all `500` historical calls (`399` confirmed `$0.00938959` + `101` uncertain `$0.01678476` = `$0.02617435`) intact and extend global call ceiling from `500` → **`1,000`** calls while keeping **`$0.10` USD** hard ceiling.

## `4ab2332` Failure-Bucket Audit & Deterministic Lookup Fix (Zero Paid Calls)

- **Key audit finding:** In `4ab2332`, all `14/14` `exact_table_value` cases (`Q13`–`Q20`+), `5/6` `formula` cases, and `7/12` `narrative_paraphrase` cases hit **`ev_r=1`** (already retrieved at rank `#1`!) and failed with `budget_exceeded_query` because `ThrottlingException` retries burned the `calls=5` per-query cap.
- **Fixes applied:**
  - `backend/src/phase3/support.py`: added strict `_exact_numeric_lookup_supported` (bare non-question lookups with ≥2 numeric tokens, exact boundary match on 100% of numbers, all substantive tokens matched, strict negation conflict rejection, `±` check for `"plus minus"`). Zero LLM calls, zero false acceptances.
  - `backend/src/api/boundary_adapters.py`: raised live default pacing to `PHASE3_SEMANTIC_MIN_INTERVAL_S=1.5` and `PHASE3_SEMANTIC_MAX_THROTTLE_RETRIES=1` (keeping `0.0` / `0` for injected test doubles).
- **Verified offline results (zero paid calls):**
  - Offline 64-case deterministic replay (no Titan, no LLM verifier): **`17 / 64` passed** (`exact_table_value: 0 -> 3`, `formula: 0 -> 1`, `ambiguous: 1 -> 2`, `csv_schema_or_row: 5/12`, `unanswerable: 4/4`, **`0` false acceptances**).
  - Phase 3 offline suite: **`154 passed, 0 failed`** (`5.06s`).

## Frozen 64-Case Benchmark Progression (`8f2be08`, paced `1.5s`)

- **Raw results:** `scratch/phase3_bench64_8f2be08/bench64_results.json`
- **Overall:** **`23 / 64` passed** (`19 / 60` answerable grounded, **`4 / 4` unanswerable abstained**, **`0` false acceptances**) — up from `12 / 64` (`4e5364c`) and `15 / 64` (`4ab2332`).
- **Category gains vs `4e5364c`:** `narrative_paraphrase` `4->5/12`, `exact_table_value` `0->3/14`, `formula` `0->1/6`, `figure` `1->3/8`, `csv_schema_or_row` `2->5/12`, `ambiguous` `1->2/4`, `cross_document` `0/4`, `unanswerable_or_absent` `4/4`.
- **Retrieval (`n=48`):** R@1 `0.6875`, R@3 `0.7500`, R@5 `0.7708`, R@10 `0.8125`, MRR `0.7271`, nDCG@10 `0.7469`.
- **Latency:** P50 `5,493.3 ms`, P95 `6,906.1 ms` (driven by `1.5s` pacing across up to 3 verifier calls per uncovered query).
- **Ledger:** Delta `166` confirmed (`$0.00420510`) + `64` uncertain (`ThrottlingException`). Global cumulative: `735` confirmed (`$0.01685421`) + `227` uncertain (`$0.03877242`) = **`962 / 1,000` calls** (`$0.05562663 / $0.10`, `blocked: false`).
- **STAIR:** Remains **`DEFERRED`** until post-baseline experimentation is scheduled.

## P0 Offline Evidence-Integrity Remediation (after `6a46afa`)

- **Reproduced & fixed 7 P0 defects** (`backend/tests/phase_three/test_evidence_integrity_p0.py`, unrelated synthetic documents, all 7 failed before fix and `8/8` pass after fix):
  1. Swapped table row values (`Alpha 20 Beta 10` against `| Alpha | 10 |` / `| Beta | 20 |`) — fixed via single-row markdown locality.
  2. Numeric sign changes (`10%` vs `-10%`) — fixed via `_SIGNED_NUM_RE` preserving `-` and `+`.
  3. Percentage/unit removal (`60.1` vs `60.1%`) — fixed via exact signed+`%` token match.
  4. Formula operator reversal (`20 - 50` vs `50 - 20`) — fixed via `_OP_EXPR_RE` ordered expression check.
  5. Reused duplicate numeric values (`Loss 20 gain 30 loss 30` vs `Loss 20 and gain 30`) — fixed via `Counter` multiset containment.
  6. Wrong entity row association (`Alpha 20 10`) — fixed via single-row locality.
  7. Ambiguous dataset sheet silently picked first sheet — fixed in `structured_binding.py` to raise `_BindingError("ambiguous_structured_sheet" | "ambiguous_structured_source")` whenever >1 match exists.
- **Offline verification:** Phase 3 **`162 passed, 0 failed`** (`4.98s`). Zero paid calls made.
- **Status:** Historical `23/64` baseline (`8f2be08`), ledgers, and frozen scorer preserved intact. `LAYA` OFF, `STAIR` `DEFERRED`.

## P0 Ordered `(number, unit)` & Formula/Uncertainty Hardening (after `9f2f95a`)

- **Reproduced & fixed 4 more P0 false acceptances** (+ confirmed variable formula reversal already rejected):
  - Swapped columns within same table row (`Base 1,500 1,200 140`) — rejected via ordered subsequence `_ordered_subseq`.
  - Swapped narrative numeric associations (`Node alpha 20 node beta 10`) — rejected via ordered `(number, unit)` subsequence.
  - Physical unit mismatches (`40 psi` vs `40 bar`, `250 s` vs `250 ms`) — rejected via `_NUM_WITH_UNIT_RE`.
  - Missing uncertainty symbols (`6.84 ± 0.07` / `plus minus` vs `6.84 and 0.07`) — rejected via explicit `±` / `+/-` / `plus minus` presence check.
  - Variable-based formula operator reversal (`W mod i`, `y - x = 10`) — hardened `_OP_EXPR_RE` for both numeric and variable operands.
- **Offline verification:** Phase 3 **`167 passed, 0 failed`** (`5.25s`, all `13/13` P0 controls green).
- **Cumulative ledger remaining:** **`38 / 1,000` calls**, `103,783 / 250,000` output tokens, **`$0.044373 / $0.10` USD**. Extension approval required before next live canary + 64-case benchmark.

## Paced `2.0s` Frozen 64-Case Benchmark (`586cedc`, All `13` P0 Controls Enforced)

- **Raw results:** `scratch/phase3_bench64_586cedc/bench64_results.json`
- **12-query canary (`586cedc`, `2.0s` pacing):** **`7 / 12`** (`0` throttling, `0` schema errors, `0` uncertain, `0` false acceptances).
- **64-case benchmark:** **`22 / 64` passed** (`18 / 60` answerable, **`4 / 4` unanswerable abstained**, **`0` false acceptances**). Delta vs `23 / 64` (`8f2be08`): `exact_table_value` `3 -> 2/14` under stricter ordered `(num, unit)` / single-row guards.
- **Provider reliability:** **`187` confirmed calls** (`$0.00501686`), **`36` uncertain calls** (down from `93` at `4e5364c`, `-61%`), `0` `budget_exceeded_global`, `0` `schema_error`.
- **Global cumulative ledger:** `953` confirmed (`$0.02274741`) + `263` uncertain (`$0.04513254`) = **`1,216 / 1,400` calls** (`$0.06787995 / $0.10`, `blocked: false`).
- **Remaining stages (42 failures):** `deterministic_or_semantic_verification: 22`, `retrieval_miss: 8` (deadline cutoffs under `2.0s` pacing), `structured_binding_or_execution: 7`, `passage_ranking_or_chunking: 3`, `ranking_outside_verifier_top3: 2`.
- **STAIR:** Remains **`DEFERRED`**.
