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
