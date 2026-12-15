# Phase 3 Slice 2 blocker closeout

Starting commit `3e4694bf7424db5fd057cea828f9bbe84c00b46c`. Spec 0009 remains Proposed. The work stays on the BM25 and committed canonical path. LAYA was off and no provider, Dense, planning model, query embedding, or structured query execution ran.

## Reproduced evidence failures

The old service counted individual search term hits from different snippets as sufficient support. It could stop before looking at other candidates. It also counted only the initial hit against the hydration limit and allowed nearby unrelated blocks to contribute support. The following outcomes come from running the same offline replay at the starting commit and after the changes.

| Frozen case | Before | Verified decision |
| --- | --- | --- |
| Q08 | Reported both planner clauses supported. Returned prose including page 17 blocks `3` and `4` | Insufficient evidence for the requested causal inference under this slice's deterministic rules. Page 17 block `3` contains relevant attributed prose. The `Forecast Uncertainty` heading, block `1`, remains unresolved with `heading_alignment_missing`. |
| Q26 | Reported support from page 16 block `1186` and neighboring notes | Insufficient evidence. Caption `1184` identifies Table 2. Block `1186` contains flattened values. The canonical publication supplies no verified Table 2 grid for binding years to the requested values. |
| Q37 | Reported support from page 3 blocks including `79` and `blk-52` | Insufficient evidence for a figure claim. Page 5 block `blk-80` is the caption. Image `111` is unresolved with `visual_description_unverified`. The caption cannot stand in for the figure. |

The verification path accepts a literal passage or an explicitly checked statement form. The nearest verified section heading can qualify a literal excerpt when both match and belong to the same physical page. It no longer scans neighboring blocks or same page objects for words to complete a claim. Figure and table lookups require the matching canonical object label. Numeric table claims require a verified grid. Expanded anchors consume the same limit of 24 as primary anchors. Page provenance comes from intersecting input spans with physical source ranges. Dataset schema records remain discovery metadata and never issue PDF citations. [Support rules](../../backend/src/phase3/support.py), [canonical hydration](../../backend/src/phase3/hydration.py).

Every clause and comparison receives a coverage row, including ambiguous, unsupported and over budget requirements. Numeric comparisons require compatible verified metric, unit and period. The supported explicit operand form is `subject: metric = value unit in YYYY`. Observed inconsistent values for the same operand keep separate citations and cause conflicting coverage. Unstructured comparison or causal entailment remains limited. A missing committed BM25 generation is unavailable. Delivery checks all contributing pointers and workspace revocation in one SQLite read, bracketed by live access revision checks. It withholds evidence when a source changes before that fence. [Planner](../../backend/src/phase3/planner.py), [retrieval and coverage](../../backend/src/phase3/retrieval.py), [atomic publication check](../../backend/src/phase2/pipeline/commit_store.py).

## Reproduction and quality boundary

```bash
AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PYTHONPATH=backend:backend/src \
  backend/.venv/bin/python backend/scripts/replay_phase3_slice2.py \
  --archive "$HOME/kre-pre-phase3-qual-ccea806" > /tmp/slice2-replay.json
```

The runner builds disposable lexical stores from the saved PDF publications and offline dataset schema publication from source bytes checked against saved commit pointers. It checks the frozen 64 case SHA-256 `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156` and reads no historical score reports. The committed JSON contains only case IDs, coverage and statuses, target match flags, counts, and citation locators and digests. It omits query text, evidence text, private paths, timings, and random IDs. [Runner](../../backend/scripts/replay_phase3_slice2.py), [per-case evidence](2026-12-15-phase3-slice2-per-case.json).

The starting implementation marked 54 of 64 cases answered with expansion. That count used the invalid support rule. The stricter replay returned insufficient evidence for all 64 cases in both modes. It matched zero frozen targets and charged at most 24 anchors. Two independent runs produced byte identical JSON with SHA-256 `1556d51d0dc007ea82d24be46d0202d717490056d31caa5b763519bc1488b459`. The suite verifies positive literal excerpts, typed comparison operands and section qualification on independent controls. The evidence here verifies the blocker fixes and does not establish broad answerability of the 64 case set. Historical artifacts and benchmark wording were preserved.

## Skip investigation

The normal workspace contains the saved archive. The configured offline skip is `tests/phase_one/test_upload_and_extractor.py::test_e2e_upload_once_and_extract_from_s3`, which requires live AWS S3 and ODL Lambda and is disabled through `PHASE1_LIVE_TEST=0`.

Using an isolated home directory without the saved archive reproduced two additional skips:

| Exact test ID | Reason |
| --- | --- |
| `tests/phase_two/test_pre_phase3_scorer_cli.py::test_scorer_replays_saved_indexes_without_historical_reports` | Saved pre-Phase 3 qualification archive is unavailable |
| `tests/phase_two/test_pre_phase3_scorer_cli.py::test_scorer_rejects_manifest_span_past_the_canonical_anchor` | Saved PDF qualification archive is unavailable |

Both tests execute in the normal archive equipped workspace. Neither skip comes from Slice 2 retrieval changes.

The focused Phase 3 and scorer run finished with `37 passed`. The threaded Slice 2 races and other Slice 2 regressions were rechecked together with `20 passed`. The full offline backend suite finished with `453 passed, 1 skipped in 156.90s`.
