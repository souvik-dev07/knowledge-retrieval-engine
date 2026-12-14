# Phase 1 PDF requalification closeout

The offline replay at baseline `0d59e9033c7afcd85aa7af079732355d6f15d7d9` reproduced the missing IRS sample grid and the false acceptance of the FDIC chart. With the fixes, three frozen targets have verified, admitted evidence and five remain unresolved. All four source PDFs matched the unchanged [frozen manifest](2026-12-12-phase1-generalization-holdout.json), SHA-256 `18b5bec46b249405e4c7958ee5d84a68714cd0fb3040e38679d365fe329268fb`. The [original live report](2026-12-14-phase1-requalification-live-report.md) remains in the record. LAYA stayed off. No live provider requests or new embeddings ran.

## Confirmed defects

### IRS sample grid

On page 3, native ODL block `1516` contains `Sample Table` at `[394.383, 740.077, 458.287, 751.601]`. The saved heading batch sent target `h-31`, and `raw.md:31` changed from `###### Sample Table` to plain text in `published.md:31`. The heading edit projects the block to a paragraph before panel discovery. The baseline panel finder admitted caption candidates only from headings and captions, so it lost the independent sample panel boundary. `Your tax is—` appears elsewhere and does not supply this anchor. [Baseline panel finder, lines 143–180](https://github.com/souvik-dev07/knowledge-retrieval-engine/blob/0d59e9033c7afcd85aa7af079732355d6f15d7d9/backend/src/phase1/repair/structure/panel_tables.py#L143-L180), [heading projection](../../backend/src/phase1/publication/repaired.py#L59), [publication order](../../backend/src/phase1/publication/repaired.py#L170).

Panel discovery now confirms the candidate caption against PDF words positioned in its own source box, independent of the heading level or role. The existing positioned-grid checks still require repeated aligned numeric rows and distinct source headers. Across the four holdouts, all 36 baseline verified grids retained identical header and row hashes. The sample is the only added grid. [Caption and panel discovery](../../backend/src/phase1/repair/structure/panel_tables.py#L143), [grid checks](../../backend/src/phase1/repair/structure/panel_tables.py#L29).

### FDIC chart

Page 10 Chart 7 resolves to grouped crop `figure-309`, caption block `309`, source box `[72.897, 453.692, 484.778, 685.478]`. The bytes sent to the replay stub matched archived crop SHA-256 `7d9af54ede21d2adc96a07e1b4e01cacea431236238808fc3f86b1badee7b771`. The crop shows stacked columns, both legend items, the billions-of-dollars unit, 2006 and 2025 endpoints, and y-axis ticks 200, 0, −200, −400, −600 and −800. The retained response calls it a line graph with two lines and supplies only the tick range. It has no independent verification record. [Chart grouping](../../backend/src/phase1/repair/structure/chart_extents.py), [crop binding](../../backend/src/phase1/repair/vision/apply_descriptions.py#L54).

The baseline reported a successful description as an accepted repair even though canonical coverage marked `figure-309` unresolved. The report now uses the canonical figure outcome and the same verifier as publication. Excluded components cannot override the grouped figure's status. In replay, the report shows `sent=true`, `accepted=false`, `outcome=rejected` and `reason=visual_description_unverified`. The canonical block supplies no trusted description, has no typed evidence ID, and produces an excluded input with no text or admitted payload. The prior live PASS for this target was incorrect. [Report decision](../../backend/src/phase1/repair/report.py#L30), [outcome fields](../../backend/src/phase1/repair/report.py#L192), [independent verification](../../backend/src/phase1/publication/coverage.py#L34), [embedding exclusion](../../backend/src/phase2/embedding/preparation/builder.py#L224).

### Restart-safe selective repair budget

The historical runner kept its aggregate ledger in memory and lost it at reboot. The live report records 13 calls before reboot and 13 after it, exceeding the shared 16-call cap even though total repair charges stayed below $0.010. The surviving post-reboot ledger records 10 images, 20,371 input tokens and 1,463 output tokens. The historical dollar total was $0.00285621. [Original live cost record](2026-12-14-phase1-requalification-live-report.md#L8).

Bounded repair uses a durable journal. Workers lock a separate file and reload the journal for reservations and settlements. Before provider dispatch, the reservation is synchronized to disk and the replacement's directory is synchronized. A restarted worker charges unfinished reservations as uncertain across calls, images, input tokens, output tokens and cost. A worker still handling a pending call can settle its own reservation. Fresh job IDs still draw from the shared limit. Tests exited a subprocess between reservation and settlement, exercised each budget dimension, and checked interleaved workers and the normal repair entry point. The test exercised process death and disk reload. Reboot durability depends on keeping the same journal and lock on a persistent local filesystem that honors file locking and synchronization. [Durable journal](../../backend/src/aws/payroll_persistence.py#L16), [transaction and settlement](../../backend/src/aws/payroll_persistence.py#L87), [repair wiring](../../backend/src/phase1/repair/service.py#L136), [restart tests](../../backend/tests/phase_one/test_repair_budget_persistence.py).

For bounded runs, use an explicit `--budget-state` on the repair or qualification CLI, or set `PHASE1_REPAIR_BUDGET_STATE`. Preserve the path across attempts and restarts. The repair CLI defaults to `repair-usage.json` beside the output or under the supplied run root, the standard ingestion runner uses its output directory, and the qualification CLI defaults to a sibling of its manifest. Use one path for one approved cumulative cap. Existing caps cannot be changed within a journal. The ledger retains the existing convention that a zero image limit leaves images bounded by the call cap. Supply a positive image cap when a separate image limit applies. [Repair CLI](../../backend/src/phase1/repair/cli.py#L80), [ingestion runner](../../backend/src/main.py#L331), [qualification CLI](../../backend/src/phase1/repair/vision/qualification_dispatch.py#L707).

## Eight frozen targets

| Frozen target | Source and canonical anchor | Offline result |
| --- | --- | --- |
| `table-p3-last` | IRS p. 3, `panel-table-3-3960-6216` | Verified 40 rows. The final row `2,975 / 3,000 / 299 / 299 / 299 / 299` remains admitted. |
| `table-p4-first` | IRS p. 4, `panel-table-4-420-7590` | Verified 60 rows. The first row `3,000 / 3,050 / 303 / 303 / 303 / 303` remains admitted. |
| `table-sample` | IRS p. 3, `panel-table-3-3924-7516` | Restored 4 rows and one admitted payload, including `25,300 / 25,350 / 2,807 / 2,575 / 2,807 / 2,708`. |
| `finance-chart-7` | FDIC p. 10, `figure-309` | Saved description rejected. Zero admitted payloads. |
| `math-5` | Math p. 3, `display-3-5-10847` | `formula_structure_unverified`. Complete independent KL, sum, sign and underbrace attachments unavailable. No dispatch. |
| `math-7` | Math p. 3, `display-3-7-19830` | `formula_structure_unverified`. Complete independent fraction, radical and subscript structure unavailable. No dispatch. |
| `scan-opening` | Manuscript p. 1, `ocr-1` | `independent_transcription_required`. The opening anchor alone cannot verify the full raster region. No dispatch. |
| `scan-close` | Manuscript p. 2, `ocr-2` | `independent_transcription_required`. The closing anchor alone cannot verify the faint lines over the full region. No dispatch. |

[Formula coverage](../../backend/src/phase1/publication/coverage.py#L55), [OCR pre-dispatch gate](../../backend/src/phase1/repair/region_detection.py#L256), [machine-readable replay](2026-12-14-phase1-requalification-closeout.json).

## Offline verification and reproduction

The full offline backend suite passed 409 tests with one skipped in 211.61 seconds. The original 22-page structural control passed 15 of 15 source checks, including all nine historical table grids, using 19 stub requests. The frozen replay used the native ODL envelopes as saved. It reconstructed heading replies from the archived accepted edits, and returned saved image descriptions only when the new image bytes matched the archived SHA-256. Unretained, unrelated responses were represented as unavailable. The replay does not substitute those for verification of any frozen target. Embedding readiness was a dry run with the archived exact-key cache. The restored IRS sample adds one cache miss, and there is one unrelated math cache miss. Neither requested a vector.

Run from the repository root with Python 3.12, the backend dependencies and Poppler. Set `ARCHIVE` to the retained `requal_aa4ce33` directory containing `sources/`, native ODL responses, saved repair outputs and `titan_cache.sqlite`. Use fresh output folders outside the archive.

```bash
export AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PHASE1_LIVE_TEST=0
PYTHONPATH=backend/src backend/.venv/bin/python backend/scripts/replay_phase1_requalification.py \
  "$ARCHIVE" /tmp/kre-phase1-before --baseline
PYTHONPATH=backend/src backend/.venv/bin/python backend/scripts/replay_phase1_requalification.py \
  "$ARCHIVE" /tmp/kre-phase1-after
PYTHONPATH=backend/src backend/.venv/bin/python backend/scripts/replay_structural_holdout.py /tmp/kre-phase1-structural
(cd backend && .venv/bin/python -m pytest -q --tb=short)
```
