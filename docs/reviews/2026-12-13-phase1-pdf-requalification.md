# Phase 1 PDF recovery and requalification

Baseline `7de39d7`. LAYA off. No paid calls.

The four source digests and saved native ODL responses were reused from the [frozen holdout](2026-12-12-phase1-generalization-holdout.json) and [live evidence](2026-12-12-phase1-generalization-live-evidence.json). The offline replay intercepted repair after rendering and before client construction. It simulated image allocations against a shared ledger, preserved deferred outcomes, and used existing Titan cache entries only to compare usage with forecasts for their original payload hashes. It did not generate new descriptions, transcriptions, or embeddings. Files and replay scripts are in `/tmp/kre-close-7de39d7/`.

## Execution changes

- Journaled extraction commits an attempt in SQLite before calling Lambda, then persists the response. A restart replays stored responses and leaves incomplete reservations charged. A bounded run sets both `ODL_ATTEMPT_JOURNAL` and `ODL_MAX_ATTEMPTS` and supplies an immutable source version. The journal is scoped to a run on shared local storage. Keep the database across restarts. [Attempt journal](../../backend/src/phase1/extraction/attempts.py#L10) · [ODL caller](../../backend/src/phase1/extraction/odl.py)
- Repair verifies visible page furniture against positioned words and the rendered page. Dispositions count in physical page coverage without entering retrieval. The initial allocation uses remaining shared and per-job capacity, including pending and uncertain attempts, before rasterization. Exact duplicate regions and same-page fragment batches share planning capacity. Job-level allocations let a batch reserve room for later documents. Individual provider attempts still reserve against the ledger immediately before dispatch. [Page furniture](../../backend/src/phase1/repair/structure/page_furniture.py#L14) · [Budget selection](../../backend/src/phase1/repair/pending.py#L25)
- Source-image OCR and complex display review can use an independent crop transcription supplied by a trusted reviewer. A PDF digest, page, bounds and rendered image digest must match before dispatch. Only a matching proposal can enter evidence. The same crop identity and independent description bind a grouped chart description to publication. The new formula path inventories candidates, while the existing vector fraction recovery remains available. [OCR planning](../../backend/src/phase1/repair/region_detection.py#L256) · [Display detection](../../backend/src/phase1/publication/source_displays.py#L26) · [Crop binding](../../backend/src/phase1/repair/vision/worker.py) · [Chart grouping](../../backend/src/phase1/repair/structure/chart_extents.py#L25)
- Position-based panel recovery uses source rules or a bounded caption, repeated column alignment and exact numeric word positions. It publishes individual physical grids and keeps continuation locations and group labels. Panel labels with independent source confirmation leave the heading hierarchy even when a complete grid remains ambiguous. The additional reconstruction covers the numeric grids the evidence can support. Mixed or unbounded panels still rely on existing recovery and may remain unresolved. [Panel recovery](../../backend/src/phase1/repair/structure/panel_tables.py)

## Frozen targets

| Target | Result on saved source and native response |
|---|---|
| `math-5`, page 3 | Detected `display-3-5-10847` with the three underbrace fragments. Its mathematical grouping remains unverified. |
| `math-7`, page 3 | Detected `display-3-7-19830` with both radical glyphs and surrounding fraction glyphs in the extent. Its complete structure remains unverified. |
| `finance-chart-7`, page 10 | Grouped `figure-309` at `[72.897, 453.692, 484.778, 685.478]` with the plot body and both axes. The saved description for the small `311` crop cannot verify this new extent. |
| `scan-opening`, page 1 | OCR target `ocr-1` identified. Independent handwritten transcription unavailable in saved artifacts. |
| `scan-close`, page 2 | OCR target `ocr-2` identified. Independent handwritten transcription unavailable in saved artifacts. |
| `table-p3-last`, page 3 | Verified in `panel-table-3-3960-6216`. The bounds are 2,975 and 3,000, with four values of 299. |
| `table-p4-first`, page 4 | Verified in `panel-table-4-420-7590`. The bounds are 3,000 and 3,050, with four values of 303. The 3,000 group label remains outside the heading hierarchy. |
| `table-sample`, page 3 | Verified in the separate sample grid `panel-table-3-3924-7516`. The four filing values for 25,300 to 25,350 are 2,807, 2,575, 2,807, and 2,708 in source column order. |

The report distinguishes pre-dispatch detections from recovered evidence. There are 24 unresolved mathematical display candidates, up from 20 located previously. The two handwritten pages still have no verified text. Independently confirmed page furniture on IRS page 27 now counts as covered with no repair call. The 22-page historical structural control passed all 15 checks with no narrative contamination, using 19 stubbed requests and zero live requests.

The full backend suite passed 395 tests in 210.45 seconds. The live AWS test was skipped. The test run used `AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PHASE1_LIVE_TEST=0`.

| Saved-response replay | Covered pages | Repair crop pages | Repair crop time | Images selected | Phase 1 unresolved | Phase 2 unresolved records | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| FDIC | 21/21 | 5 | 916 ms | 5 | 9 | 16 | PARTIAL |
| IRS | 27/27 | 0 | 0 ms | 0 | 1 | 2 | PARTIAL |
| Math | 25/25 | 4 | 2,019 ms | 5 | 51 | 102 | PARTIAL |
| Library of Congress | 2/2 | 0 | 0 ms | 0 | 3 | 11 | FAILED |

All four replays made zero provider calls. Images selected counts requests the local plan could make under its allocation, and unresolved counts include deliberately held dispatch and publication issues. Repair crop time excludes classification and source audits, which can use their own local rendering. For comparison, the saved live math run rendered 15 repair crop pages in 8,839 ms and sent six images. The IRS replay recovered 36 physical grids and reduced the 93 numeric headings in the saved output to zero.

## Token forecast

The estimator uses the historical byte forecast for ordinary text and a digit-density adjustment for numeric-heavy payloads. The adjustment was checked across odd and even page groups in saved usage. It remains a forecast. Reservations and settlement still use UTF-8 byte capacity and the provider's actual token count respectively. [Batch estimator](../../backend/src/phase2/embedding/batch.py#L63)

| Saved payloads | Count | Previous forecast | New forecast | Actual | Reserved |
|---|---:|---:|---:|---:|---:|
| FDIC | 28 | 4,783 | 4,783 | 4,731 | 19,086 |
| IRS | 115 | 44,630 | 102,468 | 103,104 | 178,332 |
| Math | 64 | 14,332 | 14,332 | 14,780 | 57,247 |

The IRS aggregate error fell from 58,474 tokens to 636. Summed absolute error across individual payloads fell from 58,546 to 5,802. All 207 unique saved provider results matched their original payload hashes and token telemetry.

## Bounded live plan

Stop before paid execution. Reuse the saved native responses first. If an approved run needs new actual extraction, pin the Lambda version and provider settings from the original [preflight](2026-12-12-phase1-generalization-qualification.md#live-preflight), recheck the deployed limits and rates, and configure a four-attempt journal before dispatch. The dollar ceilings below remain proposed maxima.

| Stage | Scope | Ceiling |
|---|---|---:|
| Native ODL | At most four synchronous attempts, including uncertain calls and restarts. Persist and verify each raw response before moving on. | $0.150 |
| Selective repair | At most 16 attempts, 12 images, 64,000 input and 8,000 output tokens. Allocate before rendering and limit each job against the shared ledger. | $0.010 |
| Optional independent verification | Separate ledger, at most eight attempts, eight images, 32,000 input and 4,000 output tokens. Obtain independent source transcriptions first for otherwise unverifiable targets. | $0.005 |
| Embeddings | Inspect typed evidence and approve exact new manifests first. Reuse only hash-matching vectors. At most 400 attempts and 600,000 input tokens, with one attempt per payload. | $0.014 |
| Total | Stage ceilings are independent. | $0.179 |

Rank recoverable targets before allocating each document's share. An initial allocation may reserve two scan images, five grouped chart or other source crops, and five math images, with no IRS render required by the frozen targets. Unused slots stay available within the same hard cap after a new plan and review. Keep ambiguous outcomes partial. Compare native, deterministic and verified repair results against the unchanged expected targets before releasing the embedding stage.
