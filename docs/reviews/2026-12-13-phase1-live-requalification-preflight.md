# Phase 1 live requalification preflight

**Approval pending.** The code under test is `aa4ce3345c60c9d06cf27cf458a9a9c46c607116` on `rebuild`. All four saved ODL responses and source PDFs were identified by SHA-256. LAYA was off. This preflight made zero provider calls, incurred $0, and established no live recovery. [Structured evidence](2026-12-13-phase1-live-requalification-preflight.json)

## Source checks

| Frozen target | Direct PDF observation | Dispatch disposition |
|---|---|---|
| `math-5` | Page 3 display (5) shows the initial KL term, the sum over (t > 1), and the negative log term with their three underbrace attachments. The full page confirms the outer brackets at the crop edge. | Literal LaTeX reference frozen before dispatch. Approval pending. |
| `math-7` | Page 3 display (7) shows both definitions, both radical bars and all three denominators. The padding shows part of the preceding display. The independent reference covers display (7) only. | A proposal containing the preceding display would fail the exact reference check. Approval pending. |
| `finance-chart-7` | Page 10 grouped crop shows the title, both legend labels, dollar billions, ticks 200 through −800 with signs, and endpoints 2006 and 2025. | Literal description frozen and bound to the grouped crop. Approval pending. |
| `scan-opening` | The opening words are legible on the first raster page. A full page also contains a visibly edited final line and a digital footer. | Withheld. The pinned OCR path expects a whole-page reference, and the opening anchor alone cannot verify that crop. |
| `scan-close` | The closing words are legible on the second raster page. The page also contains faint pencil text and a digital footer. | Withheld. The closing anchor alone cannot verify the whole-page crop. |

The math and chart references were written from the original rendered pages and corresponding production crops before any provider output. The exact-format verifier can reject differences in notation or wording even where the meaning agrees. The [structured evidence](2026-12-13-phase1-live-requalification-preflight.json) records each source, bound and crop digest. The five crops took approximately 5.69 seconds to render across four local page batches. A separate allowlist probe exercised only the three permitted request shapes against a local stub and left all three targets unadmitted.

## IRS controls and cache reuse

All three IRS targets matched a unique row in their own positioned source panel and remained typed evidence after fresh deterministic repair from the saved ODL response. Page 27 remained verified page furniture.

| Target | Page | Values in source column order |
|---|---:|---|
| `table-p3-last` | 3 | 2,975 · 3,000 · 299 · 299 · 299 · 299 |
| `table-p4-first` | 4 | 3,000 · 3,050 · 303 · 303 · 303 · 303 |
| `table-sample` | 3 | 25,300 · 25,350 · 2,807 · 2,575 · 2,807 · 2,708 |

All 208 historical payload rows matched their cached payload digests and source versions. They refer to 207 unique vectors. The current offline output has 79 cache-matched admitted inputs in a dry run and 143 inputs without matching vectors. No new embeddings were generated. The current offline output differs from the prior live outputs, so broader embedding work requires review of the exact new payloads.

## Optional paid stage

The first proposed paid step is at most one Nova Lite repair attempt each for the two formulas and the chart, with a shared $0.010 ceiling. Each request must carry the preflight crop digest. A persistent shared ledger, an exclusive run lock, and one-attempt scopes preserve bounds across restarts. The probe used a local stub. New ODL extraction, paid independent verification and embeddings are outside this approval request. The original $0.179 total ceiling and individual stage limits remain in the [bounded plan](2026-12-13-phase1-pdf-requalification.md#bounded-live-plan).

Local evidence, original crop bytes, receipts and scratch scripts are in `/tmp/kre-live-aa4ce33/`.
