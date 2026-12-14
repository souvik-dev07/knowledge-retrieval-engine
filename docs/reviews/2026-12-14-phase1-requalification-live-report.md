# Phase 1 Bounded Live Requalification Report

## 1. Execution Context and Ceilings

- **Repository HEAD**: `97e64545afa839177873b52cd900631c3b88e05d` (`aa4ce3345c60c9d06cf27cf458a9a9c46c607116` code base) on `rebuild`
- **Preflight followed**: `docs/reviews/2026-12-13-phase1-pdf-requalification.md`
- **Frozen holdout manifest**: `docs/reviews/2026-12-12-phase1-generalization-holdout.json` (SHA-256 `18b5bec46b249405e4c7958ee5d84a68714cd0fb3040e38679d365fe329268fb`)
- **Workspace continuity note**: `/tmp` was cleared during the Dec 14 system reboot after an initial pre reboot selective repair pass (`13` calls, `$0.001428105`). All four frozen PDFs were re-downloaded and SHA-256 verified into persisted scratch storage, and bounded journaled ODL extraction (`ODL_ATTEMPT_JOURNAL`, `ODL_MAX_ATTEMPTS=4`) ran once to restore raw native ODL responses.
- **LAYA**: OFF. No production code changes. Preexisting edits in `backend/REFACTOR.md` and `backend/src/phase1/README.md` preserved untouched.
- **Evidence artifact**: `docs/reviews/2026-12-14-phase1-requalification-live-evidence.json`

## 2. Stage Spend vs Approved Ceilings

| Stage | Ceiling | Actual Calls / Invocations | Actual Tokens | Actual Cost (USD) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Native ODL (`odl-parser-lambda-prod`, `hybrid=True`, `save_images=False`) | $0.150 (4 attempts) | 4 journaled invocations | n/a | $0.001227 (`20,887` ms billed, `61.3556` GB-s) | PASS |
| Selective LLM Repair (`image_allocation`: finance 5, math 5, table 0, scan 2) | $0.010 (16 calls, 12 images) | 13 confirmed, 10 images, 0 uncertain | 20,371 input / 1,463 output | $0.001428105 (pre reboot run also `$0.001428105`, combined `$0.00285621`) | PASS |
| Optional Independent Verification | $0.005 (8 calls, 8 images) | 0 paid calls (no fabricated attestations; manual source inspection only) | 0 | $0.000 | PASS |
| Titan V2 Embeddings (`amazon.titan-embed-text-v2:0`, `1024` dims) | $0.014 (400 calls, 600,000 tokens) | 216 confirmed, 0 retries, 0 uncertain | 157,214 input | $0.00314428 | PASS |
| **Total (this complete run)** | **$0.179** | **233** | **177,585 input / 1,463 output** | **$0.005799385** (`$0.00722749` including pre reboot repair) | **PASS** |

## 3. Per Document Summary (Phase 1 and Phase 2)

| Document | Pages | ODL ms | Repair Calls / Images | Crop Pages / Render ms | Repair Wall ms | Blocks / Figures | Unresolved | Titan V2 Embedded / Cost / Wall ms | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `finance` (21 pp) | 21 / 21 | 3247.2 | 6 / 5 | 5 / 961.34 | 5460.83 | 385 / 5 | 4 | 23 / 23, `4,368` tokens, `$0.00008736`, `22210.02` ms | PARTIAL |
| `table` (27 pp) | 27 / 27 (page 27 `verified_page_furniture`) | 11121.6 | 1 / 0 | 0 / 0.0 | 6717.72 | 1,911 / 0 (`0` numeric headings) | 1 (`figure_not_aligned_to_markdown`) | 127 / 127, `138,161` tokens, `$0.00276322`, `127133.29` ms | PARTIAL |
| `math` (25 pp) | 25 / 25 | 8465.8 | 6 / 5 | 4 / 1903.94 | 7229.89 | 530 / 4 | 48 | 66 unique + 1 cached (`67/67`), `14,685` tokens, `$0.00029370`, `66089.92` ms | PARTIAL |
| `scan-loc-draft` (2 pp) | 2 / 2 (0 text) | 1185.3 | 0 / 0 | 0 / 0.0 | 34.39 | 8 / 0 | 3 (`empty_markdown` + 2 `independent_transcription_required`) | 0 / 0 | FAILED |

- **Vector integrity**: All `216` vectors in `titan_cache.sqlite` verified at `1024` finite dimensions with unit L2 norm (`|L2 - 1.0| <= 1e-4`) and `0` invalid vectors.
- **IRS numeric table coverage**: Admitted table inputs rose from `4` (in `7de39d7`) to `74` here, and numeric bracket headings dropped from `93` to `0`.

## 4. Eight Frozen Targets Evaluation

### Five Remaining Focus Targets
1. `finance-chart-7` (`finance.pdf`, page 10, `figure-309`, crop `[72.897, 453.692, 484.778, 685.478]`): **RECOVERED (PASS)**. Grouped chart crop produced a complete, accurate description containing title `"Unrealized Gains (Losses) on Investment Securities"`, both legend series (`"Held-to-Maturity Securities"` and `"Available-for-Sale Securities"`), unit `billions of dollars`, y axis range `-800 to 200`, and x axis `2006 to 2025`, with zero fabricated bar values.
2. `math-5` (`math.pdf`, page 3, `display-3-5-10847`): **TRUTHFUL WITHHOLD / FIDELITY MISS**. Detected in `plan.source_displays`, flagged `formula_structure_unverified`, and withheld from verified embeddings.
3. `math-7` (`math.pdf`, page 3, `display-3-7-19830`): **TRUTHFUL WITHHOLD / FIDELITY MISS**. Detected in `plan.source_displays`, flagged `formula_structure_unverified`, and withheld from verified embeddings.
4. `scan-opening` (`scan-loc-draft.pdf`, page 1, `ocr-1`): **TRUTHFUL WITHHOLD / OCR MISS**. Planned as `ocr-1` and held at `independent_transcription_required` (`FAILED`) because no trusted independent `RegionAttestation` exists and attestations were not fabricated.
5. `scan-close` (`scan-loc-draft.pdf`, page 2, `ocr-2`): **TRUTHFUL WITHHOLD / OCR MISS**. Planned as `ocr-2` and held at `independent_transcription_required` (`FAILED`) for the same reason.

### Three IRS Recovery Targets Check
6. `table-p3-last` (`table.pdf`, page 3, `panel-table-3-3960-6216`): **PASS**. `40` rows, last row verified as `2,975 | 3,000 | 299 | 299 | 299 | 299`.
7. `table-p4-first` (`table.pdf`, page 4, `panel-table-4-420-7590`): **PASS**. `60` rows, first row verified as `3,000 | 3,050 | 303 | 303 | 303 | 303`, with `0` numeric bracket headings in the document.
8. `table-sample` (`table.pdf`, page 3, `25,300` to `25,350`): **REGRESSION vs OFFLINE REPLAY**. Unlike the offline replay (`1,912` blocks, `panel-table-3-3924-7516`), the live run dispatched `heading_batch` (`1` call) which demoted `###### Your tax is—` on page 3, yielding `1,911` blocks where page 3 sample cells `1514` and `1520` remained `paragraph` blocks (`'2,795 2,801 2,807 2,813'`) rather than a structured `panel-table-3-*` grid (the `25,300` to `25,350` main table row on page 6 remained verified in `panel-table-6-2190-7590`).
