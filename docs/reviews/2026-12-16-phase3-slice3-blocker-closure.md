# Phase 3 Slice 3 blocker closure

Baseline `610ab4861dc9027a17e89904d507a31a99733346`. Spec 0009 remains Proposed.

## Retrieval and query embedding

- Dense search previously ran on the assumption that a committed generation would yield usable hits. Search failures could end the query, and empty or unbound results could retain the planned route in telemetry. The retriever now uses at most one BM25 search per requirement per scope when Dense is unavailable, fails, is empty, or has no verified result. A literal requirement also uses lexical fallback when its Dense passages do not support the requested form. General natural language still receives verified passages when answer verification is unsupported. Hybrid reuses the BM25 results it already requested. Scoped and wider passes retain the pinned workspace and hard document scope, the common deadline, the 24-anchor budget, and the delivery fence. Telemetry records the searches performed, the effective route, and fallback reasons. [Dense search](../../backend/src/phase3/slice3_retrieval.py), [canonical input verification](../../backend/src/phase3/hydration.py)
- The Titan seam previously accepted a call without a ledger and treated a missing query budget as an unconfigured account. The seam now requires a ledger, a query budget, and a price for the model and region. It rejects conflicting limits and caps the ledger scope at one call, including concurrent or repeated use of the same query ID with that ledger. The existing Titan reservation and settlement path still accounts for provider usage or uncertainty before another attempt can be considered. The existing ledger is process local. [Query embedding seam](../../backend/src/phase3/embedding_seam.py), [Titan reservation](../../backend/src/phase2/embedding/titan.py)

## Replay method

The 64 frozen cases contain 72 expected targets, including 54 eligible PDF targets. Strict typed scoring requires the expected document, physical page, content anchors and evidence type. Canonical strict matching uses primary passages. Content-grounded scoring keeps the document, page and content anchors and includes verified structural context. Lexical and Dense candidates resolve to their saved, version-bound indexed input records. Candidate scoring measures discovery from index text. Canonical scoring measures the actual verified passages returned. The scorer checks every passage in candidate evidence and claim evidence against the saved canonical blocks, including text, offsets, physical pages, and verified table row coordinates. It also checks publication identity and top-level citation attachment. Any failed check aborts the replay.

The Slice 2 evidence-conditioned abstention measure counts an answerable case only when every frozen target matches and the query returns insufficient evidence. The report gives the strict typed count and the corresponding content-grounded count. Neither count treats text presence as proof of entailment. Supported requirements and unsupported claims are reported separately. [Replay runner](../../backend/scripts/benchmark_phase3_slice3.py)

```bash
cd backend
AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PYTHONPATH=.:src \
  .venv/bin/python -m scripts.benchmark_phase3_slice3 \
  --archive ~/kre-pre-phase3-qual-ccea806 --out /tmp/slice3-replay.json
```

Frozen SHA-256 `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`. The replay uses the saved native vectors and local index publication. LAYA stayed off, and provider calls and re-embedding were both zero. Historical benchmark reports are preserved. [Historical results](2026-12-16-phase3-slice3-benchmark.json)

## Frozen results

The two runs agreed on every case and all non-timing summaries. The matched candidate and canonical totals were equal in each arm. The replay independently checked 80,632 emitted passages across the four arms, including repeats across requirements and queries.

| Requested arm | Strict typed recall | Content-grounded recall | Strict abstentions | Content abstentions | p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 18/54 | 37/54 | 14 | 31 | 137 / 277 ms |
| Dense with lexical fallback | 17/54 | 38/54 | 13 | 30 | 153 / 288 ms |
| Unweighted RRF | 18/54 | 39/54 | 14 | 31 | 147 / 243 ms |
| Adaptive | 18/54 | 37/54 | 14 | 31 | 145 / 296 ms |

Dense added the expected text for Q58 and Q59 on physical page 2 of the FOMC projections. Those passages failed the expected table type, and the structured operands remained outside this slice. Dense missed the Q09 narrative passage on physical page 16 of the same document. BM25 ranked it first and RRF ranked it seventh. Q09 had other verifiable candidates and the natural language request could not be judged by the literal verifier, so the Dense fallback criteria did not trigger. RRF retained the Q09 passage and added both content-only matches. Adaptive produced the same target coverage as BM25. The JSON records per-case route decisions, the zero-based target indices for gains and losses, first matching ranks, and candidate and canonical input counts gained or lost against BM25. [Per-case replay evidence](2026-12-16-phase3-slice3-verified-replay.json)

The explicit Dense arm executed lexical fallback in 45 cases covering 49 requirements. The RRF arm used BM25 as part of its planned route and recorded Dense insufficiency for 49 requirements. Adaptive recorded Dense insufficiency for six requirements and reused its planned lexical lane. Effective adaptive routes were 54 BM25, five Dense and 11 RRF.

The frozen cases produced zero supported requirements and zero unsupported claims across every arm. The regression controls establish positive literal support, fail closed accounting, and recovery with strict source binding. General answer coverage and Q09-like paraphrase misses remain open.

The focused Phase 3 suite passed 61 tests. The full offline backend suite passed 480 tests and skipped `tests/phase_one/test_upload_and_extractor.py::test_e2e_upload_once_and_extract_from_s3`, which requires live AWS S3 and ODL Lambda.
