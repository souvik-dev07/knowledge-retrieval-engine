# Phase 3 Slice 6 corrected qualification

Baseline `682227c7f03ddc2804d666944d93d4cabc5b820e`. Spec 0009 remains Proposed. Qualification changed the runners, scorer, tests and reports. The engine and both existing question sets were preserved. LAYA stayed off. Spent $0 and sent zero embedding or paid synthesis requests.

## Historical disposition

The historical JSON remains byte identical with SHA-256 `9476404c2ee72a910a79b2eddabeef8fa6db39f1ddb7c9546dd8001032de6d48`. The accompanying report now flags its invalid comparisons. The old 20-case arm assigned direct executor results a 0.5 ms latency, inserted selected sources into ranking, accepted substrings and partial answers, and checked revocation only after a tombstone was present. Its synthesis stub emitted free text using the retired protocol. The old 64-case matrix came from Slice 3 retrieval. These artifacts remain available for historical inspection. [Historical report and invalidation](2026-12-16-phase3-slice6-qualification-report.md)

## Corrected method

- All 64 archived questions and all 20 historical fixture questions run verbatim through `Slice5Retriever`, with no ground-truth plans. Seven additional synthetic-fixture questions ask about colliding identifiers without exposing expected answers. The seven manually specified executor controls have their own measured results and contribute zero ranked hits. Questions and source bytes alone enter the system under test. The scorer receives the detached answers and relevance judgments after the query returns.
- Timings use an external monotonic clock around each execution. Document rankings deduplicate emitted candidates by document. Evidence rankings deduplicate by committed input ID and bind matches to physical pages through the input manifest. Each candidate can earn one new frozen evidence judgment. Precision uses a fixed cutoff denominator and recall uses the total judged targets. Each matrix reports Precision@1, @3, @5 and @10, Recall at the same cutoffs, MRR and graded nDCG. Cases with no relevant judgments have no IR score.
- A complete answer requires every expected requirement and typed value, correct units and operation, and independently verified sources. Numeric answers are compared as exact rational values and the scorer replays the frozen CSV selection and lineage. Whole expected sentences are required for attributed PDF claims. Every surfaced citation undergoes publication, canonical and original-source checks. An unsupported source span earns no claim credit. Partial answers, wrong units, fabricated claims, and arbitrary text added to the rendered answer cannot count as complete. The historical frozen benchmark supplies retrieval anchors for most cases and a complete numeric answer oracle for Q44. Its verified answer rate is a lower bound over the full answerable set. [Scorer](../../backend/scripts/slice6_scoring.py), [Runner](../../backend/scripts/qualify_phase3_slice6.py)

## Results

Each requested route produced the same answer counts in the table. The blind and synthetic arms had no Dense vectors. The per-case effective route records when Dense or RRF requests fell back to lexical search. The archived arm used hash-matching saved query and document vectors.

| Arm | Cases | Verified complete / answerable | False negatives | False positives / negatives | False-positive rate | Strict abstention accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen original questions | 64 | 1 / 60 | 59 | 0 / 4 | 0% | 4 / 4 |
| Historical and new synthetic fixtures | 27 | 10 / 20 | 10 | 0 / 7 | 0% | 6 / 7 |
| Blind original ingestion | 10 | 2 / 7 | 5 | 0 / 3 | 0% | 2 / 3 |

The frozen answer was Q44, independently verified at 17,460 records. Its 59 misses remain visible even though the other frozen positives lack a complete answer oracle. The fixture arm includes one incorrect asserted answer. S13 emitted a numerical average of 150 without the required unit. Its direct executor control verified the stored exact fraction 300/2 and separately recorded the absent unit. S09 rejected an unbound PDF continuation in its direct executor control. S16 rejected arithmetic between operands whose units were unavailable. All seven direct executor controls passed.

C01 and C02 asked for diagnosis and operator action for ERR-4012 and ERR-4021. Both retrieved the labeled passages and withheld the answer. ERR-40121 and ERR-4099 returned no answer or relevant evidence credit. SVC-ALPHA-1 and SVC-ALPHA-2 also returned their relevant passages without certifying the answers. The ambiguous default versus production timeout question withheld any conclusion.

Candidate citation checks in the adaptive run audited 16,686 distinct citations across frozen questions, 92 across fixture questions and 103 across blind questions. Of those totals, 768 frozen candidate citations and six fixture candidate citations failed the conservative source check. The blind candidate checks had zero failures. Candidate verification failures remain visible in the per-case audit. They are excluded from complete grounded answers.

The adaptive synthetic queries produced four valid fixture presentations. A separate positive control accepted one atom-ID presentation and a negative control rejected one fabricated prose response. Both rendered the independently checked excerpt. Two concurrent controls paused a real mixed Slice 5 query in its synthesis adapter. Revoking its structured operand or replacing its narrative publication withheld the entire response while preserving the recorded attempt. Fixture execution measures contract behavior and establishes no live-model result.

## Retrieval matrices at a glance

| Corpus | Requested route | Document MRR | Evidence MRR | Document Recall@5 | Evidence Recall@5 | Monotonic p50 / p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | bm25 | 0.7661 | 0.3021 | 0.7581 | 0.3021 | 121.517 / 270.569 |
| Frozen | dense | 0.7661 | 0.1567 | 0.7581 | 0.1875 | 159.431 / 324.620 |
| Frozen | hybrid_rrf | 0.7661 | 0.2495 | 0.7581 | 0.2812 | 151.627 / 295.662 |
| Frozen | adaptive | 0.7661 | 0.2882 | 0.7581 | 0.3021 | 149.293 / 307.159 |
| Synthetic | bm25 | 0.6136 | 0.9286 | 0.6136 | 0.9286 | 1.454 / 2.878 |
| Synthetic | dense | 0.6136 | 0.9286 | 0.6136 | 0.9286 | 1.348 / 2.015 |
| Synthetic | hybrid_rrf | 0.6136 | 0.9286 | 0.6136 | 0.9286 | 1.356 / 2.555 |
| Synthetic | adaptive | 0.6136 | 0.9286 | 0.6136 | 0.9286 | 1.358 / 2.156 |
| Blind | bm25 | 0.4375 | 0.4722 | 0.5000 | 0.4167 | 2.514 / 8.155 |
| Blind | dense | 0.4375 | 0.4722 | 0.5000 | 0.4167 | 2.555 / 7.231 |
| Blind | hybrid_rrf | 0.4375 | 0.4722 | 0.5000 | 0.4167 | 2.526 / 7.241 |
| Blind | adaptive | 0.4375 | 0.4722 | 0.5000 | 0.4167 | 2.528 / 7.341 |

The frozen run has document judgments for 62 cases and eligible evidence judgments for 48. The corresponding counts are 22 and 14 for the fixtures, and eight and six for the blind corpus. The CSV provides every metric, route, category and expected source format with its denominator.

## Independent blind sources

The blind manifest was hashed before any engine processing. It freezes four original source hashes, ten original questions, expected values, physical PDF paragraphs, CSV physical rows, and the negative and unauthorized controls. The source hashes were absent from the archived qualification set. The pipeline processed two original EPA PDFs through local Poppler extraction and Phase 2 publication, and two original CSVs through the dataset pipeline. A separate PDF library checked physical source pages. Both PDFs remained partial. The public Palmer Penguins dataset supplied the two passing counts, 344 records and 152 records for the filtered species. The original IANA CSV was published only to the separate workspace. Its question returned unavailable with no foreign disclosure. This was credited to isolation. The strict abstention measure counts only insufficient evidence or clarification, so this unavailable response remains outside its numerator. The other blind positives missed through unsupported reasoning or unavailable binding, including the two average questions routed into structured binding without a matching dataset.

[Blind freeze and exact locators](fixtures/2026-12-16-phase3-slice6-blind.json) · [EPA fact sheet](https://www.epa.gov/system/files/documents/2023-01/Basic%20Radon%20Facts%20Factsheet.pdf) · [EPA publication guide](https://www.epa.gov/system/files/documents/2023-03/Radon%20Publications%20One-Pager.pdf) · [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) · [IANA registry](https://www.iana.org/assignments/http-status-codes)

## Replay and deliverables

[Per-case evidence](2026-12-16-phase3-slice6-corrected-results.json) · [All measurement matrices](2026-12-16-phase3-slice6-measurement-matrices.csv) · [Separate live cost estimate](2026-12-16-phase3-slice6-live-cost-estimate.json)

The original downloaded source bytes are retained in `/tmp/kre-s6-blind/sources`. To rebuild that directory, fetch the source URLs listed in the manifest and save under their listed filenames. The runner rejects byte changes, historical overlap, and altered blind judgments before ingestion.

```bash
cd backend
AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PYTHONPATH=.:src \
  .venv/bin/python -m scripts.qualify_phase3_slice6 \
  --archive ~/kre-pre-phase3-qual-ccea806 \
  --blind-manifest ../docs/reviews/fixtures/2026-12-16-phase3-slice6-blind.json \
  --blind-sources /tmp/kre-s6-blind/sources \
  --out /tmp/slice6-results.json --matrix-out /tmp/slice6-matrices.csv \
  --cost-out /tmp/slice6-live-cost.json
```

## Live qualification estimate

The proposed single adaptive blind pass has a conditional envelope of **$0.054824**, or **$0.055** rounded up. It includes two native ODL extractions, an allowance for four selective repairs, up to 200 document embedding calls, ten query embeddings, ten possible synthesis calls, and an S3 allowance. The local PDF artifacts admitted 13 inputs with a 5,091-token conservative bound, about $0.000102 for document embeddings alone. A fresh native extraction can change that input count. The conditional envelope caps the native document embedding stage at 1,638,400 tokens. It assumes 120 billed seconds per ODL invocation at 3,008 MiB and requires the deployed server-side timeout and regional rates to be verified. A client read timeout alone cannot establish that ceiling. Approval and a measured native post-extraction preflight remain pending before dispatch. [Titan V2 pricing](https://aws.amazon.com/blogs/machine-learning/get-started-with-amazon-titan-text-embeddings-v2-a-new-state-of-the-art-embeddings-model-on-amazon-bedrock/) · [Bedrock pricing](https://aws.amazon.com/bedrock/pricing/) · [Lambda pricing](https://aws.amazon.com/lambda/pricing/)

Native ODL, selective vision repair, blind Dense retrieval, raw log ingestion, PDF visual and grid qualification, and live model accuracy remain unavailable in this run.

## Regression verification

The focused Phase 3 suite passed 93 tests. The full offline backend suite passed 512 and skipped the live AWS S3 and ODL Lambda integration test. Scorer controls rejected an altered number, altered unit, invalid fraction, tampered lineage, partial result, swapped citation, citation ID inconsistent with the locator, truncated expected sentence, and fabricated prose.
