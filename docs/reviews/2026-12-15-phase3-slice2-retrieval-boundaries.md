# Phase 3 Slice 2 retrieval and verification boundaries

**Starting revision:** `6e47274b2265716fab8bc39fe6e17dd287193e00` on `rebuild`

The starting code skipped discovery when the planner marked an inference unsupported. Hydration then discarded passages unless their text satisfied the request's literal support rule. The natural language regression reproduced the missing retrieval result even though the temporary Phase 2 index contained a relevant, canonical passage.

## Implemented boundary

1. **Candidate relevance.** Existing scoped BM25 ranks committed generation locators. A planner limitation on reasoning keeps its coverage reason while permitting discovery. The result records authorized candidate IDs independently.
2. **Canonical integrity.** Hydration checks retained publication identity, the indexed payload hash, manifest lineage, canonical block eligibility, parent span limits, and physical page offsets. It returns attributed passages independently of whether they answer the question. Round-robin hydration lets multiple requirements share one 24-anchor budget. A structural expansion follows one committed immediate section and one explicit, canonical caption or continuation relationship. Unrelated same-page blocks and unresolved evidence are withheld.
3. **Requirement support.** Deterministic tests evaluate already hydrated canonical passages. Exact quotations and compatible typed comparison operands can pass. Keyword hits, a linked caption alone, and other candidate excerpts do not establish an inference. A regression disables claim verification and shows that the ranked locators and hydrated passages remain identical.
4. **Final claim verification and delivery.** The service emits only verified support passages in `claim_evidence` and only those citations at the top level. Candidate passages carry their own citations. Unsupported and conflicting outcomes retain their explicit coverage status. One live authorization and publication fence covers every document contributing returned candidate metadata or evidence. A concurrent deletion test also checks the candidate-only path. No answer synthesis was added.

[Discovery gate](../../backend/src/phase3/planner.py#L39), [canonical reader](../../backend/src/phase3/hydration.py#L93), [structural expansion](../../backend/src/phase3/hydration.py#L177), [claim verifier](../../backend/src/phase3/support.py#L70), [delivery fence](../../backend/src/phase3/retrieval.py#L112).

## Frozen replay

The same 64 cases contain 72 expected targets, including 54 PDF targets eligible for this slice. Candidate recall uses ranked input text and its indexed pages. Canonical recall matches the frozen normalized substring anchors in verified source passages on the expected physical page. Verifier support is counted separately. The runner audits every emitted canonical passage against the saved block, exact offsets, digest and physical page, and detects supported coverage without attributable claim evidence. The frozen answerability label counts global false abstentions. The narrower evidence-conditioned count requires every expected target in the withheld case to match verified canonical evidence. This count measures available evidence against the oracle and does not independently certify that a requested inference follows.

| Measure | Literal hydration | With structural expansion |
| --- | ---: | ---: |
| Ranked candidate targets, all / eligible PDF recall | 18/72 · 25.00% / 18/54 · 33.33% | 18/72 · 25.00% / 18/54 · 33.33% |
| Verified canonical targets, all / eligible PDF recall | 10/72 · 13.89% / 10/54 · 18.52% | 10/72 · 13.89% / 10/54 · 18.52% |
| Cases with verified source passages | 64/64 | 64/64 |
| Structural passages attached | 0 | 53 |
| Supported requirements | 0/74 | 0/74 |
| Unsupported claims emitted | 0 | 0 |
| False abstentions against all answerable labels | 60/60 | 60/60 |
| Evidence-conditioned false abstentions | 9 | 9 |
| Maximum hydrated anchors | 24 | 24 |

For Q08, Q26, and Q37 the replay surfaced verified excerpts on the expected pages 17, 16, and 5. The excerpts did not satisfy all frozen target anchors. The causal inference in Q08, the unverified table grid in Q26, and the unresolved figure in Q37 remain unclaimed. Structural expansion returned additional attributed context without increasing strict target recall on this set. Independent positive controls verify supported excerpts and compatible comparison operands, and negative controls cover unverified inference, irrelevant neighbors, citation provenance and candidate-only revocation.

```bash
AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PYTHONPATH=backend:backend/src \
  backend/.venv/bin/python backend/scripts/replay_phase3_slice2.py \
  --archive "$HOME/kre-pre-phase3-qual-ccea806" > /tmp/slice2-boundaries.json
```

The frozen benchmark SHA-256 remains `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`. Historical benchmarks and reports were preserved. [Replay runner](../../backend/scripts/replay_phase3_slice2.py), [sanitized per-case evidence](2026-12-15-phase3-slice2-boundaries-evidence.json).

Two independent replays of the saved archive produced byte-identical sanitized output. The evidence JSON SHA-256 is `6cf4cb1a88599685aa90ebfe02ce1b9b5decb83d0d0c24d58914374dd86c1c04`.

The focused Phase 3 suite passed all 43 tests. The full offline backend suite passed 459 tests and skipped `tests/phase_one/test_upload_and_extractor.py::test_e2e_upload_once_and_extract_from_s3` because it requires live AWS S3 and ODL Lambda.

LAYA stayed off. No paid calls, Dense retrieval, LLM planning, structured query execution, or re-embedding ran. Spec 0009 remains Proposed, and Slice 3 was outside this work.
