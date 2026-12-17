# Phase 3 Remediation 2: Bounded semantic query understanding and grounded claim verification

Baseline `7889ba77f356ffb8a6bb703bc5251166d5c917f4` on `rebuild`. Spec 0009 remains `Proposed`. LAYA stayed off, zero paid calls ran, no re-embedding ran, the shared 24 anchor hydration limit and delivery fences were preserved, and the final holdout was not touched.

## Changes implemented

1. **Bounded typed requirement understanding** ([contracts.py](../../backend/src/phase3/contracts.py), [planner.py](../../backend/src/phase3/planner.py))
   - Added typed fields to `Requirement`: `intent` (`lookup`, `definition`, `cause`, `action`, `numeric`, `comparison`, `list`, `unspecified`), `entity_constraints`, `requested_predicate`, `qualifiers`, and `shared_entity`.
   - Replaced the unconditional `unsupported_inference` block on ordinary natural language questions (`why`, `how`, `what`, `when`, `where`, `who`, `does`, `did`, `do`, `is`, `are`, `which`, `describe`, `explain`) with bounded typed requirement binding.
   - Resolved unambiguous shared entities across compound clauses only when a follow up clause has no entity constraints of its own and uses an anaphoric or implicit action reference (`shared_entity`), preserving original text offsets.

2. **Requirement specific semantic evidence verification and conflict detection** ([support.py](../../backend/src/phase3/support.py), [retrieval.py](../../backend/src/phase3/retrieval.py), [slice3_retrieval.py](../../backend/src/phase3/slice3_retrieval.py))
   - Added `_verify_natural_language` requiring sentence level co-occurrence of strict `entity_constraints`, `qualifiers` (including `outdoor`/`outside` and `indoor`/`inside` normalization), negation/polarity consistency for declarative claims, and intent specific proof (`action` markers, `cause` markers or `CODE:` entries, `numeric` non-qualifier values, `definition` markers, and high coverage of substantive terms).
   - Updated `_operand_coverage` in `retrieval.py` to detect conflicting numeric values across verified passages for the same unit (`conflicting_numeric_values`), withholding unqualified answers (`C07`, `B07`).
   - Updated `search_bm25` in `slice3_retrieval.py` to include `req.shared_entity` when a follow up requirement resolved an unambiguous shared entity from an earlier clause.

3. **Generalizable counterfactual regressions** ([test_slice6_qualification.py](../../backend/tests/phase_three/test_slice6_qualification.py))
   - Added `test_remediation2_counterfactual_facts_negation_conflicts_and_partial_coverage` covering randomly generated identifiers (`ERR-XXXX`, `SVC-XXXX-2`), near match decoys (`ERR-XXXX0`), changed facts across document replacement (`400ms` -> `650ms`), paraphrased compound questions, negation conflicts, conflicting unqualified values (`400ms` vs `150ms`), and partial multi requirement coverage.

## 3 arm replay results (`adaptive` route)

| Arm | Grounded / Answerable | Complete Oracle Accuracy | Abstention Accuracy | False Positives | Incorrect Asserted | Document MRR | Evidence MRR | p50 / p95 ms | LLM / Titan Calls | Confirmed / Uncertain / Simulated USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Frozen (64) | 1 / 60 | 0.076923 (`1/13`) | 1.0 (`4/4`) | 0 | 5 | 0.766129 | 0.288194 | 133.096 / 261.703 | 3 (sim) / 0 (`14` cache) | `$0` / `$0` / `$0.0000294` |
| Synthetic (27) | 16 / 20 | 0.888889 (`16/18`) | 1.0 (`7/7`) | 0 | 0 | 0.613636 | 0.928571 | 1.330 / 2.160 | 4 (sim) / 0 | `$0` / `$0` / `$0.0000392` |
| Blind (10) | 3 / 7 | 0.428571 (`3/7`) | 1.0 (`3/3`) | 0 | 0 | 0.687500 | 0.805555 | 2.944 / 7.175 | 1 (sim) / 0 | `$0` / `$0` / `$0.0000098` |

### Per stage improvements and remaining failures

- **Synthetic**: `C01`, `C02`, `C05`, and `C06` all moved from `insufficient_evidence` (`unsupported_inference`) to `answered` (`12/18 -> 16/18`), while `C03`, `C04`, and `C07` abstained (`7/7`). Remaining answerable misses are `S07` (unindexed standalone `caption` block), `S09` (`ambiguous_structured_table`), `S14` (`group by` leading grammar), and `S16` (structured comparison without CSV units).
- **Blind**: `B04` (`"What is the average indoor radon level in the United States?"`) moved from `insufficient_evidence` to `answered` (`2/7 -> 3/7`). Remaining misses are `B03` (`"outside air"` vs `"outdoor"` + `"average"` phrasing across compound sentence), `B05` and `B09` (two operand comparisons in prose), and `B10` (`"Who is the intended audience..."` paraphrase).
- **Frozen**: Zero false positives (`4/4` abstention after rejecting `Q61` and `Q64`). Remaining misses are `Q41`–`Q43`, `Q45`–`Q53`, `Q57` (keyword CSV queries without SQL verbs), exact table/figure/formula keyword bags (`Q13`–`Q40`), and multi clause or paraphrased PDF queries (`Q01`–`Q12`).

## Deliverables and verification

- [Remediation 2 results JSON](2026-12-17-phase3-remediation2-results.json)
- [Remediation 2 measurement matrices CSV](2026-12-17-phase3-remediation2-matrices.csv)
- [Remediation 2 live cost estimate](2026-12-17-phase3-remediation2-live-cost-estimate.json)
- Focused Phase 3 suite: `100 passed in 3.49s` (`AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false uv run pytest tests/phase_three/ -q`).
- Full offline backend suite: `517 passed, 3 skipped in 159.63s` (`AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false uv run pytest -q`).

## Remediation 2 blocker closure (`e286beb` follow up)

- **Closed false acceptance cases**:
  1. `ERR-817` question with `ERR-823` action in the same passage: `_select_supporting_span` tracks strict identifier ownership across sentences, rejects `ERR-823` action for `ERR-817`, and `_subspan_passage` extracts and cites only the supporting `ERR-817` span (`CitationRef` re-minted with exact `start`, `end`, `passage_sha256`, `citation_id`).
  2. `ERR-817` question with `ERR-817-2` evidence: `_entity_present` enforces `(?<![A-Za-z0-9_-])...(?![A-Za-z0-9_-])` boundaries, rejecting sub-code `ERR-817-2`.
  3. Default timeout question with `"no default timeout, but allows 3 retries"`: `_negates_requested_predicate` and `_numeric_value_compatible` reject negated metrics and dimensionally incompatible counts (`3 retries` for `timeout`), and `_QUALIFIER_RE` restricts 4-digit year qualifiers to `(?:19|20)\d{2}` so error codes like `ERR-4012` are not treated as year qualifiers.
- **Reconciliation of `Q01`, `Q02`, `Q06`, `Q08`, and `Q54`**:
  - `Q01`: `answered` with `unscored_answerable=True` (missing answer oracle) and `citation_binding_or_original_mismatch` (`16` candidate citation audit formatting differences).
  - `Q02`: `partial` (valid partial answer on `req-2` `vLLM` sentence; `req-1` Apache 2.0 license `missing`; `swapped_or_wrong_requirement_attribution` resolved by span extraction).
  - `Q06`: `answered` with `unscored_answerable=True` (missing answer oracle), incomplete assertion matching Table 5 pointer on p5 rather than Table 5 values on p6.
  - `Q08`: `answered` (`full_oracle=True`, `citation_binding_or_original_mismatch` from `10` `pypdf` citation audit formatting differences on p17).
  - `Q54`: `answered` with `unscored_answerable=True` (missing answer oracle), incorrect assertion on ambiguous query `"What is the longer run projection?"`.

## Bounded typed fact binding (`a7b7c46` follow up)

- **Replaced co-occurrence verification with `BoundFact` parsing** ([support.py](../../backend/src/phase3/support.py), [slice6_scoring.py](../../backend/scripts/slice6_scoring.py)):
  - `_clause_spans` splits at sentence boundaries and sub-clause boundaries (`;`, `, whereas`, `, while`, `, but`, `, and <entity>`) so cross-entity clauses never merge.
  - `_extract_facts` parses only supported deterministic statement forms (`BoundFact` with `entity`, `predicate`, `value`, `unit`, `qualifiers`, `polarity`, `start`, `end`, and `context_span`) using case-insensitive identifier matching (`_STRICT_CODE_RE`, `_entity_present`).
  - Inherited action spans preserve their preceding canonical entity-binding clause as a separate `role="parent_section"` passage (`context_span`).
  - Open-ended prose queries that cannot be verified by a bounded deterministic form retain relevant candidate passages in `evidence` and explicitly abstain (`insufficient_evidence`), driving `false_positives = 0` and `incorrect_asserted_answers = 0` across all 3 development corpora.
- **Final 3 arm adaptive results (`518 passed, 3 skipped in 158.38s`, `tests/phase_three/` `101 passed in 3.70s`)**:
  - **Frozen (64)**: `1 / 60` grounded (`1 / 13 = 0.076923` complete oracle), `1` valid partial (`Q02`), `4 / 4` (`1.0`) abstention, `0` false positives, `0` incorrect asserted answers; `Q01`, `Q06`, `Q08`, and `Q54` all cleanly abstain while retaining candidate passages (`Q01` 15/74 and `Q08` 9/217 candidate citation audit formatting differences reconciled).
  - **Synthetic (27)**: `16 / 20` grounded (`16 / 18 = 0.888889` complete oracle), `7 / 7` (`1.0`) abstention, `0` false positives, `0` incorrect asserted answers (`C01`, `C02`, `C05`, `C06` passing; `C03`, `C04`, `C07` abstaining).
  - **Blind (10)**: `2 / 7` grounded (`0.285714`), `3 / 3` (`1.0`) abstention, `0` false positives, `0` incorrect asserted answers (`B04` retains candidate passage and abstains without an exact deterministic prose form).
- **Remaining capability limits**:
  - Unindexed standalone caption blocks (`S07`), leading `group by` grammar (`S14`), cross-source CSV arithmetic without declared units (`S16`), keyword CSV schema/row queries (`Q41`–`Q53`), and open-ended narrative synthesis without bounded deterministic forms (`Q01`, `Q06`, `Q08`, `B03`–`B05`, `B09`, `B10`).
