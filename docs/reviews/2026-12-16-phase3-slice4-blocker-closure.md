# Phase 3 Slice 4 correctness and integration

Baseline `4b1112ed7fb85debd54f20097144e556f3b031f5`. Spec 0009 remains Proposed.

## Changes

- The coordinator binds each original requirement against committed Knowledge Map metadata. Source, sheet, grid and column selectors must resolve uniquely. The allowlisted grammar supports explicit projections, predicates, sorting, counts, numeric aggregates, grouped counts and sums, and arithmetic with explicit operands. A submitted plan is checked against that binding before execution. Unknown requirement IDs and conflicting source, filter, operation or operand selections are rejected. Paging, display scale and tighter resource limits are execution controls. [Plan binding](../../backend/src/phase3/structured_binding.py#L204)
- Numeric execution keeps exact fractions through arithmetic. When a scale is requested, it rounds the final display using round half to even. Recurring results without a scale display as a fraction. Invalid predicate operands, comparisons over mixed column types, and nonnumeric grouped sums are rejected. Missing source units cannot be supplied by a plan, and cross-source arithmetic with unknown units is withheld. Stored fractional percentages and printed PDF percentages cannot be combined without compatible representation metadata. Multi-column sorting preserves secondary keys and physical record order for ties, with nulls last. Exact arithmetic stops on numeric inputs beyond the 1,000 digit or exponent bound. [Structured execution](../../backend/src/phase3/structured_executor.py#L287), [arithmetic](../../backend/src/phase3/structured_executor.py#L865)
- A multi-page PDF grid must start at the committed root and follow the complete declared continuation chain. Every grid must be verified, and physical pages, row numbers and cell coordinates must reconcile. A matching header cannot join independent panels. The archived IRS panels can be selected as individual grids, and their attempted unbound join is rejected. [Grid validation](../../backend/src/phase3/structured_grid.py#L202)
- Structured and narrative requirements share one authorized workspace snapshot and one deadline. Structured operands share the row, group and working memory limits. Narrative retrieval retains its 24-anchor limit and skips requirements assigned to the structured executor. Delivery fences all contributing sources, including complete selections with zero matching rows, and preserves settled provider telemetry if the resulting evidence is withheld. [Coordinator](../../backend/src/phase3/slice4_retrieval.py#L145)

## Replaying lineage

Each structured result includes the bound execution plan, exact value or fraction, selection hash, scan counts, and a source locator. Each lineage entry binds the workspace, document, publication, source and published versions, artifact, sheet or ordered grid blocks, and the stable IDs of the columns used in projection, predicates, grouping, sorting or aggregation. Its plan digest uses the canonical JSON plan with the cursor elided. Pagination also binds the exact verified matched selection.

To independently check the selection digest, stream the committed source in physical order and apply the recorded predicates. For each matching row, serialize the sequence `[block_id, row_number, physical_page, selected_cell_coordinates, selected_cells]`. Cells appear in source column order and use `[kind, is_null, display, unit]`. Dataset rows use null block and page values and an empty coordinates array. Use UTF-8 JSON with sorted keys, ASCII escaping, and compact separators. Feed each row's binary SHA-256 digest into a second SHA-256 in physical row order. An aggregate verifier can recompute the exact operands from the same stream. Tests independently recompute both a count selection and a filtered numeric selection digest. [Lineage contract](../../backend/src/phase3/structured_contracts.py), [Cursor and selection implementation](../../backend/src/phase3/structured_executor.py)

## Offline qualification

```bash
cd backend
AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PYTHONPATH=.:src \
  .venv/bin/python -m scripts.qualify_phase3_slice4 \
  --archive ~/kre-pre-phase3-qual-ccea806 --out /tmp/slice4-qualification.json
```

- Manual-plan executor fixtures passed 13 of 13. They cover CSV selections, an independently verified aggregate and selection digest, verified PDF grids, rejection of an unbound PDF join, and rejection of cross-dataset arithmetic with unknown units. These fixtures measure execution of an explicitly authored selection.
- The original-question run submitted all 64 frozen queries verbatim. Q44 answered `17,460` from the population CSV, with independent full-row and digest verification. The other 63 cases yielded insufficient evidence, and no frozen unanswerable case received an answer. Verified retrieval independently checked 15,972 passages and matched 18 strict PDF targets. The structured result matched one CSV target. The frozen target values are read only after the question has executed. [Qualification runner](../../backend/scripts/qualify_phase3_slice4.py)
- Two independent runs produced byte-identical output. The [per-case replay evidence](2026-12-16-phase3-slice4-verified-replay.json) has SHA-256 `0151e58e20043f494abad92fd6abe579c1d9493030877436129f2a64c2c1ea89`. The frozen benchmark SHA-256 is `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`. Historical reports are preserved. LAYA stayed off. All runs used local artifacts and indexes with zero paid calls or re-embedding.

The deterministic grammar requires unambiguous source labels and operands. Free form row clues, schema questions, and cross-source comparisons without an explicit calculation remain unresolved. The historical qualification measures execution of manually specified plans. [Historical qualification](2026-12-16-phase3-slice4-qualification.json)

The focused offline Phase 3 suite passed 68 tests. The full offline backend suite passed 487 tests and skipped `tests/phase_one/test_upload_and_extractor.py::test_e2e_upload_once_and_extract_from_s3`, which requires live AWS S3 and ODL Lambda.
