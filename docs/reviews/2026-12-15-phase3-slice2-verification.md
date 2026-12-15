# Phase 3 Slice 2 Verification

## 1. Scope and Baseline

* **Development baseline**: `008e435553260190abfdccc0fd8e7ba79ba927f9` (Slice 1 exact grounded PDF lookup)
* **Spec**: `docs/specs/0009-phase3-grounded-retrieval.md` (kept in `Proposed` status)
* **Controls**: `LAYA` off, zero paid calls, zero Dense retrieval, zero structured row execution, zero LLM planning, zero re-embedding.

## 2. Implemented Slice 2 Modules

* [contracts.py](../../backend/src/phase3/contracts.py): `Slice2QueryRequest`, `Requirement`, `QueryPlan`, `HydratedEvidence`, `RequirementCoverage`, `Slice2Telemetry`, `Slice2QueryResult`.
* [planner.py](../../backend/src/phase3/planner.py): Deterministic multi requirement decomposition (`decompose_query`) and acyclic DAG validation (`validate_dag`).
* [discovery.py](../../backend/src/phase3/discovery.py): Workspace wide Knowledge Map candidate discovery (`discover_candidates`) with hard `document_ids` scope enforcement.
* [hydration.py](../../backend/src/phase3/hydration.py): `CanonicalDocumentReader` progressive bounded context hydration (`parent_section`, `±2` `adjacent_block`, `page_caption`) strictly gated on `status == "evidence"` and physical page `CitationRef`s.
* [retrieval.py](../../backend/src/phase3/retrieval.py): `Slice2Retriever` with pinned workspace view, requirement aware BM25, one coordinated broader fallback, cross document coverage tracking (`answered` / `partial` / `insufficient_evidence` / `unavailable`), and live delivery fence.

## 3. Offline 64 Case Benchmark (Frozen Hash `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`)

| Slice | Cases | Ev Recall (No Hydration) | Ev Recall (With Hydration) | Avg Context Bytes | Avg Elapsed (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PDF Only | 40 | `0.6500` | `0.7500` | `12,513.2` | `59.79` |
| Index Eligible | 54 | `0.6667` | `0.7500` | `10,836.7` | `57.07` |

Boundary failure reproduction (`Q08`, `Q10`, `Q26`, `Q34`, `Q37`, `Q39`, `Q40`):
* `Q10`, `Q34`, `Q39` (`3 / 7`) recovered from `False` to `True` via bounded progressive hydration (`parent_section`, `adjacent_block`, `page_caption`).
* `Q40` (`unseen_fomc_sep_20241218` p4 `Figure 2`) remained truthfully unrecovered because the figure is `image_budget_deferred` (non admissible).
* `Q08`, `Q26`, `Q37` matched a higher ranked BM25 chunk on an earlier page whose local term overlap satisfied the query without triggering hydration on the target page.
