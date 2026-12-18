# 0009 Revision Proposal: Bounded Semantic Verification and Knowledge Map Planning

**Status:** Proposed
**Date:** 2026-12-18
**Base specification:** [0009-phase3-grounded-retrieval.md](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/specs/0009-phase3-grounded-retrieval.md) (`Proposed`)

## Summary

This revision defines the smallest justified extension to Spec `0009` for natural language queries that cannot be certified by deterministic exact matching alone. Both new stages remain disabled by default behind explicit configuration and require separate approval before live provider execution.

## 1. Bounded Semantic Verification Stage

* **Location**: [semantic_verifier.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/semantic_verifier.py) (`BoundedSemanticVerifier`), wired disabled by default into [slice5_retrieval.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/slice5_retrieval.py) and [boundary_adapters.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/api/boundary_adapters.py).
* **Inputs**: Only the immutable `Requirement` and primary canonical `HydratedEvidence` text.
* **Structured Output**: `SemanticVerdictResponse` (`supported`, `contradicted`, `insufficient`, or `ambiguous`), verbatim `supporting_span`, `claimed_entity`, `claimed_predicate`, `polarity`, and `causal_relation_present`.
* **Fail Closed Rules**:
  1. An LLM verdict plus a verbatim quotation never automatically proves factual support.
  2. Source authenticity (`supporting_span` present in canonical evidence) is validated separately from semantic entailment.
  3. Cross references (`_CROSS_REF_RE`), meta discussion pointers (`_META_DISCUSSION_RE`), temporal sequences (`after`), consequence clauses (`When X fails, Y`), circular restatements, polarity mismatches, missing qualifiers, missing numeric values, and foreign strict identifiers are rejected fail closed.
  4. At most one bounded attempt runs per unresolved narrative requirement, under the shared `PersistentUsageLedger` (`provider_budget.json`, `$0.10` USD qualification ceiling).

## 2. Optional Knowledge Map Assisted Query Planning

* **Location**: [kmap_planner.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/kmap_planner.py) (disabled by default).
* **Contract**: Receives bounded authorized Workspace Knowledge Map metadata and returns a validated typed execution plan without generating answer facts or bypassing canonical verification.
