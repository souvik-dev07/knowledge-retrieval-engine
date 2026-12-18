# Semantic Verification Architecture

This document defines the bounded semantic verification design separating deterministic exact verification from optional model assisted paraphrase verification.

## 1. Deterministic Verification (`support.py`)
* **Location**: [support.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/support.py)
* **What it verifies**: Exact quotations, strict error and service identifiers, bound numeric facts, units, qualifiers, negation, verified table cells, and non circular causal connectives (`because`, `due to`, `caused by`, `results from`, `arises from`, `triggered by`, `causes`, `triggers`, `leads to`, mid sentence `when`).
* **What was removed**: All hardcoded predicate synonym lists (`_PREDICATE_SYNONYMS`) were removed so deterministic verification never depends on benchmark vocabulary. Temporal clauses (`after`), conditional consequence clauses (`When X fails, Y`), circular tautologies, and meta discussion pointers (`is discussed in the appendix`, `remains a topic of ongoing engineering discussion`) are rejected structurally.

## 2. Bounded Model Assisted Semantic Verification (`semantic_verifier.py`)
* **Location**: [semantic_verifier.py](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/backend/src/phase3/semantic_verifier.py)
* **Disabled by default**: Preserves Spec `0009` authority and budget limits until explicitly enabled and approved.
* **Inputs and accounting**: Receives only the immutable `Requirement` text and the primary canonical `HydratedEvidence` passage, reserving tokens on the shared `PersistentUsageLedger` (`provider_budget.json`) before dispatch.
* **Fail closed validation**: Expects a typed `SemanticVerdictResponse` (`supported`, `contradicted`, `insufficient`, or `ambiguous`) plus a verbatim `supporting_span`. Any verdict other than `supported`, any fabricated `supporting_span` absent from the canonical passage, any missing entity/identifier, or any foreign identifier is rejected fail closed, and server minted `CitationRef` offsets bind strictly to the validated span.
