# Live Canary Execution Plan

This plan prepares a small representative development canary for you to run once you explicitly approve live provider calls. No paid calls have been run yet, `LAYA` stays off, and the untouched final holdout stays separate.

## Canary coverage (12 queries across 6 development sources)

1. Two narrative PDF questions (including one multi-sentence paraphrase).
2. Two PDF table lookup questions (cell values with headers and units).
3. Two PDF formula questions (variable definitions and error ranges).
4. One PDF figure caption question.
5. Two CSV structured questions (one aggregation and one schema question).
6. Two plain text or log error identifier questions (near-match codes like `ERR-4012` vs `ERR-4021`).
7. One negation or unanswerable control question (verifying strict abstention).

## Provider configuration

* **ODL PDF Extraction**: `odl-parser-lambda-prod` in `ap-south-1` (`hybrid=True`, `save_images=False`), used only when `PHASE3_USE_ODL=true`.
* **Dense Embeddings**: `amazon.titan-embed-text-v2:0` in `ap-south-1`, `1024` dimensions, normalized cosine similarity (`$0.02` per `1M` input tokens).
* **Bounded Semantic Verification and Synthesis**: `apac.amazon.nova-lite-v1:0` (`$0.06` per `1M` input tokens, `$0.24` per `1M` output tokens), gated by `PHASE3_ENABLE_SEMANTIC_VERIFIER` (disabled by default) and `UsageLedger` (`provider_budget.json`).

## Call bounds, token limits, and hard budget

* **ODL extraction**: `3` PDFs (`<= 3` Lambda invocations, bounded by `ODL` attempt cap `2` per document).
* **Titan V2 document embeddings**: `<= 250` newly admitted or changed chunks across `3` PDFs (`<= 120,000` input tokens, `<= $0.0024` USD).
* **Titan V2 query embeddings**: `12` queries (`<= 1,500` reserved input tokens, `<= $0.00003` USD).
* **Bounded semantic verification**: at most `1` attempt per unresolved narrative requirement, `256` max output tokens (`<= 24` calls, `<= 48,000` input tokens, `<= 6,144` output tokens, `<= $0.0044` USD).
* **Answer synthesis**: at most `1` attempt per answered query (`<= 12` calls, `<= 24,000` input tokens, `<= 3,072` output tokens, `<= $0.0022` USD).
* **Total estimated cost**: under `$0.01` USD.
* **Hard qualification ceiling**: `$0.10` USD enforced via `PersistentUsageLedger` (`provider_budget.json`), failing closed before dispatch if exceeded.

## How you can run it later

When you are ready to run live calls, set `PHASE3_USE_ODL=true`, `PHASE3_ENABLE_LIVE_TITAN=true`, and `LAYA_ENABLED=false` against a fresh isolated workspace directory, keeping the final holdout untouched until the engine and scorer are frozen.
