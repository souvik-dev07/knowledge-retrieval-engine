# Live Canary Execution Plan

This plan prepares the initial 12 query Phase 3 live baseline canary for your approval. No paid calls have been run yet. Optional semantic verification, Knowledge Map LLM planning, and `LAYA` stay disabled for this initial live baseline and will be qualified separately.

## Frozen canary inputs

The frozen 12 query manifest lives at [2026-12-22-phase3-live-canary.json](file:///home/swyra/Desktop/Projects/knowledge-retrieval-engine/docs/reviews/fixtures/2026-12-22-phase3-live-canary.json), covering:

1. Two narrative PDF questions (`LC01`, `LC02`).
2. Two PDF table questions (`LC03`, `LC04`).
3. Two PDF formula questions (`LC05`, `LC06`).
4. One PDF figure caption question (`LC07`).
5. Two CSV structured questions (`LC08` count, `LC09` schema).
6. One log exact identifier question (`LC10`, `ERR-4012` vs `ERR-4021`).
7. One negation control (`LC11`).
8. One unanswerable control (`LC12`).

## Reconciled provider limits, retries, and costs

| Component | Configuration | Max calls / retries | Reserved tokens | Estimated max cost (USD) |
|---|---|---|---|---|
| ODL Lambda extraction | `odl-parser-lambda-prod` (`ap-south-1`, `hybrid=True`, `save_images=False`) | `3` PDFs (`<= 2` attempts per doc) | N/A | `$0.0060` |
| S3 upload and staging | Virtual host `s3v4` | Minimal PUT/GET for `3` PDFs | N/A | `$0.0005` |
| Titan V2 document embeddings | `amazon.titan-embed-text-v2:0`, `1024` dims, cosine | `<= 250` chunks (`max_attempts=1`) | `<= 120,000` input | `$0.0024` |
| Titan V2 query embeddings | `amazon.titan-embed-text-v2:0`, `1024` dims, cosine | `<= 12` queries (`max_attempts=1`) | `<= 1,500` input | `$0.00003` |
| Optional semantic verifier | Disabled for initial baseline | `0` | `0` | `$0.00` |
| Optional KMap LLM planner | Disabled for initial baseline | `0` | `0` | `$0.00` |
| `LAYA` | Disabled (`LAYA_ENABLED=false`) | `0` | `0` | `$0.00` |
| **Total estimated max** | | | | **`$0.00893`** |
| **Hard qualification ceiling** | `PersistentUsageLedger` (`provider_budget.json`) | Fails closed pre dispatch | | **`$0.10`** |

## Preflight command (zero paid calls)

```bash
cd backend && AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PYTHONPATH=src:. uv run python scripts/run_live_canary.py
```

## Abort conditions and resumable artifacts

Execution aborts immediately if:

* Any `PersistentUsageLedger` reservation would exceed the `$0.10` hard ceiling.
* Any foreign workspace citation or tombstoned document is disclosed.
* More than `1` Bedrock retry or more than `2` ODL attempts occur per document.
* Either unanswerable control (`LC11`, `LC12`) returns `status="answered"`.
* `LAYA_ENABLED=true` or `PHASE3_ENABLE_SEMANTIC_VERIFIER=true` is set during the baseline run.

Resumable state is persisted under `--out-dir` in `provider_budget.json`, `titan_cache.sqlite`, `commits.sqlite`, `kmap.sqlite`, `bm25/`, `qdrant/`, and `canary_results.json`.

## Live execution command (requires your explicit approval)

```bash
cd backend && PHASE3_USE_ODL=true PHASE3_ENABLE_LIVE_TITAN=true PHASE3_ENABLE_SEMANTIC_VERIFIER=false LAYA_ENABLED=false PYTHONPATH=src:. uv run python scripts/run_live_canary.py --execute --confirm-paid-approval --out-dir /path/to/canary_ws
```
