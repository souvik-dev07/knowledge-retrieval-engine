# Phase 3 Slice 1 offline verification

Slice 1 uses the existing authenticated workspace boundary and a literal PDF passage request. The local endpoint is `POST /api/v1/workspaces/{workspace_id}/query/exact`. Its body accepts `query`, an optional committed `document_id`, and an optional exact Knowledge Map `section` title. The existing query endpoint retains its behavior. Set `PHASE3_STORE_DIR` to the directory used by Phase 2 publication, with `commits.sqlite`, `kmap.sqlite`, and `bm25/`. An unconfigured or inaccessible store yields 503. [Route](../../backend/src/api/workspace_boundary_routes.py), [exact lookup](../../backend/src/phase3/exact_lookup.py).

## Frozen scorer preflight

The scorer verifies the frozen benchmark hash `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`. It reruns the existing BM25, Dense, and historical reciprocal rank fusion using saved query vectors and committed indexes. It scores against canonical locators and streams the pinned dataset rows for the six structured cases. It reads no historical result files. SQLite and Qdrant open copies in temporary storage so the archived stores remain untouched.

Two independent runs gave byte identical reports with SHA-256 `d6768978cc4ae4bb8a4f55621f1017fd2326952f184b5579f2fd0c13203e8429`. The 60 answerable cases reproduced the historical per-case scorer v2 metrics and all four historical denominator tables. Structured verification matched six of six. The four unanswerable cases have candidate counts only. A ranking hit does not establish answerability. The historical v1 and v2 reports remain unchanged. [Frozen benchmark](2026-12-15-pre-phase3-benchmark-64.json), [scorer](../../backend/scripts/qualify_pre_phase3_evidence.py).

```bash
AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PYTHONPATH=backend/src \
  backend/.venv/bin/python backend/scripts/qualify_pre_phase3_evidence.py \
  --qual-dir "$HOME/kre-pre-phase3-qual-ccea806" > /tmp/kre-phase3-rescore.json
```

## Passage and delivery proof

Publication retains the PDF's canonical chunks and input manifest as immutable bytes in the same SQLite transaction as its commit pointer. Lookup pins the workspace snapshot and authoritative pointers together, scopes existing BM25 by committed generation before scoring, and hydrates only selected documents and exact canonical spans. The retained digest, search payload hash, source versions, page, and block offsets bind the answer and citation. A final read fences replacement and workspace revocation against live workspace ownership and source tombstones. Tests cover replacement before scoring and before delivery, source revocation in either store, missing and tampered retained artifacts, and release of query pins.

An offline probe republished the saved Mistral PDF artifacts into a disposable lexical store, removed the working files, and queried the retained bytes. The service returned the rolling buffer cache passage on page 2, block `72`, offsets `0–537`, passage SHA-256 `a23f79d8fded118153f569b2f8e8101e7e124c9c4a4da2f9dd2e8f5be09ade6f`. It also returned the sliding window attention passage on page 1, block `55`, offsets `0–708`. Both calls used zero providers and zero tokens. This probe exercised the service with saved real PDF artifacts. The authenticated route regressions use isolated fixtures. [Atomic publication](../../backend/src/phase2/pipeline/commit_store.py), [canonical span binding](../../backend/src/phase3/exact_evidence.py), [integration tests](../../backend/tests/phase_three/test_exact_lookup.py).

## Boundaries

The request is a literal narrative passage lookup. Structured execution, synthesis, Dense query retrieval, context expansion, and broader fallback remain later slices. Older commit pointers without retained canonical bytes fail closed. The slice retains prior bytes in the commit store and protects access with the delivery fence. Physical retention cleanup and deployed smoke tests were outside this qualification. Citation metadata identifies the exact span. A separate citation opening endpoint is outside this slice. LAYA stayed off. No provider calls, paid calls, or re-embedding ran.

## Regression result

The final offline backend regression suite completed with `426 passed, 1 skipped in 155.57s`. It ran with `AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PHASE1_LIVE_TEST=0` and local ASGI socketpair support for HTTP integration. The exact lookup route was absent at the starting HEAD. The new tests cover request authentication, workspace isolation, live replacement and deletion fences, immutable artifact retention, and withholding missing or tampered evidence.

## Slice 1 acceptance follow up

The scorer correction is isolated in commit `23045c2`. It validates committed PDF identities and chunked artifact digests, checks every eligible narrative input span against its anchor, text and physical pages, and refuses to score when a required saved artifact or index generation is missing. The original benchmark hash, both historical reports, and the byte identical recomputed report hash recorded above were preserved.

An additional lookup regression reproduced a page citation error for a paragraph merged across pages 3 and 4. Slice 1 now intersects the selected input span with the physical source spans and emits only the matching page's exact substring. The regression checks page 4, offsets, and a digest of the emitted text. A match that crosses physical pages is withheld by this single passage slice. A missing committed lexical generation returns 503 instead of an ordinary search miss. Tests also verify that a hard source selector cannot widen to a second authorized document and that excluded or unresolved text cannot supply the passage.

The offline Mistral probe retained page 2 block `72` and page 1 block `55`, with unchanged passage hashes and zero provider calls. The focused suite passed all 17 tests. Acceptance applies to offline Slice 1 only. Spec 0009 remains Proposed.

The complete offline backend suite after this follow up finished with `433 passed, 1 skipped in 153.44s`. LAYA remained off and no provider calls or query embeddings ran.
