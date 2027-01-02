# KRE5 migration qualification — 2027-01-02

Status: **Local candidate; not merged, not deployed, not live-qualified.** The original `rebuild` checkout at `eb4a047` is clean. The new uppercase KRE working tree was imported as-is (including existing uncommitted source changes) into the isolated branch `migration/kre-five-phase-20270102`. See `source_manifest.json` for exact upstream source hashes. Prior saved reports describe their historical repository/snapshot, not this checkout.

## Implementation

- The new 81-file engine lives in `src/kre_core/` with explicit package imports to avoid old `phase1`/`phase2`/`phase3`/`aws` module collisions. Namespaced tests and unchanged frozen benchmarks live in `kre5_validation/`.
- `KRE5_STORE_DIR` selects the new isolated index, workspace-scoped ingestion, existing workspace query, frontend `/query` and `/query/stream` adapters. Legacy answer caches and exact lookup do not silently fall back when the switch is active. The original legacy implementation is retained for rollback; no existing source files were physically deleted. The configuration is not activated on the original checkout.
- The migration wrapper retained the original CSV/XLSX bytes for structured registration, uses existing DOCX/PPTX native adapters and controlled XLS conversion, revalidates workspace ownership, source versions, committed artifact digests and tombstones, and blocks test-registry identity in production. Document source hashes are bound to the original source version. New route authentication was exercised with local test identities, not a deployed identity provider or signed-in browser.
- Offline query mode explicitly disables Nova generation, semantic verification, LLM planning, LAYA, bounded recovery and live query embeddings. PDF ODL on new ingest is guarded by the explicit local-only `KRE5_ENABLE_ODL` switch; no AWS calls were made here. This candidate does not qualify live service or production deployment.

## Tests actually executed

| Suite | Passed / total |
|---|---:|
| Phase 1 | 31/31 |
| Phase 2 | 31/31 |
| Phase 3 | 23/23 |
| Phase 4 | 26/26 |
| Phase 5 | 7/7 |
| New-core cross-phase regressions | 191/191 |
| New migration/security/HTTP controls | 10/10 |
| Existing old API regression controls, migration mode off | 11/11 |
| **Total** | **330/330** |

New-core suite also passed 309/309 in both environments before bridge changes. The final suite uses the original repository's Python environment. Provider calls were explicitly blocked. HTTP tests are real local ASGI routes, not remote deployments; repositories and live-provider transport are local fixtures or mocks.

## Frozen corpus offline diagnostic

The two CSV mismatches were LF/CRLF normalization; restored the exact CRLF bytes only in the isolated fixture copies, verified all 17 source hashes/lengths, and kept the original repositories unchanged. Ten PDF documents use previously saved extraction receipts normalized against the original PDFs; seven non-PDF sources processed locally. New generation `gen_f5b307e2d783`: 6,090 regions (5,738 verified, 344 uncertain, 8 rejected), 1,744 chunks, 1,738 BM25 records. Old `gen_3245e40f2e2a` and its live runner/result data are absent. Existing cache has 126 matching keys out of 1,151 unique Titan-eligible inputs; 1,025 unique new vectors needed, at most 1,030 missing chunks and ~199,455 estimated input tokens, before query embeddings. Reuse is keyed by the actual existing core cache scheme; no new vectors fabricated.

Frozen 60-question run with no generation: 55 retrieval-complete, document Recall@10 90.18%, source+locator Recall@10 76.79%, 44 Phase 4 packets ready, 40 gold evidence delivered, 1 verified answer, 6/60 frozen scorer v2/v3 grounded including correct refusals/partial support, zero operational errors, zero invalid citations among one returned citation, zero provider calls. This is NOT a live benchmark or a comparison with historical 51/60. Recall averages per question, matching gold source/page targets among top 10 primary items per requirement (56 questions with resolvable gold sources); it is not a global fused ranking. The initial old-API bridge run at 15/60 was interrupted after identifying redundant per-query dataset loading. The full pinned replay loaded the identical dataset registry once in 5.068 s, ran 60 in 9.298 s, and matched the first 15 answers, statuses and citations exactly. Core p50/p95 70.376/114.697 ms excludes registry loading, API network and providers. The actual UI-facing service still reloads the registry per request; a bounded generation-scoped cache is an outstanding performance improvement.

Artifacts (local ignored run directory): `replay_20270102_a/phase1_2_audit.json`, `snapshot_summary.json`, `raw_questions_only_results.json`, `pinned_questions_only_results.json`, `scored_report.json`. Raw outputs preceded scoring. The question and ground-truth SHA-256 match the frozen manifest. No scorer or question content changed.

## Remaining work before cutover

1. Recover the historical full dense snapshot if available or explicitly approve generation of missing Titan vectors and a bounded Nova-enabled replay. Full live model dispatch is not enabled in the migration adapter. The existing engine's provider contracts are imported; live runtime wiring, budgeting, pacing and regression qualification must be verified before cutover. No production accuracy gain is claimed.
2. Authoritative production identity adapter (existing old registry is test-only), persistent deployment storage, concurrent publication/version/authorization race controls, and real frontend/browser qualification. Legacy routes are still available with migration switch off. No deployment, merge or push authorized.
3. Reusable dataset registry needs bounded caching keyed by generation and authorized source scope, with fresh authorization checks; no global stale cache introduced.

## Approved live requalification — completed 2027-01-02

The user approved a hard $0.05 maximum. Revalidated the original three-document vector artifact and contextual text, not merely text hashes. 125 unique contexts reused from the preserved vector artifact, 1,027 new unique embeddings; two service throttles from initial burst, each retried once visibly at slower pacing. All 1,156/1,156 eligible chunks have genuine compatible Titan vectors, zero missing or mismatched. Committed separate dense generation `gen_b4a05a16a0d1`, preserving canonical documents, regions, chunks and BM25, with copied Knowledge Map links and new manifest. No ODL or source re-ingestion. The 60 frozen questions ran exactly once in this dense generation using actual Titan v2 query vectors and Nova Lite planning, semantic verification, scalar planning and answer generation, LAYA and bounded recovery off. All raw responses recorded before the key was read; frozen scorer v2 and v3 unchanged.

| Metric | Result |
|---|---:|
| Retrieval coverage | 55/60 |
| Document Recall@10 / MRR@10 | 90.18% / 0.7124 |
| Source+locator Recall@10 / MRR@10 | 79.46% / 0.4349 |
| Phase 4 ready | 49/60 |
| Complete gold evidence delivered | 50/60 |
| Asked intent | 49/60 |
| Both frozen scorers strict grounded | 48/60 (80%) |
| Verified-answer delivery states | 48/60 (43 independently scored passes) |
| Valid abstention/guidance/clarify credited | 5 |
| Invalid citations flagged | 0 of 78 returned |
| Operational query errors | 0 |
| Phase 5 core latency p50 / p95 | 3.838 s / 7.810 s |
| Full query wall p50 / p95 | 4.183 s / 8.166 s |

Twelve scorer failures: seven lacking complete gold evidence in final packet, five with gold delivered but scorer failure. Structured aggregates 10/10, structured lookup 5/5, semantic 17/20, PDF table 5/8, PDF calculation 1/2, multi-source 2/5, comparison 1/2, mixed join 2/3, remaining expected refusal/clarify/partial controls 5/5. A real unsafe answer was demonstrated independently: Q054 produced Potdar as chairman, but original PDF page 4 identifies him as acknowledged assistant and Narendra Jadhav as chairman. Other lexical-proxy failures have not been independently adjudicated; frozen score preserved.

| Model stage | Attempts | Confirmed | Input tokens | Output tokens | Conservative USD |
|---|---:|---:|---:|---:|---:|
| Titan document | 1029 | 1027 | 264815 | 0 | 0.01077060 |
| Titan query | 60 | 60 | 1075 | 0 | 0.00004300 |
| Nova Lite | 76 | 76 | 211864 | 8362 | 0.02943744 |
| Total | 1165 | 1163 | 477754 | 8362 | 0.04025104 |

All attempts settled; two document-throttle attempts held as uncertain conservative reservations, zero pending, zero Nova throttle or budget denial. Approximate billed confirmed usage at published base list rates $0.02003652 (not invoice); conservative accounted total $0.04025104 below approved $0.05. The run used 21 semantic calls, 1 scalar-planning call, 31 generation calls and 23 other Nova structured-plan calls. Query wall duration 319.94 s, includes safe pacing. Raw output, dense manifest, actual provider-event reserve/settle ledger and score report retained under ignored `live_replay_20270102/`. No future paid work or automatic retry.

This live benchmark matches the historical new KRE mode-A score 48/60, but the rebuilt source/index generation is not identical to the historical best 51/60. It does not reach the >=56/60 qualification target. Original repository and new source checkout remain unchanged; no commit, merge, push, deploy or default production cutover. This run qualifies the imported live engine and benchmark harness locally, not the old authentication service's production identity or deployed API.

## Follow-up debugging — 2027-01-02 (zero new provider calls)

All 12 failed live cases traced using saved production results and exact source artifacts. Implemented in the isolated migration checkout:
- `phase1/pdf/native_table_proof.py` exact rectangular native-grid proof (row order, cell contents, disjoint physical columns, bounds, unique headers), explicit Phase 1 table repair wiring and legacy normalization backfill only with a hash-verified native PDF. No blanket trust promotion. On the actual attention paper, Table 1 and its row become verified; the value 0.539 is physically proved. On the same 17-document frozen corpus, 5,738→5,740 verified regions; uncertain 344→342, rejected 8 unchanged; 1,744 chunks unchanged.
- `phase3/planner.py` strict numeric equality shorthand for row-count clauses, with schema binding and ambiguity checks unchanged. Q148 full 17-source scope now deterministically executes 25 records (R1), rather than requiring Nova planning for the shorthand. Negative controls decline OR and compound shorthand.
- `phase4/verifier.py` mixed semantic review now receives independently verified structured execution evidence, including requirement, result, units and source; previously the CSV result was not serialized to the semantic provider. Captured actual Q148 verifier request contains 25 rows; model response was intentionally not simulated as a pass. `phase4/bedrock_verifier.py` resolves contradiction pair IDs to transmitted aliases and omits pairs whose operands were not sent.
- `phase3/table_candidates.py` bounded verified caption/table adjacency retrieval lane for speculative structured fallback, with source/version/page/order/trust constraints. Repaired Q014 source reaches Phase 3 and Phase 4 verified evidence on the full authorized workspace (0.539 absent in original evidence packet). No claim of final answer correctness until live verification.
- 324/324 migrated tests including five new independent regression controls and local API test identity passed. Wrong cell/column/coordinates, missing source, wrong source, wrong page, uncertain table, and ambiguous numeric count controls covered. Test mode explicitly ENVIRONMENT=test, KRE_AUTH_MODE=test; production identity untouched.
- Separate dense snapshot `live_replay_20270102/repair_dense_v1/index`, generation gen_a8de53c43e00, 1,156/1,156 genuine Titan vectors (all 1,152 unique exact contextual inputs reused), zero missing/mismatch and zero new provider calls. Frozen question and answer hashes unchanged. All 60 offline Phase 3/4 diagnostics replayed; 56/60 retrieval complete and 47/60 Phase 4 ready with semantic provider disabled (same counts on old snapshot with current parser, with exactly one changed evidence packet Q014; all other 59 packets unchanged). This is diagnostic, not a new end-to-end score. Original 48/60 live score still stands.

| Failed case | Root cause and outcome |
|---|---|
| Q014 | Legacy explicit table proof absent and table lost in fallback ranking; exact native proof and retrieval lane fixed; final model answer untested. |
| Q054 | Incorrect chairman vs acknowledged assistant relation accepted by generation; document/page exists; answer-level role entailment remains open. |
| Q064 | Correct source retrieved, different section/page and incomplete requested purpose; ranking/answer content open. |
| Q046 / Q047 | Legacy balance-sheet Textract receipts lack executable metadata, exact source rows exist but withheld; complex header and row proof remains open. |
| Q048 | Flattened comprehensive income table; stale receipt lacks typed header/row binding. Deterministic probe generates an incorrect numeric-as-header partial table; not promoted as a fix. |
| Q146 | Services and total sales source-native rows present; independent local Phase 1 probe reconstructed them, but complete safe publication and scalar binding not yet qualified; no promotion. |
| Q135 / Q136 | Multi-source relevant pages retrieved, but required abstract/intro locations or complete method contrast missing; ranking and answer completeness open. |
| Q137 | Both gold source locations delivered, semantic verifier nevertheless partial and flagged conflict hints; verified packet/decision qualification still needed. |
| Q144 | Both slide amounts returned, frozen lexical scorer failed on scoped qualifiers; do not alter answer key/scorer or count a pass. |
| Q148 | Numeric shorthand and missing structured result in review packet fixed; actual PDF EPS binding and final combined response unqualified. |

No new AWS calls, no embedding recomputation, no scorer edits. Original source and original rebuild branch unchanged. The extra slow lexical replay was stopped after it produced the separate source index; full faster 60-case genuine cached-vector diagnostic finished. No remaining process. A future paid qualification must be explicitly approved and code/receipt changes independently validated before production cutover.

## Second bounded live repair round (2027-01-02)

Approved additional cap: USD 0.05. Frozen 60 questions and original 17-source corpus unchanged. Local candidate adds native multi-line-header table excerpt proof (legacy SEC p6/p13, exact ordered rows, physical columns and headers; no incomplete executable dataset), role/qualifier-aware generation prompt v6, and independent routing scoring. All existing 6,090 source-region IDs and texts preserved versus repair v1; verified 5,740→5,742, uncertain 342→340. All 1,156 genuine document vectors and 60 query embeddings reused, no new Titan calls. New index generation gen_0887b8f8afde.

Live result (frozen answer scorer): 50/60 grounded, strict and asked-intent; previous 48/60 grounded, 2 gains Q014 and Q054, no losses. Phase 3 56/60 complete, Phase 4 50/60 ready, gold delivered 52/60. Doc R@10 90.18%, locator proxy R@10 79.46%, zero invalid citation IDs. 75/75 Nova Lite confirmed; 209,038 input / 8,181 output tokens, zero uncertain or pending. Base estimated USD 0.01450572; conservative 0.02901144 (<0.05). No re-indexing provider work. Raw results and unchanged frozen scorer in live_replay_20270102/repair_dense_v2.

Supplementary routing rubric (separate from answer score): 56/56 source-labeled queries reach all gold documents; 30/36 all annotated PDF pages/slides reached (union of ranked retrieval and verified delivered records), 28/36 delivered (previous 26/36). 3 native DOCX section-page labels not directly measurable. CSV 15/15 all gold docs, 12/12 filtered-row support, 10/12 complete expected filter-row sets, 14/15 grounded. Cross-document 8/8 all gold docs, 4/6 all measurable PDF/slide positions, 4/8 grounded. All 10 non-grounded cases reach correct document(s), 6 reach all correct measurable locations: 50 grounded + 6 location-only = 56/60 diagnostic, NOT 56 grounded.

Four exact-page ranking misses Q046/Q064/Q135/Q136. Six location-success, downstream misses Q047/Q048/Q137/Q144/Q146/Q148. Q046 exact p6 excerpt verified but not top-10 retrieved; Q047 p6 reached but no answer; Q048 p5 ranked but no evidence delivered; Q137 both correct pages delivered, semantic partial; Q144 both slides delivered, scope/answer completeness; Q146/Q148 p4 reached but typed proof/semantic binding fails. Final qualification target >=56/60 grounded remains unmet, no default cutover, original and source repositories untouched. Separate post-run local fix: structured PDF citations now preserve unanimously confirmed physical page and multi-page list; 326/326 offline regressions (325 at live candidate). This last fix has NOT been live rerun; frozen score not revised.

## Bounded retrieval ranking and provider-packet repair (2027-01-02)

User required max retrieval top-K 20 and only best 7–10 items per model request. No provider use or re-indexing. Current pinned generation gen_0887b8f8afde, 17 sources, same 60 query vectors. No question IDs, file names, page or answer constants in production rank lanes.

- Q046: original BM25 already had weighted morphology, but metric/date header was not a distinct relevance signal; correct verified non-executable table BM25 #16. Generic independently verified table row-label + exact date-column lane recovers p6 at #1.
- Q064: same page was BM25 #12/dense #8, evicted by interleave. Bounded dual-retriever consensus rerank recovers p8 at #6, within the existing <=20 shortlist. Exclude non-verified, non-textual and date-only distractors; the first iteration displaced Q043's gold page; corrected generic term coverage prevents that regression.
- Q135/Q136: two requirements shared whole-query vector and broad source scope. Generic exact document-alias/title evidence and actual abstract role lane select correct source per comparison operand, both pairs of page-1 abstracts at #1 each. No new per-operand embedding.
- slice3_engine.py caps requested search return K<=20, combined bounded shortlist per requirement allocation <=20 across ordinary query, final rank <=10/requirement. Actual frozen replay maximum total primary=20; no top-40/80 probe in new path. Lexical/vector scoring normal index; candidate pools not widened beyond 20.
- Phase4 packet builder, item classification, and Phase5 generation preserve retrieval priority only as a selection hint, not a trust upgrade. Whole short verified abstracts stay intact within character budget. Semantic review uses up to 7 single / 10 multi, includes structured summaries; answer generation uses optional target 7/10 with hard cap 10 including structured summaries and explicit mandatory overflow refusal. Captured semantic/generator input for all four cases contains exact requested numeric/role/mechanism evidence on all six target pages; no model invoked and no answer score inferred. For targets, forced semantic counts 7/7/10/10 and generator 7 each (token budget).
- Final frozen Phase3-only location evaluation top10 30/36 -> 35/36, gains Q022/Q046/Q064/Q135/Q136, zero prior top10 location losses; top7 27/36 -> 33/36, six gains, zero losses. Q045 remains preexisting exact-page miss (prior live grounded). Phase3 complete 56/60, Phase4 offline ready 47/60; not a fresh live grounded assessment. Full final results bounded_rank_offline_final.json in repair_dense_v2. 331/331 offline tests incl generic synthetic alias/source isolation, date/row negative, distractor and hard provider ceiling/abstract payload controls. New live and genuinely fresh holdout qualification remains necessary; prior live 50/60 unchanged. No production cutover or commit/push.

## Live bounded-ranking qualification (2027-01-02)

User explicitly requested another live 60-question run. Same frozen questions, answers and 17-source corpus; generation gen_0887b8f8afde copied without changing artifacts. All 1,156 document vectors and 60 query embeddings reused. Code SHA manifest checked unchanged after execution. No indexing/provider embeddings. All 60 queries settled in bounded_rank_live_v1; frozen answer scorer and separate location evaluator unchanged.

- Grounded/strict 50/60 (unchanged), asked-intent 51/60, gold delivered 57/60 (previous 52). Gains Q046, Q064; losses Q034, Q142. Phase3 complete 56/60, Phase4 ready 49/60 (previous 50). No operational errors or invalid citation IDs. Exact PDF/slide all-position routing 35/36 (previous 30/36); delivery 33/36 (previous 28/36). All 56/56 source-labeled queries reached all correct documents. Frozen locator Recall@10 88.39% vs 79.46%; MRR@10 52.15% vs 44.68%. Document Recall@10 unchanged 90.18%. 
- Combined grounded-or-correct-measurable-location 60/60 (50 grounded plus 10 location-only); Q142 DOCX section-page label cannot be mapped reliably to native paragraphs, so one case has an unmeasured source location. Do not call this 60/60 grounded or production qualified. CSV 14/15 grounded, all 15 sources correct, 12/12 filtered-row support, 10/12 complete filter coverage; cross-doc 3/8 grounded, 8/8 all correct documents, 6/6 all measurable PDF/slide positions.
- Failed strict questions: Q034 input token matrix D x N (new regression, semantic insufficient despite source p2), Q047 total assets 383266 million (table binding), Q048 comprehensive income 30656 million (p5 retrieved, not verified delivered), Q146 services share 28.09% (operand binding), Q135 survey vs SDC purpose (correct abstracts, missing accurate-but-uninterpretable finding), Q136 A-MoD vs EA computational efficiency (correct abstracts; incomplete token skipping, Taylor training complexity), Q137 standard attention matrix size vs EA training complexity (semantic partial), Q142 Yjs vs DigiLocker project names (internal aliases, not human names; regression), Q144 failed visit costs (both numbers correct, omitted scope), Q148 Year2005 bills + diluted EPS (mixed verification partial). All ten reached correct measurable source locations; 9/10 delivered those locations.
- Nova Lite 76 confirmed/76 attempts, 215076 input and 8483 output tokens, zero uncertain/pending; zero Titan calls. Estimated $0.01494048, conservative $0.02988096 under $0.05 ceiling. No new paid calls pending, no production cutover, no scorer changes.

## Post-push disjoint random-60 qualification — 2027-01-02

Core lock pushed to rebuild at e6db477c8648f7b461cd112c4c97af22c269547e; runner-only source-isolation correction pushed at 1ad16bc2ddd7f9118fb42116375cfacbe36c376e. 87 core files still byte-identical. New durable workspace ws_random60_20270102, generation gen_a2f41ea1a763. Uniform sample without replacement from the 120 IDs absent from prior frozen 60, seed 12578061310861553886. Sample question SHA 9d44e9c389c8de990ed4fc18a6d5b4df64382bc9e695582b12b999621bf6063b; gold SHA 51a2907c29cfc627b293669229e7f05ba5fff451c3c3f416752942b9dce5197a. No benchmark answers supplied to retrieval, no scorer modifications. All 17 original byte hashes verified, 10 PDF raw receipt imports re-normalized against independently copied original bytes (prior workspace envelopes rejected, not copied), seven native source extractions, 6,090 new scoped evidence IDs (5,742 verified / 340 uncertain / 8 rejected), 1,744 chunks, 1,156 authentic exact-matched document vectors; no ODL or fresh document embedding call. New durable registry has 17 source snapshots and zero overlapping evidence IDs with the previous workspace.

Result: 32/60 grounded and strict (28/55 COMPLETE, 4/4 NO_SUPPORT, 0/1 FAILED; last case needs rubric review). Asked 36/60; gold delivered 39/60; Phase3 complete 56/60; Phase4 ready 41/60. All expected source docs reached 49/56, any 50/56, all delivered 45/56. All measured PDF/slide positions routed 22/33, delivered 18/33; three DOCX section-page labels not native-page measurable. Phase3 document R@10 81.25%, MRR@10 65.09%; locator R@10 65.18%, MRR@10 44.69%. Zero operational errors, invalid citation IDs, and no quota uncertainty. CSV 8/12 grounded, 12/12 routed, 6/10 matching returned filter rows, 4/10 complete expected filter row sets. Cross-doc 0/2 grounded, 1/2 all correct docs, 0/2 all positions. Grounded-or-all-measurable-location 41/60: 32 grounded plus 9 location-only; no unsupported metric substitution. Different question set, not a paired regression. Seven additional misses wrong page, seven missing required docs, five document-only where no comparable PDF/slide locator exists. 33 semantic questions 18 grounded; six structured lookup 6/6; five structured aggregates 3/5. Four out-of-domain controls 4/4. 34 answered, 24 abstained, 2 clarification. Prior fixed sample 50/60 was not representative of full question distribution; no production qualification.

Live 60/60 questions executed: Titan 60/60 query calls 945 input tokens, Nova Lite 68/68 calls 168443 input and 6698 output tokens, totals 128 confirmed, 0 uncertain or pending. Estimated $0.011733, conservative $0.023466 under $0.05. End-to-end response p50 3.702s/p95 7.591s. The new report is stored under release_evidence/20270102-random60-new-workspace with exact local artifact hashes and sanitized per-case output. No further live calls, no deployment or scorer revision.
