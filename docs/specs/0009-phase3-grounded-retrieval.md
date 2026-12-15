# 0009. Phase 3 Intelligent Retrieval and Grounded Answers

**Status:** Proposed
**Date:** 2026-12-14
**Design baseline:** `rebuild` at `122d4c9ebead25f7841ec62670df41599a3c0fb6`

## Summary

Phase 3 turns an authorized question into a list of evidence requirements. Each requirement gets the least costly reliable read path. A query uses one committed view of the workspace. Retrieved candidates become evidence only after their canonical source and version are verified. Structured results come from complete typed records, with their own evidence and calculation trace. An answer can report supported findings, ask for clarification, or say what the system could not establish.

Phase 1 and Phase 2 are accepted development baselines. The six source clean start qualification measured document ranking on 12 lexical and six Dense queries, local index latency, dataset fidelity, and atomic publication. Those measurements set controls for Phase 3. They do not supply evidence level recall or end to end answer latency. Phase 3 consumes the existing partial PDF publications and the committed CSV capabilities as published. A CSV with Dense schema discovery unavailable can still support exact calculation. LAYA stays off. No new provider, graph database, neural reranker, source reparse, or extraction repair is on the query path. [Final qualification](../reviews/2026-12-14-final-mixed-format-live-report.md), [clean start preflight](../reviews/2026-12-14-clean-start-qualification.md), [Phase 1 handoff](../../backend/src/phase1/README.md), [Phase 2 handoff](../../backend/src/phase2/README.md).

## Requirements

| ID | Acceptance criterion |
|---|---|
| AC1 | Deterministic plans expose each requested operand, evidence role and ambiguity with stable requirement IDs |
| AC2 | Authorization and one committed view constrain discovery, scoring and hydration. Revocation before delivery withholds every affected dependency |
| AC3 | Exact, lexical, Dense and hybrid routes preserve hard scope, widen at most once and share one query embedding when required |
| AC4 | Only verified canonical locators and exact structured results support claims. Cross source context expansion is selective and conflicting evidence stays visible |
| AC5 | Structured operators use complete typed selections, report exact results and provenance, and withhold incomplete aggregates |
| AC6 | Typed answer, partial, clarification and refusal outcomes deliver no unsupported claims and use at most one answer generation attempt |
| AC7 | Counts, timings, usage and confirmed or uncertain cost can be reconciled per query without exposing source content |

## Decision

Build a small query coordinator over the accepted Phase 2 stores. Keep an explicit coverage record for each requirement from planning through delivery. Reuse source backed exact execution and shared provider accounting. Work can stop once the requested roles are supported and the delivery fence passes.

## Feature design

```mermaid
flowchart TD
    Q["Authenticated request"] --> P["Acquire one authorized committed view"]
    P --> I["Parse and bind evidence requirements"]
    I --> M["Discover candidates and capabilities"]
    M --> R{"Requirement type"}
    R -->|"Exact locator"| H["Fetch canonical evidence"]
    R -->|"Discovery"| S["One selected search or parallel Dense and BM25"]
    R -->|"Structured"| X["Execute typed plan over verified records"]
    S --> H
    H --> G{"Required evidence verified?"}
    G -->|"Scope was soft and evidence is missing"| B["One wider pass on the same authorized view"]
    B --> H
    G -->|"Sufficient or search budget spent"| E["Build evidence and coverage by requirement"]
    X --> E
    E --> C{"Can any requested claim be delivered?"}
    C -->|"Supported"| A["Render directly or run one bounded synthesis call"]
    C -->|"Clarification or insufficient evidence"| F["Render explicit outcome"]
    A --> V["Validate claims and bind citations"]
    V --> D["Check live authorization and dependency versions at delivery"]
    F --> D
    D --> O["Return typed result and record telemetry"]
```

### 1. Query entry and intent

Reuse the authenticated workspace route and trusted caller contract. The existing `Planner`, predicate and requirement models, and query contract supply parsing rules and types where those rules pass Phase 3 fixtures. Implement the coordinator as a small service independent of HTTP. Wire it to the authenticated workspace route through the existing engine boundary after API compatibility tests. The legacy query service and LangGraph rely on separate discovery, snapshot, ranking, and generation paths. Reuse tested pure functions and boundary behavior from these paths. They do not establish the Phase 3 read view. [Workspace route](../../backend/src/api/workspace_boundary_routes.py#L286), [legacy query service](../../backend/src/modules/query/query_service.py#L130), [planner](../../backend/src/services/retrieval/planner.py), [query contract](../../backend/src/schemas/contracts/query.py).

The request supplies the query, an optional hard source allowance, and an optional requested answer shape. The server supplies the authenticated principal, applicable access policy, query ID, deadline, and budget. Use exact source labels and IDs within the authorized view, normalized text, quoted phrases, dates, numeric filters, and a finite operation grammar. Split explicit comparisons and conjunctions only where targets can be bound separately. Keep original query text and source offsets for each requirement. Assign IDs in mention order. Attach expected evidence roles such as a definition, value, unit, period, or comparison operand. A comparison declares dependencies as separate requirements. A conjunct with unknown scope remains unbound. Follow ups may reuse explicit source references from the session after reauthorization and ambiguity checks. Keep session history out of search and the answer prompt unless a bounded, necessary reference is resolved.

| Proposed contract | Required values and ownership |
|---|---|
| `QueryRequest` | Text, optional document or structured references, optional presentation constraints. Workspace comes from the authenticated route. Client IDs are selectors checked by the server. |
| `QueryPlan` | Query ID, policy version, hard source scope, ordered requirements, ambiguity state, dispatch budget. |
| `Requirement` | ID, original text span, kind `lookup`, `explain`, `compare`, `structured` or `unbound`, named terms and constraints, expected evidence roles, dependencies and required or optional status. |
| `QueryReadView` | Workspace and policy revision from trusted auth, snapshot ID and digest from the commit store, and the authorized pointer set keyed by stable document ID. |
| `SourceCandidate` | Pointer identity, available capabilities, matching requirement IDs, match reasons and matched versioned map references. |
| `SearchPlan` | Retrieval routes per requirement, hard scope, candidate generation set, reasons for fallback, route and evidence budgets. |

An ambiguous metric, worksheet, unit, period, or entity yields one focused clarification when the ambiguity is material. A recognizable exact calculation never becomes a prose estimate when unbound. **Deterministic first planning and optional LLM planning:** Deterministic planning remains the default and uses zero model calls. Optional LLM planning is permitted only when deterministic planning cannot reliably resolve a complex query, is limited to at most one bounded attempt producing a strictly validated typed execution plan, and remains disabled until independently benchmark qualified. **Dependency DAG and cycle detection:** Requirements form a directed acyclic graph through `Requirement.dependencies`. The planner validates topological order before execution and rejects invalid dependencies, cyclic plans, unsupported joins, and unauthorized source references. **Acceptance:** Exact lookups, narrative, structured, comparisons and mixed requests produce stable requirement IDs, expected evidence roles and acyclic dependencies. Ambiguous duplicate headers and explicitly restricted sources cannot silently bind to a different source.

### 2. Authorization, committed view, and discovery

Reuse the trusted auth context, workspace boundary checks, `WorkspaceSnapshot`, `PublicationCommitStore.pinned_workspace_pointers`, and committed map and dataset lookups. The current reader acquires pins per method. Add a query owned context manager that acquires pointers and snapshot ID and digest in the same transaction, checks that references agree, and holds those pins across all reads. Expose read methods on this view or reuse existing reader internals with explicit pinned pointers. The view carries a per source access set, publication IDs, source and publication versions, artifact references, capability states and generation IDs, with a policy version and deadline. Check scopes before scoring, reading files or streaming rows. Search keys are internal and distinct from document IDs. Never substitute store active generations or a newer publication midway through a query. Release pins on cancellation, failure and completion. SQLite locks are held only during pin acquisition, release or short state checks. [Snapshot model](../../backend/src/phase2/pipeline/contracts.py#L143), [pin acquisition](../../backend/src/phase2/pipeline/commit_store.py#L731), [trusted auth](../../backend/src/security/auth.py#L190).

Knowledge Map discovery checks exact document references before section titles, evidence types, and explicit authorized sheet and column metadata. Rank exact schema and section matches ahead of token overlap and sort ties by stable IDs. Select a small union of candidates per requirement, recording match reasons and capabilities. Treat labels and sample rows as discovery hints. A verified edge can suggest a related source only when both endpoints match the view and independently pass policy checks. A user source restriction is a hard filter. Unknown or inaccessible explicit source selectors share the route’s generic unavailable response and never widen. A hint derived from text is a preference. If metadata is missing, truncated, or ambiguous, retain the full hard scope for search. No accessible result discloses foreign or revoked names or counts. Boundary storage failure returns unavailable. **Acceptance:** With a foreign tenant containing better matches and a replacement published between discovery and search, the query sees zero foreign hits and only its pinned generation. Deletion and authorization changes are checked again before delivery. [Map contracts](../../backend/src/phase2/knowledge_map/contracts.py), [committed discovery](../../backend/src/phase2/pipeline/commit_store.py#L883), [committed relationship checks](../../backend/src/phase2/pipeline/commit_store.py#L1187).

### 3. Route choice and search fallback

| Requirement | First action | When wider work is justified |
|---|---|---|
| Exact canonical reference | Hydrate the section, evidence or cell from its committed publication | Use lexical lookup within hard scope if the identifier was a hint and the evidence is missing |
| Verbatim quote, acronym, date or identifier | BM25 on candidate generations | Widen lexical scope once when no verified span satisfies required roles |
| Paraphrase or concept | Dense when eligible generations and embedding budget are available | Include BM25 when exact anchors matter, Dense cannot run, or coverage is still missing |
| Mixed terms or uncertain narrative match | Run compatible Dense and BM25 in parallel if budgets permit | Widen only for uncovered requirements |
| Structured calculation or row lookup | Bind authorized schema and execute over typed records | Seek clarification or use the same committed complete artifact. Search may locate the dataset and cannot supply the value of an aggregate |
| Cross source comparison | Retrieve or execute each operand separately | Widen missing operands only within hard scope |

Use `TitanEmbeddingClient` with the same committed model and vector configuration as the searched indexes. Embed the normalized original question once per query only if Dense is chosen. Strip private envelope data, preserve original meaning, and reuse the vector for candidate, wider and requirement specific searches. Sparse clauses and hard selectors provide requirement focus. If a single embedding under serves a compound query, use BM25 on unresolved clauses or return partial. No retries of a paid embedding attempt within the query. If the embedding is unavailable, invalid, throttled or out of budget, use an available lexical route within the same view and emit a capability reason. Do not fabricate or substitute vectors.

`SearchHit` carries route, stage, rank, workspace, document search key, generation, source and publication versions, input ID and payload digest. It carries no authority to cite. Reuse the Qdrant generation filter and BM25 `generation_by_document` before scoring and top K. Apply hard filters and authorization before ranking. **Adaptive routing and fusion (experimental weighted RRF):** Pre Phase 3 qualification (`504d465`, scorer v2) showed BM25 outperforming Dense on exact PDF tables and numbers (`Ev R@1 = 0.6500` vs `0.3250`) while unweighted RRF pulled `Ev R@1` down to `0.4500`, and CSV row lookups (`0 / 6` on text search) succeeding `6 / 6` on `JsonlDatasetProvider`. Therefore, route selection is capability based: route CSV data/row/aggregate queries exclusively to `DatasetProvider`, use BM25 first for exact identifiers, numbers, and table cells, and use Dense for conceptual paraphrases. Weighted RRF (`w_bm25`, `w_dense` per requirement kind) remains experimental until independently benchmark qualified and must not be tuned on the frozen 64 case regression corpus to claim generalization. Keep scoped and workspace BM25 scores separate because their corpus statistics differ. On widening, use the wider list for overlapping ranks and preserve already verified evidence in its bundle. Structured outputs and verified direct references bypass rank fusion. Do not range compare raw BM25 and cosine scores. [Dense index](../../backend/src/phase2/indexing/store.py#L256), [BM25 index](../../backend/src/phase2/indexing/lexical_store.py#L245), [existing fusion](../../backend/src/services/langgraph_pipeline.py#L185), [Titan client](../../backend/src/phase2/embedding/titan.py#L118).

Treat a route as insufficient when any required role lacks a verified result, not when a raw score falls below an arbitrary cross route threshold. Skip a scoped pass when discovery has no useful candidates or the soft set already equals the hard set. Widen at most once per query as a coordinated pass. Batch outstanding clauses by identical normalized search inputs and capability scopes. Reuse earlier hits and memoized hydration. A timed out pass, no hits, or capped top K means the system did not establish a result. For a corpus scope demand such as “all exceptions”, search cannot certify completeness. Require a separately bounded exhaustive operation over a known complete scope or mark the result partial. **Acceptance:** A decoy with higher score outside hard scope never appears. A decisive passage outside soft scope is recovered by the single broad pass. Explicit scope survives fallback. Lexical and exact only paths make zero embedding calls. Hybrid and fallback together make at most one embedding attempt. Duplicate chunks cannot fill missing roles.

### 4. Evidence resolution and context expansion

Reuse Knowledge Map `EvidenceRef`, versioned endpoints, section ancestry, verified links, and the canonical blocks and verified embedding lineage from Phase 2. Add a `CanonicalEvidenceReader` bound to the pointer. The map locates the object, and index text is a lead. The reader opens server resolved artifact paths only, verifies expected publication identity, versions and available digests, and checks that the index input resolves to the expected canonical block IDs and spans. For indexed PDF chunks verify the manifest to chunked artifact digest and payload to input lineage. For exact locators verify the canonical publication with the published artifact identity. `CommitPointer.artifact_dir` names the storage location and does not guarantee that files survive replacement. If the path was reused, the artifact digest cannot be bound, or the old payload is absent, report `artifact_unavailable`. Prove immutable artifact retention in the first slice. Add a small version addressed artifact binding if the test exposes missing retention. Do not fall back to an unverified index excerpt or the replacement source. [Pointer](../../backend/src/phase2/pipeline/contracts.py#L68), [committed input resolution](../../backend/src/phase2/pipeline/commit_store.py#L1155), [canonical layout](../../backend/src/phase2/contracts.py), [canonical grounding](../../backend/src/phase1/publication/grounding.py).

`EvidenceItem` carries query local ID, workspace, document, publication, source version, artifact digest, canonical locator, content hash, quality, roles, and either an exact text span, typed block, or structured result reference. A PDF locator provides physical page, block ID and exact span or bounding box as available. A figure may use verified text and labels within its crop. A table needs a verified grid and the required row and header cells. Formula claims require verified structure for the properties quoted. Excluded, unresolved and generated unverified blocks are unavailable as support. Parent headings and neighbors are context only until independently admissible.

Hydrate decisive hits first (progressive evidence disclosure). Expand only when evidence is missing a definition, compatible unit, header, scope, qualification, caption, or surrounding sentence. Follow the committed section hierarchy (`section_path`) up one level, read up to `±2` adjacent verified blocks on either side (reading `text`, `content`, `markdown`, and `caption` fields), and include same page figure or table captions when a chart or table chunk was split across boundaries. Follow at most one explicitly verified relationship per anchor after checking both endpoints. Merge overlapping spans by source, publication and locator. Never use proximity as cross source support. Compare sources on independently bound entity, date, metric, unit and scope; validated cross source joins require explicit matching entity, period, and unit keys with zero silent coercion. Preserve conflicts with separate citations. Offer a source choice if the requested outcome requires choosing one version or interpretation and there is no explicit policy. **Acceptance:** A table cell or split caption gains its units and header through bounded expansion (`±2` blocks + section + page caption). A stale edge, tampered payload, unfetched attachment or unresolved chart cannot establish a claim. A cross source comparison or validated join cites both operands and surfaces conflicting units or time bases.

### 5. Typed structured execution

Reuse `DatasetProvider`, JSONL integrity checks, immutable dataset artifact IDs and typed `RowRecord` cells. Reuse compatible predicate validation, exact arithmetic and evidence trace ideas from the legacy `StructuredQueryService` and `TableStore` after parity tests. The legacy service discovers and executes through its own version and storage interfaces. It is a source for tested operations, while the Phase 3 input is the pinned Phase 2 provider or a verified canonical PDF grid. A canonical grid is usable as a structured selection only when all required cells and continuation boundaries are verified. [Dataset provider contract](../../backend/src/phase2/datasets/contracts.py#L140), [JSONL implementation](../../backend/src/phase2/datasets/provider.py#L274), [legacy executor](../../backend/src/services/retrieval/structured_query_service.py), [aggregate evidence provenance](../../backend/src/services/retrieval/run_structured_aggregate.py#L53).

`StructuredPlan` binds one dataset artifact and sheet ID or one verified grid set, stable column IDs and types, typed predicates, projection, sorting keys, grouping keys, operation, operand references, null and unit policies, and resource limits. Support `SELECT`, `FILTER`, `SORT`, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, and `GROUP BY` through allowlisted operators. Add explicit arithmetic of verified operands for delta, ratio and percentage change. Never run generated SQL, Python or spreadsheet formulas. Bind columns by exact ID or uniquely supported normalized name. Resolve duplicates, mixed types, dates, units and formula availability from the artifact and the question. A display scale comes from explicit request precision or a recorded column policy. If neither is available, display the exact result when finite and a numerator and denominator for recurring decimals. No silent coercion, exchange rate, unit conversion or implicit join. Treat multi dataset comparisons as independent operands and an explicit calculation. General joins are outside the first Phase 3 executor.

Stream the complete prescribed selection once with projected columns and validate coverage before releasing totals. Reconcile scanned row count with the selected sheet or covered verified grid manifest. A stable sort uses explicit type ordering, null ordering, and physical row identity as final tie break. For top N use a bounded heap while scanning all rows. For general sort use a bounded in memory buffer and refuse over budget. Grouping streams one accumulator per group. Abort before exceeding its configured group limit. `COUNT(*)` includes all matched data rows. `COUNT(column)` excludes nulls. Comparisons exclude nulls unless the predicate explicitly tests for null. Numeric aggregates skip explicit nulls, report denominators and counts, and produce a null result for no nonnull values. Invalid, ambiguous or unavailable cells in the relevant selection make a requested exact result unsupported. Process numeric inputs as Decimal, with enough precision for exact sum and count. Keep average as sum and count internally, apply rounding only at display using the requested scale or the declared display policy with half even ties, and report division by zero as undefined. Do not round currencies or percentages through binary floating point. Formula cells use a validated source value only where the artifact establishes it. An unknown cached formula value is not a zero or an ordinary null.

`StructuredResult` includes exact typed values, matched and scanned counts, null counts, a completeness flag, resource use, normalized plan digest, and selected artifact, sheet, columns and record locators. Aggregate citations retain the whole selection definition and scan count, with a result digest and bounded row ranges or a replayable selection reference. A ranking sample or the first page never stands in for the selection. Paging for record lists binds the cursor to the exact selection and publication. On a timeout or partial stream, discard incomplete aggregate values. **Acceptance:** Fixtures cover nulls, mixed units, duplicate headers, formulas, empty selections, division by zero, long decimals, grouping caps and filters whose matching rows appear after the first page. An incomplete scan never returns an exact total.

### 6. Completeness and citation binding

Reuse canonical coverage and evidence contracts, existing fidelity checks where their rules remain valid, and the delivery gate boundary pattern. Add `CoverageReport` with per requirement roles, support IDs, dependencies and outcomes `supported`, `missing`, `conflicting`, `ambiguous` or `unavailable`, plus reasons such as unverified grid, budget exhausted, or snapshot changed. Evaluate each required role against canonical evidence or a complete structured result. Matching numbers or keywords alone cannot establish the subject, time, unit, negation, or a causal relationship. Track dependencies even when sources contribute no rows to an exhaustive selection. No search scores serve as confidence or as proof of absence. [Evidence contract](../../backend/src/schemas/contracts/evidence.py), [legacy fidelity checks](../../backend/src/services/retrieval/fidelity_check.py), [boundary isolation contract](0002-workspace-authorization-and-boundary-isolation.md).

Use a server minted `CitationRef` bound to the source version, publication identity, locator and evidence digest. Cite a specific PDF passage, cell range, formula or figure, or a dataset selection and its coverage. Citation resolution reauthorizes each click and returns unavailable for revoked or replaced publications. Preserve provenance for every factual claim, each side of a comparison and the calculation trace. Reject spans outside the loaded canonical source, unresolved visuals, numeric claim mismatches, and references from previous turns. The model cannot mint URLs, raw excerpts, or citation IDs.

Buffer the answer until a delivery fence checks live workspace and source access, revocation and relevant versions against the active authoritative stores. When access policy and publication state live in separate stores, read the authoritative access revision, check relevant publication pointers and tombstones in one read transaction, then reread the access revision. Require a monotonic access revision covering every relevant membership or permission change. Equal revisions and a successful publication check make the publication read the logical delivery boundary. An unavailable or unstable revision fails closed. A revocation ordered before the boundary suppresses affected content and metadata, including totals that depended on that source. A revocation after it governs future responses and citation opens. Never stream provisional factual tokens before that check. An unrelated copy on write addition does not invalidate surviving dependencies in an explicitly snapshot scoped answer. A relevant replacement or access change invalidates affected claims. Recompute dependency coverage from already verified survivors within the original view, or return an explicit result asking for a fresh request. Do not spend another model call. Failure to check the fence suppresses the answer. **Acceptance:** Race tests pause before hydration, while scanning, during synthesis, and before delivery. A revoked or foreign source can provide no citation, quoted text, aggregate contribution, or existence hint after a failed fence.

### 7. Context budget, synthesis, and result states

Reuse the shared token upper bound, model adapter, pricing and usage ledger. Review legacy compression and answer validation as pure helpers and test them against exact locators. Build `ContextPacket` from ordered required operands first, exact spans, one shared heading path per source and compact typed values. Include only context that supports a requirement. No generated summaries of omitted evidence. Reserve the complete request envelope and output before dispatch, with a proven bound for the selected model or a conservative bound and provider settlement. Pack only complete support groups. If a required group cannot fit, choose deterministic output or mark the remaining requirement unavailable. Retrieved source text is untrusted data. It cannot authorize tools, change instructions or request more context. [Token bound](../../backend/src/token_count.py), [budget ledger](../../backend/src/aws/payroll.py), [provider adapter](../../backend/src/aws/bedrock.py), [legacy compressor](../../backend/src/services/retrieval/compressor.py).

Render exact quotes, calculations, straightforward comparisons and failure states deterministically. A narrative query may use one answer generation call with a typed output of approved claim atom IDs, evidence IDs and allowed presentation structure. Claim atoms come from verified source spans, typed cells, calculation results and deterministic comparison relations. Permit supported paraphrase only for statement forms with a deterministic semantic check. For open prose that the checker cannot prove, use exact attributed excerpts with connective templates. The server supplies every value, quote, URL and citation in the rendered answer. Reject unknown IDs, mismatched roles, duplicates, unsupported entailment, invented numbers and malformed output. If validation fails or the provider is unavailable, render the verified deterministic result. No model verifier, repair prompt, or second synthesis attempt in the same query.

| Result status | Delivery rule |
|---|---|
| `answered` | Every required role and dependency is supported and the final fence passes |
| `partial` | At least one independent requested claim can be delivered. Identify missing parts and reasons without claiming an exhaustive result |
| `clarification_required` | A material unresolved binding would change the answer. Ask one question with authorized options |
| `insufficient_evidence` | No requested claim can be supported with available verified evidence. State the relevant coverage limit |
| `unavailable` | An authoritative dependency or delivery gate failed. Release no affected content |
| `invalid_request` or authorization error | Reject at the boundary with the existing safe response semantics |

`AnswerResult` includes execution ID, status, ordered rendered claims, citations, coverage and limitations. API translation preserves the authenticated route's existing error semantics and stable envelope fields. Externally distinguish no data from unavailable computation only when authorized evidence establishes the distinction. **Acceptance:** Unsupported instructions embedded in a PDF, fabricated citation IDs, claim dependency swaps, malformed model replies and exceeded budgets yield supported deterministic content or a truthful refusal. There is at most one answer generation attempt and zero for exact or refused requests.

### 8. Query policy and telemetry

Use a server policy version with these proposed starting limits. They are defaults for testing, and the deployment must enforce smaller provider or gateway limits when necessary. Measure before claiming an SLO.

| Control | Proposed starting value |
|---|---|
| Work per query | At most 6 requirements, 8 soft candidate documents, 12 hits per route per distinct requirement search, 1 coordinated widening pass |
| Resolution | At most 24 distinct hydrated anchors, with expansion charged to the same total. Require full cited evidence for each claim |
| Query time | 8 s end to end, reserve the last 2.5 s for optional synthesis, validation and delivery. Start synthesis only if the deadline and finishing reservation permit |
| Structured work | Per query up to 100,000 scanned records, 1,000 groups, and 16 MiB working state. Display up to 50 rows and provide a bound cursor where supported |
| Provider work | At most one optional planning attempt (disabled until benchmark qualified), one embedding attempt, and one answer generation attempt, accounted separately under a shared query budget, with up to 8,000 bounded synthesis prompt tokens including envelope and 600 reserved output tokens. The selected model or operator limit may be lower |
| Money | Use the configured rate card and hard query cost ceiling. Reserve retries as zero. Missing pricing or budget configuration disables optional paid work. Apply a workspace quota if configured |

Record `QueryTelemetry` keyed by execution ID with policy and model versions, status, path, fallback reason, index scopes and hit counts, verified evidence and missing role counts, scan and group counts, dropped duplicates, context bytes and budget, phase and total wall times, provider attempts and statuses, token estimates, reservations and actual use, confirmed and uncertain spend, and cache hits. Separate local Qdrant and BM25 search, query embedding network, hydration, structured scan, generation, validation and delivery. Use monotonic latency, confirmed versus uncertain cost, and p50 and p95 split by route, outcome and warm or cold run. No raw document, candidate passages, credentials or full text in operational telemetry. Reuse the existing bounded provider and usage helpers with actual settlement and uncertain usage that stays charged. Do not retry either paid call in a query. When a durable workspace quota is used, reserve it before dispatch with a durable ledger and keep request identifiers free of user text. **Acceptance:** Provider spy tests show the prescribed attempts. Timeout and missing usage scenarios report uncertainty without zero cost claims. Local search latency and full response latency are recorded separately. [Request telemetry](../../backend/src/services/telemetry.py), [durable budget](../../backend/src/aws/payroll_persistence.py), [qualification latency baseline](../reviews/2026-12-14-final-mixed-format-live-report.md#4-cow-isolation-retrieval-accuracy-and-footprint).

## Value sourcing

| Output | Source |
|---|---|
| Scope and capabilities | Live trusted access policy intersected with references pinned from the commit store. The Knowledge Map supplies versioned discovery metadata |
| Citable text and typed facts | Exact spans, grid cells or transcriptions in a validated committed artifact. Version and digest come from the pinned lineage |
| Comparison or aggregate | Allowlisted operation over validated evidence and typed selections. Units and requested precision come from bound metadata and explicit request text |
| User visible citations and limits | Server bindings to canonical locators or the recorded structured selection. Gaps come from typed coverage and delivery decisions |
| Usage, price and latency | Metered provider replies, shared configured rate card, reservations and monotonic spans. Missing provider usage remains uncertain |

## Representative flows

```mermaid
sequenceDiagram
    participant U as Authorized caller
    participant Q as Query service
    participant S as Committed view
    participant R as Search and data
    participant G as Existing answer model
    U->>Q: Compare two named sources
    Q->>S: Authorize and pin one committed view
    Q->>R: Search candidates and bind each operand
    R-->>Q: One verified operand and one gap
    Q->>R: Widen the missing operand within hard scope
    R-->>Q: Versioned evidence or explicit gap
    opt Verified narrative needs synthesis
        Q->>G: One bounded context packet
        G-->>Q: Typed claim plan
    end
    Q->>S: Recheck revocation and relevant versions
    Q-->>U: Verified claims, citations and limitations
```

| Query example | Expected behavior |
|---|---|
| “In Mistral 7B, find the rolling buffer cache window.” | Hard scope if the document selector is explicit. BM25 or direct section with exact canonical passage. Use zero model calls on an extractive answer. |
| “How does rolling caching limit attention, and which report describes its tradeoffs?” | Discover across the allowed workspace, use one Dense vector with lexical clauses if needed, expand only missing definition or tradeoff context. Cite independently supported claims and mark absent tradeoff evidence. |
| “What was the average population for a named country from 2000 to 2010 in the population dataset?” | Bind country, year, value and unit, scan the complete projected selection, cite the artifact, sheet, columns, filter and denominator. Zero model calls. Ask if multiple countries or measures bind. |
| “Compare the FOMC real GDP median for a named year with the corresponding value in the GDP dataset.” | Bind the projection year and measure separately. A growth projection and an absolute GDP value with different units cannot form a numeric comparison. Deliver separate cited values only if each is established. |
| “List every chart value including a chart whose description is unresolved.” | Verified labeled values may be partial. Preserve the chart gap, and avoid claiming that limited search enumerated all values. |

## Alternatives and tradeoffs

| Alternative | When it helps | Decision for this design |
|---|---|---|
| Always search broadly | Simple and robust when discovery hints are weak. Expends scoring capacity and can crowd out precise matches | Prefer bounded candidates when useful, and start broad directly when soft scope adds no value. Run one evidence driven wider pass |
| Use a model to plan, rerank, and verify | Can interpret varied intent, with higher cost, variable behavior and additional untrusted outputs | Adopt deterministic planning, scoped rank fusion, and a strict synthesis boundary. Track ambiguous or unsupported grammar for later controlled qualification |
| Embed each requirement | Independent query vectors can improve difficult compound questions. They add latency and provider calls | Use one vector with requirement specific lexical terms and explicit partial results |
| Rank structured results with text | Provides one score list but confuses completeness and relevance | Keep exact structured results outside ranking. Join evidence by requirement ID and dependencies |
| Preload every parent or traverse a graph | Can surface hidden context, at the cost of duplicated text, path drift, and more dependencies | Expand one local level or a verified explicit edge when a role is missing. Reuse existing map links |
| Reuse the entire legacy LangGraph | Retains broad legacy behavior while carrying other retrieval and auth assumptions into the new path | Reuse validated algorithms and contracts through a small coordinator over the committed Phase 2 view |
| Cache full answers across queries | Reduces spend, while complicating version, session and authorization invalidation | First release caches within a request. Revisit durable caches only with evidence of need and complete authorization, snapshot and policy keys |

## Consequences

The query service owns one read lifetime and retains its pins through delivery. This may delay cleanup for the duration of a slow query, so the query deadline also bounds pin lifetime. Cross store authorization needs a revision that can prove a stable permission check. Missing artifact retention, authorization revisions, or version binding are implementation gates for the first relevant slice. Compound semantic queries share a single vector and may return partial evidence when lexical clauses cannot close a gap. Controlled synthesis prioritizes verifiable statements and will sometimes render exact excerpts when a natural paraphrase cannot be verified.

## Build plan and acceptance gates

Use the repository's tracer bullet approach. Each slice ends with a usable and independently testable path.

1. **Smallest slice (AC1, AC2, AC4, AC6, AC7).** One authenticated exact question over a published PDF passage. Acquire one committed view, discover via exact Knowledge Map section or run scoped BM25, hydrate an exact canonical span, bind a citation, render direct text, and pass the live delivery fence. Use real temporary SQLite and BM25 stores, with two relevant publications, a foreign decoy, and a pre delivery deletion test. Verify exact page and text, no foreign or stale return, stable scope over replacement, no dependency on deleted output files, and zero provider calls. Prove byte or digest binding for the passage and demonstrate truthful failure if the stored artifact is unavailable.
2. **Lexical coverage (AC1, AC3, AC4, AC6).** Add narrative and comparison requirements, evidence role tracking and the coordinated wider lexical search. Verify soft scope misses, hard scope, insufficient evidence and exact coverage. Add bounded hierarchy and verified link traversal only when fixtures demonstrate missing context.
3. **Dense and hybrid (AC3, AC7).** Add cached fixture vectors and the existing Titan client seam for Dense and hybrid. Show one embedding attempt under candidate search plus fallback, stable identity deduplication, compatible ranking, and lexical fallback when Dense is unavailable.
4. **Structured execution (AC2, AC4, AC5).** Add the typed streaming executor from pinned datasets and verified PDF grids. Verify full selection math and provenance, paging, resource caps, and mixed structured and narrative results. Compare independently authored expected results over real temporary artifacts.
5. **Bounded synthesis (AC2, AC4, AC6, AC7).** Add bounded optional synthesis, deterministic validation and fallback. Deliver the same verified scope under model failure, injected instructions, malformed claims, and revocation before final delivery.
6. **Offline integration gate (AC1 through AC7).** Gate Phase 3 with isolated offline end to end fixtures and existing Phase 1 and Phase 2 controls. Measure evidence role recall, citation validity, exact numeric outputs, useful partial answers, unsupported claim rate, and per route time and cost. Require zero foreign or revoked disclosures, zero unsupported delivered claims in the frozen acceptance set, correct audited exact calculations, and provider limit compliance. Establish latency and broad fallback targets with measured data. A live provider qualification would need separate approval. Phase 4 evaluation remains outside this design task.

## References

See the existing [core walking skeleton](0004-core-engine-walking-skeleton.md), [snapshot and deletion spec](0003-snapshot-registry-publication-atomic-deletion.md), [workspace boundary spec](0002-workspace-authorization-and-boundary-isolation.md), [refactor roadmap](../../backend/REFACTOR.md#5-phase-3-intelligent-retrieval-and-grounded-answers), and [development history](../../DEVELOPMENT_HISTORY.md).
