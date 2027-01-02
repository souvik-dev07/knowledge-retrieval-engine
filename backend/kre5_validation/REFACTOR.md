# KRE Refactor: Evidence-First Retrieval

**Status:** Proposed, not implemented or benchmark-qualified  
**Repository:** `SGOD-pro/knowledge-retrieval-engine`  
**Audit reference:** `re-factor` at `a4089075499b6611117f441b2983bda16a1fd306` (previously inspected remote revision, not a fresh HEAD check)  
**Scope:** Simplify extraction, ingestion and retrieval before introducing intelligent routing or additional enrichment.

## 1. Objective

Build a reliable, low-complexity RAG engine that supports mixed-format workspaces, preserves source evidence, retrieves relevant context efficiently and executes exact structured-data operations without relying on LLM arithmetic.

The previous refactor introduced multiple retrieval capabilities and overlapping routing decisions before the baseline was fully qualified. The new design reduces mandatory components. Additional capabilities must earn their place through measured improvements.

### Core decisions

| Component | Proposed decision |
|---|---|
| PDF extraction | Retain ODL Hybrid and qualify its actual deployed contract |
| Images, charts and diagrams | Use the existing vision model where needed; preserve source references |
| Document representation | Common Markdown view plus typed, source-backed JSON evidence |
| Chunking | Structure-aware chunks with deterministic context metadata |
| Dense retrieval | One benchmark-qualified embedding model |
| Lexical retrieval | BM25, built during ingestion |
| CSV/Excel and document tables | Native typed datasets and deterministic execution |
| OKF | Dataset metadata/discovery representation; optional beyond the baseline |
| Knowledge Map | Compact, versioned capability and source registry |
| PageIndex / Knowledge Graph | Defer until a specific benchmark demonstrates need |
| LAYA | Add after a stable deterministic routing baseline |
| Verification | Mandatory evidence and completeness checks |

Do not delete existing implementations solely because they are deferred. Freeze the existing branch and preserve benchmark artifacts for comparison.

## 2. Overall architecture

```mermaid
flowchart TD
    A[Workspace document upload] --> B[File validation and format identification]
    B --> C{Actual format}
    C --> D[PDF: ODL Hybrid and visual enrichment]
    C --> E[DOCX / PPTX / TXT: native extraction]
    C --> F[CSV / Excel: native structured parsing]
    D --> G[Unified document representation]
    E --> G
    F --> G
    G --> H[Coverage and provenance validation]
    H --> I[Canonical evidence storage]
    I --> J[Structure-aware chunks]
    I --> K[Complete typed datasets]
    I --> L[Source and capability metadata]
    J --> M[Single embedding model and BM25]
    K --> N[Deterministic structured executor]
    L --> O[Workspace Knowledge Map]
    M --> O
    K --> O
    O --> P[Atomic baseline publication]
    P --> Q[Requirement-aware query routing]
    Q --> R[Hybrid search]
    Q --> N
    R --> S[Evidence join and verification]
    N --> S
    S --> T[Grounded answer or explicit failure]
    P -.-> U[Optional enrichment after qualification]
    U -.-> O
```

The common representation is a contract, not a requirement to convert every file to PDF or flatten every source into text.

## 3. Phase 1: Extraction

### 3.1 File validation and routing

Validate actual file type, supported format, size, corruption and resource limits before invoking a parser. Use extension as a hint, not the sole source of truth. Reject invalid or unsupported formats explicitly. Bound decompression, page count and processing time.

| Format | Extraction path |
|---|---|
| PDF | ODL Hybrid Lambda; use visual enrichment for unsupported or incomplete figure descriptions |
| CSV | Native CSV parser; preserve headers, encoding, row identity and data types |
| XLS / XLSX | Native workbook reader; preserve every sheet, cells, units and formula metadata |
| DOCX | Native document parser; preserve reading order, headings, paragraphs, tables and figures |
| PPTX | Native slide parser; preserve slides, shapes, text, notes, tables and chart data |
| TXT | Native text reader; preserve encoding and line offsets |
| JSON / Parquet | Deferred unless explicitly included in the first implementation slice |

### 3.2 PDF extraction and visual enrichment

Use the already deployed ODL parser rather than inventing a new PDF engine. Verify its hybrid flag, supported modes, request/response schema and backend connectivity against the actual deployed Lambda before modifying KRE's adapter.

Use normal/native extraction for readable content and hybrid processing for complex layout, tables or scanned content where supported. Use the existing vision model for descriptions of embedded images, diagrams and charts where needed. Avoid duplicate picture enrichment if ODL already supplies a sufficient description. Do not treat generated descriptions as original text or exact numeric evidence.

The ODL adapter resolves each request from explicit API or CLI flags, then process environment, then configured dotenv files and typed defaults. The defaults are `ODL_HYBRID_ENABLED=true` and `ODL_SAVE_IMAGES=false`. A confidential request always disables image export. The ingestion and repair CLIs both accept `--hybrid` / `--no-hybrid`, `--save-images` / `--no-save-images`, and `--confidential`. The generic extraction and text helpers inherit the same configured defaults. Deterministic repair and local replay control repair and publication separately from ODL request options.

The positioned Poppler fallback publishes partial text coverage. A typographically prominent label needs positioned prose context before it becomes a heading. Unverified labels remain source-located. A page of such labels can be partial with no searchable chunks. Offline layout and text-layer gaps remain visible in readiness. Figure repair uses positioned source structures to group components and leaves undersized, unbound tiles unresolved when the full extent cannot be established.

```mermaid
flowchart TD
    A[Original PDF] --> B[ODL Hybrid Lambda]
    B --> C[Ordered elements and source locations]
    C --> D[Text, headings and tables]
    C --> E[Figures, charts and images]
    E --> F{Sufficient description already present?}
    F -->|Yes| G[Reuse description]
    F -->|No| H[Vision model description]
    D --> I[Merge by stable element identity and reading order]
    G --> I
    H --> I
    I --> J[Validate coverage and provenance]
    J --> K[document.md]
    J --> L[evidence.json]
    J --> M[Typed tables and asset references]
```

Rules:

- Preserve the existing Lambda payload format unless a versioned contract change is explicitly approved.
- Insert image references and descriptions at the original figure position, using stable element IDs rather than fuzzy text matching.
- Keep caption, description and figure reference linked. Label AI-generated descriptions separately from original captions.
- Use private, authorized asset references or an access-controlled resolver. Do not make private workspace images public by default.
- Preserve page number, bounding box when available, original element order, section identity and source version.
- Preserve multi-page tables, merged cells, headers and units. If table cells or chart values cannot be validated, report limitations rather than invent numbers.
- For scanned PDFs, text recognition remains necessary even when integrated into a hybrid or vision model. A separate OCR engine is not mandatory.
- Retain raw parser output or a durable reference for diagnosis and replay.

Illustrative Markdown output (not an actual extracted document):

```markdown
# Annual Financial Report

## Financial results
<!-- source: page=2, block=b002 -->

Original extracted paragraph.

| Year | Revenue (INR crore) |
| --- | ---: |
| 2024 | 100 |
| 2025 | 150 |

<!-- source: page=3, block=b003 -->
![Revenue chart](asset://figure-003)

**Original caption:** Annual revenue by year.

**AI-generated visual description:** Bar chart showing an increase in revenue between 2024 and 2025.
```

The Markdown is a readable projection. Canonical JSON and typed data retain the machine-readable evidence and exact source locations. Asset URIs above are illustrative, not a finalized storage protocol.

### 3.3 Common extraction contract

Every adapter produces the same logical envelope while preserving its native structure:

| Field | Purpose |
|---|---|
| `workspace_id`, `source_id`, `source_version` | Authorization and immutable identity |
| `content_hash`, `source_format`, `pipeline_version` | Reproducibility |
| `native_structure` | Pages, sections, slides, sheets or line ranges |
| `blocks` | Ordered, typed evidence elements |
| `tables` | Typed records or durable references |
| `assets` | Authorized image/figure references and descriptions |
| `coverage`, `exclusions`, `quality_status` | Explicit completeness and failures |

Each block carries a stable ID, type, location, order, parent/section reference where applicable, content or artifact reference, and provenance. Large datasets and documents may use paginated manifests rather than a single giant JSON payload.

A source must not be marked complete merely because a parser returned non-empty text. Compare against independent source inventory where feasible (pages, sheets, rows, slides), record exclusions and distinguish partial from failed extraction.

## 4. Phase 2: Ingestion

### 4.1 Context-preserving chunking

The problem with traditional RAG is not chunking itself but losing relevant context through arbitrary boundaries. Use a simple deterministic approach first.

```mermaid
flowchart TD
    A[Ordered canonical narrative blocks] --> B[Group by section and logical boundaries]
    B --> C[Split within model token limits]
    C --> D[Attach title, heading path and source location]
    D --> E[Record parent and neighboring chunk references]
    E --> F[Single embedding model]
    E --> G[BM25 index]
    F --> H[Versioned retrieval artifacts]
    G --> H
    H --> I[Small-to-large retrieval at query time]
    I --> J[Fetch bounded parent or neighboring context if needed]
```

- Keep headings with their relevant text; preserve section boundaries where possible.
- Use token-aware chunk sizes, bounded overlap and stable chunk identities.
- Attach deterministic context; avoid an LLM call for every chunk.
- Embed narrative prose and suitable visual descriptions; index schema/navigation metadata for datasets instead of embedding every row.
- Keep tables and their linked captions intact as typed evidence. Numeric questions use the structured executor.
- Use one embedding model/configuration initially. Do not select models merely by text length or vector dimension. Qualify model identity, version, normalization, metric and input limits.
- Never embed documents during Q&A. Only the question or bounded rewrites may be embedded at query time.
- If dense indexing fails, expose that capability as unavailable and retain a valid lexical baseline where possible. Never substitute pseudo-embeddings as if they were real model vectors.

### 4.2 CSV and Excel dataset artifacts

Phase 1 extracts CSV, XLSX, XLSM and XLS into a versioned dataset artifact.
The local CLI emits it directly. S3 upload completion streams the source into
temporary storage, extracts once, uploads the artifact files and commits the
manifest key to the existing document version metadata. These entry points
bypass the legacy OKF fact builder and the legacy TableStore ingestion path.
TableStore remains the authority for callers of the earlier structured retrieval
implementation.

Each artifact contains a deterministic `dataset.md` concept and `index.md`,
a typed `dataset.json` manifest, and one complete JSON Lines record stream per
sheet. The descriptor follows the [OKF v0.3 specification][okf-spec]. It contains
source facts, schema and coverage, with up to five bounded sample rows only
when a trusted caller authorizes samples. Upload defaults to no samples.
The Markdown and typed rows stay separate, and a sheet with no supported cell
grid is marked unavailable. There are no model calls for these formats.

Workspace, document, source version and source SHA-256 bind the artifact.
Sheet and column identities are positional within the source, and row identities
use physical source coordinates. Under the conservative `auto` header policy, inferred labels remain data records so no legitimate row is excluded from `row_count`, while explicit `first_row` promotes row 1 to a confirmed `header` record with a separate count from data rows and `none` marks all rows as records. Duplicate labels retain separate
column IDs. Mixed types remain visible. CSV empty strings and absent cells have
distinct representations. Native formula metadata stays separate from typed
values and source caches remain unverified. XLS reports unavailable expression
and cache provenance.

The JSON Lines encoding is a local interchange choice, with tagged numeric
strings to preserve decimal precision and large integers. The logical contract
keeps schema, row coordinates, value tags, units, nulls and cache state
independent of the physical representation. Phase 2 can consume artifacts
through the Phase 1 manifest and integrity reader without reparsing the source.

#### Future DatasetProvider capabilities

A future provider resolves a workspace-authorized, immutable source and
sheet reference, then returns its schema and coverage. It must expose ordered
typed records with stable row and column IDs and declare support for
projection (SELECT), FILTER, SORT and pagination. Pushdown is optional and
must preserve the observable result and coverage. JSON line storage, Parquet and
databases can implement the same contract. A cursor must bind to the source
version, sheet and requested order, with a stable row ID tie breaker.

The provider must represent unavailable values separately from explicit nulls
and empty strings, and declare source types, units, precision and formula
provenance. COUNT must distinguish rows from non-null values. SUM, AVG, MIN, MAX
and GROUP BY must define accepted types, unit compatibility, null and error
behavior and deterministic ordering. A provider must surface incomplete
selections before reporting exhaustive operations. Phase 1 supplies the
metadata and rows required for these operations. Dataset registration, pushdown
and query execution are separate phases.

[okf-spec]: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md

### 4.3 Structured execution on Lambda

| Library | Intended use |
|---|---|
| Python `csv` | Streaming CSV parsing |
| `openpyxl` | XLSX parsing, preferably read-only mode for large files |
| `xlrd` or equivalent | Legacy XLS, if retained |
| pandas | Bounded filtering, aggregation and grouping |
| NumPy | Numeric operations where justified |
| `Decimal` | Exact decimal arithmetic for financial values |

Do not assume pandas/NumPy deployment is cheap. Measure package size, cold start, memory and execution time. Start with the lightest implementation that meets correctness needs. For datasets exceeding Lambda resource limits, use bounded streaming or a separately approved execution strategy; never silently sample an aggregate.

Use allowlisted typed operations, explicit null/unit policies, registered immutable datasets and complete matching selections. Do not execute arbitrary generated Python, SQL or shell code. Excel cached formula values must be validated; missing/stale values require an explicit limitation or approved recalculation path.

### 4.4 Workspace Knowledge Map

Phase 2 publishes a versioned, workspace-scoped metadata directory in SQLite.
`phase2.knowledge_map.builder` projects validated canonical headings, evidence
locators and relationships, plus registered dataset schema and verified Dense
and BM25 generation references. The map stores metadata and source references.
Original content, rows and vectors stay in their existing artifacts and indexes.

`KnowledgeMapStore.stage` validates an immutable candidate against the current
document revision. `publish` compares that revision before committing the map
in one SQLite transaction. Concurrent replacement or deletion invalidates old
staging. Local links resolve to published endpoints. Explicit cross-document
links require caller-provided verification provenance, matching source and
publication versions, valid endpoints and a single authorized workspace.
Source replacement and deletion remove affected links. Canonical chunk
adjacency remains proximity metadata.

Discovery lists sources, resolves exact document and sheet references, and
finds sections and authorized columns using bounded metadata pages. Use
`capabilities` to check snapshot references against current index stores and the
dataset registry. The map accepts workspace identity and source artifact paths
from an authorized caller. Dataset schema lookups fail closed when the active
registry generation changes. Combined atomic publication across source artifacts,
dataset registration, dense/BM25 index generations, and the Knowledge Map is
coordinated through a single SQLite `PublicationCommitStore` pointer and
`CommittedSnapshotReader` under `phase2.pipeline`.

Metadata matches are candidate preferences. An explicit user restriction can
narrow the authorized scope. Otherwise the caller keeps a broader-search
fallback, including when there are no matching headings or schema labels.

## 5. Phase 3: Intelligent retrieval and grounded answers

**Status:** Proposed at `122d4c9` on `rebuild`. Phase 1 and Phase 2 are
accepted development baselines. Phase 3 consumes their committed artifacts,
including partial PDF coverage and CSV datasets with lexical and structured
capabilities. The qualified document ranking and local search timings are
baseline controls for future end to end evidence and answer checks.

```mermaid
flowchart LR
    A["Authorized query"] --> B["Pin one committed workspace view"]
    B --> C["Interpret and bind requirements"]
    C --> D["Discover sources and capabilities"]
    D --> E["Direct passage, BM25, Dense or hybrid"]
    D --> F["Exact structured execution"]
    E --> G["Resolve canonical evidence and fill gaps"]
    G -->|"Only for unmet requirements in soft scope"| H["One wider authorized pass"]
    H --> G
    G --> I["Verify coverage and bind citations"]
    F --> I
    I --> J["Direct rendering or one bounded synthesis call"]
    J --> K["Check live authorization before delivery"]
    K --> L["Answer, partial, clarification or refusal"]
```

| Decision | Phase 3 behavior |
|---|---|
| Query understanding | Deterministic requirement parsing and schema binding with explicit ambiguity and dependencies |
| Snapshot and discovery | Use one authorized committed view for discovery, scoring, evidence hydration and typed data reads. The Knowledge Map proposes candidate sources. Explicit user scope remains a hard boundary |
| Search | Prefer direct resolution, BM25, Dense or a compatible hybrid based on evidence needs. Use one query embedding when needed and reuse it in the wider pass. Apply authorized generation filters before top K |
| Evidence | Resolve index hits to versioned canonical spans and verified typed results. Expand context only when a required definition, unit, header or qualification is missing. Preserve conflicting source claims with separate citations |
| Structured execution | Use the accepted typed dataset stream and verified PDF grids with allowlisted operations. Require complete selections for totals and preserve exact decimal arithmetic and replayable calculation provenance |
| Answer and delivery | Render exact claims directly. Permit one bounded synthesis attempt for narrative answers and validate its claim and citation bindings. Recheck access, deletion and relevant versions before releasing factual content |
| Telemetry | Measure local and remote latency separately. Track requirement coverage, attempts, actual and reserved tokens, confirmed and uncertain cost, and partial outcomes |

The smallest slice is an authenticated exact PDF lookup from a committed map
and scoped BM25 through canonical passage hydration, citation binding, and the
delivery gate. It uses real temporary Phase 2 stores and zero provider calls.
The first acceptance cases cover the exact page and span, an excluded foreign
decoy, replacement during the query, and deletion before delivery.

The full [Phase 3 build spec](../docs/specs/0009-phase3-grounded-retrieval.md)
defines reusable code, missing capabilities, typed contracts, routing and
fallback rules, example flows, budgets, failure states, tradeoffs, and the
ordered implementation plan. LAYA stays off. The design uses the existing
providers and stores and has no neural reranker or mandatory graph database.

## 6. Phase 4: Evaluation

Evaluate from extraction onward, not only final Q&A. Use fixed, versioned corpora, holdout questions and consistent scorer/configuration. Preserve the historical baseline; do not claim direct improvement when datasets or scoring differ.

| Layer | Measurements |
|---|---|
| Extraction | Page/slide/sheet coverage, text fidelity, reading order, table cell accuracy, figure-description grounding |
| Ingestion | Evidence preservation, index completeness, duplicate work, failure and retry behavior |
| Retrieval | Recall@k, evidence precision, context sufficiency, source isolation |
| Answer | Grounded accuracy, correctness, completeness, false refusals |
| Efficiency | Ingestion cost, provider calls, tokens/query, p50/p95 latency, Lambda memory and cold start |

Include mixed PDF pages (text, tables and charts), scanned pages, multi-page tables, multi-sheet workbooks, unrelated files in one workspace, related cross-source questions, missing evidence and source replacement/deletion.

Compare a single embedding model plus BM25 against alternatives only after the extraction and evidence contracts pass. No numerical improvement is assumed in advance.

## 7. Phase 5: Intelligent routing and optional enrichment

**Status (`2027-01-02`):** Evaluated and **closed with `decision_mode="deterministic_only"` and `ENABLE_LAYA=false` as production defaults**. Controlled live qualification (`LAYA_ROUTING_MILESTONE_CLOSEOUT.md`) tested LAYA System-1 (`20–22/50` routing vs deterministic `25/50`, zero Bedrock spend), standalone Nova Micro (`31/50` routing, `0/50` operational failures, `$0.002068`), and full end-to-end Mode A vs Mode B on `82` real queries (`ws_mixed_60` `48/60` vs `48/60`, `fresh_holdout_v1` `10/12` strict / `12/12` safe both modes, `independent_holdout_v2` `8/10` both modes, `+$0.00174` extra cost). Both LAYA and Nova Micro remain preserved as disabled-by-default experimental/opt-in providers. Hardened packet guards block optional escalations from dropping baseline evidence or bypassing semantic verification.

Add LAYA only after the deterministic baseline has measurable performance and identified failure categories. LAYA proposes bounded routing/expansion decisions; code validates authorization, readiness, compatibility, deadlines and budgets before executing them.

| Candidate | Reintroduce only if |
|---|---|
| PageIndex | Whole-document hierarchical navigation measurably improves long-document questions |
| Knowledge Graph | Source-supported relationship questions measurably improve over baseline |
| OKF fact extraction | Canonical fact discovery provides measurable benefit beyond dataset descriptors |
| Additional embedding model | A controlled evaluation shows improvement sufficient to justify complexity/cost |
| LAYA | It improves routing or coverage within bounded token and latency costs |

## 8. Implementation order and acceptance gates

```mermaid
flowchart TD
    A[1. Extraction] --> B{Source fidelity and coverage pass?}
    B -->|No| A
    B -->|Yes| C[2. Ingestion]
    C --> D{Evidence and index publication pass?}
    D -->|No| C
    D -->|Yes| E[3. Retrieval]
    E --> F{Grounded end-to-end behavior pass?}
    F -->|No| E
    F -->|Yes| G[4. Evaluation]
    G --> H[5. Intelligent routing only where justified]
```

| Phase | Deliverable / gate |
|---|---|
| 1 | Unified extraction output and deterministic OKF dataset descriptors. Validate source fidelity, coverage, order and failure states. |
| 2 | Canonical storage, context-aware chunks, one model, BM25, dataset registration and Knowledge Map. Verify readiness and version isolation. |
| 3 | Hybrid search, exact structured execution, evidence joins and verified answers; test mixed requirements |
| 4 | Reproducible benchmark with quality/cost/latency evidence and blind cases |
| 5 | Bounded routing/enrichment experiments with an ablation proving incremental value |

Write and test one phase at a time. Do not introduce a new capability to compensate for an unqualified earlier phase. Coding agents may assist with autocomplete, but interfaces, invariants and acceptance tests should be understood and reviewed by the developer.

## 9. Existing audit findings to carry forward


These are findings from the earlier static inspection of `a408907`, not newly reproduced failures. Paths below are relative to `backend/src/`. Some are design gaps or risks rather than confirmed runtime bugs. The deployed ODL implementation may differ from the repository.

| ID | Finding | Evidence |
|---|---|---|
| EXT-001 | Initial routing uses extension only | `ingestion/format_router.py:18-31` |
| EXT-002 | TXT, JSON and Parquet not in supported format set | `ingestion/format_router.py:14-26` |
| EXT-003 | No dedicated initial heavy-PDF route in KRE format router; ODL internal triage requires verification | `ingestion/format_router.py:18-31` |
| EXT-004 | Local PDF fallback mainly extracts plain text, with attempted OCR for textless pages | `ingestion/adapters/pdf_adapter.py:185-235` |
| EXT-005 | CSV rows become text chunks | `ingestion/adapters/csv_adapter.py:38-84` |
| EXT-006 | Dedicated PPTX table/chart extraction absent from inspected adapter | `ingestion/adapters/pptx_adapter.py:8-46` |
| EXT-007 | Chunk-based coverage cannot independently establish full source coverage | `modules/documents/documents_service.py:277-283` |
| EXT-008 | Hybrid flag absent from inspected Lambda payload | `ingestion/adapters/pdf_adapter.py:65-75` |
| EXT-009 | Dev/test skips ODL invocation; add explicit integration qualification, retain isolated unit tests | `ingestion/adapters/pdf_adapter.py:27-30` |
| EXT-010 | Repository PDF Lambda handler returns placeholder; reconcile deployed implementation | `lambdas/pdf_parser/main.py:25-33` |
| ING-001 | Blanket dual embedding calls | `ingestion/embed_service.py:225-239` |
| ING-002 | BGE failure produces deterministic pseudo-vectors | `ingestion/embed_service.py:164-170` |
| ING-003 | Embedding failure is logged and ingestion proceeds; capability readiness must remain truthful | `ingestion/parse_service.py:290-323` |
| ING-004 | Multiple PageIndex/OKF invocation sites; duplicate work not yet reproduced | `ingestion/parse_service.py:294-321`, `modules/documents/documents_service.py:346-376` |
| ING-005 | Snapshot save failure can be followed by Ready status | `modules/documents/documents_service.py:311-344` |
| ING-006 | Zip-based embedding assembly lacks explicit equal-count check; truncation risk | `ingestion/embed_service.py:248-279` |
| ING-007 | Missing selective capability assignment in inspected ingestion path; simplify using parser types rather than a costly classifier | `ingestion/parse_service.py:269-321` |

Earlier proposed ING-008 through ING-014 (unified manifest, hierarchy preservation, content classification, per-block registry, ordered orchestration, workspace publication, document-level versus block-level capabilities) and KM-001 (unified capability map) are design work items, not additional confirmed defects. Retain the useful contracts while dropping per-block semantic model switching.

## 10. References and unresolved decisions

Original KRE design contracts:

- `PROJECT.md:19-25,36-43`: minimum sufficient capabilities, verified claims, bounded work and provenance.
- `ARCHITECTURE.md:5-38,47-78`: canonical evidence, independent baseline publication, Knowledge Map and execution/discovery distinction.
- `REQUIREMENTS.md:5-24,26-54,65-87`: source identity, capability readiness, requirement routing, selective embedding, fallback, graph provenance and coverage.
- `TECHNICAL_SPEC.md:16-60,147-155,176-200`: evidence and capability contracts, exact execution, verification and operational bounds.
- `DEVELOPMENT.md:30-40`: module definition of done and reuse of compatible infrastructure.

External references discussed previously (recheck exact versions during implementation):

- [OpenDataLoader PDF](https://github.com/opendataloader-project/opendataloader-pdf)
- [ODL JSON schema](https://opendataloader.org/docs/reference/json-schema)
- [Open Knowledge Format specification][okf-spec]
- [Anthropic contextual retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [AWS Lambda Python packaging](https://docs.aws.amazon.com/lambda/latest/dg/python-package.html)

Open decisions before coding:

- Actual deployed ODL Lambda request/response contract, hybrid mode and image-description integration.
- Exact common evidence schema and compatibility with existing repository contracts.
- Embedding model, token limits, chunk size and overlap, chosen using measured quality and cost.
- OKF descriptor conformance and metadata storage layout.
- Structured dataset storage and Lambda resource limits.
- Numerical acceptance thresholds and benchmark corpus.

This document is a proposed simplification, not evidence that the new architecture is implemented or faster. It does not replace the current authoritative architecture documents until reviewed and approved. No repository changes, deployment or tests are performed by creating this file.

## Implementation navigation

The package layout for the existing pipeline is documented under
[Phase 1](src/phase1/README.md) and [Phase 2](src/phase2/README.md). Phase 2
exposes directly importable services under `phase2.chunking`,
`phase2.embedding.preparation`, and `phase2.embedding` (split into `contracts`,
`sanitization`, `admission`, `persistence`, `readiness`, `batch`, `titan`, and
`cache`, with dynamic version-bound `evidence_rejections.json` metadata and no
CLI wrappers or benchmark IDs in production code; benchmark qualification tooling
lives in `backend/scripts/qualify_titan_embeddings.py`). See the
[initial package parity report](../docs/reviews/2026-12-09-phase-package-refactor.md)
for the original module mapping and the
[cleanup verification](../docs/reviews/2026-12-09-phase-package-cleanup.md)
for the current compatibility commands and frozen output comparison.

## Post-refactor decisions and deferred enhancements

Phase 2 includes embedding preparation, indexing, dataset registration and the Workspace Knowledge Map. The items below are **proposed or deferred enhancements**, not implemented capabilities, and do not replace the core five-phase roadmap above.

### After Phase 2 (planned, not implemented)

- Dynamic multi-image batching for unresolved PDF regions (extending beyond the current bounded qualification batch).
- Strict typed JSON responses with exact region ID matching.
- Reject missing, duplicate, and unknown IDs at response parsing boundaries.
- Retry only failed regions and cache independently verified results.
- Strengthen OCR, formula, table, and figure semantic verification.
- Benchmark token usage, cost, accuracy, and latency against individual calls.
- Evaluate provider prompt caching only when beneficial; avoid growing chat history.
- Test extraction generalization on unseen PDFs.

### Later roadmap (deferred, not implemented)

- JSON, standalone image, and video ingestion.
- Phase 3 metadata-filtered and direct small-passage retrieval routing (Phase 2 Knowledge Map section hierarchy, cursor pagination, and committed discovery are now implemented).
- Central phase-wise orchestration across Phase 3+ query execution.
- Automatic semantic cross-document relationship extraction (Phase 2 storage and committed discovery of caller-verified `VerifiedRelationship` links are now implemented).
- Differential document ingestion (changed-page detection, differential extraction, and selective page remapping) for consideration after Phase 4; current replacement reprocesses the changed document while Copy-on-Write workspace snapshots preserve unchanged documents without reprocessing.
- Slack, Jira, and enterprise chat integrations with workspace permissions and human approval before external AI replies.

## Phase 1 and Phase 2 baseline closure (2026-12-14)

Phase 1 and Phase 2 are accepted as verified development baselines at `95a9049` (`409 passed, 1 skipped` in `151.50s` with isolated `tmp_path` fixtures, plus clean-start six-document live qualification at `$0.00576745` total cost against the `$0.095` ceiling: ODL `3` calls `$0.000838`, selective repair `12` calls `$0.00185679`, Titan V2 `183` calls `$0.00307266`). Phase 3 retrieval remains unimplemented.

- **Document-level retrieval vs evidence-level accuracy**: Frozen standalone retrieval reached `1.000` `Recall@1`, `MRR`, and `nDCG@3` across `12` BM25 mixed-format queries and `6` Dense PDF queries, while source-level fidelity preserves truthful withholding where extraction or repair is incomplete (`unseen_mistral_7b` retains `3` `insufficient_source_table_grid` tables and `1` `image_budget_deferred`; `unseen_fomc_sep_20241218` rejected `5` `ungrounded_numeric_value` and `1` `ungrounded_text_rewrite` proposals plus `13` deferred images; complex multi-line math displays and unattested handwritten OCR remain withheld).
- **Local search latency vs end-to-end query latency**: Measured local index search latencies (`BM25 p50=2.11ms / p95=9.24ms`; `Dense p50=5.09ms / p95=6.27ms`) exclude remote Bedrock Titan V2 query embedding network calls required for end-to-end semantic search.
- **Successful publication vs complete extraction**: `CombinedBaselinePipeline` atomically `PUBLISHED` all `3` PDFs (`cow_preserved=True`, `0` foreign workspace hits) and committed all `3` CSV datasets (`100%` exact row, column, decimal, and null verification under `header_policy="first_row"`), while document readiness remains truthfully `PARTIAL` where unresolved evidence exists and CSV datasets remain `DEGRADED` until dense schema descriptor embedding is integrated into dataset publication.

Evidence: [final mixed-format live report](../docs/reviews/2026-12-14-final-mixed-format-live-report.md) and [live evidence JSON](../docs/reviews/2026-12-14-final-mixed-format-live-evidence.json).
