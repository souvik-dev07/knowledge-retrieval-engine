# Phase 2 packages

Phase 2 provides directly importable Python services for web APIs and Lambda
handlers, with no CLI or `argparse` dependencies in `src/phase2`.

## Package layout

- `phase2.chunking`: `ContextAwareChunker`, `chunk_document_dir`, and
  `chunk_output_directory` build canonical schema 2.0 chunks (`service.py`,
  `narrative.py`, `boundaries.py`).
- `phase2.contracts`: typed JSON boundary and record definitions for schema 2.0
  chunks and schema 1.0 embedding inputs.
- `phase2.embedding.preparation`: `EmbeddingInputBuilder`,
  `EmbeddingPreparationConfig`, `build_embedding_inputs`, `encode_manifest`, and
  `load_embedding_inputs` assemble schema 1.0 manifests with deterministic
  serializers, token budgeting, and canonical validation.
- `phase2.embedding`: bounded Amazon Titan Text Embeddings V2
  (`amazon.titan-embed-text-v2:0`, 1024 dimensions, normalized cosine vectors)
  orchestration split into cohesive modules:
  - `contracts.py`: typed admission, rejection, outcome, and readiness contracts.
  - `sanitization.py`: leading corrupted inherited heading cleanup.
  - `admission.py`: evidence-type-specific admission and version-bound
    `evidence_rejections.json` / `ApprovedInputGate` screening.
    A positive approval can satisfy manual review after the same admission policy
    required for automatic inputs. Document-wide offline visual coverage blockers
    stay visible in readiness and lexical status independently of excluded input counts.
  - `persistence.py`: atomic cache, `embedding_payloads.json`, and
    `embedding_readiness.json` writers.
  - `readiness.py`: truthful `READY` / `PARTIAL` / `NOT_READY` / `DRY_RUN`
    status and report builders.
  - `batch.py`: `embed_document` and `embed_workspace` service orchestration.
  - `titan.py` and `cache.py`: bounded Bedrock Titan V2 client and atomic
    content-hash cache.
- `phase2.indexing`:
  - Dense indexing: Qdrant-backed dense vector indexing (`QdrantDenseIndexStore`,
    `index_document`, `index_workspace`, `remove_document_from_index`,
    `search_dense_index`) under `contracts.py`, `store.py`, and `service.py`, with
    workspace isolation, generation-scoped `uuid5(workspace_id:document:input_id:generation)`
    point IDs, atomic `active_generations.json` publication switching, stale
    generation cleanup, and `dense_index_manifest.json` publication.
  - Lexical indexing: BM25Plus lexical indexing (`BM25LexicalIndexStore`,
    `index_document_lexical`, `index_workspace_lexical`,
    `remove_document_from_lexical_index`, `search_lexical_index`,
    `tokenize_lexical`) under `lexical_contracts.py`, `lexical_tokenizer.py`,
    `lexical_store.py`, and `lexical_service.py`, with independent admission
    screening, generation-scoped atomic `active_lexical_generations.json`
    switching, and process-local thread safety (`threading.RLock`).
- `phase2.datasets`: SQLite-backed `DatasetRegistry` with active-generation
  locking and verified Dense and BM25 readiness, storage-neutral
  `DatasetProvider` / `JsonlDatasetProvider` (explicit multi-sheet disambiguation,
  redacted schema responses via `redact_sheet_profile`, column projection,
  single-pass integrity verification, typed streaming, and unkeyed integrity
  cursor pagination), and schema-only discovery adapters
  (`build_dataset_embedding_inputs` with wide-schema token-budget partitioning,
  `build_dataset_lexical_records`, `index_registered_dataset_lexical`) under
  `contracts.py`, `registry.py`, `provider.py`, and `discovery.py`.
- `phase2.knowledge_map`: SQLite-backed `KnowledgeMapStore` and builders
  (`build_document_map`, `build_dataset_map`) binding `resolve_index_input` to
  committed index generations, requiring new publication identities on
  content-changing replacements, and invalidating stale relationship links.
- `phase2.pipeline`: `CombinedBaselinePipeline`, `PublicationCommitStore`, and
  `CommittedSnapshotReader` under `contracts.py`, `commit_store.py`, and
  `service.py` coordinating staged validation, bounded retry/recovery,
  degraded lexical fallback, rollback/abandoned-generation cleanup, and a
  single authoritative SQLite commit pointer across all participating stores.

## Evaluation tooling

Benchmark-specific qualification scripts live outside `src/phase2` under
`backend/scripts/qualify_titan_embeddings.py` and
`backend/scripts/titan_qualification_specs.py`. Hybrid RRF belongs to later features.

## Structured dataset handoff

Phase 1 owns extraction (`schema_version=2` manifests) and the OKF descriptor.
Phase 2 registers validated artifacts in `DatasetRegistry`, serves typed rows
through `JsonlDatasetProvider`, and adapts authorized schema metadata to
`EmbeddingManifest` (`dataset_schema`) and `BM25LexicalIndexStore` without
reparsing source files or embedding raw data rows. Legacy `schema_version=1`
artifacts are rejected by `load_dataset` with regeneration guidance. Existing
PDF chunking, embedding, dense and BM25 paths are independent of this handoff.
See [Future DatasetProvider capabilities](../../REFACTOR.md#future-datasetprovider-capabilities)
for future connector and query execution requirements.


## Workspace Knowledge Map

`phase2.knowledge_map.builder` projects canonical documents and registered
datasets into `DocumentMap`. Pass actual index publication results and stores
to attach verified generation references. Source metadata and capability
snapshots use `SourceSummary`. The nodes hold locators and authorized schema
metadata, independent of original text, rows and vectors.

`KnowledgeMapStore` persists the directory in SQLite. Use `stage` then
`publish` for optimistic validation or `register` for the direct path.
`list_sources`, `find_sections`, `find_columns` and relationship listings
provide bounded keyset pages. A filtered page can be empty while its cursor
still advances. Supply the active `DatasetRegistry` to serve sheet and column
metadata. Use `capabilities` with the current stores before dispatching
retrieval. `resolve_evidence` and `resolve_index_input` use version-bound
identities. Verified cross-document links require an external verification
reference. Independent source replacement or deletion invalidates them.

All workspace IDs and artifact paths are supplied by an authorized caller.
Map transactions are local to SQLite. Candidate matches remain soft and allow
broader workspace search. Phase 3 plans include candidate-scoped BM25,
selective context resolution and retrieval benchmarking.

## Accepted baseline status (2026-12-14)

Phase 2 is accepted as a verified development baseline at `95a9049` (`409` offline tests passing with isolated `tmp_path` fixtures; zero dependencies on deleted `backend/output/`). Clean-start live qualification across `6` frozen documents (`3` PDFs, `3` CSVs) verified `183/183` Titan V2 calls (`$0.00307266`, `177` unique normalized 1024-dim vectors, `0` retries), `PUBLISHED` atomic CoW PDF commits, `DEGRADED` CSV commits (`header_policy="first_row"`, `100%` exact row/value fidelity, dense schema descriptor embedding deferred outside `publish_dataset`), `cow_preserved=True` on incremental addition, `0` foreign workspace hits, and `1.000` document-level `Recall@1`/`MRR`/`nDCG@3` on frozen BM25 (`12` queries, local `p50=2.11ms`) and Dense (`6` queries, local `p50=5.09ms`, excluding Bedrock query embedding latency) benchmarks. See [final mixed-format live report](../../../docs/reviews/2026-12-14-final-mixed-format-live-report.md).
