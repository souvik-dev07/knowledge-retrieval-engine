# Phase 1: Extraction, Repair, Publication & Audit

Phase 1 implements file validation, format-specific extraction, source-backed PDF repair, canonical publication, and audit telemetry.

Use `phase1.extraction.service.DocumentExtractor` for dispatch across formats and `phase1.repair.service.PDFRepair` for PDF repair orchestration.

From `backend`, start the repair command with:
```bash
PYTHONPATH=src uv run python -m phase1.repair.cli --help
```
The documented `python -m phase1.pdf_repair` command remains as a delegate for older runbooks and saved invocations.

---

## Root (`phase1/`)

| File | Responsibility |
|---|---|
| `__init__.py` | Package marker for Phase 1. |
| `pdf_repair.py` | Preserves the documented `phase1.pdf_repair` CLI entrypoint by delegating to `phase1.repair.cli`. |

---

## `ingestion/` — Upload & File Validation

| File | Responsibility |
|---|---|
| `__init__.py` | Package marker for ingestion. |
| `upload.py` | `DocumentUploadService`: S3 presigned URL generation, `HeadObject` verification, and DynamoDB metadata persistence. |
| `validation.py` | `ValidatedFile`, `sanitize_filename`, `validate_s3_upload_binding`, `validate_file_bytes`, `validate_pdf_bytes`: validates actual file types, sizes, corruption, and resource limits before parsing. |

---

## `extraction/` — Format Decoders & ODL Transport

| File | Responsibility |
|---|---|
| `__init__.py` | Package marker for extraction. |
| `service.py` | `DocumentExtractor`, `ExtractedDocument`: dispatches validated S3 objects to format-specific decoders and produces the common extraction envelope. |
| `odl.py` | `PDFExtractor`, `ODLExtractionResult`, `element_page`, `iter_blocks`: extracts ordered Markdown, structured blocks, and assets from the ODL Hybrid Lambda. |
| `offline_pdf.py` | `extract_positioned_pdf`: recovers the local PDF text layer with explicit, partial layout coverage. |
| `office.py` | Local Word (`.docx`) and PowerPoint (`.pptx`) decoding. |
| `tabular.py` | Local CSV and Excel (`.xls`, `.xlsx`) decoding. |

---

## `repair/` — Source-Backed PDF Repair

### Top-level orchestration & planning

| File | Responsibility |
|---|---|
| `__init__.py` | Package marker for repair. |
| `cli.py` | `main`: CLI entrypoint to run source-backed PDF repair and publish canonical artifacts. |
| `service.py` | `PDFRepair`: orchestrates source-backed PDF repair without changing publication contracts. |
| `job.py` | `RepairRun`: immutable identity, timing, and mode for a single repair job. |
| `contracts.py` | Shared data models (`FigureDescriptionRecord`, `RepairTarget`, `RepairTargetOutcome`, `RepairIssue`, `SourceFigureTarget`, `RepairPatch`). |
| `source.py` | `RepairSource`, `read_source`: reads source evidence and aligns extraction blocks to Markdown lines. |
| `plan.py` | `RepairPlan`, `FigureTargets`, `RepairChanges`: accumulates targets and edits for a single PDF repair. |
| `line_detection.py` | `detect_headings_and_figures`, `record_unaligned_figures`: identifies heading edits and figures at their source Markdown lines. |
| `region_detection.py` | `detect_regions`, `add_missing_pages`, `add_damaged_blocks`: identifies formula, table, fragment, and missing-page repair targets. |
| `reconcile.py` | `ResolvedTargets`, `reconcile_targets`: applies source-backed proposals before queuing residual vision repairs. |
| `pending.py` | `PendingTargets`, `select_pending_targets`: selects bounded residual repair work in dispatch priority order. |
| `dispatch.py` | Bedrock dispatch, per-attempt accounting, and job limits. |
| `provider_responses.py` | `parse_repair_json`: strict Converse `toolUse` and JSON/fence fallback parser. |
| `verification.py` | `verify_source_patch`: independent source-only verification and deterministic table recovery. |
| `report.py` | `publish_repair`: publishes verified edits and assembles coverage, timing, and target outcomes. |
| `markdown_patterns.py` | Markdown markers shared by repair planning and publication. |

### `repair/deterministic/` — Pure Rule-Based Repairs

| File | Responsibility |
|---|---|
| `__init__.py` | Package marker for deterministic repair. |
| `rules.py` | `RuleProposal`, `RuleOutcome`, `normalize_glyphs`, `apply_r01_to_r14`: deterministic Markdown and source structure repair rules. |
| `service.py` | `DeterministicRepairReport`, `resolve_proposals`, `run_deterministic_repair`: deterministic repair planning and atomic conflict resolution. |

### `repair/structure/` — Positioned Source Evidence & Layout

| File | Responsibility |
|---|---|
| `__init__.py` | Package marker for structure analysis. |
| `layout.py` | `SourceText`, `PageLayout`, `TableCell`, `SourceTable`, `read_page_layout`: reads source PDF text positions for independent table and formula evidence. |
| `prose.py` | `source_structure_proposals`: source-position checks for prose, algorithms, and page furniture. |
| `algorithms.py` | `algorithm_rows`: reads algorithm regions from independently positioned page text. |
| `formulas.py` | `extracted_equations`, `proposal_equations`, `source_equations`, `display_equations`: verifies positional encoding equations without discarding mathematical grouping. |
| `figures.py` | `read_positioned_words`, `figure_proposals`: reconstructs native figure components around a source-confirmed caption. |
| `fragments.py` | `FragmentFigure`, `group_figure_fragments`, `group_geometric_image_fragments`: associates broken figure labels with captions on the same physical page. |
| `geometric_figures.py` | `geometric_figure_proposals`: binds grouped raster panels to their physical captions and labels. |
| `caption_tables.py` | `table_below_caption`, `table_above_caption`: recovers table grids adjacent to a positioned caption. |
| `positioned_tables.py` | `rule_collector`, `table_from_caption`, `extraction_table_end`: reconstructs source grids bounded by PDF rules or strongly aligned text rows. |
| `table_alignment.py` | `recover_table_grid`: verifies rectangular table rows using native PDF text positions and saved cells. |

### `repair/vision/` — Bounded Vision Repair & Figure Descriptions

| File | Responsibility |
|---|---|
| `__init__.py` | Package marker for vision repair. |
| `eligibility.py` | `architecture_fragment`, `unreadable`, `is_blank_or_uniform_image`, `exclusion_reason`: conservative checks for visual evidence before requesting a description. |
| `rendering.py` | `PdfPageInfo`, `CropRequest`, `RenderedCrop`, `RenderStats`, `inspect_pdf_pages`, `normalize_odl_bbox`: source-backed PDF page inspection, coordinate normalization, and bounded crop rendering. |
| `crops.py` | `CropBatch`, `render_repair_crops`: renders each selected physical page once within the repair job limits. |
| `worker.py` | `ModelRepairs`, `run_model_repairs`: dispatches bounded provider work and collects repair results in source order. |
| `structure_requests.py` | Requests and parses narrowly scoped structural patches. |
| `review.py` | `review_structure`: verifies proposed headings and structural patches before accepting edits. |
| `description.py` | `FigureDescription`: downloads and describes figures with job-local image reuse. |
| `apply_descriptions.py` | `apply_descriptions`: binds completed figure descriptions to the source line or canonical figure. |

---

## `publication/` — Canonical Blocks, Grounding & Replay

| File | Responsibility |
|---|---|
| `__init__.py` | Package marker for canonical publication and Markdown projection. |
| `identity.py` | `publication_version`, `markdown_headings`, `canonical_headings`: derives publication identity and heading locators. |
| `alignment.py` | `normalized`, `active_lines`, `native_blocks`, `align_lines`: matches native evidence to source Markdown positions. |
| `edits.py` | `AppliedEdits`, `apply_edits`: applies verified edits and retains original Markdown line locators. |
| `projection.py` | `reconcile_markdown`, `source_order`, `repair_projection`: reconciles accepted Markdown edits with published source evidence. |
| `repaired.py` | `RepairProjection`, `project_repair`: projects accepted repairs into versioned canonical blocks. |
| `coverage.py` | `verified_visual_description`, `classify_block`, `annotate_blocks`: shared publication states for structured source evidence. |
| `grounding.py` | `ground_source_blocks`, `ground_publication`: applies source-backed evidence repairs to both fresh and replayed PDFs. |
| `source_displays.py` | `recover_numbered_displays`: recovers numbered PDF displays as positioned glyphs, with no inferred notation. |
| `source_sections.py` | `restore_source_sections`: restores section hierarchy where native text agrees with positioned headings. |
| `source_visuals.py` | `bind_source_figures`: binds figures and retires their extracted fragments using physical page geometry. |
| `tables.py` | `MarkdownTable`, `markdown_tables`, `native_table_markdown`: table projections for native grids and existing Markdown artifacts. |
| `replay.py` | `recover_legacy`: recovers evidence from legacy flat Phase 1 artifacts without model calls. |

---

## `audit/` — Page Inventory, Telemetry & Pricing

| File | Responsibility |
|---|---|
| `__init__.py` | Package marker for audit. |
| `pages.py` | `ShortLineRun`, `detect_short_line_runs`, `PageAuditRecord`, `select_page_scope`: per-page physical PDF vs ODL extraction audit and repair scope selection. |
| `pricing.py` | `ModelRate`, `lookup_rate`, `calculate_token_cost_usd`: dated Bedrock model/region rate card and exact `Decimal` cost accounting. |
| `audit` | `pages.py`, `pricing.py`, `telemetry.py` |
| `telemetry.py` | `StageTimings`, `CallRecord`, `UsageBreakdown`, `JobTelemetry`: Phase 1 telemetry, stage timings, usage breakdown, and `Decimal` cost reporting. |

---

## Core Schemas & Contracts

| Package / File | Key Schemas & Data Models |
|---|---|
| `ingestion/validation.py` | `ValidatedFile` |
| `extraction/service.py` | `ExtractedDocument` |
| `extraction/odl.py` | `ODLExtractionResult` |
| `repair/contracts.py` | `FigureDescriptionRecord`, `RepairTarget`, `RepairTargetOutcome`, `RepairIssue`, `SourceFigureTarget`, `RepairPatch` |
| `repair/job.py` | `RepairRun` |
| `repair/plan.py` | `RepairPlan`, `FigureTargets`, `RepairChanges` |
| `audit/pages.py` | `PageAuditRecord`, `ShortLineRun` |
| `audit/pricing.py` | `ModelRate` |
| `audit/telemetry.py` | `StageTimings`, `CallRecord`, `UsageBreakdown`, `JobTelemetry` |

## Deterministic structured datasets

Use `phase1.datasets.extract_dataset` for local CSV, XLSX, XLSM and XLS sources.
The Phase 1 CLI writes the artifact under `<output-dir>/datasets`. S3 upload
completion publishes the artifact privately under the workspace and document
and returns `dataset_manifest_key` in the version metadata. For S3 extraction,
`DocumentExtractor` accepts `dataset_output_root` to retain a local artifact.

The artifact contains `index.md`, `dataset.md`, `dataset.json` and one
`sheet-N.jsonl` file per sheet. Use `load_dataset` with the authorized
workspace, document and source version to check integrity and stream records.
Column and sheet IDs retain physical positions, and each row ID preserves its
source coordinate. Inferred headers remain in the typed stream. CSV empty
strings stay distinct from absent fields. Spreadsheet expressions and unverified
cached values carry separate provenance when the format exposes them.

The upload path uses no samples. A trusted local caller can authorize up to five
sample rows and display inferred source labels with `include_samples=True`.
Otherwise the Markdown uses positional names and the typed manifest retains
the source labels. Malformed inputs and resource limit
violations fail before manifest publication. Empty sheets remain in the inventory.
See the [dataset contract](../../REFACTOR.md#42-csv-and-excel-dataset-artifacts)
for limitations and the boundary to later phases.
