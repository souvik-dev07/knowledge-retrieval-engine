"""Project validated document and dataset publications into compact map metadata."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from phase1.publication.heading_text import heading_navigation_text
from phase2.contracts import CanonicalArtifact, EvidenceType, RelationshipKind
from phase2.datasets.contracts import DatasetProvider, redact_sheet_profile
from phase2.datasets.discovery import build_dataset_embedding_inputs
from phase2.datasets.publication import verify_dense_dataset_publication
from phase2.datasets.registry import DatasetRegistry
from phase2.embedding.admission import load_document_admission_inputs
from phase2.embedding.preparation.builder import _unique_object
from phase2.embedding.preparation.validation import validate_document
from phase2.indexing.contracts import DenseIndexConfig, DocumentIndexResult
from phase2.indexing.lexical_contracts import DocumentLexicalResult
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.store import QdrantDenseIndexStore

from .contracts import (
    BlockRef, ColumnRef, Coverage, DatasetRef, DocumentMap, EndpointKind, EndpointRef, EvidenceRef, IndexRef,
    LocalRelationship, SectionRef, SheetRef, Strength,
)
from .index_refs import dense_reference, lexical_reference

_TYPED_ALIASES = {
    "algorithm": EvidenceType.CODE,
    "caption": EvidenceType.CAPTION,
    "equation": EvidenceType.FORMULA,
    "image": EvidenceType.FIGURE,
    "key_value": EvidenceType.NARRATIVE,
    "sidenote": EvidenceType.NARRATIVE,
}


def _edge(source: EndpointRef, target_kind: EndpointKind, target_id, kind: RelationshipKind,
          strength: Strength = "explicit") -> LocalRelationship:
    return LocalRelationship(source=source, target=EndpointRef(kind=target_kind, id=str(target_id)),
                             kind=kind, strength=strength)


def _canonical_manifest(directory: Path, document: CanonicalArtifact) -> tuple[list[dict], tuple[str, ...]]:
    if not (directory / "embedding_inputs.json").is_file():
        return [], ("embedding_manifest_unavailable",)
    _, eligible, excluded, blockers = load_document_admission_inputs(directory)
    for record in (*eligible, *excluded):
        source = record["source"]
        if tuple(source.get(key) for key in ("document_id", "source_version", "published_version", "filename")) != (
            document.document_id, document.source_version, document.published_version, document.filename,
        ):
            raise ValueError("Embedding input publication identity mismatch")
    return [*eligible, *excluded], blockers


def _sections(document: CanonicalArtifact) -> tuple[SectionRef, ...]:
    by_id = {str(row.id): row for row in document.sections}
    sections = []
    for row in document.sections:
        block=document.blocks[str(row.id)]
        title = heading_navigation_text(block.model_dump(mode="python"))
        if title is None:
            raise ValueError("Canonical heading has no title")
        headings = [title]
        parent_id = str(row.parent_id) if row.parent_id is not None else None
        ancestor = parent_id
        while ancestor is not None:
            parent = by_id[ancestor]
            ancestor_block=document.blocks[ancestor]
            headings.append(heading_navigation_text(ancestor_block.model_dump(mode="python")) or "")
            ancestor = str(parent.parent_id) if parent.parent_id is not None else None
        sections.append(SectionRef(id=str(row.id), title=title, heading_path=tuple(reversed(headings)),
                                   level=row.level, parent_id=parent_id, child_ids=tuple(map(str, row.child_ids)),
                                   page_refs=tuple(row.page_refs)))
    return tuple(sections)


def _evidence(document: CanonicalArtifact, memberships, records: list[dict]) -> tuple[EvidenceRef, ...]:
    evidence = []
    by_anchor = defaultdict(list)
    for row in records:
        by_anchor[str(row["source"]["anchor_id"])].append(row)
    for chunk in document.chunks:
        evidence.append(EvidenceRef(id=chunk.id, type=EvidenceType.NARRATIVE,
                                    heading_ids=tuple(map(str, chunk.heading_ids)), page_refs=tuple(chunk.page_refs),
                                    source_ids=tuple(map(str, chunk.source_block_ids)),
                                    embedding_input_ids=tuple(sorted(r["id"] for r in by_anchor[chunk.id]))))
    for typed_id in document.typed_evidence_ids:
        block_id = str(typed_id)
        block = document.blocks[block_id]
        if getattr(block, "status", None) != "evidence":
            continue
        kinds = {r["type"] for r in by_anchor[block_id]} & set(EvidenceType)
        evidence_type = next(iter(kinds)) if len(kinds) == 1 else _TYPED_ALIASES.get(block.type, block.type)
        if evidence_type not in set(EvidenceType):
            continue
        evidence.append(EvidenceRef(id=block_id, type=evidence_type,
                                    heading_ids=tuple(map(str, memberships.get(block_id, ()))),
                                    page_refs=(block.page,) if block.page is not None else (),
                                    source_ids=(block_id,),
                                    embedding_input_ids=tuple(sorted(r["id"] for r in by_anchor[block_id]))))
    return tuple(evidence)


def _relationships(document, sections, evidence, records) -> tuple[LocalRelationship, ...]:
    edges: set[LocalRelationship] = set()
    section_ids = {s.id for s in sections}
    evidence_ids = {r.id for r in evidence}

    def target_kind(target: str) -> EndpointKind:
        if target in section_ids:
            return "section"
        return "evidence" if target in evidence_ids else "block"

    for section in sections:
        source = EndpointRef(kind="section", id=section.id)
        if section.parent_id is not None:
            edges.add(_edge(source, "section", section.parent_id, RelationshipKind.PARENT))
        edges.update(_edge(source, "section", child, RelationshipKind.CHILD) for child in section.child_ids)
    for row in evidence:
        source = EndpointRef(kind="evidence", id=row.id)
        edges.update(_edge(source, "section", ref, RelationshipKind.SECTION) for ref in row.heading_ids)
    for chunk in document.chunks:
        source = EndpointRef(kind="evidence", id=chunk.id)
        for kind in (RelationshipKind.PREVIOUS_CHUNK, RelationshipKind.NEXT_CHUNK):
            target = getattr(chunk, kind.value)
            if target is not None:
                edges.add(_edge(source, "evidence", target, kind, "proximity"))
    for block_id, block in document.blocks.items():
        source = EndpointRef(kind=target_kind(block_id), id=block_id)
        for kind in (RelationshipKind.CAPTION, RelationshipKind.PARENT, RelationshipKind.CONTINUATION):
            target = (block.model_extra or {}).get(kind.value)
            if target is not None:
                t_kind: EndpointKind = "block" if kind == RelationshipKind.CAPTION else target_kind(str(target))
                edges.add(_edge(source, t_kind, target, kind))
        for child in (block.model_extra or {}).get("child_ids", ()):
            edges.add(_edge(source, target_kind(str(child)), child, RelationshipKind.CHILD))
    for record in records:
        source_id = str(record["source"]["anchor_id"])
        source = EndpointRef(kind=target_kind(source_id), id=source_id)
        for link in record["relationships"]:
            if link["kind"] not in (RelationshipKind.EXPLICIT_REFERENCE, RelationshipKind.REFERRED_TO_BY):
                continue
            target = link["target_id"]
            edges.add(_edge(source, target_kind(target), target, RelationshipKind(link["kind"]), link["strength"]))
    return tuple(sorted(edges, key=lambda r: (r.source.kind, r.source.id, r.kind, r.target.kind, r.target.id,
                                              r.strength)))


def build_document_map(
    doc_dir: Path, *, workspace_id: str,
    dense_result: DocumentIndexResult | None = None, dense_store: QdrantDenseIndexStore | None = None,
    dense_config: DenseIndexConfig | None = None,
    lexical_result: DocumentLexicalResult | None = None, lexical_store: BM25LexicalIndexStore | None = None,
    allow_staged: bool = False,
) -> DocumentMap:
    """Build from an authorized canonical artifact directory and optional active indexes."""
    raw = json.loads((doc_dir / "chunked.json").read_bytes(), object_pairs_hook=_unique_object)
    document = CanonicalArtifact.model_validate(raw)
    memberships, invalid, _ = validate_document(raw)
    if invalid:
        raise ValueError("Invalid canonical structural references")
    if raw.get("workspace_id", workspace_id) != workspace_id:
        raise ValueError("Canonical artifact workspace mismatch")
    records, blockers = _canonical_manifest(doc_dir, document)
    sections = _sections(document)
    evidence = _evidence(document, memberships, records)
    blocks = tuple(BlockRef(id=key, type=row.type, status=row.status, page=row.page)
                   for key, row in document.blocks.items())
    identity = workspace_id, doc_dir.name, str(document.source_version), str(document.published_version)
    counts = raw.get("coverage", {})
    coverage = Coverage(status=raw["status"], evidence=counts.get("evidence", len(evidence)),
                        containers=counts.get("container", 0), unresolved=counts.get("unresolved", 0),
                        excluded=counts.get("excluded", 0), missing_pages=tuple(raw.get("missing_pages", ())))
    limitations = tuple(sorted(set(blockers) | {
        issue["reason"] for issue in raw.get("unresolved", ()) if issue.get("reason")
    }))
    return DocumentMap(
        workspace_id=workspace_id, document_id=str(document.document_id), source_version=identity[2],
        published_version=identity[3], filename=document.filename,
        document_type=Path(document.filename).suffix.lower().lstrip(".") or "unknown", search_key=doc_dir.name,
        sections=sections, evidence=evidence, blocks=blocks, edges=_relationships(document, sections, evidence, records),
        coverage=coverage, limitations=limitations,
        dense=dense_reference(identity, dense_result, dense_store, dense_config, doc_dir=doc_dir, allow_staged=allow_staged),
        bm25=lexical_reference(identity, lexical_result, lexical_store, allow_staged=allow_staged),
    )


def build_dataset_map_for_registration(
    registration,
    provider: DatasetProvider | None = None,
    *,
    dense_result: DocumentIndexResult | None = None,
    dense_store: QdrantDenseIndexStore | None = None,
    dense_config: DenseIndexConfig | None = None,
    dense_max_input_tokens: int | None = None,
    lexical_result: DocumentLexicalResult | None = None,
    lexical_store: BM25LexicalIndexStore | None = None,
    allow_staged: bool = False,
) -> DocumentMap:
    """Build a DocumentMap from a verified DatasetRegistration without requiring active overwrite."""
    workspace_id = registration.workspace_id
    dataset_id = registration.dataset_id
    manifest = registration.manifest
    sheets = []
    evidence = []
    edges = []
    dense = IndexRef(reason="dense_publication_unavailable")
    dense_ids = defaultdict(list)
    if dense_result is not None and dense_result.status != "UNAVAILABLE":
        if dense_store is None:
            raise ValueError("Dense dataset publication requires its active index store")
        verify_dense_dataset_publication(
            registration, dense_result, dense_store, dense_config, max_input_tokens=dense_max_input_tokens,
        )
        dense = IndexRef(
            status=dense_result.status,
            generation=dense_result.index_generation,
            digest=dense_result.index_sha256,
            indexed_count=dense_result.indexed_count,
        )
        options = {} if dense_max_input_tokens is None else {"max_input_tokens": dense_max_input_tokens}
        for row in build_dataset_embedding_inputs(registration, **options)["inputs"]:
            if row["status"] == "eligible":
                dense_ids[row["source"]["anchor_id"]].append(row["id"])
    for registered in manifest.sheets:
        if provider is not None and not allow_staged:
            sheet, _ = provider.get_schema(
                workspace_id,
                dataset_id,
                registered.sheet_id,
                expected_artifact_id=registration.artifact_id,
                expected_source_version=registration.source_version,
            )
            if sheet != redact_sheet_profile(manifest, registered):
                raise ValueError("Dataset provider did not return the authorized active sheet schema")
        else:
            sheet = redact_sheet_profile(manifest, registered)
        columns = tuple(
            ColumnRef(
                id=c.column_id,
                name=c.name,
                source_column=c.source_column,
                types=c.types,
                units=c.units,
            )
            for c in sheet.columns
        )
        sheets.append(
            SheetRef(
                id=sheet.sheet_id,
                name=sheet.name,
                source_sheet=sheet.source_sheet,
                row_count=sheet.row_count,
                coverage=sheet.coverage,
                limitations=sheet.limitations,
                columns=columns,
            )
        )
        sheet_endpoint = EndpointRef(kind="sheet", id=sheet.sheet_id)
        edges.extend(_edge(sheet_endpoint, "column", column.id, RelationshipKind.CHILD) for column in columns)
        if sheet.coverage != "unavailable":
            anchor = f"dataset:{sheet.sheet_id}:schema"
            evidence.append(
                EvidenceRef(
                    id=anchor,
                    type=EvidenceType.DATASET_SCHEMA,
                    embedding_input_ids=tuple(dict.fromkeys([anchor, *dense_ids[sheet.sheet_id]])),
                )
            )
            edges.append(_edge(EndpointRef(kind="evidence", id=anchor), "sheet", sheet.sheet_id, RelationshipKind.PARENT))
    identity = workspace_id, registration.document_id, registration.source_version, registration.published_generation
    bm25 = lexical_reference(identity, lexical_result, lexical_store, dataset=registration, allow_staged=allow_staged)
    capabilities = replace(
        registration.capabilities,
        dense_discovery=dense.status != "UNAVAILABLE",
        lexical_discovery=bm25.status != "UNAVAILABLE",
    )
    coverage_status = {"READY": "COMPLETE", "PARTIAL": "PARTIAL", "UNAVAILABLE": "UNAVAILABLE"}
    return DocumentMap(
        workspace_id=workspace_id,
        document_id=registration.document_id,
        source_version=identity[2],
        published_version=identity[3],
        filename=manifest.filename,
        document_type=manifest.format,
        search_key=registration.document_id,
        dataset=DatasetRef(id=dataset_id, artifact_id=registration.artifact_id, capabilities=capabilities),
        sheets=tuple(sheets),
        evidence=tuple(evidence),
        edges=tuple(edges),
        dense=dense,
        bm25=bm25,
        coverage=Coverage(
            status=coverage_status[registration.readiness],
            evidence=len(evidence),
            unresolved=sum(sheet.coverage != "complete" for sheet in sheets),
        ),
        limitations=capabilities.limitations,
    )


def build_dataset_map(
    registry: DatasetRegistry, provider: DatasetProvider, *, workspace_id: str, dataset_id: str,
    dense_result: DocumentIndexResult | None = None, dense_store: QdrantDenseIndexStore | None = None,
    dense_config: DenseIndexConfig | None = None, dense_max_input_tokens: int | None = None,
    lexical_result: DocumentLexicalResult | None = None, lexical_store: BM25LexicalIndexStore | None = None,
    allow_staged: bool = False,
) -> DocumentMap:
    """Reuse the authorized dataset schema projection for each active registered sheet."""
    registration = registry.get_dataset(workspace_id, dataset_id)
    if registration is None:
        raise ValueError("Dataset is not registered in this workspace")
    with registry.lock_active_dataset(
        workspace_id, dataset_id, artifact_id=registration.artifact_id, source_version=registration.source_version,
        published_generation=registration.published_generation,
    ) as registration:
        return build_dataset_map_for_registration(
            registration,
            provider,
            dense_result=dense_result,
            dense_store=dense_store,
            dense_config=dense_config,
            dense_max_input_tokens=dense_max_input_tokens,
            lexical_result=lexical_result,
            lexical_store=lexical_store,
            allow_staged=allow_staged,
        )
