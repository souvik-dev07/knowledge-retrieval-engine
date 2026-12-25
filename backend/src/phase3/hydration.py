"""Bounded canonical evidence and section context hydration."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from time import monotonic
import json

from pydantic import TypeAdapter

from phase1.extraction.offline_prose import physical_prose_slice
from phase1.publication.heading_text import heading_navigation_text
from phase2.contracts import CanonicalArtifact, CanonicalBlock, EmbeddingManifest, EvidenceType, RelationshipKind
from phase2.embedding.preparation.serializers.evidence import typed_content
from phase2.embedding.sanitization import sanitize_admitted_record
from phase2.indexing.contracts import DenseIndexSearchHit
from phase2.indexing.lexical_contracts import LexicalSearchHit
from phase2.knowledge_map.contracts import DocumentMap, EvidenceRef
from phase2.pipeline.canonical import CanonicalPublication
from phase2.pipeline.contracts import CommitPointer, CorruptedArtifactError

from .contracts import EvidencePassage, HydratedEvidence, Requirement
from .exact_evidence import CitationRef, _physical_ranges
from .support import literal_present
from .support_text import _sentence_spans


_manifest_adapter = TypeAdapter(EmbeddingManifest)


class UnboundSearchHit(CorruptedArtifactError):
    """Index hit metadata or text disagrees with the committed input."""


@dataclass(slots=True)
class HydrationBudget:
    deadline: float
    limit: int = 24
    anchors: set[tuple[str, str, str]] = field(default_factory=set)
    denials: int = 0

    @property
    def exhausted(self) -> bool:
        return monotonic() >= self.deadline or len(self.anchors) >= self.limit

    def claim(self, pointer: CommitPointer, anchor: str) -> bool:
        key = (pointer.document_id, pointer.publication_id, anchor)
        if monotonic() >= self.deadline or (key not in self.anchors and len(self.anchors) >= self.limit):
            self.denials += 1
            return False
        self.anchors.add(key)
        return True


def _mint_citation(
    pointer: CommitPointer,
    digest: str,
    page: int | None,
    block_id: str,
    left: int | None,
    right: int | None,
    text: str,
    *,
    line_start: int | None = None,
    line_end: int | None = None,
    offset_start: int | None = None,
    offset_end: int | None = None,
    row_index: int | None = None,
    col_index: int | None = None,
    cell_coordinates: tuple[tuple[int, int, int], ...] = (),
) -> CitationRef:
    loc = {
        "document_id": pointer.document_id,
        "publication_id": pointer.publication_id,
        "source_version": pointer.source_version,
        "published_version": pointer.published_version,
        "artifact_sha256": digest,
        "page": page,
        "block_id": str(block_id),
        "start": left,
        "end": right,
        "line_start": line_start,
        "line_end": line_end,
        "offset_start": offset_start,
        "offset_end": offset_end,
        "row_index": row_index,
        "col_index": col_index,
        "cell_coordinates": cell_coordinates,
        "passage_sha256": sha256(text.encode()).hexdigest(),
    }
    citation_id = sha256(json.dumps([pointer.workspace_id, loc], sort_keys=True).encode()).hexdigest()
    return CitationRef(citation_id=citation_id, **loc)


def reconstruct_verified_table_rows(
    block_dict: dict,
    filename: str,
    caption: str | None,
) -> list[tuple[int, int, tuple[tuple[int, int, int], ...], str]]:
    """Reconstruct (row_index, row_page, cell_coordinates, text) from a verified canonical table block."""
    if (block_dict.get("type") != "table" or block_dict.get("status") != "evidence"
            or block_dict.get("grid_verified") is not True):
        return []
    kind, context_lines, row_lines, reason = typed_content(block_dict, filename, caption)
    if kind != "table" or reason is not None or not row_lines:
        return []
    default_page = block_dict.get("page")
    if type(default_page) is not int or default_page < 1:
        return []
    raw_rows = block_dict.get("rows") or []
    header_prefix = "\n".join(context_lines)
    out: list[tuple[int, int, tuple[tuple[int, int, int], ...], str]] = []
    for idx, row_text in enumerate(row_lines, start=1):
        row_page = default_page
        row_num = idx
        coords: list[tuple[int, int, int]] = []
        raw_row = raw_rows[idx - 1] if idx - 1 < len(raw_rows) else None
        if isinstance(raw_row, dict):
            rn = raw_row.get("row number")
            if type(rn) is int and rn > 0:
                row_num = rn
            cells = raw_row.get("cells") or []
            cell_pages: list[int] = []
            for c_idx, cell in enumerate(cells, start=1):
                if not isinstance(cell, dict):
                    continue
                cr = cell.get("row number") if type(cell.get("row number")) is int else row_num
                cc = cell.get("column number") if type(cell.get("column number")) is int else c_idx
                cp = cell.get("page number") if type(cell.get("page number")) is int and cell.get("page number") > 0 else default_page
                cell_pages.append(cp)
                coords.append((cr, cc, cp))
            if cell_pages:
                row_page = cell_pages[0]
        elif isinstance(raw_row, list):
            for c_idx in range(1, len(raw_row) + 1):
                coords.append((row_num, c_idx, default_page))
        full_text = f"{header_prefix}\n{row_text}" if header_prefix else row_text
        out.append((row_num, row_page, tuple(coords), full_text))
    return out


def _table_input_positions(input_text: str, row_lines: list[str]) -> tuple[int, ...]:
    """Bind a ranked atomic table input to its exact canonical row units."""
    _,separator,body=input_text.rpartition("\n\n")
    if not separator or not body:
        raise UnboundSearchHit("Table input lacks its canonical row body")
    canonical={line:i for i,line in enumerate(row_lines)}
    positions=[]
    for line in body.splitlines():
        if line not in canonical:
            raise UnboundSearchHit("Table input row differs from canonical grid")
        positions.append(canonical[line])
    if not positions or any(b!=a+1 for a,b in zip(positions,positions[1:])):
        raise UnboundSearchHit("Table input rows are not a contiguous canonical partition")
    return tuple(positions)


def verify_canonical_passage(part: EvidencePassage, canonical: dict[str, dict[str, dict]], filename: str = "doc.pdf") -> bool:
    """Independently verify a text span or table row passage against retained canonical blocks."""
    citation = part.citation
    doc_blocks = canonical.get(citation.document_id, {})
    block = doc_blocks.get(citation.block_id)
    if not block or block.get("status") != "evidence":
        return False
    if part.proof_scope != block.get("proof_scope", "claim"):
        return False
    if citation.start is None and citation.end is None and citation.row_index is not None:
        if (block.get("native_header_role_unverified") is True or not part.grid_verified
                or block.get("grid_verified") is not True or part.proof_scope != "claim"):
            return False
        cap_id = block.get("caption_id")
        caption = None
        if cap_id is not None:
            cap_blk = doc_blocks.get(str(cap_id))
            if cap_blk and cap_blk.get("status") == "evidence":
                caption = cap_blk.get("content")
        reconstructed = reconstruct_verified_table_rows(block, filename, caption)
        for row_num, row_page, coords, expected_text in reconstructed:
            if row_num == citation.row_index:
                expected_hash = sha256(expected_text.encode()).hexdigest()
                return (
                    row_page == citation.page
                    and coords == citation.cell_coordinates
                    and part.text == expected_text
                    and citation.passage_sha256 == expected_hash
                )
        return False
    if not isinstance(block.get("content"), str) or citation.start is None or citation.end is None:
        return False
    start, end = citation.start, citation.end
    content = block["content"]
    ranges = block.get("source_spans")
    physical = (
        any(span["page"] == citation.page and span["start"] <= start < end <= span["end"] for span in ranges)
        if ranges is not None else (
            block.get("page") == citation.page
            if block.get("page") is not None
            else (
                citation.page is None
                and block.get("line_start") is not None
                and block.get("line_start") == citation.line_start
                and block.get("line_end") == citation.line_end
            )
        )
    )
    return (
        physical
        and 0 <= start < end <= len(content)
        and content[start:end] == part.text
        and sha256(part.text.encode()).hexdigest() == citation.passage_sha256
    )


def complete_source_sentence_ranges(content: str, start: int, end: int) -> tuple[tuple[int, int], ...]:
    """Never promote a chunk-edge slice to a complete source sentence."""
    return tuple((a-start, b-start) for a,b,_ in _sentence_spans(content)
                 if start <= a < b <= end)


class CanonicalDocumentReader:
    """Verified canonical artifact reader supporting progressive bounded hydration."""

    def __init__(self, pointer: CommitPointer, doc_map: DocumentMap, retained: CanonicalPublication) -> None:
        self.pointer = pointer
        self.doc_map = doc_map
        identity = (pointer.document_id, pointer.source_version, pointer.published_version)
        if retained.digest != pointer.canonical_digest or not retained.matches(identity):
            raise CorruptedArtifactError("Canonical publication identity mismatch")
        self.digest = retained.digest
        self.artifact = CanonicalArtifact.model_validate_json(retained.chunked)
        manifest = _manifest_adapter.validate_json(retained.manifest)
        self.inputs = {item["id"]: item for item in manifest["inputs"]}
        self.chunks = {chunk.id: chunk for chunk in self.artifact.chunks}
        self.sections_by_id = {sec.id: sec for sec in doc_map.sections}
        self.block_refs = {block.id: block for block in doc_map.blocks}
        self.edges = {}
        for edge in doc_map.edges:
            if edge.strength == "explicit":
                self.edges.setdefault((edge.source.kind, edge.source.id), []).append(edge)

    def hydrate_hit(
        self,
        hit: LexicalSearchHit | DenseIndexSearchHit,
        evidence: EvidenceRef,
        requirement: Requirement,
        budget: HydrationBudget,
        *,
        hydrate_context: bool,
    ) -> HydratedEvidence | None:
        """Verify source integrity and return attributed passages without assessing the request."""
        pointer = self.pointer
        item = self.inputs.get(hit.input_id)
        if item is None or item["status"] != "eligible":
            return None
        source = item["source"]
        _, payload_digest, _, _ = sanitize_admitted_record(item)
        if (
            str(source["anchor_id"]) != evidence.id
            or (source["document_id"], source["source_version"], source["published_version"])
            != (pointer.document_id, pointer.source_version, pointer.published_version)
            or item["content_sha256"] != hit.original_content_sha256
            or payload_digest != hit.payload_sha256
            or sha256(hit.text.encode()).hexdigest() != payload_digest
        ):
            raise UnboundSearchHit("Index hit does not bind to canonical input")

        chunk = self.chunks.get(evidence.id)
        spans = source["spans"]
        anchor_spans = {str(span["block_id"]): span for span in chunk.spans} if chunk else {}
        if item["type"] == EvidenceType.NARRATIVE and (
            not chunk or (chunk.source_version, chunk.published_version)
            != (pointer.source_version, pointer.published_version)
        ):
            raise CorruptedArtifactError("Narrative input has no committed anchor")
        if chunk is None:
            block = self.artifact.blocks.get(evidence.id)
            if not block or block.status != "evidence":
                return None
            if block.type == "table":
                passages = self._table_passages(block, evidence, item["text"])
                if not passages:
                    return None
                if hydrate_context:
                    passages.extend(self._context(evidence, passages, requirement, budget))
                return HydratedEvidence(
                    requirement_id=requirement.id, document_id=pointer.document_id,
                    evidence_id=evidence.id, input_id=hit.input_id, evidence_type=evidence.type,
                    pages=tuple(sorted({part.citation.page for part in passages if part.citation.page is not None})),
                    section_path=tuple(self.sections_by_id[hid].title for hid in evidence.heading_ids
                                       if hid in self.sections_by_id),
                    text="\n".join(part.text for part in passages),
                    citations=tuple(part.citation for part in passages),
                    hydrated_from=("canonical_hit", *dict.fromkeys(part.role for part in passages if part.role != "primary")),
                    passages=tuple(passages),
                )
            if not block.content:
                return None
            spans = [{"block_id": evidence.id, "start": 0, "end": len(block.content)}]
            anchor_spans = {evidence.id: spans[0]}

        passages: list[EvidencePassage] = []
        for span in spans:
            block_id = str(span["block_id"])
            block = self.artifact.blocks.get(block_id)
            parent_span = anchor_spans.get(block_id)
            left, right = span["start"], span["end"]
            if (
                not block or block.status != "evidence" or block_id not in evidence.source_ids
                or not block.content or parent_span is None
                or not parent_span["start"] <= left < right <= parent_span["end"] <= len(block.content)
            ):
                raise CorruptedArtifactError("Canonical input span differs from its anchor")
            for passage in self._passages(block, left, right, "primary"):
                page = passage.citation.page
                if page is not None and (page not in evidence.page_refs or page not in source["page_refs"]):
                    raise CorruptedArtifactError("Canonical input span differs from its physical page")
                passages.append(passage)
        if not passages:
            return None
        if hydrate_context:
            passages.extend(self._context(evidence, passages, requirement, budget))
        return HydratedEvidence(
            requirement_id=requirement.id, document_id=pointer.document_id,
            evidence_id=evidence.id, input_id=hit.input_id, evidence_type=evidence.type,
            pages=tuple(sorted({part.citation.page for part in passages if part.citation.page is not None})),
            section_path=tuple(self.sections_by_id[hid].title for hid in evidence.heading_ids
                               if hid in self.sections_by_id),
            text="\n".join(part.text for part in passages),
            citations=tuple(part.citation for part in passages),
            hydrated_from=("canonical_hit", *dict.fromkeys(part.role for part in passages if part.role != "primary")),
            passages=tuple(passages),
        )

    def _table_passages(self, block: CanonicalBlock, evidence: EvidenceRef, input_text: str) -> list[EvidencePassage]:
        """Serialize verified table rows using typed_content without fabricating text offsets."""
        block_dict = block.model_dump(mode="python")
        # Newly recovered physical source grids can participate in discovery,
        # but physical occupancy does not prove their header or relation roles.
        # Never hydrate a proof-capable passage from this unresolved schema.
        if block_dict.get("native_header_role_unverified") is True:
            return []
        cap_id = block_dict.get("caption_id")
        caption = None
        if cap_id is not None:
            cap_blk = self.artifact.blocks.get(str(cap_id))
            if cap_blk and cap_blk.status == "evidence":
                caption = cap_blk.content
        default_page = block.page if block.page and block.page > 0 else (evidence.page_refs[0] if evidence.page_refs else None)
        if default_page is None or default_page not in evidence.page_refs:
            return []
        rows = reconstruct_verified_table_rows(block_dict, self.artifact.filename, caption)
        if not rows:
            return []
        _,_,row_lines,reason=typed_content(block_dict,self.artifact.filename,caption)
        if reason or len(row_lines)!=len(rows):
            return []
        positions=_table_input_positions(input_text,row_lines)
        passages: list[EvidencePassage] = []
        for row_num, row_page, coords, full_text in (rows[i] for i in positions):
            cit = _mint_citation(
                self.pointer, self.digest, row_page, str(block.id), None, None, full_text,
                row_index=row_num, cell_coordinates=coords,
            )
            passages.append(EvidencePassage(text=full_text, role="primary", grid_verified=True, citation=cit))
        return passages

    def _passages(self, block: CanonicalBlock, left: int, right: int, role: str):
        if not block.content:
            return
        extra = block.model_extra or {}
        scope = extra.get("proof_scope", "claim")
        if scope not in {"claim", "literal_only"}:
            raise CorruptedArtifactError("Unknown canonical proof scope")
        if scope == "literal_only":
            offsets = extra.get("physical_page_text_offsets")
            origin_ok=(extra.get("native_cell_prose_provenance") == "independent_child_text_only"
                       or (extra.get("native_recovery_origin") == "original_positioned_words"
                           and extra.get("native_text_source_proof_status") == "verified"
                           and (extra.get("native_text_source_proof") or {}).get("kind") == "recovered_positioned_page_text"))
            if (not origin_ok
                    or not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(i) is not int for i in offsets)
                    or offsets[0] < 0 or offsets[1] - offsets[0] != len(block.content)):
                raise CorruptedArtifactError("Literal fragment lacks source-bound offsets")
        if extra.get("line_group_provenance")=="positioned_contiguous_text_lines":
            try:
                physical_prose_slice(block.model_dump(mode="python"),left,right)
            except ValueError as exc:
                raise CorruptedArtifactError("Positioned prose physical and logical spans disagree") from exc
        for page, start, end in _physical_ranges(block, left, right):
            text = block.content[start:end]
            yield EvidencePassage(
                text=text, role=role, grid_verified=extra.get("grid_verified") is True,
                proof_scope=scope,
                source_sentence_ranges=complete_source_sentence_ranges(block.content,start,end),
                citation=_mint_citation(
                    self.pointer,
                    self.digest,
                    page,
                    str(block.id),
                    start,
                    end,
                    text,
                    line_start=extra.get("line_start"),
                    line_end=extra.get("line_end"),
                    offset_start=extra.get("offset_start"),
                    offset_end=extra.get("offset_end"),
                ),
            )

    def _context(self, evidence: EvidenceRef, passages: list[EvidencePassage],
                 requirement: Requirement, budget: HydrationBudget):
        """One immediate section and one explicit caption or continuation from the pinned map."""
        if any(part.proof_scope != "claim" for part in passages):
            return
        expanded = set()
        primary = {part.citation.block_id for part in passages}
        anchor_edges = self.edges.get(("evidence", evidence.id), ())
        if evidence.heading_ids:
            heading_id = evidence.heading_ids[-1]
            section = self.sections_by_id.get(heading_id)
            heading = self.artifact.blocks.get(heading_id)
            if (
                section and heading and heading.status == "evidence" and heading.type == "heading"
                and heading_navigation_text(heading.model_dump(mode="python")) == section.title
                and any(literal_present(term, section.title) for term in requirement.terms)
                and any(edge.kind == RelationshipKind.SECTION and edge.target.kind == "section"
                        and edge.target.id == heading_id for edge in anchor_edges)
                and budget.claim(self.pointer, heading_id)
            ):
                expanded.add(heading_id)
                yield from self._passages(heading, 0, len(heading.content), "parent_section")
        for source_id in sorted(primary):
            source = self.artifact.blocks[source_id]
            references = source.model_extra or {}
            for kind in ("block", "evidence"):
                for edge in self.edges.get((kind, source_id), ()):
                    role = {RelationshipKind.CAPTION: "caption", RelationshipKind.CONTINUATION: "continuation"}.get(edge.kind)
                    target_id = edge.target.id
                    if (role is None or edge.target.kind not in {"block", "evidence"}
                            or str(references.get(edge.kind.value)) != target_id
                            or target_id in primary | expanded):
                        continue
                    if role == "caption" and not {"caption", "figure", "chart", "table"} & set(requirement.terms):
                        continue
                    node = self.block_refs.get(target_id)
                    block = self.artifact.blocks.get(target_id)
                    if (not node or not block or node.status != "evidence" or block.status != "evidence"
                            or (block.model_extra or {}).get("proof_scope", "claim") != "claim"
                            or not block.content or not budget.claim(self.pointer, target_id)):
                        continue
                    yield from self._passages(block, 0, len(block.content), role)
                    return
