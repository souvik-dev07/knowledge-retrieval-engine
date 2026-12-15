"""ObjectGraph-inspired progressive canonical context hydration."""

from __future__ import annotations

from hashlib import sha256
import json

from pydantic import TypeAdapter

from phase2.contracts import CanonicalArtifact, CanonicalBlock, EmbeddingManifest, EvidenceType
from phase2.embedding.sanitization import sanitize_admitted_record
from phase2.indexing.lexical_contracts import LexicalSearchHit
from phase2.knowledge_map.contracts import DocumentMap, EvidenceRef
from phase2.pipeline.canonical import CanonicalPublication
from phase2.pipeline.contracts import CommitPointer, CorruptedArtifactError

from .contracts import HydratedEvidence
from .exact_evidence import CitationRef, _physical_ranges

_manifest_adapter = TypeAdapter(EmbeddingManifest)


def _block_text(block: CanonicalBlock) -> str:
    parts = [p for p in (block.content, (block.model_extra or {}).get("caption")) if isinstance(p, str) and p.strip()]
    return "\n".join(parts)


def _mint_citation(
    pointer: CommitPointer,
    digest: str,
    page: int,
    block_id: str,
    left: int,
    right: int,
    text: str,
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
        "passage_sha256": sha256(text.encode()).hexdigest(),
    }
    citation_id = sha256(json.dumps([pointer.workspace_id, loc], sort_keys=True).encode()).hexdigest()
    return CitationRef(citation_id=citation_id, **loc)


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
        self.block_order = list(self.artifact.blocks.keys())
        self.block_pos = {bid: idx for idx, bid in enumerate(self.block_order)}
        self.sections_by_id = {sec.id: sec for sec in doc_map.sections}

    def hydrate_hit(
        self,
        hit: LexicalSearchHit,
        evidence: EvidenceRef,
        requirement_id: str,
        missing_terms: set[str],
        *,
        hydrate_context: bool = True,
        max_neighbor_blocks: int = 2,
    ) -> HydratedEvidence | None:
        """Verify hit lineage and progressively hydrate bounded canonical context if needed."""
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
            raise CorruptedArtifactError("Lexical hit does not bind to canonical input")

        texts: list[str] = []
        citations: list[CitationRef] = []
        pages: set[int] = set()
        hydrated_from: list[str] = ["canonical_hit"]
        seen_blocks: set[str] = set()

        # 1. Verify and extract primary canonical spans
        chunk = self.chunks.get(evidence.id)
        anchor_spans = {str(s["block_id"]): s for s in chunk.spans} if chunk else {}

        for span in source["spans"]:
            block_id = str(span["block_id"])
            block = self.artifact.blocks.get(block_id)
            if not block or block_id not in evidence.source_ids or block.status != "evidence":
                continue
            start, end = span["start"], span["end"]
            if chunk is not None:
                anchor_span = anchor_spans.get(block_id)
                if (
                    not block.content
                    or anchor_span is None
                    or not anchor_span["start"] <= start < end <= anchor_span["end"] <= len(block.content)
                ):
                    raise CorruptedArtifactError("Canonical input span differs from its anchor")
                for page, left, right in _physical_ranges(block, start, end):
                    if page not in evidence.page_refs or page not in source["page_refs"]:
                        raise CorruptedArtifactError("Canonical input span differs from its physical page")
                    seg = block.content[left:right]
                    texts.append(seg)
                    pages.add(page)
                    citations.append(_mint_citation(pointer, self.digest, page, block_id, left, right, seg))
            else:
                # Typed non-chunk evidence (e.g. table, formula, figure)
                btxt = _block_text(block)
                if btxt and block.page is not None and block.page > 0:
                    if block.page not in evidence.page_refs:
                        raise CorruptedArtifactError("Typed evidence page mismatch")
                    texts.append(btxt)
                    pages.add(block.page)
                    citations.append(_mint_citation(pointer, self.digest, block.page, block_id, 0, len(btxt), btxt))
            seen_blocks.add(block_id)

        if not citations:
            return None

        # Check if progressive hydration is needed for missing requirement terms
        combined_low = " ".join(texts).casefold()
        still_missing = {t for t in missing_terms if t not in combined_low}

        if hydrate_context and still_missing:
            # 2a. Parent section hierarchy (up 1 level)
            section_titles: list[str] = []
            for hid in evidence.heading_ids:
                sec = self.sections_by_id.get(hid)
                if sec is not None:
                    section_titles.append(sec.title)
                    h_blk = self.artifact.blocks.get(sec.id)
                    if h_blk and h_blk.status == "evidence" and str(h_blk.id) not in seen_blocks:
                        htxt = _block_text(h_blk)
                        if htxt and h_blk.page is not None and h_blk.page > 0:
                            texts.append(htxt)
                            pages.add(h_blk.page)
                            citations.append(_mint_citation(pointer, self.digest, h_blk.page, str(h_blk.id), 0, len(htxt), htxt))
                            seen_blocks.add(str(h_blk.id))
                            if "parent_section" not in hydrated_from:
                                hydrated_from.append("parent_section")

            # 2b. Adjacent verified blocks (+/- max_neighbor_blocks) around primary source blocks
            for bid in list(seen_blocks):
                pos = self.block_pos.get(bid)
                if pos is None:
                    continue
                lo = max(0, pos - max_neighbor_blocks)
                hi = min(len(self.block_order), pos + max_neighbor_blocks + 1)
                for n_bid in self.block_order[lo:hi]:
                    if n_bid in seen_blocks:
                        continue
                    nb = self.artifact.blocks.get(n_bid)
                    if nb is None or nb.status != "evidence":
                        continue
                    ntxt = _block_text(nb)
                    if ntxt and nb.page is not None and nb.page > 0:
                        texts.append(ntxt)
                        pages.add(nb.page)
                        citations.append(_mint_citation(pointer, self.digest, nb.page, n_bid, 0, len(ntxt), ntxt))
                        seen_blocks.add(n_bid)
                        if "adjacent_block" not in hydrated_from:
                            hydrated_from.append("adjacent_block")

            # 2c. Same-page verified captions/headings/figures if still missing terms
            combined_low = " ".join(texts).casefold()
            if any(t not in combined_low for t in still_missing):
                for pno in sorted(pages):
                    for blk in self.artifact.blocks.values():
                        bid_str = str(blk.id)
                        if bid_str in seen_blocks or blk.status != "evidence" or blk.page != pno:
                            continue
                        if blk.type not in ("caption", "heading", "figure", "table"):
                            continue
                        btxt = _block_text(blk)
                        if btxt:
                            texts.append(btxt)
                            citations.append(_mint_citation(pointer, self.digest, pno, bid_str, 0, len(btxt), btxt))
                            seen_blocks.add(bid_str)
                            if "page_caption" not in hydrated_from:
                                hydrated_from.append("page_caption")

        sec_path = tuple(
            self.sections_by_id[hid].title for hid in evidence.heading_ids if hid in self.sections_by_id
        )
        return HydratedEvidence(
            requirement_id=requirement_id,
            document_id=pointer.document_id,
            evidence_id=evidence.id,
            input_id=hit.input_id,
            evidence_type=evidence.type,
            pages=tuple(sorted(pages)),
            section_path=sec_path,
            text="\n".join(texts),
            citations=tuple(citations),
            hydrated_from=tuple(hydrated_from),
        )
