"""Build versioned Titan embedding inputs from schema 2.0 without model calls."""

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from phase1.publication.heading_text import heading_navigation_text
from phase1.publication.coverage import source_text_issue
from phase2.contracts import (
    CanonicalArtifact,
    EmbeddingDocument,
    EmbeddingInput,
    EmbeddingManifest,
    EmbeddingSource,
    EvidenceType,
    RelationshipKind,
    SourceId,
    SourceSpan,
)
from phase2.embedding.preparation.budget import _narrative_parts, _typed_parts
from phase2.embedding.preparation.formula_context import adjacent_definition
from phase2.embedding.preparation.references import EvidenceReferences
from phase2.embedding.preparation.serializers.evidence import (
    compact,
    typed_content,
)
from phase2.embedding.preparation.validation import NARRATIVE, validate_document
from token_count import proven_token_upper_bound as byte_count

MODEL_ID = "amazon.titan-embed-text-v2:0"
MAX_MODEL_TOKENS = 8192
MAX_MODEL_CHARACTERS = 50_000
DEFAULT_BUDGET = 4096
RelationshipLink = tuple[RelationshipKind, str, Literal["explicit", "proximity"]]


def encode_manifest(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def _pages_for_span(block, span):
    source_spans = block.get("source_spans")
    if source_spans:
        return {source["page"] for source in source_spans
                if span["start"] < source["end"] and source["start"] < span["end"]}
    return {block["page"]} if block.get("page") is not None else set()


@dataclass(frozen=True, slots=True)
class EmbeddingPreparationConfig:
    max_input_tokens: int = DEFAULT_BUDGET

    def __post_init__(self) -> None:
        if type(self.max_input_tokens) is not int or not 16 <= self.max_input_tokens <= MAX_MODEL_TOKENS:
            raise ValueError(f"Input budget must be between 16 and {MAX_MODEL_TOKENS}")


class EmbeddingInputBuilder:
    """Prepare one immutable, locally budgeted embedding publication."""

    def __init__(self, config: EmbeddingPreparationConfig = EmbeddingPreparationConfig()) -> None:
        self.config = config

    def build(self, document, *, artifact_sha256: str | None = None, integrity: str = "in_memory") -> EmbeddingManifest:
        return _assemble(document, max_input_tokens=self.config.max_input_tokens,
                         artifact_sha256=artifact_sha256, integrity=integrity)


def build_embedding_inputs(doc, *, max_input_tokens=DEFAULT_BUDGET, artifact_sha256=None, integrity="in_memory") -> EmbeddingManifest:
    return EmbeddingInputBuilder(EmbeddingPreparationConfig(max_input_tokens)).build(
        doc, artifact_sha256=artifact_sha256, integrity=integrity,
    )


def _assemble(doc, *, max_input_tokens, artifact_sha256, integrity) -> EmbeddingManifest:
    """Return a manifest. UTF-8 bytes budget payloads; Titan token counts are unmeasured."""
    memberships, invalid, unsafe = validate_document(doc)
    blocks = doc["blocks"]
    identity: EmbeddingDocument = {
        "document_id": doc["document_id"], "source_version": doc["source_version"],
        "published_version": doc["published_version"], "filename": doc["filename"],
    }
    title = next((heading_navigation_text(b) for b in blocks.values()
                  if b["status"] == "evidence" and b["type"] == "heading" and b.get("level") == 1
                  and str(b["id"]) not in unsafe | invalid), doc["filename"])
    ordered = sorted(blocks.values(), key=lambda block: (block.get("sequence", 0), str(block["id"])))
    order = {str(block["id"]): index for index, block in enumerate(ordered)}
    issued: list[EmbeddingInput] = []

    def caption_for(block):
        caption_id = str(block.get("caption_id"))
        if caption_id in invalid | unsafe:
            return None
        linked = blocks.get(caption_id)
        if linked is not None:
            if linked["status"] != "evidence":
                return None
            if block.get("caption_provenance") == "source_caption_geometry":
                return block.get("caption")
            return linked.get("content")
        return block.get("caption")

    reference_index = EvidenceReferences(blocks, memberships, caption_for, unsafe | invalid)
    chunks_by_id = {chunk["id"]: chunk for chunk in doc["chunks"]}

    def record(
        kind: str, anchor: SourceId, part: int, heading_ids: list[SourceId], refs: Sequence[SourceId],
        pages: Iterable[int], links: Iterable[RelationshipLink], text: str | None = None,
        reason: str | None = None, spans: Iterable[SourceSpan] = (), assets: Iterable[str] = (),
    ) -> None:
        if text is not None and (byte_count(text) > max_input_tokens or len(text) > MAX_MODEL_CHARACTERS):
            raise ValueError(f"Enriched input exceeds budget: {anchor}")
        content_hash = digest(text.encode()) if text is not None else None
        source: EmbeddingSource = {
            **identity, "title": title, "anchor_id": anchor, "part": part, "heading_ids": heading_ids,
            "heading_path": [heading_navigation_text(blocks[str(ref)]) for ref in heading_ids],
            "page_refs": sorted(pages), "block_ids": list(dict.fromkeys(ref for ref in refs if str(ref) in blocks)),
            "source_lineage_ids": list(dict.fromkeys(refs)), "spans": list(spans),
            "asset_refs": list(assets),
        }
        issued.append({
            "id": "embed-" + digest(compact(["1.0", MODEL_ID, source, kind, content_hash, reason]).encode()),
            "type": kind, "status": "eligible" if reason is None else "excluded", "reason": reason,
            "text": text, "content_sha256": content_hash, "source": source,
            "relationships": [{"kind": k.value, "target_id": ref, "strength": strength}
                              for k, ref, strength in sorted(set(links))],
            "token_budget": {"utf8_bytes": byte_count(text or ""), "estimated_tokens": None,
                             "provider_tokens": None, "limit": max_input_tokens},
        })

    def context(heading_ids, extras=()):
        names = [title, *(heading_navigation_text(blocks[str(ref)]) for ref in heading_ids), *extras]
        return "\n".join(dict.fromkeys(name.strip() for name in names if name and name.strip())) + "\n\n"

    # A caption is redundant only when a usable typed owner actually
    # carries it into at least one admissible input. An unresolved image
    # must never make an independently verified caption disappear.
    bound_captions = set()
    for owner in ordered:
        cid = owner.get("caption_id")
        key = str(owner["id"])
        if cid is None:
            continue
        linked=blocks.get(str(cid),{})
        independently_verified = (
            linked.get("caption_provenance") == "source_caption_geometry"
            and linked.get("page") is not None and len(linked.get("bbox") or ()) == 4
            and str(cid) not in invalid | unsafe
        )
        if owner["status"] != "evidence" or key in invalid | unsafe:
            if not independently_verified:
                bound_captions.add(str(cid))
            continue
        linked_caption = caption_for(owner)
        kind, extras, units, reason = typed_content(owner, doc["filename"], linked_caption)
        if reason or not linked_caption or linked_caption not in extras:
            if not independently_verified:
                bound_captions.add(str(cid))
            continue
        prefix=context(memberships.get(key, []),extras)
        if not independently_verified or any(unit.strip() and byte_count(unit)+byte_count(prefix)<=max_input_tokens for unit in units):
            bound_captions.add(str(cid))

    def explicit_links(text: str, anchor: SourceId, heading_ids) -> Iterable[RelationshipLink]:
        for target in sorted(reference_index.resolve(text, anchor, heading_ids)):
            yield RelationshipKind.EXPLICIT_REFERENCE, target, "explicit"

    def section_links(heading_ids: list[SourceId]) -> list[RelationshipLink]:
        return [(RelationshipKind.SECTION, str(ref), "explicit") for ref in heading_ids]

    formula_context = defaultdict(list)
    for row in ordered:
        if row["status"] != "evidence" or row["type"] not in NARRATIVE or str(row["id"]) in invalid | unsafe:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n\n", row["content"]):
            for _, target, _ in explicit_links(sentence, row["id"], memberships.get(str(row["id"]), [])):
                if blocks[target]["type"] in {"formula", "equation"} and byte_count(sentence.strip()) <= 256:
                    formula_context[target].append((row["id"], sentence.strip(), "explicit"))

    seen = defaultdict(int)
    eligible_seen = defaultdict(int)
    duplicate_bytes = narrative_bytes = eligible_unique_bytes = 0
    for chunk in doc["chunks"]:
        anchor = chunk["id"]
        spans = chunk["spans"]
        heading_ids = chunk["heading_ids"]
        core_links = section_links(heading_ids)
        core_links.extend((field, str(chunk[field.value]), "proximity")
                          for field in (RelationshipKind.PREVIOUS_CHUNK, RelationshipKind.NEXT_CHUNK)
                          if chunk.get(field.value) is not None
                          and chunks_by_id[chunk[field.value]]["heading_ids"] == heading_ids)
        prefix = context(heading_ids)
        reason = None
        if doc["status"] == "FAILED":
            reason = "canonical_document_failed"
        elif any(str(ref) in invalid | unsafe for ref in [*heading_ids, *chunk["source_block_ids"]]):
            reason = "unverified_narrative_source"
        elif max_input_tokens - byte_count(prefix) < 4:
            reason = "narrative_context_exceeds_budget"
        parts = [(None, spans)] if reason else _narrative_parts(spans, blocks, max_input_tokens - byte_count(prefix))
        for index, (body, part_spans) in enumerate(parts, 1):
            pages = set()
            for span in part_spans:
                key = str(span["block_id"])
                row = blocks[key]
                left, right = span["start"], span["end"]
                pages.update(_pages_for_span(row, span))
                content = row["content"]
                narrative_bytes += byte_count(content[left:right])
                overlap_end = min(right, max(left, seen[key]))
                duplicate_bytes += byte_count(content[left:overlap_end])
                if body is not None:
                    eligible_unique_bytes += byte_count(content[max(left, eligible_seen[key]):right])
                    eligible_seen[key] = max(eligible_seen[key], right)
                seen[key] = max(seen[key], right)
            parent_links: list[RelationshipLink] = [
                (RelationshipKind.PARENT, str(blocks[str(s["block_id"])]["parent_id"]), "explicit")
                for s in part_spans if str(s["block_id"]) not in invalid
                and blocks[str(s["block_id"])].get("parent_id") is not None
            ]
            record(EvidenceType.NARRATIVE.value, anchor, index, heading_ids, [s["block_id"] for s in part_spans], pages,
                   [*core_links, *parent_links, *explicit_links(body or "", anchor, heading_ids)],
                   text=prefix + body if body is not None else None, reason=reason, spans=part_spans)

    typed_ids = set(map(str, doc["typed_evidence_ids"]))
    for block in ordered:
        key = str(block["id"])
        if key not in typed_ids and block["status"] == "evidence" and key not in invalid | unsafe:
            continue
        heading_ids = memberships.get(key, [])
        links = section_links(heading_ids)
        for field in (RelationshipKind.CAPTION, RelationshipKind.PARENT, RelationshipKind.CONTINUATION):
            target = str(block.get(field.value))
            if target in blocks and target != key and key not in invalid:
                links.append((field, target, "explicit"))
        if key not in invalid:
            links.extend((RelationshipKind.CHILD, str(ref), "explicit") for ref in block.get("child_ids", ()))
        pages = {block["page"]} if block.get("page") else set()
        refs = [block["id"], *block.get("source_block_ids", ())]
        assets = [source for source in [block.get("source"), *(item.get("source") for item in block.get("source_fragments", ()))]
                  if isinstance(source, str) and source]
        assets = [source.partition("?")[0] if source.startswith(("http://", "https://")) else source for source in assets]
        if doc["status"] == "FAILED" or block["status"] != "evidence" or key in invalid | unsafe:
            reason = ("invalid_structural_reference" if key in invalid else source_text_issue(block)
                      or ("unresolved_canonical_evidence" if key in unsafe else block.get("reason"))
                      or f"canonical_{block['status']}")
            record(block["type"], block["id"], 1, heading_ids, refs, pages, links,
                   reason="canonical_document_failed" if doc["status"] == "FAILED" else reason, assets=assets)
            continue
        kind, extras, units, reason = typed_content(block, doc["filename"], caption_for(block))
        if block["type"] == "caption" and key in bound_captions:
            reason = "bound_caption"
        if not reason and not any(unit.strip() for unit in units):
            reason = "embedding_text_missing"
        prefix = context(heading_ids, extras)
        definition = (adjacent_definition(block, ordered[order[key] + 1:order[key] + 5], memberships, unsafe | invalid)
                      if kind == "formula" and not formula_context[key] else None)
        if kind == "formula" and (formula_context[key] or definition):
            ref, sentence, strength = formula_context[key][0] if formula_context[key] else (*definition, "proximity")
            enriched = context(heading_ids, [*extras, sentence])
            if byte_count(enriched) + sum(map(byte_count, units)) <= max_input_tokens:
                prefix = enriched
                refs.append(ref)
                links.append((RelationshipKind.REFERRED_TO_BY, str(ref), strength))
        parts = [(None, reason)] if reason else _typed_parts(units, max_input_tokens - byte_count(prefix),
                                                            "" if kind == "code" else "\n")
        for index, (body, reason) in enumerate(parts, 1):
            record(kind, block["id"], index, heading_ids, refs, pages, links,
                   text=prefix + body if body is not None else None, reason=reason, assets=assets)

    total_unique = sum(byte_count(b["content"]) for b in blocks.values()
                       if b["status"] == "evidence" and b["type"] in NARRATIVE)
    return {
        "schema_version": "1.0", "document": identity, "document_status": doc["status"],
        "canonical_artifact": {"sha256": artifact_sha256 or digest(encode_manifest(doc)), "integrity": integrity},
        "token_budget": {"model_id": MODEL_ID, "max_input_tokens": max_input_tokens,
                         "model_max_tokens": MAX_MODEL_TOKENS, "model_max_characters": MAX_MODEL_CHARACTERS,
                         "method": "utf8_byte_count", "bound_applies_to": "byte_covering_tokenizers",
                         "provider_tokenizer_verified": False},
        "coverage": {"canonical_narrative_bytes": total_unique, "eligible_unique_bytes": eligible_unique_bytes,
                     "missing_narrative_bytes": total_unique - eligible_unique_bytes, "duplicated_bytes": duplicate_bytes,
                     "duplication_ratio": duplicate_bytes / narrative_bytes if narrative_bytes else 0},
        "canonical_issues": doc.get("unresolved", []), "missing_pages": doc.get("missing_pages", []),
        "inputs": issued,
    }


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_embedding_inputs(path: Path, *, max_input_tokens: int = DEFAULT_BUDGET) -> EmbeddingManifest:
    raw = path.read_bytes()
    artifact = json.loads(raw, object_pairs_hook=_unique_object)
    CanonicalArtifact.model_validate(artifact)
    integrity = "chunked_artifact_only"
    if "inputs" in artifact:
        for name, field in (("repaired.md", "markdown_sha256"), ("blocks.json", "blocks_sha256")):
            upstream = (path.parent / name).read_bytes()
            if digest(upstream) != artifact["inputs"].get(field):
                raise ValueError(f"Canonical input digest mismatch: {name}")
            if name == "blocks.json":
                publication = json.loads(upstream, object_pairs_hook=_unique_object)
                for key in ("document_id", "source_version", "published_version", "filename"):
                    if publication.get(key) is not None and publication[key] != artifact.get(key):
                        raise ValueError(f"Canonical upstream {key} mismatch")
        integrity = "upstream_digests_verified"
    return build_embedding_inputs(artifact, max_input_tokens=max_input_tokens,
                                  artifact_sha256=digest(raw), integrity=integrity)
