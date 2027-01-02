"""Deterministic structure-aware chunking preserving sections, tables, equations, and provenance."""

from __future__ import annotations

import hashlib
import math
import re

from .contracts import (
    CHUNKER_VERSION,
    CanonicalDocument,
    CanonicalRegion,
    EvidenceChunk,
    EvidenceKind,
    RegionDisposition,
    TrustLevel,
    compute_chunk_id,
)

__all__ = [
    "chunk_document",
    "estimate_tokens",
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")
_END_PUNCT_RE = re.compile(r"[.!?:\"'\)\]]\s*$")


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimate (~1.33 tokens/word, floor 1 for non-empty)."""
    words = len(text.split())
    return max(1, math.ceil(words * 1.33)) if words else 0


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _can_join_cross_page(prev: CanonicalRegion, curr: CanonicalRegion) -> bool:
    """True only when a narrative paragraph clearly continues across a physical PDF page break."""
    if prev.kind is not EvidenceKind.NARRATIVE or curr.kind is not EvidenceKind.NARRATIVE:
        return False
    if prev.trust_level is not curr.trust_level:
        return False
    if prev.heading_path != curr.heading_path:
        return False
    p_prev = prev.locator.pdf_page_number
    p_curr = curr.locator.pdf_page_number
    if p_prev is None or p_curr is None or p_curr != p_prev + 1:
        return False
    prev_text = prev.active_text.rstrip()
    curr_text = curr.active_text.lstrip()
    if not prev_text or not curr_text:
        return False
    # Continuation heuristic: previous page ended mid-sentence AND next page starts lowercase.
    return (not _END_PUNCT_RE.search(prev_text)) and curr_text[0].islower()


def _split_oversized_text(text: str, max_tokens: int, overlap_sentences: int = 1) -> list[str]:
    """Split only oversized narrative blocks on sentence boundaries (never mid-word)."""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    sentences = _SENTENCE_SPLIT_RE.split(text)
    if len(sentences) <= 1:
        return [text]

    parts: list[str] = []
    cur: list[str] = []
    cur_toks = 0
    for sent in sentences:
        stoks = estimate_tokens(sent)
        if cur and cur_toks + stoks > max_tokens:
            parts.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences > 0 else []
            cur_toks = sum(estimate_tokens(s) for s in cur)
        cur.append(sent)
        cur_toks += stoks
    if cur:
        parts.append(" ".join(cur))
    return parts


def _choose_embed_slot(kind: EvidenceKind, trust: TrustLevel, embed_eligible: bool) -> str | None:
    """Assign each eligible chunk to its qualified embedding model slot.

    - 'narrative_dense' (Titan v2, 1024-dim): approved source-linked narrative prose, lists,
      captions, footnotes, and AI-described visual figures only (no raw LaTeX, matrices,
      algorithm blocks, or raw tables/rows by default).
    - 'discovery_dense' (BGE-small, 384-dim): short headings & dataset schema descriptors.
    - None: rejected regions, raw equations/algorithms, bare image URLs, raw tables/rows.
    """
    if trust is TrustLevel.REJECTED or not embed_eligible:
        return None
    if kind in {EvidenceKind.HEADING, EvidenceKind.DATASET_SCHEMA}:
        return "discovery_dense"
    if kind in {
        EvidenceKind.NARRATIVE,
        EvidenceKind.LIST,
        EvidenceKind.CAPTION,
        EvidenceKind.FOOTNOTE,
        EvidenceKind.FIGURE,
    }:
        return "narrative_dense"
    return None


def chunk_document(
    doc: CanonicalDocument,
    *,
    max_tokens: int = 380,
    overlap_sentences: int = 1,
) -> list[EvidenceChunk]:
    """Convert a CanonicalDocument into deterministic, context-preserving EvidenceChunks.

    Guarantees:
      - Headings stay attached to section heading_path (never orphaned).
      - Equations, algorithms, tables, table rows, figures, and dataset schemas are atomic.
      - Legitimate cross-page narrative continuations join cleanly.
      - REJECTED / EXCLUDED / PRESERVED-only regions are NOT emitted into active search chunks.
      - Neighbor pointers (prev_chunk_id / next_chunk_id) and parent heading chunk IDs are linked.
    """
    if max_tokens < 64:
        raise ValueError("max_tokens must be >= 64")

    indexable = [
        r for r in doc.regions
        if r.disposition is RegionDisposition.INDEXED
        and r.trust_level is not TrustLevel.REJECTED
        and r.active_text.strip()
    ]
    if not indexable:
        return []

    raw_chunks: list[tuple[EvidenceKind, str, tuple[str, ...], tuple[str, ...], CanonicalRegion, TrustLevel, tuple[str, ...], bool, dict]] = []
    atomic_kinds = {
        EvidenceKind.HEADING,
        EvidenceKind.TABLE,
        EvidenceKind.TABLE_ROW,
        EvidenceKind.EQUATION,
        EvidenceKind.ALGORITHM,
        EvidenceKind.FIGURE,
        EvidenceKind.CAPTION,
        EvidenceKind.DATASET_SCHEMA,
        EvidenceKind.KEY_VALUE,
    }

    idx = 0
    while idx < len(indexable):
        reg = indexable[idx]
        if reg.kind in atomic_kinds:
            raw_chunks.append((
                reg.kind,
                reg.active_text.strip(),
                reg.heading_path,
                (reg.evidence_id,),
                reg,
                reg.trust_level,
                reg.trust_reasons,
                reg.embed_eligible,
                dict(reg.structured_data),
            ))
            idx += 1
            continue

        # Accumulate narrative / list / footnote regions within the same section & trust level,
        # allowing explicit cross-page continuation paragraphs.
        group: list[CanonicalRegion] = [reg]
        group_tokens = estimate_tokens(reg.active_text)
        idx += 1
        while idx < len(indexable):
            nxt = indexable[idx]
            if nxt.kind in atomic_kinds:
                break
            if nxt.heading_path != reg.heading_path or nxt.trust_level is not reg.trust_level:
                break
            same_page = (
                nxt.locator.pdf_page_number == group[-1].locator.pdf_page_number
                and nxt.locator.sheet_id == group[-1].locator.sheet_id
            )
            cross_page_ok = _can_join_cross_page(group[-1], nxt)
            if not same_page and not cross_page_ok:
                break
            nxt_toks = estimate_tokens(nxt.active_text)
            if group_tokens + nxt_toks > max_tokens and not cross_page_ok:
                break
            group.append(nxt)
            group_tokens += nxt_toks
            idx += 1

        joined_text = "\n\n".join(r.active_text.strip() for r in group)
        ev_ids = tuple(r.evidence_id for r in group)
        trust_reasons = tuple(dict.fromkeys(rs for r in group for rs in r.trust_reasons))
        pieces = _split_oversized_text(joined_text, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
        for piece in pieces:
            raw_chunks.append((
                reg.kind,
                piece,
                reg.heading_path,
                ev_ids,
                reg,
                reg.trust_level,
                trust_reasons,
                any(r.embed_eligible for r in group),
                {},
            ))

    # Build immutable EvidenceChunk objects with stable IDs, parent heading IDs, and neighbors.
    chunk_ids: list[str] = []
    for c_idx, (_, text, _, _, _, _, _, _, _) in enumerate(raw_chunks):
        chunk_ids.append(
            compute_chunk_id(
                doc.workspace_id,
                doc.source_id,
                doc.source_version,
                CHUNKER_VERSION,
                c_idx,
                _text_hash(text),
            )
        )

    heading_parent_by_path: dict[tuple[str, ...], str] = {}
    chunks: list[EvidenceChunk] = []
    for c_idx, (kind, text, hpath, ev_ids, anchor, trust, reasons, emb_ok, sdata) in enumerate(raw_chunks):
        cid = chunk_ids[c_idx]
        parent_id: str | None = None
        if kind is EvidenceKind.HEADING:
            parent_id = heading_parent_by_path.get(hpath[:-1]) if len(hpath) > 1 else None
            heading_parent_by_path[hpath] = cid
        else:
            parent_id = heading_parent_by_path.get(hpath)

        chunks.append(
            EvidenceChunk(
                chunk_id=cid,
                workspace_id=doc.workspace_id,
                source_id=doc.source_id,
                source_version=doc.source_version,
                content_hash=doc.content_hash,
                chunk_index=c_idx,
                kind=kind,
                text=text,
                text_hash=_text_hash(text),
                token_estimate=estimate_tokens(text),
                heading_path=hpath,
                source_evidence_ids=ev_ids,
                locator=anchor.locator,
                trust_level=trust,
                trust_reasons=reasons,
                parent_chunk_id=parent_id,
                prev_chunk_id=chunk_ids[c_idx - 1] if c_idx > 0 else None,
                next_chunk_id=chunk_ids[c_idx + 1] if c_idx + 1 < len(chunk_ids) else None,
                embed_slot=_choose_embed_slot(kind, trust, emb_ok),
                structured_data=sdata,
            )
        )
    return chunks
