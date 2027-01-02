"""Routing-grade workspace Knowledge Map with PageIndex/STAIR rollups, OKF descriptors, and split trust."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .contracts import CanonicalDocument, EvidenceChunk, EvidenceKind, RegionDisposition, TrustLevel
from .graph import build_typed_edges
from .local_store import atomic_write_json, read_json, workspace_lock

__all__ = [
    "KnowledgeMapConflictError",
    "KnowledgeMapStore",
    "StagedMapCandidate",
    "audit_knowledge_map",
    "build_map_projection",
    "score_map_boost",
]

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has",
    "have", "not", "but", "can", "into", "over", "per", "all", "our", "its", "their",
    "does", "during", "employ", "first", "second", "third", "three", "why", "you",
    "used", "use", "type", "types", "need", "top", "how", "what", "when", "where",
    "which", "who", "more", "most", "some", "such", "than", "then", "also", "been",
    "being", "both", "each", "many", "much", "only", "very", "will", "would", "could",
    "should", "may", "might", "between", "under", "about", "after", "before", "while",
    "case", "study", "details", "further", "full", "random", "weight",
    "method", "mode", "results", "data", "train",
})
_EQ_TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
_UNIT_RE = re.compile(r"\((%|G|M|B|K|ms|s|FLOPs|Hz|dB|KB|MB|GB|USD|\$)\)")
_PANEL_MARKER_RE = re.compile(r"^\([a-z0-9]+\)$", re.IGNORECASE)
_TOKEN_EXTRACT_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{1,}")


class KnowledgeMapConflictError(RuntimeError):
    """Raised when optimistic revision check fails during Knowledge Map publication."""


@dataclass(frozen=True)
class StagedMapCandidate:
    workspace_id: str
    stage_id: str
    expected_revision: int
    generation: str
    payload: dict[str, Any]


def _extract_routing_terms(text: str, *, limit: int = 12) -> list[str]:
    """Extract clean, high-signal technical terms without broken ligature fragments or panel markers."""
    cleaned = text.replace("\ufb01", "fi").replace("\ufb02", "fl")
    cleaned = re.sub(r"\b([A-Za-z]+if)\s+(cations?)\b", r"\1i\2", cleaned, flags=re.IGNORECASE)
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_EXTRACT_RE.findall(cleaned):
        if _PANEL_MARKER_RE.match(raw):
            continue
        low = raw.lower().strip("._-")
        if len(low) < 3 or low in _STOPWORDS or low in seen:
            continue
        # Reject tokens that are bare punctuation/digits or truncated ligature fragments.
        if re.fullmatch(r"\d+", low):
            continue
        seen.add(low)
        terms.append(low)
        # Preserve hyphenated parts for multi-part identifiers (e.g. 'self-attention', 'en-de').
        if "-" in low:
            for part in low.split("-"):
                if len(part) >= 3 and part not in _STOPWORDS and part not in seen:
                    seen.add(part)
                    terms.append(part)
        if len(terms) >= limit:
            break
    return terms


def _extract_heading_phrase(text: str) -> str | None:
    """Return normalized multi-word section phrase (2..6 words) for phrase routing."""
    cleaned = re.sub(r"^\s*#+\s*", "", text).strip()
    cleaned = re.sub(
        r"^\s*(?:\d+(?:\.\d+)*\.?|[A-Z](?:\.\d+)*\.?|Appendix\s+[A-Z]\.?)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = cleaned.replace("\ufb01", "fi").replace("\ufb02", "fl")
    cleaned = re.sub(r"[^A-Za-z0-9\-\s]+", " ", cleaned).strip()
    words = [w for w in cleaned.split() if w]
    if 2 <= len(words) <= 6:
        return " ".join(w.lower() for w in words)
    return None


def _extract_header_units(header_text: str) -> list[dict[str, str]]:
    """OKF-inspired unit/measurement descriptor extracted deterministically from table headers."""
    units: list[dict[str, str]] = []
    for part in header_text.split("|"):
        label = part.strip()
        if not label:
            continue
        m = _UNIT_RE.search(label)
        if m:
            units.append({"column": label, "unit": m.group(1)})
    return units


def _rollup_section_page_ranges(sections: list[dict[str, Any]]) -> int:
    """Bottom-up tree rollup ensuring every parent covers all descendants (0 inversions).

    Returns the remaining count of parent-child page-range inconsistencies (should be 0).
    """
    sec_by_id = {s["chunk_id"]: s for s in sections}
    children_map: dict[str, list[dict[str, Any]]] = {}
    for s in sections:
        pid = s.get("parent_chunk_id")
        if pid in sec_by_id:
            children_map.setdefault(pid, []).append(s)

    memo: dict[str, tuple[int | None, int | None]] = {}

    def _compute(cid: str, visiting: set[str]) -> tuple[int | None, int | None]:
        if cid in memo:
            return memo[cid]
        if cid in visiting:
            node = sec_by_id[cid]
            return node.get("page_start"), node.get("page_end")
        visiting.add(cid)
        node = sec_by_id[cid]
        starts: list[int] = [node["page_start"]] if isinstance(node.get("page_start"), int) else []
        ends: list[int] = [node["page_end"]] if isinstance(node.get("page_end"), int) else []
        for child in children_map.get(cid, []):
            cs, ce = _compute(child["chunk_id"], visiting)
            if isinstance(cs, int):
                starts.append(cs)
            if isinstance(ce, int):
                ends.append(ce)
        visiting.discard(cid)
        p_start = min(starts) if starts else None
        p_end = max(ends) if ends else None
        node["page_start"] = p_start
        node["page_end"] = p_end
        memo[cid] = (p_start, p_end)
        return p_start, p_end

    for s in sections:
        _compute(s["chunk_id"], set())

    inconsistencies = 0
    for s in sections:
        pid = s.get("parent_chunk_id")
        parent = sec_by_id.get(pid) if pid else None
        if not parent:
            continue
        ps, pe = parent.get("page_start"), parent.get("page_end")
        cs, ce = s.get("page_start"), s.get("page_end")
        if None not in (ps, pe, cs, ce) and (cs < ps or ce > pe):  # type: ignore[operator]
            inconsistencies += 1
    return inconsistencies


def build_map_projection(
    *,
    documents: Sequence[CanonicalDocument],
    chunks: Sequence[EvidenceChunk],
    index_capabilities: dict[str, Any],
) -> dict[str, Any]:
    """Project compact routing metadata, OKF descriptors, and ObjectGraph-inspired typed links."""
    sources: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    equations: list[dict[str, Any]] = []
    figures: list[dict[str, Any]] = []
    algorithms: list[dict[str, Any]] = []
    schemas: list[dict[str, Any]] = []
    routing_terms: dict[str, list[str]] = {}
    routing_phrases: dict[str, list[str]] = {}

    chunk_by_ev: dict[str, EvidenceChunk] = {}
    for ch in chunks:
        for ev_id in ch.source_evidence_ids:
            chunk_by_ev[ev_id] = ch

    def _add_term(term: str, target_id: str) -> None:
        bucket = routing_terms.setdefault(term, [])
        if target_id not in bucket:
            bucket.append(target_id)

    def _add_phrase(phrase: str, target_id: str) -> None:
        bucket = routing_phrases.setdefault(phrase, [])
        if target_id not in bucket:
            bucket.append(target_id)

    for doc in documents:
        counts = doc.region_counts()
        active_verified = sum(
            1 for r in doc.regions
            if r.disposition is not RegionDisposition.EXCLUDED and r.trust_level is TrustLevel.VERIFIED
        )
        active_uncertain = sum(
            1 for r in doc.regions
            if r.disposition is not RegionDisposition.EXCLUDED and r.trust_level is TrustLevel.UNCERTAIN
        )
        excluded_count = counts["disposition"].get(RegionDisposition.EXCLUDED.value, 0)
        sources.append({
            "workspace_id": doc.workspace_id,
            "source_id": doc.source_id,
            "source_version": doc.source_version,
            "content_hash": doc.content_hash,
            "source_format": doc.source_format,
            "title": doc.title,
            "total_pages": doc.total_pages,
            "doc_publication_gate_pass": doc.doc_publication_gate_pass,
            "doc_authoritative_for_phase2": doc.doc_authoritative_for_phase2,
            "partial_quality_policy": "verified_regions_authoritative_uncertain_discoverable_rejected_quarantined",
            "doc_defects": list(doc.doc_defects),
            "region_counts": counts,
            "active_verified_regions": active_verified,
            "active_uncertain_regions": active_uncertain,
            "excluded_regions": excluded_count,
        })
        for t in _extract_routing_terms(doc.title, limit=8):
            _add_term(t, f"source:{doc.source_id}")

        for r in doc.regions:
            linked_chunk = chunk_by_ev.get(r.evidence_id)
            base = {
                "source_id": doc.source_id,
                "evidence_id": r.evidence_id,
                "chunk_id": linked_chunk.chunk_id if linked_chunk else None,
                "heading_path": list(r.heading_path),
                "pdf_page_number": r.locator.pdf_page_number,
                "bbox": list(r.locator.bbox) if r.locator.bbox else None,
                "coord_convention": r.locator.coord_convention,
                "region_ids": list(r.locator.region_ids),
                "trust_level": str(r.trust_level),
                "disposition": str(r.disposition),
                "trust_reasons": list(r.trust_reasons),
            }
            if r.kind is EvidenceKind.TABLE:
                sd = r.structured_data
                hdr_line = r.raw_text.splitlines()[0] if r.raw_text else ""
                row_groups = [g.get("label") for g in sd.get("row_groups", []) if isinstance(g, dict) and g.get("label")]
                header_paths = [c.strip() for c in hdr_line.strip().strip("|").split("|") if c.strip()]
                units = _extract_header_units(hdr_line)
                tables.append({
                    **base,
                    "descriptor_format": "okf-like-table-v1",
                    "source": sd.get("source"),
                    "textract_confidence": sd.get("textract_confidence"),
                    "header_paths": header_paths,
                    "units": units,
                    "merged_cell_count": len(sd.get("merged_cells", [])),
                    "row_groups": row_groups,
                    "multilevel_header": sd.get("multilevel_header"),
                    "record_count": len(sd.get("records", [])),
                    "preview": r.active_text[:180] if r.trust_level is not TrustLevel.REJECTED else "",
                })
                for g in row_groups:
                    for gt in _extract_routing_terms(str(g), limit=4):
                        _add_term(gt, f"table:{r.evidence_id}")
                for term in _extract_routing_terms(hdr_line, limit=8):
                    _add_term(term, f"table:{r.evidence_id}")
            elif r.kind is EvidenceKind.EQUATION:
                tags = _EQ_TAG_RE.findall(r.raw_text)
                equations.append({
                    **base,
                    "eq_tags": tags,
                    "source_geometry_verified": r.structured_data.get("source_geometry_verified"),
                    "warnings": list(r.structured_data.get("warnings", [])),
                })
                for tag in tags:
                    _add_term(f"eq:{tag}", f"equation:{r.evidence_id}")
            elif r.kind is EvidenceKind.FIGURE:
                figures.append({
                    **base,
                    "arrangement": r.structured_data.get("arrangement"),
                    "panel_count": r.structured_data.get("panel_count"),
                    "caption_element_id": r.structured_data.get("caption_element_id"),
                    "description_source": r.structured_data.get("description_source"),
                    "image_urls": list(r.image_urls),
                })
            elif r.kind is EvidenceKind.ALGORITHM:
                algorithms.append({**base, "preview": r.active_text[:180]})

        if doc.dataset_manifest:
            for sh in doc.dataset_manifest.get("sheets", []):
                col_labels = [str(c.get("label", "")) for c in sh.get("columns", [])]
                schemas.append({
                    "descriptor_format": "okf-v0.3-like-dataset-v1",
                    "source_id": doc.source_id,
                    "source_version": doc.source_version,
                    "sheet_id": sh.get("sheet_id"),
                    "sheet_name": sh.get("sheet_name"),
                    "status": sh.get("status"),
                    "row_count": sh.get("row_count", 0),
                    "columns": sh.get("columns", []),
                    "column_labels": col_labels,
                    "header_policy": sh.get("header_policy"),
                })
                for cl in col_labels:
                    if cl.strip():
                        _add_term(cl.lower().strip(), f"schema:{doc.source_id}:{sh.get('sheet_id')}")

    # Build hierarchical sections with direct child stats, then roll up page ranges bottom-up.
    children_by_parent: dict[str, list[EvidenceChunk]] = {}
    for ch in chunks:
        if ch.parent_chunk_id:
            children_by_parent.setdefault(ch.parent_chunk_id, []).append(ch)

    for ch in chunks:
        if ch.kind is EvidenceKind.HEADING:
            kids = children_by_parent.get(ch.chunk_id, [])
            pages = [
                p for p in ([ch.locator.pdf_page_number] + [k.locator.pdf_page_number for k in kids])
                if p is not None
            ]
            sections.append({
                "source_id": ch.source_id,
                "chunk_id": ch.chunk_id,
                "parent_chunk_id": ch.parent_chunk_id,
                "heading_path": list(ch.heading_path),
                "text": ch.text,
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
                "child_chunk_count": len(kids),
                "child_kinds": sorted({str(k.kind) for k in kids}),
                "trust_level": str(ch.trust_level),
            })
            for term in _extract_routing_terms(ch.text, limit=6):
                _add_term(term, f"section:{ch.chunk_id}")
            phrase = _extract_heading_phrase(ch.text)
            if phrase:
                _add_phrase(phrase, f"section:{ch.chunk_id}")

    _rollup_section_page_ranges(sections)
    # Build ObjectGraph-inspired typed edges across active chunks (strictly verified, bounded).
    typed_edges = [e.to_dict() for e in build_typed_edges(chunks)]

    return {
        "sources": sources,
        "sections": sections,
        "tables": tables,
        "equations": equations,
        "figures": figures,
        "algorithms": algorithms,
        "schemas": schemas,
        "links": typed_edges,
        "routing_terms": dict(sorted(routing_terms.items())),
        "routing_phrases": dict(sorted(routing_phrases.items())),
        "capabilities": index_capabilities,
    }


def score_map_boost(query: str, projection: dict[str, Any]) -> dict[str, float]:
    """Return soft ranking boosts for candidate source_ids/chunk_ids (never a hard filter)."""
    q_low = query.lower()
    q_terms = _extract_routing_terms(query, limit=12)
    boosts: dict[str, float] = {}

    for phrase, targets in projection.get("routing_phrases", {}).items():
        if phrase in q_low:
            for tgt in targets:
                boosts[tgt] = boosts.get(tgt, 0.0) + 1.5
    for term in q_terms:
        for tgt in projection.get("routing_terms", {}).get(term, []):
            boosts[tgt] = boosts.get(tgt, 0.0) + 0.5
    return boosts


def audit_knowledge_map(
    projection: dict[str, Any],
    *,
    active_chunk_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Audit Knowledge Map separating structural integrity, fidelity, discovery, verified, and readiness."""
    sources = projection.get("sources", [])
    sections = projection.get("sections", [])
    tables = projection.get("tables", [])
    equations = projection.get("equations", [])
    figures = projection.get("figures", [])
    algorithms = projection.get("algorithms", [])
    links = projection.get("links", [])
    routing_terms = projection.get("routing_terms", {})
    routing_phrases = projection.get("routing_phrases", {})

    dangling_refs = 0
    if active_chunk_ids is not None:
        for s in sections:
            if s.get("chunk_id") not in active_chunk_ids:
                dangling_refs += 1
        for lst in (tables, equations, figures, algorithms):
            for item in lst:
                cid = item.get("chunk_id")
                if cid is not None and cid not in active_chunk_ids:
                    dangling_refs += 1
        for lnk in links:
            if lnk.get("src_chunk_id") not in active_chunk_ids or lnk.get("dst_chunk_id") not in active_chunk_ids:
                dangling_refs += 1

    # Verify parent-child page-range consistency across the full workspace.
    sec_by_id = {s["chunk_id"]: s for s in sections if "chunk_id" in s}
    page_inconsistencies = 0
    for s in sections:
        parent = sec_by_id.get(s.get("parent_chunk_id"))
        if not parent:
            continue
        ps, pe, cs, ce = parent.get("page_start"), parent.get("page_end"), s.get("page_start"), s.get("page_end")
        if None not in (ps, pe, cs, ce) and (cs < ps or ce > pe):  # type: ignore[operator]
            page_inconsistencies += 1

    # Verify document root spans total_pages when known.
    incomplete_roots = 0
    for src in sources:
        tp = src.get("total_pages")
        roots = [s for s in sections if s.get("source_id") == src.get("source_id") and s.get("parent_chunk_id") is None]
        if tp and roots:
            max_end = max((r.get("page_end") or 0) for r in roots)
            if max_end < tp:
                incomplete_roots += 1

    eq_verified = sum(1 for e in equations if e.get("trust_level") == "verified")
    eq_uncertain = sum(1 for e in equations if e.get("trust_level") == "uncertain")
    eq_quarantined = sum(1 for e in equations if e.get("disposition") == "quarantined")
    tbl_verified = sum(1 for t in tables if t.get("trust_level") == "verified")
    tbl_uncertain = sum(1 for t in tables if t.get("trust_level") == "uncertain")
    tbl_with_records = sum(1 for t in tables if t.get("record_count", 0) > 0)
    missing_page_locators = sum(
        1 for item in (tables + equations + figures + algorithms)
        if item.get("pdf_page_number") is None
    )
    fig_with_caption = sum(1 for f in figures if f.get("caption_element_id") is not None)
    sec_with_pages = sum(1 for s in sections if s.get("page_start") is not None)
    edge_counts = dict(sorted(Counter(str(l.get("link_type", "")) for l in links).items()))

    pub_passed = sum(1 for s in sources if s.get("doc_publication_gate_pass"))
    excluded_total = sum(s.get("excluded_regions", s.get("region_counts", {}).get("disposition", {}).get("excluded", 0)) for s in sources)
    verified_regions_total = sum(
        s.get("active_verified_regions", max(0, s.get("region_counts", {}).get("trust", {}).get("verified", 0) - s.get("region_counts", {}).get("disposition", {}).get("excluded", 0)))
        for s in sources
    )
    uncertain_regions_total = sum(
        s.get("active_uncertain_regions", s.get("region_counts", {}).get("trust", {}).get("uncertain", 0))
        for s in sources
    )
    rejected_regions_total = sum(s.get("region_counts", {}).get("trust", {}).get("rejected", 0) for s in sources)
    structural_ok = (dangling_refs == 0 and page_inconsistencies == 0 and len(sources) > 0)

    return {
        # Separated policy dimensions (never conflated!).
        "structural_integrity": {
            "pass": structural_ok,
            "dangling_chunk_refs": dangling_refs,
            "missing_page_locators": missing_page_locators,
            "parent_child_page_inconsistencies": page_inconsistencies,
            "incomplete_document_roots": incomplete_roots,
        },
        "source_fidelity": {
            "status": "pass" if (pub_passed == len(sources) and sources) else "partial",
            "doc_publication_gates_passed": pub_passed,
            "doc_publication_gates_total": len(sources),
            "equations_quarantined": eq_quarantined,
            "equations_uncertain": eq_uncertain,
            "tables_uncertain": tbl_uncertain,
        },
        "discovery_eligibility": {
            "regions_discoverable": verified_regions_total + uncertain_regions_total,
            "regions_quarantined_inspection_only": rejected_regions_total,
            "regions_excluded_noise": excluded_total,
        },
        "verified_evidence_eligibility": {
            "verified_regions": verified_regions_total,
            "verified_tables": tbl_verified,
            "verified_equations": eq_verified,
        },
        "capability_readiness": projection.get("capabilities", {}),
        # Flat summary fields retained for readability & backward compatibility.
        "sources_count": len(sources),
        "sections_count": len(sections),
        "sections_with_page_range": sec_with_pages,
        "tables_count": len(tables),
        "tables_verified": tbl_verified,
        "tables_with_structured_records": tbl_with_records,
        "equations_count": len(equations),
        "equations_verified": eq_verified,
        "equations_uncertain": eq_uncertain,
        "equations_quarantined": eq_quarantined,
        "figures_count": len(figures),
        "figures_with_caption_id": fig_with_caption,
        "algorithms_count": len(algorithms),
        "proximity_links_count": edge_counts.get("adjacent_proximity", 0),
        "graph_edge_counts": edge_counts,
        "routing_terms_count": len(routing_terms),
        "routing_phrases_count": len(routing_phrases),
        "dangling_chunk_refs": dangling_refs,
        "missing_page_locators": missing_page_locators,
        "parent_child_page_inconsistencies": page_inconsistencies,
        "integrity_pass": structural_ok,
    }


class KnowledgeMapStore:
    """Atomic local JSON Knowledge Map enforcing single-workspace isolation and optimistic revision CAS."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _ws_dir(self, workspace_id: str) -> Path:
        return self.store_dir / "workspaces" / workspace_id

    def _head_path(self, workspace_id: str) -> Path:
        return self._ws_dir(workspace_id) / "km_head.json"

    def _staged_path(self, workspace_id: str, stage_id: str) -> Path:
        return self._ws_dir(workspace_id) / "staged_km" / f"{stage_id}.json"

    def _cross_links_path(self, workspace_id: str) -> Path:
        return self._ws_dir(workspace_id) / "km_cross_links.json"

    def _lock_path(self, workspace_id: str) -> Path:
        return self._ws_dir(workspace_id) / ".km.lock"

    def current_revision(self, workspace_id: str) -> int:
        head = read_json(self._head_path(workspace_id), None)
        return int(head["revision"]) if isinstance(head, dict) else 0

    def stage(
        self,
        *,
        workspace_id: str,
        stage_id: str,
        generation: str,
        projection: dict[str, Any],
    ) -> StagedMapCandidate:
        expected = self.current_revision(workspace_id)
        for src in projection.get("sources", []):
            if src.get("workspace_id") != workspace_id:
                raise ValueError("Cross-workspace source rejected in Knowledge Map staging.")
        atomic_write_json(
            self._staged_path(workspace_id, stage_id),
            {
                "workspace_id": workspace_id,
                "stage_id": stage_id,
                "expected_revision": expected,
                "generation": generation,
                "projection": projection,
            },
        )
        return StagedMapCandidate(workspace_id, stage_id, expected, generation, projection)

    def publish(self, candidate: StagedMapCandidate) -> int:
        """Commit staged map atomically if workspace revision still matches expected_revision."""
        with workspace_lock(self._lock_path(candidate.workspace_id)):
            actual_rev = self.current_revision(candidate.workspace_id)
            staged_file = self._staged_path(candidate.workspace_id, candidate.stage_id)
            if actual_rev != candidate.expected_revision:
                staged_file.unlink(missing_ok=True)
                raise KnowledgeMapConflictError(
                    f"Knowledge Map revision conflict for {candidate.workspace_id!r}: "
                    f"expected {candidate.expected_revision}, actual {actual_rev}"
                )
            new_rev = actual_rev + 1
            atomic_write_json(
                self._head_path(candidate.workspace_id),
                {
                    "workspace_id": candidate.workspace_id,
                    "revision": new_rev,
                    "generation": candidate.generation,
                    "projection": candidate.payload,
                },
            )
            staged_file.unlink(missing_ok=True)
            return new_rev

    def add_verified_cross_link(
        self,
        *,
        workspace_id: str,
        src_source_id: str,
        dst_source_id: str,
        link_type: str,
        provenance: dict[str, Any],
    ) -> None:
        """Record an explicit cross-document link ONLY with caller verification provenance."""
        if not provenance or not provenance.get("verified_by"):
            raise ValueError("Cross-document links require explicit caller verification provenance.")
        published = {s["source_id"] for s in self.list_sources(workspace_id)}
        if src_source_id not in published or dst_source_id not in published:
            raise ValueError("Cross-document link endpoints must exist in the same published workspace.")
        with workspace_lock(self._lock_path(workspace_id)):
            links: list[dict[str, Any]] = read_json(self._cross_links_path(workspace_id), [])
            links = [
                x for x in links
                if not (
                    x.get("src_source_id") == src_source_id
                    and x.get("dst_source_id") == dst_source_id
                    and x.get("link_type") == link_type
                )
            ]
            links.append({
                "workspace_id": workspace_id,
                "src_source_id": src_source_id,
                "dst_source_id": dst_source_id,
                "link_type": link_type,
                "provenance": provenance,
            })
            atomic_write_json(self._cross_links_path(workspace_id), links, indent=2)

    def remove_source_links(self, *, workspace_id: str, source_id: str) -> None:
        with workspace_lock(self._lock_path(workspace_id)):
            path = self._cross_links_path(workspace_id)
            if not path.is_file():
                return
            links: list[dict[str, Any]] = read_json(path, [])
            kept = [x for x in links if x.get("src_source_id") != source_id and x.get("dst_source_id") != source_id]
            atomic_write_json(path, kept, indent=2)

    def _load_projection(self, workspace_id: str) -> dict[str, Any]:
        head = read_json(self._head_path(workspace_id), None)
        if isinstance(head, dict) and isinstance(head.get("projection"), dict):
            return head["projection"]
        return {
            "sources": [], "sections": [], "tables": [], "equations": [],
            "figures": [], "algorithms": [], "schemas": [], "links": [],
            "routing_terms": {}, "routing_phrases": {}, "capabilities": {},
        }

    def list_sources(self, workspace_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        return self._load_projection(workspace_id).get("sources", [])[:limit]

    def find_sections(self, workspace_id: str, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        q = query.lower().strip()
        hits = [
            s for s in self._load_projection(workspace_id).get("sections", [])
            if q in s.get("text", "").lower() or any(q in h.lower() for h in s.get("heading_path", []))
        ]
        return hits[:limit]

    def capabilities(self, workspace_id: str) -> dict[str, Any]:
        return self._load_projection(workspace_id).get("capabilities", {})
