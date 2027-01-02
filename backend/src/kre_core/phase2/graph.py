"""ObjectGraph-inspired typed edges, edge-specific policies, and two-phase dependency resolver."""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Sequence

from .contracts import EvidenceChunk, EvidenceKind, TrustLevel

__all__ = [
    "CONTEXT_ATTACHMENT_EDGE_TYPES",
    "EDGE_POLICIES",
    "EdgeTraversalPolicy",
    "EdgeType",
    "GraphEdge",
    "GraphExpansionResult",
    "ResolvedContext",
    "TRANSITIVE_DEPENDENCY_EDGE_TYPES",
    "build_typed_edges",
    "expand_evidence_graph",
    "resolve_evidence_context",
]

_REF_RE = re.compile(r"\b(figure|fig\.?|table|section|eq\.?|equation)\s*\(?\s*(\d+(?:\.\d+)*)\s*\)?", re.IGNORECASE)
_CAP_LABEL_RE = re.compile(r"^\s*(?:\*\*Original caption:\*\*\s*)?(figure|fig\.?|table)\s+(\d+)\b", re.IGNORECASE)
_CAP_INLINE_RE = re.compile(r"(?:\*\*Original caption:\*\*\s*)?(figure|fig\.?|table)\s+(\d+)\b", re.IGNORECASE)
_DEFINITION_RE = re.compile(
    r"\b(?:we define|is defined as|are defined as|denotes?|refers? to)\b",
    re.IGNORECASE,
)


class EdgeType(StrEnum):
    """Distinct structural, dependency, context-attachment, and informational edge classes."""

    REQUIRES = "requires"
    ADJACENT_PROXIMITY = "adjacent_proximity"
    SECTION_PARENT = "section_parent"
    CONTINUATION = "continuation"
    EXPLICIT_REFERENCE = "explicit_reference"
    FIGURE_CAPTION = "figure_caption"
    TABLE_CAPTION = "table_caption"
    FORMULA_EXPLANATION = "formula_explanation"
    DEFINITION = "definition"
    UNVERIFIED_SUGGESTION = "unverified_suggestion"


@dataclass(frozen=True)
class EdgeTraversalPolicy:
    """Explicit traversal rules per edge type (only source-supported dependencies recurse)."""

    transitive_dependency: bool
    attach_as_context: bool
    max_hops: int


EDGE_POLICIES: dict[EdgeType, EdgeTraversalPolicy] = {
    EdgeType.REQUIRES: EdgeTraversalPolicy(transitive_dependency=True, attach_as_context=True, max_hops=2),
    EdgeType.FORMULA_EXPLANATION: EdgeTraversalPolicy(transitive_dependency=True, attach_as_context=True, max_hops=1),
    EdgeType.CONTINUATION: EdgeTraversalPolicy(transitive_dependency=True, attach_as_context=True, max_hops=1),
    EdgeType.FIGURE_CAPTION: EdgeTraversalPolicy(transitive_dependency=False, attach_as_context=True, max_hops=1),
    EdgeType.TABLE_CAPTION: EdgeTraversalPolicy(transitive_dependency=False, attach_as_context=True, max_hops=1),
    EdgeType.DEFINITION: EdgeTraversalPolicy(transitive_dependency=False, attach_as_context=True, max_hops=1),
    EdgeType.EXPLICIT_REFERENCE: EdgeTraversalPolicy(transitive_dependency=False, attach_as_context=True, max_hops=1),
    EdgeType.SECTION_PARENT: EdgeTraversalPolicy(transitive_dependency=False, attach_as_context=False, max_hops=0),
    EdgeType.ADJACENT_PROXIMITY: EdgeTraversalPolicy(transitive_dependency=False, attach_as_context=False, max_hops=0),
    EdgeType.UNVERIFIED_SUGGESTION: EdgeTraversalPolicy(transitive_dependency=False, attach_as_context=False, max_hops=0),
}

TRANSITIVE_DEPENDENCY_EDGE_TYPES: frozenset[str] = frozenset(
    str(et) for et, pol in EDGE_POLICIES.items() if pol.transitive_dependency
)
CONTEXT_ATTACHMENT_EDGE_TYPES: frozenset[str] = frozenset(
    str(et) for et, pol in EDGE_POLICIES.items() if pol.attach_as_context
)


@dataclass(frozen=True)
class GraphEdge:
    """Directed typed edge between two active chunks with explicit verification state."""

    workspace_id: str
    edge_type: EdgeType
    src_chunk_id: str
    dst_chunk_id: str
    verified: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_id": self.workspace_id,
            "link_type": str(self.edge_type),
            "src_chunk_id": self.src_chunk_id,
            "dst_chunk_id": self.dst_chunk_id,
            "verified": self.verified,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GraphExpansionResult:
    """Compatibility bounded expansion output preserving primary seed order."""

    seed_chunk_ids: tuple[str, ...]
    expanded_chunks: tuple[dict[str, Any], ...]
    traversed_edges: tuple[dict[str, Any], ...]
    hops_used: int
    truncated: bool


@dataclass(frozen=True)
class ResolvedContext:
    """Two-phase dependency resolution & hydration result (primary ranking preserved)."""

    seed_chunk_ids: tuple[str, ...]
    primary_chunks: tuple[dict[str, Any], ...]
    dependency_chunks: tuple[dict[str, Any], ...]
    ordered_chunks: tuple[dict[str, Any], ...]
    missing_ids: tuple[str, ...]
    unresolved_dependency_ids: tuple[str, ...]
    traversed_edges: tuple[dict[str, Any], ...]
    examined_edges: int
    hops_used: int
    total_tokens: int
    truncated: bool
    cycle_detected: bool
    warnings: tuple[str, ...]
    verified_answer_eligible_ids: tuple[str, ...]
    inspection_only_ids: tuple[str, ...]


def build_typed_edges(chunks: Sequence[EvidenceChunk]) -> list[GraphEdge]:
    """Derive deterministic, source-supported typed edges strictly within each (workspace_id, source_id)."""
    if not chunks:
        return []

    by_source: dict[tuple[str, str], list[EvidenceChunk]] = {}
    for ch in chunks:
        by_source.setdefault((ch.workspace_id, ch.source_id), []).append(ch)

    edges: list[GraphEdge] = []
    seen: set[tuple[str, str, str]] = set()
    for (ws_id, _src_id), doc_chunks in by_source.items():
        _build_doc_typed_edges(ws_id, doc_chunks, edges, seen)
    return edges


def _build_doc_typed_edges(
    workspace_id: str,
    chunks: Sequence[EvidenceChunk],
    edges: list[GraphEdge],
    seen: set[tuple[str, str, str]],
) -> None:
    chunk_ids = {c.chunk_id for c in chunks}

    def _add(et: EdgeType, src: str, dst: str, *, verified: bool = True, reason: str = "") -> None:
        if src == dst or src not in chunk_ids or dst not in chunk_ids:
            return
        key = (str(et), src, dst)
        if key not in seen:
            seen.add(key)
            edges.append(GraphEdge(workspace_id, et, src, dst, verified, reason))

    figures_by_num: dict[str, list[str]] = {}
    tables_by_num: dict[str, list[str]] = {}
    sections_by_num: dict[str, list[str]] = {}
    equations_by_num: dict[str, list[str]] = {}
    captions_by_kind_num: dict[tuple[str, str], str] = {}
    figure_chunks_by_page: dict[int, list[EvidenceChunk]] = {}

    for c in chunks:
        if c.kind is EvidenceKind.HEADING:
            m = re.match(r"^\s*#*\s*(\d+(?:\.\d+)*)\b", c.text)
            if m:
                sections_by_num.setdefault(m.group(1), []).append(c.chunk_id)
        elif c.kind is EvidenceKind.CAPTION:
            m = _CAP_LABEL_RE.match(c.text)
            if m:
                ckind = "table" if m.group(1).lower().startswith("t") else "figure"
                captions_by_kind_num[(ckind, m.group(2))] = c.chunk_id
        elif c.kind is EvidenceKind.EQUATION:
            for tag in re.findall(r"\\tag\{(\d+)\}", c.text):
                equations_by_num.setdefault(tag, []).append(c.chunk_id)
        elif c.kind is EvidenceKind.FIGURE:
            m_fig = _CAP_INLINE_RE.search(c.text)
            if m_fig and not m_fig.group(1).lower().startswith("t"):
                figures_by_num.setdefault(m_fig.group(2), []).append(c.chunk_id)
            if c.locator.pdf_page_number is not None:
                figure_chunks_by_page.setdefault(c.locator.pdf_page_number, []).append(c)

    for idx, c in enumerate(chunks):
        if c.next_chunk_id:
            _add(EdgeType.ADJACENT_PROXIMITY, c.chunk_id, c.next_chunk_id, verified=True, reason="reading_order")
        if c.parent_chunk_id:
            _add(EdgeType.SECTION_PARENT, c.parent_chunk_id, c.chunk_id, verified=True, reason="heading_hierarchy")

        # Cross-page narrative continuation within the same section.
        if idx + 1 < len(chunks):
            nxt = chunks[idx + 1]
            if (
                c.kind is EvidenceKind.NARRATIVE
                and nxt.kind is EvidenceKind.NARRATIVE
                and c.heading_path == nxt.heading_path
                and c.locator.pdf_page_number is not None
                and nxt.locator.pdf_page_number is not None
                and nxt.locator.pdf_page_number == c.locator.pdf_page_number + 1
            ):
                _add(EdgeType.CONTINUATION, c.chunk_id, nxt.chunk_id, verified=True, reason="cross_page_same_section")

        # Formula explanation: equation followed immediately by symbol definitions ('where ...').
        if c.kind is EvidenceKind.EQUATION and idx + 1 < len(chunks):
            nxt = chunks[idx + 1]
            if nxt.kind is EvidenceKind.NARRATIVE and re.match(r"^\s*(?:where|here)\b", nxt.text, re.IGNORECASE):
                _add(EdgeType.FORMULA_EXPLANATION, c.chunk_id, nxt.chunk_id, verified=True, reason="post_equation_where")

        # Table-caption & figure-caption binding (same page, adjacent within 2 chunks).
        if c.kind is EvidenceKind.TABLE:
            for offset in (-2, -1, 1, 2):
                j = idx + offset
                if 0 <= j < len(chunks):
                    cand = chunks[j]
                    if cand.locator.pdf_page_number == c.locator.pdf_page_number and cand.kind is EvidenceKind.CAPTION:
                        m = _CAP_LABEL_RE.match(cand.text)
                        if m and m.group(1).lower().startswith("t"):
                            _add(EdgeType.TABLE_CAPTION, c.chunk_id, cand.chunk_id, verified=True, reason=f"table_{m.group(2)}_caption")
                            tables_by_num.setdefault(m.group(2), []).append(c.chunk_id)
                            break
        elif c.kind is EvidenceKind.FIGURE:
            bound = False
            for offset in (-2, -1, 1, 2):
                j = idx + offset
                if 0 <= j < len(chunks):
                    cand = chunks[j]
                    if cand.locator.pdf_page_number == c.locator.pdf_page_number and cand.kind is EvidenceKind.CAPTION:
                        m = _CAP_LABEL_RE.match(cand.text)
                        if m and not m.group(1).lower().startswith("t"):
                            _add(EdgeType.FIGURE_CAPTION, c.chunk_id, cand.chunk_id, verified=True, reason=f"figure_{m.group(2)}_caption")
                            figures_by_num.setdefault(m.group(2), []).append(c.chunk_id)
                            bound = True
                            break
            # Link a figure chunk to its co-located explicit caption reference on the same page
            # (handles multi-panel figures where panel N holds the caption).
            if not bound and "**Original caption:**" not in c.text and c.locator.pdf_page_number is not None:
                for sib in figure_chunks_by_page.get(c.locator.pdf_page_number, []):
                    if sib.chunk_id != c.chunk_id and "**Original caption:**" in sib.text:
                        _add(EdgeType.FIGURE_CAPTION, c.chunk_id, sib.chunk_id, verified=True, reason="same_page_panel_caption")
                        break

        # Link standalone "Figure N:" caption to its same-page figure when caption is >2 chunks away.
        if c.kind is EvidenceKind.CAPTION and c.locator.pdf_page_number is not None:
            m = _CAP_LABEL_RE.match(c.text)
            if m and not m.group(1).lower().startswith("t"):
                page_figs = figure_chunks_by_page.get(c.locator.pdf_page_number, [])
                for fig in page_figs:
                    _add(EdgeType.FIGURE_CAPTION, fig.chunk_id, c.chunk_id, verified=True, reason=f"figure_{m.group(2)}_page_caption")

        # Explicit source-supported definitions linked to their parent heading.
        if c.kind is EvidenceKind.NARRATIVE and c.parent_chunk_id and _DEFINITION_RE.search(c.text):
            _add(EdgeType.DEFINITION, c.parent_chunk_id, c.chunk_id, verified=True, reason="explicit_definition_clause")

    # Resolve explicit in-text references (Figure N, Table N, Section X.Y, Eq. (N)) inside the same document.
    for c in chunks:
        if c.kind not in {EvidenceKind.NARRATIVE, EvidenceKind.LIST, EvidenceKind.CAPTION, EvidenceKind.FOOTNOTE}:
            continue
        for ref_kind, ref_num in _REF_RE.findall(c.text):
            rk = ref_kind.lower()
            targets: list[str] = []
            if rk.startswith("fig"):
                targets = list(figures_by_num.get(ref_num, []))
                cap = captions_by_kind_num.get(("figure", ref_num))
                if cap and cap not in targets:
                    targets = [cap] + targets
            elif rk.startswith("tab"):
                targets = list(tables_by_num.get(ref_num, []))
                cap = captions_by_kind_num.get(("table", ref_num))
                if cap and cap not in targets:
                    targets = [cap] + targets
            elif rk.startswith("sec"):
                targets = list(sections_by_num.get(ref_num, []))
            elif rk.startswith("eq"):
                targets = list(equations_by_num.get(ref_num, []))
            for tgt in targets[:2]:
                _add(EdgeType.EXPLICIT_REFERENCE, c.chunk_id, tgt, verified=True, reason=f"ref_{rk}_{ref_num}")


def _chunk_tokens(chunk: dict[str, Any]) -> int:
    tok = chunk.get("token_estimate")
    if isinstance(tok, int) and tok > 0:
        return tok
    return max(1, len(str(chunk.get("text", "")).split()))


def resolve_evidence_context(
    *,
    workspace_id: str,
    seed_chunk_ids: Sequence[str],
    edges: Sequence[dict[str, Any]],
    chunk_lookup: dict[str, dict[str, Any]],
    max_hops: int = 1,
    max_nodes: int = 10,
    max_tokens: int = 4000,
    max_examined_edges: int = 200,
    max_fanout: int = 12,
    max_seconds: float = 0.5,
    allowed_edge_types: set[str] | frozenset[str] | None = None,
    source_ids: Sequence[str] | None = None,
    include_uncertain: bool = True,
    include_rejected: bool = False,
) -> ResolvedContext:
    """Two-phase ObjectGraph-inspired dependency resolver & evidence hydrator.

    Phase 1: depth-bounded BFS closure over verified edges obeying edge-specific policy:
      - Only `TRANSITIVE_DEPENDENCY_EDGE_TYPES` recurse beyond hop 1.
      - Enforces hop, node, examined-edge, fanout, token, time, and no-progress ceilings.
      - Workspace isolation enforced on every chunk and edge endpoint.
    Phase 2: cycle-safe DFS post-order over induced dependency subgraph so prerequisites precede dependents.
    Ranking guarantee: `primary_chunks` stay in exact seed input order and are NEVER displaced by neighbors.
    Budget guarantee: `max_tokens` trims lower-priority dependency chunks first; never skips primary seeds.
    """
    if max_hops < 0 or max_hops > 2:
        raise ValueError("max_hops must be bounded between 0 and 2.")
    if max_nodes < 1 or max_nodes > 16:
        raise ValueError("max_nodes must be bounded between 1 and 16.")
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive.")
    if max_examined_edges < 1 or max_fanout < 1 or max_seconds <= 0:
        raise ValueError("max_examined_edges, max_fanout, and max_seconds must be positive.")

    deadline = time.monotonic() + max_seconds
    warnings: list[str] = []
    missing_ids: list[str] = []
    unresolved_deps: list[str] = []
    primary_ids: list[str] = []
    seen_primary: set[str] = set()

    allowed_sources = set(source_ids) if source_ids is not None else None
    for sid in seed_chunk_ids:
        chunk = chunk_lookup.get(sid)
        if chunk is None or str(chunk.get("workspace_id", "")) != workspace_id:
            missing_ids.append(sid)
            continue
        if allowed_sources is not None and str(chunk.get("source_id", "")) not in allowed_sources:
            missing_ids.append(sid)
            warnings.append(f"excluded_unauthorized_source_seed:{sid}")
            continue
        trust = str(chunk.get("trust_level", ""))
        if trust == str(TrustLevel.REJECTED) and not include_rejected:
            missing_ids.append(sid)
            warnings.append(f"excluded_quarantined_seed:{sid}")
            continue
        if trust == str(TrustLevel.UNCERTAIN) and not include_uncertain:
            missing_ids.append(sid)
            continue
        if sid not in seen_primary:
            seen_primary.add(sid)
            primary_ids.append(sid)

    # Build directed adjacency strictly scoped to workspace_id and verified allowed edges.
    allowed = allowed_edge_types if allowed_edge_types is not None else CONTEXT_ATTACHMENT_EDGE_TYPES
    dep_adj: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    ctx_adj: dict[str, list[tuple[str, dict[str, Any]]]] = {}

    for e in edges:
        if not e.get("verified", False):
            continue
        ew = str(e.get("workspace_id", ""))
        if ew and ew != workspace_id:
            continue
        et = str(e.get("link_type", ""))
        if et not in allowed:
            continue
        s = str(e.get("src_chunk_id", ""))
        d = str(e.get("dst_chunk_id", ""))
        sc = chunk_lookup.get(s)
        dc = chunk_lookup.get(d)
        if sc is None or dc is None:
            continue
        if str(sc.get("workspace_id", "")) != workspace_id or str(dc.get("workspace_id", "")) != workspace_id:
            continue
        if allowed_sources is not None and (
            str(sc.get("source_id", "")) not in allowed_sources
            or str(dc.get("source_id", "")) not in allowed_sources
        ):
            continue
        if et in TRANSITIVE_DEPENDENCY_EDGE_TYPES:
            dep_adj.setdefault(s, []).append((d, e))
        else:
            ctx_adj.setdefault(s, []).append((d, e))

    # Phase 1: depth-bounded BFS closure (transitive edges may recurse up to max_hops;
    # context-attachment edges only expand at hop 0 -> 1 directly from primary seeds).
    dist: dict[str, int] = {sid: 0 for sid in primary_ids}
    q: deque[str] = deque(primary_ids)
    traversed_edges: list[dict[str, Any]] = []
    edge_keys_seen: set[tuple[str, str, str]] = set()
    truncated = False
    hops_used = 0
    examined_edges = 0
    max_closure = max_nodes * 2

    def _can_visit_chunk(cid: str) -> bool:
        ch = chunk_lookup.get(cid)
        if ch is None:
            return False
        trust = str(ch.get("trust_level", ""))
        if trust == str(TrustLevel.REJECTED) and not include_rejected:
            return False
        if trust == str(TrustLevel.UNCERTAIN) and not include_uncertain:
            return False
        return True

    while q:
        if time.monotonic() >= deadline:
            truncated = True
            warnings.append("resolver_deadline_exceeded")
            break
        u = q.popleft()
        du = dist[u]
        if du >= max_hops:
            continue
        # Only genuine dependency edges recurse beyond hop 0.
        candidate_edges = list(dep_adj.get(u, []))
        if du == 0:
            candidate_edges.extend(ctx_adj.get(u, []))
        fanout = 0
        for v, edge in candidate_edges:
            if examined_edges >= max_examined_edges or time.monotonic() >= deadline:
                truncated = True
                warnings.append("resolver_edge_or_time_budget_exceeded")
                unresolved_deps.append(v)
                break
            if fanout >= max_fanout:
                truncated = True
                unresolved_deps.append(v)
                continue
            examined_edges += 1
            fanout += 1
            if not _can_visit_chunk(v):
                if v not in unresolved_deps:
                    unresolved_deps.append(v)
                continue
            et = str(edge.get("link_type", ""))
            # Non-transitive edge stays at depth 1 (never recurses).
            if du > 0 and et not in TRANSITIVE_DEPENDENCY_EDGE_TYPES:
                continue
            if v not in dist:
                if len(dist) >= max_closure:
                    truncated = True
                    if v not in unresolved_deps:
                        unresolved_deps.append(v)
                    break
                dist[v] = du + 1
                hops_used = max(hops_used, du + 1)
                if et in TRANSITIVE_DEPENDENCY_EDGE_TYPES:
                    q.append(v)
            ek = (et, u, v)
            if ek not in edge_keys_seen and v in dist:
                edge_keys_seen.add(ek)
                traversed_edges.append(edge)

    # Phase 2: cycle-safe DFS post-order over transitive dependency subgraph G[B]
    # so genuine prerequisites precede the nodes that depend on them.
    closure_set = set(dist.keys())
    visiting: set[str] = set()
    visited: set[str] = set()
    post_order: list[str] = []
    cycle_detected = False

    def _visit(u: str) -> None:
        nonlocal cycle_detected
        if u in visited:
            return
        if u in visiting:
            cycle_detected = True
            return
        visiting.add(u)
        for v, _ in dep_adj.get(u, []):
            if v in closure_set:
                _visit(v)
        visiting.discard(u)
        visited.add(u)
        post_order.append(u)

    for sid in primary_ids:
        _visit(sid)
    # Include 1-hop context attachments reached from seeds (deterministic order).
    for cid in dist:
        if cid not in visited:
            visited.add(cid)
            post_order.append(cid)

    # Hydrate primary chunks FIRST in exact seed ranking order (never displaced by neighbors!).
    primary_chunks: list[dict[str, Any]] = []
    total_tokens = 0
    for sid in primary_ids:
        if len(primary_chunks) >= max_nodes:
            truncated = True
            break
        ch = chunk_lookup[sid]
        primary_chunks.append(ch)
        total_tokens += _chunk_tokens(ch)

    if total_tokens > max_tokens:
        warnings.append(f"primary_seeds_exceed_token_budget:{total_tokens}>{max_tokens}")

    # Append non-primary dependencies in prerequisite post-order, bounded by max_nodes & max_tokens.
    primary_included_set = {c["chunk_id"] for c in primary_chunks}
    dependency_chunks: list[dict[str, Any]] = []
    for cid in post_order:
        if cid in primary_included_set:
            continue
        if len(primary_chunks) + len(dependency_chunks) >= max_nodes:
            truncated = True
            unresolved_deps.append(cid)
            break
        ch = chunk_lookup[cid]
        ctoks = _chunk_tokens(ch)
        if total_tokens + ctoks > max_tokens:
            truncated = True
            unresolved_deps.append(cid)
            continue
        dependency_chunks.append(ch)
        total_tokens += ctoks

    ordered_chunks = primary_chunks + dependency_chunks
    verified_eligible: list[str] = []
    inspection_only: list[str] = []
    for ch in ordered_chunks:
        cid = str(ch["chunk_id"])
        trust = str(ch.get("trust_level", ""))
        reasons = list(ch.get("trust_reasons", ()))
        if trust == str(TrustLevel.VERIFIED):
            verified_eligible.append(cid)
        else:
            inspection_only.append(cid)
            if trust == str(TrustLevel.REJECTED):
                warnings.append(f"quarantined_inspection_only:{cid}")
            elif reasons:
                warnings.append(f"uncertain_chunk:{cid}:{','.join(reasons[:2])}")

    if cycle_detected:
        warnings.append("dependency_cycle_detected")

    return ResolvedContext(
        seed_chunk_ids=tuple(seed_chunk_ids),
        primary_chunks=tuple(primary_chunks),
        dependency_chunks=tuple(dependency_chunks),
        ordered_chunks=tuple(ordered_chunks),
        missing_ids=tuple(missing_ids),
        unresolved_dependency_ids=tuple(dict.fromkeys(unresolved_deps)),
        traversed_edges=tuple(traversed_edges),
        examined_edges=examined_edges,
        hops_used=hops_used,
        total_tokens=total_tokens,
        truncated=truncated,
        cycle_detected=cycle_detected,
        warnings=tuple(dict.fromkeys(warnings)),
        verified_answer_eligible_ids=tuple(verified_eligible),
        inspection_only_ids=tuple(inspection_only),
    )


def expand_evidence_graph(
    *,
    seed_chunk_ids: Sequence[str],
    edges: Sequence[dict[str, Any]],
    chunk_lookup: dict[str, dict[str, Any]],
    max_hops: int = 1,
    max_nodes: int = 8,
    allowed_edge_types: set[str] | frozenset[str] | None = None,
    include_uncertain: bool = True,
    include_rejected: bool = False,
) -> GraphExpansionResult:
    """Bounded expansion preserving primary seed order (delegates to resolve_evidence_context)."""
    ws_id = ""
    for sid in seed_chunk_ids:
        if sid in chunk_lookup:
            ws_id = str(chunk_lookup[sid].get("workspace_id", ""))
            break
    if not ws_id and chunk_lookup:
        ws_id = str(next(iter(chunk_lookup.values())).get("workspace_id", ""))
    res = resolve_evidence_context(
        workspace_id=ws_id,
        seed_chunk_ids=seed_chunk_ids,
        edges=edges,
        chunk_lookup=chunk_lookup,
        max_hops=max_hops,
        max_nodes=max_nodes,
        max_tokens=10_000_000,
        allowed_edge_types=allowed_edge_types,
        include_uncertain=include_uncertain,
        include_rejected=include_rejected,
    )
    return GraphExpansionResult(
        seed_chunk_ids=res.seed_chunk_ids,
        expanded_chunks=res.ordered_chunks,
        traversed_edges=res.traversed_edges,
        hops_used=res.hops_used,
        truncated=res.truncated,
    )
