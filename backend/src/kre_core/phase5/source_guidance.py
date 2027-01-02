"""Zero-LLM authorized source guidance and bounded full-page/section recovery gathering."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.kre_core.phase4 import EvidencePacket
from src.kre_core.phase4.verifier import format_locator_label

from .contracts import BoundedRecoveryConfig, SourceGuidanceEntry

__all__ = [
    "build_source_guidance",
    "collect_recovery_pages",
    "format_source_guidance_text",
]


def _page_or_slide_key(locator: dict[str, Any]) -> str:
    for k in ("pdf_page_number", "slide_number", "sheet_id", "page_number"):
        val = locator.get(k)
        if val not in (None, ""):
            return str(val)
    return ""


def _guidance_note(trust_level: str, kind: str) -> str:
    if trust_level == "verified":
        return "Authorized verified region that may be relevant; complete answer support was not established."
    if kind in {"table", "table_row", "figure", "equation"}:
        return "Contains unverified or uncertain table/figure/formula extraction; inspect the original document page."
    return "Contains uncertain extraction; may be relevant, not verified to contain the answer."


def build_source_guidance(
    packet: EvidencePacket,
    sources_by_id: dict[str, dict[str, Any]],
    *,
    max_entries: int = 5,
) -> tuple[SourceGuidanceEntry, ...]:
    """Return deduplicated authorized candidate locations without claiming definite answer presence.

    Excludes rejected/quarantined items and any source absent from `sources_by_id` (authorized scope).
    """
    def _is_weak_noise(item: Any) -> bool:
        return any(str(w).startswith(("weak_lexical_overlap", "no_query_term_overlap")) for w in (getattr(item, "warnings", ()) or ()))

    candidates: list[tuple[int, float, Any]] = []
    for item in packet.verified_evidence:
        if item.source_id in sources_by_id and item.trust_level == "verified" and not _is_weak_noise(item):
            candidates.append((0, -float(item.relevance_score), item))
    for item in packet.inspection_only_evidence:
        if item.source_id in sources_by_id and item.trust_level != "rejected" and not _is_weak_noise(item):
            candidates.append((1, -float(item.relevance_score), item))
    for item in packet.dependency_context:
        if item.source_id in sources_by_id and item.trust_level != "rejected" and not _is_weak_noise(item):
            candidates.append((2, -float(item.relevance_score), item))

    candidates.sort(key=lambda t: (t[0], t[1]))
    seen_locs: set[tuple[str, str]] = set()
    entries: list[SourceGuidanceEntry] = []
    for _, _, item in candidates:
        page_key = _page_or_slide_key(item.locator)
        dedup_key = (item.source_id, page_key or item.evidence_id)
        if dedup_key in seen_locs:
            continue
        seen_locs.add(dedup_key)
        src_meta = sources_by_id.get(item.source_id) or {}
        entries.append(
            SourceGuidanceEntry(
                source_id=item.source_id,
                source_version=item.source_version,
                title=str(src_meta.get("title") or item.source_id),
                source_format=str(src_meta.get("source_format") or ""),
                locator_label=format_locator_label(item.locator) or (f"Page {page_key}" if page_key else "Document"),
                page_or_slide=page_key,
                heading_path=tuple(item.heading_path),
                kind=item.kind,
                trust_level=item.trust_level,
                evidence_id=item.evidence_id,
                note=_guidance_note(item.trust_level, item.kind),
            )
        )
        if len(entries) >= max(1, max_entries):
            break
    return tuple(entries)


def format_source_guidance_text(
    entries: tuple[SourceGuidanceEntry, ...],
    *,
    reason: str = "",
) -> str:
    """Format careful source guidance prose without claiming suggested sources contain the answer."""
    if not entries:
        return f"Insufficient verified evidence to answer this question ({reason or 'no_relevant_source'})."
    header = "A verified answer could not be established automatically. Potentially relevant authorized locations to inspect (not confirmed to contain the complete answer):"
    lines = [header]
    for e in entries:
        sec = f" — {' > '.join(e.heading_path[:3])}" if e.heading_path else ""
        lines.append(f"- {e.title} ({e.locator_label}, {e.kind}, trust={e.trust_level}){sec}: {e.note}")
    return "\n".join(lines)


def _render_pdf_page_png(pdf_path: Path, page_number: int, *, dpi: int = 150) -> bytes | None:
    """Render one physical PDF page to PNG bytes via existing pdftoppm binary."""
    if not pdf_path.is_file() or page_number < 1:
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "page"
            proc = subprocess.run(
                [
                    "pdftoppm", "-png", "-singlefile", "-r", str(dpi),
                    "-f", str(page_number), "-l", str(page_number),
                    str(pdf_path), str(prefix),
                ],
                check=False, capture_output=True, timeout=10,
            )
            out = prefix.with_suffix(".png")
            if proc.returncode == 0 and out.is_file():
                return out.read_bytes()
    except Exception:
        return None
    return None


_PERIOD_OR_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_CODE_OR_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9._-]{2,}\b")
_QUERY_STOP = frozenset({
    "the", "and", "for", "with", "from", "what", "that", "this", "are", "was", "were",
    "how", "which", "who", "does", "did", "when", "where", "why", "give", "show", "list",
    "compare", "contrast", "between", "into", "their", "its", "about", "explain", "describe",
})


def _extract_recovery_constraints(query: str) -> tuple[set[str], set[str], set[str]]:
    """Extract lightweight explicit (periods, entities_or_codes, metric_terms) from a query."""
    periods = {m.group(0) for m in _PERIOD_OR_YEAR_RE.finditer(query or "")}
    entities = {
        m.group(0).lower()
        for m in _CODE_OR_ENTITY_RE.finditer(query or "")
        if m.group(0).lower() not in _QUERY_STOP
    }
    terms = {
        t.lower()
        for t in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", query or "")
        if t.lower() not in _QUERY_STOP and t.lower() not in entities
    }
    return periods, entities, terms


def _page_constraint_score(
    query: str,
    title: str,
    source_id: str,
    text: str,
) -> tuple[bool, float]:
    """Return (satisfies_explicit_constraints, relevance_score) for candidate recovery pages."""
    if not query:
        return True, 0.0
    periods, entities, terms = _extract_recovery_constraints(query)
    blob = f"{title} {source_id} {text}".lower()
    # Explicit years/periods stated in the query must appear on a selected recovery page.
    if periods and not any(p in blob for p in periods):
        return False, 0.0
    ent_hits = sum(1 for e in entities if e in blob)
    term_hits = sum(1 for t in terms if t in blob)
    if entities and ent_hits == 0 and term_hits == 0:
        return False, 0.0
    score = (ent_hits * 2.0) + float(term_hits) + (1.5 if (periods and all(p in blob for p in periods)) else 0.0)
    return True, score


def collect_recovery_pages(
    reader: Any,
    guidance: tuple[SourceGuidanceEntry, ...],
    sources_by_id: dict[str, dict[str, Any]],
    config: BoundedRecoveryConfig,
    *,
    query: str = "",
) -> tuple[tuple[dict[str, Any], ...], tuple[bytes, ...]]:
    """Retrieve complete committed page/section text for up to `config.max_pages` authorized locations.

    Excludes rejected/quarantined regions, enforces explicit source/entity/metric/period constraints
    when `query` is supplied, and caps character count from `config.max_input_tokens`.
    """
    max_pages = max(1, min(config.max_pages, 4))
    max_chars = max(500, (config.max_input_tokens - 900) * 3)
    per_page_chars = max(400, max_chars // max_pages)

    scored_candidates: list[tuple[float, dict[str, Any], SourceGuidanceEntry]] = []
    used_keys: set[tuple[str, str]] = set()
    for entry in guidance:
        key = (entry.source_id, entry.page_or_slide)
        if key in used_keys or entry.source_id not in sources_by_id:
            continue
        used_keys.add(key)

        try:
            regions = reader.get_regions(source_id=entry.source_id)
        except Exception:
            continue
        matched_parts: list[str] = []
        trust_levels: set[str] = set()
        ev_ids: list[str] = []
        for rg in regions:
            if str(rg.get("trust_level", "")).lower() == "rejected":
                continue
            if str(rg.get("disposition", "")).lower() == "quarantined":
                continue
            loc = rg.get("locator") or {}
            pg = _page_or_slide_key(loc)
            if entry.page_or_slide and pg != entry.page_or_slide:
                continue
            txt = str(rg.get("repaired_text") or rg.get("raw_text") or "").strip()
            if not txt:
                continue
            matched_parts.append(txt)
            trust_levels.add(str(rg.get("trust_level", "uncertain")).lower())
            eid = str(rg.get("evidence_id") or "").strip()
            if eid:
                ev_ids.append(eid)

        if not matched_parts:
            continue
        full_raw = "\n\n".join(matched_parts)
        ok_constraints, c_score = _page_constraint_score(query, entry.title, entry.source_id, full_raw)
        if not ok_constraints:
            continue
        scored_candidates.append(
            (
                c_score,
                {
                    "evidence_id": entry.evidence_id,
                    "source_id": entry.source_id,
                    "source_version": entry.source_version,
                    "title": entry.title,
                    "locator_label": entry.locator_label,
                    "page_or_slide": entry.page_or_slide,
                    "trust_level": "verified" if trust_levels == {"verified"} else "uncertain",
                    "region_evidence_ids": ev_ids[:20],
                    "text": full_raw[:per_page_chars],
                },
                entry,
            )
        )

    scored_candidates.sort(key=lambda t: t[0], reverse=True)
    selected_pages: list[dict[str, Any]] = []
    images: list[bytes] = []
    for _, page_obj, entry in scored_candidates[:max_pages]:
        selected_pages.append(page_obj)
        if config.enable_page_render and entry.source_format.lower() == "pdf" and entry.page_or_slide.isdigit():
            arts = (sources_by_id.get(entry.source_id) or {}).get("source_artifacts") or {}
            pdf_candidate = arts.get("local_pdf") or arts.get("pdf_path")
            if pdf_candidate:
                png = _render_pdf_page_png(Path(str(pdf_candidate)), int(entry.page_or_slide))
                if png:
                    images.append(png)
    return tuple(selected_pages), tuple(images)
