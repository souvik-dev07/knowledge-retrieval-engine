"""Deterministic exact reference lookup over CommittedSnapshotReader (zero model calls)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from src.kre_core.phase2 import CommittedSnapshotReader, TrustLevel

from .contracts import ExactReference

__all__ = [
    "ExactLookupOutcome",
    "RawLookupHit",
    "run_exact_lookup",
]


@dataclass(frozen=True)
class RawLookupHit:
    record_kind: Literal["region", "chunk"]
    record: dict[str, Any]
    ref_kind: str
    match_precision: Literal["exact_record", "exact_caption_only"] = "exact_record"


@dataclass(frozen=True)
class ExactLookupOutcome:
    status: Literal["found", "ambiguous", "quarantined_only", "not_found"]
    active_hits: tuple[RawLookupHit, ...] = ()
    quarantined_hits: tuple[RawLookupHit, ...] = ()
    ambiguous_candidates: tuple[dict[str, Any], ...] = ()
    detail: str = ""


def _allowed_source_set(
    refs: Sequence[ExactReference],
    explicit_source_ids: tuple[str, ...] | None,
) -> set[str] | None:
    if explicit_source_ids is not None:
        return set(explicit_source_ids)
    hints = {r.source_hint for r in refs if r.source_hint}
    if len(hints) == 1:
        return set(hints)
    return None


def _is_quarantined_record(rec: dict[str, Any]) -> bool:
    return (
        str(rec.get("trust_level", "")) == str(TrustLevel.REJECTED)
        or str(rec.get("disposition", "")) == "quarantined"
    )


def _match_section_heading(text: str, norm_sec: str) -> bool:
    clean = re.sub(r"^#{1,6}\s*", "", text.strip())
    if norm_sec.startswith("appendix "):
        app_id = norm_sec.removeprefix("appendix ").strip()
        return bool(re.match(rf"^(?:appendix\s+)?{re.escape(app_id)}(?:[.\s:]|$)", clean, re.IGNORECASE))
    return bool(re.match(rf"^(?:section\s+)?{re.escape(norm_sec)}(?:[.\s:]|$)", clean, re.IGNORECASE))


def _match_caption_label(text: str, prefix_pat: str, num: str) -> bool:
    pat = re.compile(
        rf"^\s*(?:[-*]\s*)?(?:\*\*Original caption:\*\*\s*)?{prefix_pat}\s+{re.escape(num)}(?:[:.\-–(]|\s|$)",
        re.IGNORECASE | re.MULTILINE,
    )
    return bool(pat.search(text))


def _collect_for_ref(
    ref: ExactReference,
    *,
    reader: CommittedSnapshotReader,
    km: dict[str, Any],
    regions: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    allowed_sources: set[str] | None,
) -> list[RawLookupHit]:
    hits: list[RawLookupHit] = []
    region_by_ev = {str(r.get("evidence_id", "")): r for r in regions}
    chunk_by_id = {str(c.get("chunk_id", "")): c for c in chunks}

    def _source_ok(sid: str) -> bool:
        return allowed_sources is None or sid in allowed_sources

    if ref.ref_kind == "evidence_id":
        reg = region_by_ev.get(ref.normalized_value)
        if reg is not None and _source_ok(str(reg.get("source_id", ""))):
            hits.append(RawLookupHit("region", reg, ref.ref_kind))
        return hits

    if ref.ref_kind == "chunk_id":
        ck = chunk_by_id.get(ref.normalized_value)
        if ck is not None and _source_ok(str(ck.get("source_id", ""))):
            hits.append(RawLookupHit("chunk", ck, ref.ref_kind))
        return hits

    if ref.ref_kind == "equation_tag":
        want = ref.normalized_value.lower().removeprefix("eq:")
        for eq in km.get("equations", []):
            sid = str(eq.get("source_id", ""))
            if not _source_ok(sid):
                continue
            tags = [str(t).lower() for t in eq.get("eq_tags", [])]
            if want in tags:
                reg = region_by_ev.get(str(eq.get("evidence_id", "")))
                if reg is not None:
                    hits.append(RawLookupHit("region", reg, ref.ref_kind))
        return hits

    if ref.ref_kind == "table_number":
        seen_evs: set[str] = set()
        for tbl in km.get("tables", []):
            sid = str(tbl.get("source_id", ""))
            if not _source_ok(sid):
                continue
            ev_id = str(tbl.get("evidence_id", ""))
            preview = str(tbl.get("preview", ""))
            reg = region_by_ev.get(ev_id)
            raw_t = str((reg or {}).get("raw_text", ""))
            rep_t = str((reg or {}).get("repaired_text", "") or "")
            if any(_match_caption_label(txt, "table", ref.normalized_value) for txt in (preview, raw_t, rep_t)):
                if reg is not None and ev_id not in seen_evs:
                    seen_evs.add(ev_id)
                    hits.append(RawLookupHit("region", reg, ref.ref_kind))
        if not hits:
            for reg in regions:
                sid = str(reg.get("source_id", ""))
                if not _source_ok(sid) or reg.get("disposition") == "excluded":
                    continue
                if reg.get("kind") not in {"table", "caption", "list"}:
                    continue
                txt = str(reg.get("repaired_text") or reg.get("raw_text") or "")
                if _match_caption_label(txt, "table", ref.normalized_value):
                    ev_id = str(reg.get("evidence_id", ""))
                    if ev_id not in seen_evs:
                        seen_evs.add(ev_id)
                        prec: Literal["exact_record", "exact_caption_only"] = (
                            "exact_record" if reg.get("kind") == "table" else "exact_caption_only"
                        )
                        hits.append(RawLookupHit("region", reg, ref.ref_kind, match_precision=prec))
        return hits

    if ref.ref_kind == "figure_number":
        seen_evs = set()
        # Match caption regions first, then prefer linked FIGURE entries when present.
        matched_caps: list[dict[str, Any]] = []
        for reg in regions:
            sid = str(reg.get("source_id", ""))
            if not _source_ok(sid) or reg.get("disposition") == "excluded":
                continue
            if reg.get("kind") not in {"figure", "caption"}:
                continue
            raw_t = str(reg.get("raw_text") or "")
            rep_t = str(reg.get("repaired_text") or "")
            if any(_match_caption_label(txt, r"(?:figure|fig\.?)", ref.normalized_value) for txt in (rep_t, raw_t)):
                matched_caps.append(reg)
        cap_keys = {
            (str(r.get("source_id", "")), str(rid))
            for r in matched_caps
            for rid in (r.get("locator") or {}).get("region_ids", [])
        }
        for fig in km.get("figures", []):
            sid = str(fig.get("source_id", ""))
            if not _source_ok(sid):
                continue
            cap_eid = fig.get("caption_element_id")
            if cap_eid is not None and (sid, str(cap_eid)) in cap_keys:
                freg = region_by_ev.get(str(fig.get("evidence_id", "")))
                if freg is not None and freg["evidence_id"] not in seen_evs:
                    seen_evs.add(freg["evidence_id"])
                    hits.append(RawLookupHit("region", freg, ref.ref_kind))
        for reg in matched_caps:
            ev_id = str(reg.get("evidence_id", ""))
            if ev_id not in seen_evs:
                seen_evs.add(ev_id)
                prec_f: Literal["exact_record", "exact_caption_only"] = (
                    "exact_record" if reg.get("kind") == "figure" else "exact_caption_only"
                )
                hits.append(RawLookupHit("region", reg, ref.ref_kind, match_precision=prec_f))
        return hits

    if ref.ref_kind == "section_number":
        seen_cids: set[str] = set()
        for sec in km.get("sections", []):
            sid = str(sec.get("source_id", ""))
            if not _source_ok(sid):
                continue
            if _match_section_heading(str(sec.get("text", "")), ref.normalized_value):
                cid = str(sec.get("chunk_id", ""))
                ck = chunk_by_id.get(cid)
                if ck is not None and cid not in seen_cids:
                    seen_cids.add(cid)
                    hits.append(RawLookupHit("chunk", ck, ref.ref_kind))
        return hits

    if ref.ref_kind == "slide_number":
        want_slide = int(ref.normalized_value) if ref.normalized_value.isdigit() else -1
        seen_cids: set[str] = set()
        for ck in chunks:
            sid = str(ck.get("source_id", ""))
            if not _source_ok(sid):
                continue
            loc = ck.get("locator") or {}
            if loc.get("kind") == "pptx_slide" and loc.get("pdf_page_number") == want_slide:
                cid = str(ck.get("chunk_id", ""))
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    hits.append(RawLookupHit("chunk", ck, ref.ref_kind))
        return hits

    if ref.ref_kind == "page_number":
        want_pg = int(ref.normalized_value) if ref.normalized_value.isdigit() else -1
        seen_cids = set()
        for ck in chunks:
            sid = str(ck.get("source_id", ""))
            if not _source_ok(sid):
                continue
            loc = ck.get("locator") or {}
            if loc.get("kind") == "pdf_region" and loc.get("pdf_page_number") == want_pg:
                cid = str(ck.get("chunk_id", ""))
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    hits.append(RawLookupHit("chunk", ck, ref.ref_kind))
        return hits

    if ref.ref_kind == "quoted_passage":
        needle = ref.normalized_value.lower()
        seen_evs = set()
        for reg in regions:
            sid = str(reg.get("source_id", ""))
            if not _source_ok(sid) or reg.get("disposition") == "excluded":
                continue
            rep_t = str(reg.get("repaired_text") or "")
            raw_t = str(reg.get("raw_text") or "")
            if needle in rep_t.lower() or needle in raw_t.lower():
                ev_id = str(reg.get("evidence_id", ""))
                if ev_id not in seen_evs:
                    seen_evs.add(ev_id)
                    hits.append(RawLookupHit("region", reg, ref.ref_kind))
        if not hits:
            for ck in chunks:
                sid = str(ck.get("source_id", ""))
                if not _source_ok(sid):
                    continue
                if needle in str(ck.get("text", "")).lower():
                    hits.append(RawLookupHit("chunk", ck, ref.ref_kind))
        return hits

    if ref.ref_kind == "source_id":
        sid = ref.normalized_value
        if not _source_ok(sid):
            return hits
        for reg in regions:
            if str(reg.get("source_id", "")) == sid and reg.get("disposition") != "excluded":
                hits.append(RawLookupHit("region", reg, ref.ref_kind))
                if len(hits) >= 5:
                    break
        return hits

    return hits


def _disambiguate_by_query_terms(
    hits: Sequence[RawLookupHit],
    ref: ExactReference,
    query_text: str | None,
) -> list[RawLookupHit]:
    """Use non-reference terms already present in the user query ONLY when they uniquely select 1 hit."""
    if not query_text:
        return list(hits)
    remainder = query_text.replace(ref.raw_value, " ").strip()
    tokens = [t.lower() for t in re.findall(r"[a-z0-9]+", remainder) if len(t) >= 3 and t.lower() not in {"show", "find", "the", "from", "with", "for", "and", "what", "where", "page", "section", "sec", "table", "figure", "fig", "equation", "appendix"}]
    if not tokens:
        return list(hits)
    matching = [
        h for h in hits
        if all(
            tok in (
                str(h.record.get("text", ""))
                + " "
                + str(h.record.get("repaired_text", "") or "")
                + " "
                + str(h.record.get("raw_text", ""))
                + " "
                + " ".join(str(x) for x in h.record.get("heading_path", ()))
            ).lower()
            for tok in tokens
        )
    ]
    if len(matching) == 1:
        return matching
    return list(hits)


def run_exact_lookup(
    reader: CommittedSnapshotReader,
    refs: Sequence[ExactReference],
    *,
    explicit_source_ids: tuple[str, ...] | None = None,
    include_uncertain: bool = True,
    query_text: str | None = None,
) -> ExactLookupOutcome:
    """Resolve exact references deterministically; never guess across ambiguous sources."""
    allowed_sources = _allowed_source_set(refs, explicit_source_ids)
    if allowed_sources is not None and not allowed_sources:
        return ExactLookupOutcome(status="not_found", detail="empty_source_constraint")

    km = reader.get_knowledge_map()
    regions = reader.get_regions()
    chunks = reader.get_chunks()

    all_hits: list[RawLookupHit] = []
    for ref in refs:
        found = _collect_for_ref(
            ref,
            reader=reader,
            km=km,
            regions=regions,
            chunks=chunks,
            allowed_sources=allowed_sources,
        )
        if ref.ref_kind in {"slide_number", "page_number"}:
            distinct_sources = sorted({str(h.record.get("source_id", "")) for h in found})
            if len(distinct_sources) > 1:
                cands = tuple(
                    {
                        "source_id": str(h.record.get("source_id", "")),
                        "evidence_id": None,
                        "chunk_id": h.record.get("chunk_id"),
                        "pdf_page_number": (h.record.get("locator") or {}).get("pdf_page_number"),
                        "trust_level": str(h.record.get("trust_level", "")),
                        "ref_kind": ref.ref_kind,
                        "normalized_value": ref.normalized_value,
                        "match_precision": h.match_precision,
                    }
                    for h in found[:10]
                )
                return ExactLookupOutcome(
                    status="ambiguous",
                    ambiguous_candidates=cands,
                    detail=f"ambiguous_{ref.ref_kind}:{ref.normalized_value}:sources={len(distinct_sources)}",
                )

        # Disambiguate numbered references across multiple sources AND within a single source.
        if ref.ref_kind in {"equation_tag", "table_number", "figure_number", "section_number"}:
            distinct_keys: dict[str, RawLookupHit] = {}
            for h in found:
                rk = str(h.record.get("evidence_id") or h.record.get("chunk_id") or "")
                distinct_keys.setdefault(rk, h)
            distinct_sources = sorted({str(h.record.get("source_id", "")) for h in distinct_keys.values()})
            if len(distinct_keys) > 1 and query_text:
                narrowed = _disambiguate_by_query_terms(list(distinct_keys.values()), ref, query_text)
                if len(narrowed) == 1:
                    found = narrowed
                    distinct_keys = {str(narrowed[0].record.get("evidence_id") or narrowed[0].record.get("chunk_id") or ""): narrowed[0]}
                    distinct_sources = [str(narrowed[0].record.get("source_id", ""))]
            if len(distinct_keys) > 1 and (len(distinct_sources) > 1 or allowed_sources is not None or len(distinct_sources) == 1):
                cands = tuple(
                    {
                        "source_id": str(h.record.get("source_id", "")),
                        "evidence_id": str(h.record.get("evidence_id") or (h.record.get("source_evidence_ids") or [""])[0]),
                        "chunk_id": h.record.get("chunk_id"),
                        "pdf_page_number": (h.record.get("locator") or {}).get("pdf_page_number"),
                        "trust_level": str(h.record.get("trust_level", "")),
                        "ref_kind": ref.ref_kind,
                        "normalized_value": ref.normalized_value,
                        "match_precision": h.match_precision,
                    }
                    for h in distinct_keys.values()
                )
                scope_lbl = "cross_source" if len(distinct_sources) > 1 else "same_source"
                return ExactLookupOutcome(
                    status="ambiguous",
                    ambiguous_candidates=cands,
                    detail=f"ambiguous_{scope_lbl}_{ref.ref_kind}:{ref.normalized_value}:matches={len(cands)}",
                )
        all_hits.extend(found)

    if not all_hits:
        return ExactLookupOutcome(status="not_found", detail="no_exact_match")

    active: list[RawLookupHit] = []
    quarantined: list[RawLookupHit] = []
    seen_keys: set[tuple[str, str]] = set()
    for h in all_hits:
        rid = str(h.record.get("evidence_id") or h.record.get("chunk_id") or "")
        key = (h.record_kind, rid)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        if _is_quarantined_record(h.record):
            quarantined.append(h)
        elif not include_uncertain and str(h.record.get("trust_level", "")) == str(TrustLevel.UNCERTAIN):
            continue
        else:
            active.append(h)

    if active:
        return ExactLookupOutcome(
            status="found",
            active_hits=tuple(active),
            quarantined_hits=tuple(quarantined),
            detail=f"exact_hits={len(active)}:quarantined={len(quarantined)}",
        )
    if quarantined:
        return ExactLookupOutcome(
            status="quarantined_only",
            quarantined_hits=tuple(quarantined),
            detail=f"quarantined_only={len(quarantined)}",
        )
    return ExactLookupOutcome(status="not_found", detail="filtered_out_by_trust_policy")
