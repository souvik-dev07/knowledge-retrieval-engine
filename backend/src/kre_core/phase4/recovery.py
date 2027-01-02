"""Bounded deterministic recovery when answerable requirements lack verified evidence."""

from __future__ import annotations

import re
import time
from typing import Sequence

from src.kre_core.phase2 import CommittedSnapshotReader, TrustLevel
from src.kre_core.phase3 import HydratedEvidence, hydrate_chunk_record

from .checks import compute_lexical_support
from .contracts import RecoveryTrace

__all__ = ["run_bounded_recovery"]

_CONV_FILLER_RE = re.compile(
    r"\b(?:according\s+to|based\s+on|can\s+you|please\s+tell\s+me|what\s+(?:is|are|was|were)\s+the|"
    r"how\s+many|how\s+much|could\s+you|in\s+the\s+provided|from\s+the\s+document)\b",
    re.IGNORECASE,
)
_QUOTED_RE = re.compile(r'"([^"]{3,160})"')
_KEY_TERM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/\-]{2,}")
_COMMON_SKIP = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where", "which", "who",
    "are", "was", "were", "have", "has", "had", "does", "did", "can", "about", "into", "their",
    "there", "show", "give", "find", "list", "tell", "report", "compare", "explain", "describe",
    "both", "each", "also", "only", "more", "most", "some", "such", "than", "then", "using",
    "used", "paper", "papers", "document", "documents", "section", "page", "table", "figure",
})


def _distill_recovery_query(text: str) -> str:
    quoted = [m.group(1) for m in _QUOTED_RE.finditer(text)]
    cleaned = _CONV_FILLER_RE.sub(" ", text)
    toks = [t for t in _KEY_TERM_RE.findall(cleaned) if t.lower() not in _COMMON_SKIP]
    merged = list(dict.fromkeys([*quoted, *toks]))
    return " ".join(merged[:18]).strip()


def run_bounded_recovery(
    reader: CommittedSnapshotReader,
    *,
    query: str,
    existing_evidence: Sequence[HydratedEvidence],
    live_sources: Sequence[dict],
    explicit_source_ids: tuple[str, ...] | None,
    triggers: Sequence[str],
    max_candidates: int = 12,
    max_ms: float = 250.0,
) -> tuple[list[HydratedEvidence], RecoveryTrace]:
    """Perform bounded zero-cost deterministic recovery strictly inside the authorized snapshot."""
    t0 = time.perf_counter()
    if not triggers or max_candidates <= 0 or max_ms <= 0:
        return [], RecoveryTrace(attempted=False, reason="no_recovery_triggers")

    # Fail closed if snapshot changed or scope became invalid before recovery.
    reader.assert_active_and_authorized(source_ids=explicit_source_ids)

    regions = reader.get_regions()
    region_by_id = {str(r.get("evidence_id", "")): r for r in regions}
    chunks = reader.get_chunks()
    chunk_by_id = {str(c.get("chunk_id", "")): c for c in chunks}
    seen_eids = {ev.citation.evidence_id for ev in existing_evidence}
    seen_cids = {ev.citation.chunk_id for ev in existing_evidence if ev.citation.chunk_id}

    candidates: list[HydratedEvidence] = []
    examined = 0
    budget_capped = False
    strategies_used: list[str] = []

    def _within_budget() -> bool:
        nonlocal budget_capped
        if len(candidates) >= max_candidates or ((time.perf_counter() - t0) * 1000.0) >= max_ms:
            budget_capped = True
            return False
        return True

    def _add_chunk(ck: dict, score: float) -> None:
        nonlocal examined
        cid = str(ck.get("chunk_id", ""))
        if not cid or cid in seen_cids:
            return
        if explicit_source_ids is not None and str(ck.get("source_id", "")) not in set(explicit_source_ids):
            return
        if str(ck.get("trust_level", "")) != str(TrustLevel.VERIFIED):
            return
        examined += 1
        hyd = hydrate_chunk_record(
            ck,
            region_by_id,
            workspace_id=reader.workspace_id,
            matched_by="bm25",
            score=score,
            rank=len(candidates) + 1,
            match_precision="approximate_lexical",
        )
        if hyd.citation.evidence_id in seen_eids:
            return
        seen_cids.add(cid)
        seen_eids.add(hyd.citation.evidence_id)
        candidates.append(hyd)

    # Strategy 1: Distilled workspace-wide BM25 (strictly verified only, never widens explicit scope).
    distilled = _distill_recovery_query(query)
    if distilled and _within_budget():
        strategies_used.append("distilled_bm25")
        hits = reader.search_bm25(
            distilled,
            top_k=max_candidates,
            source_ids=explicit_source_ids,
            include_uncertain=False,
        )
        for bh in hits:
            if not _within_budget():
                break
            ck = chunk_by_id.get(bh.chunk_id)
            if ck is not None:
                _add_chunk(ck, bh.score)

    # Strategy 2: Adjacent chunk / same-page follow-up when initial hit was caption_only or heading.
    caption_or_heading = [
        ev for ev in existing_evidence
        if ev.match_precision == "exact_caption_only" or ev.citation.kind == "heading"
    ]
    if caption_or_heading and _within_budget():
        strategies_used.append("neighbor_page_expand")
        for ev in caption_or_heading[:4]:
            if not _within_budget():
                break
            ck = chunk_by_id.get(ev.citation.chunk_id or "")
            if ck is None:
                continue
            for neigh_key in ("prev_chunk_id", "next_chunk_id"):
                nid = ck.get(neigh_key)
                if nid and nid in chunk_by_id and _within_budget():
                    _add_chunk(chunk_by_id[str(nid)], 0.5)
            page = (ck.get("locator") or {}).get("pdf_page_number")
            sid = str(ck.get("source_id", ""))
            if page is not None:
                for pck in chunks:
                    if not _within_budget():
                        break
                    if (
                        str(pck.get("source_id", "")) == sid
                        and (pck.get("locator") or {}).get("pdf_page_number") == page
                        and str(pck.get("kind", "")) in {"table", "narrative", "table_row", "equation"}
                    ):
                        _add_chunk(pck, 0.4)

    # Strategy 3: Multi-source lexical probe for named authorized sources absent from current hits.
    if _within_budget() and distilled:
        present_sources = {ev.citation.source_id for ev in existing_evidence if not ev.is_quarantined}
        q_low = query.lower()
        missing_named: list[str] = []
        allowed_set = set(explicit_source_ids) if explicit_source_ids is not None else None
        for src in live_sources:
            sid = str(src.get("source_id", ""))
            if allowed_set is not None and sid not in allowed_set:
                continue
            if sid in present_sources:
                continue
            title = str(src.get("title", ""))
            stem = sid.rsplit("-", 1)[0] if "-" in sid else sid
            if (sid and sid.lower() in q_low) or (len(stem) >= 5 and stem.lower() in q_low) or (len(title) >= 8 and title.lower() in q_low):
                missing_named.append(sid)
        if missing_named:
            strategies_used.append("missing_source_probe")
            for sid in missing_named[:3]:
                if not _within_budget():
                    break
                hits = reader.search_bm25(distilled, top_k=3, source_ids=(sid,), include_uncertain=False)
                for bh in hits:
                    if not _within_budget():
                        break
                    ck = chunk_by_id.get(bh.chunk_id)
                    if ck is not None:
                        _add_chunk(ck, bh.score)

    # Keep only candidates that pass real lexical relevance (not single incidental token overlap).
    useful: list[HydratedEvidence] = []
    for ev in candidates:
        if ev.match_precision == "exact_record":
            useful.append(ev)
            continue
        ov, matched = compute_lexical_support(query, ev.text, ev.heading_path)
        q_denom = max(1, round(len(matched) / ov)) if ov > 0 else 0
        if (q_denom <= 2 and len(matched) >= 1 and ov >= 0.50) or (len(matched) >= 2 and ov >= 0.30):
            useful.append(ev)

    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
    return useful, RecoveryTrace(
        attempted=True,
        strategy="+".join(strategies_used) if strategies_used else "none",
        triggers=tuple(triggers),
        additional_candidates_examined=examined,
        recovered_evidence_ids=tuple(ev.citation.evidence_id for ev in useful),
        elapsed_ms=elapsed,
        budget_capped=budget_capped,
        reason=f"recovered={len(useful)};examined={examined}",
    )
