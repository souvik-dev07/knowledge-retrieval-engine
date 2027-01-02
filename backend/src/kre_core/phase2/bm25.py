"""Deterministic workspace- and generation-isolated Okapi BM25 lexical index stored as local JSON."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .contracts import EvidenceChunk, TrustLevel
from .local_store import atomic_write_json, read_json

__all__ = [
    "BM25Hit",
    "BM25IndexStore",
    "tokenize_lexical",
]

# Keep identifiers, equation tags, model names, decimals, ampersand acronyms (R&D), and hyphenated terms intact.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._\-&][a-z0-9]+)*", re.IGNORECASE)
_BIG_O_RE = re.compile(r"\bO\s*\(\s*([A-Za-z0-9^_+\-*/ ]{1,24})\s*\)")
# PDF superscript footnote digits glued onto ordinary prose words (e.g. "size5" -> also "size").
# Leaves version/model/column identifiers untouched (v1, f1, l2, c001, h01, gpt4, d1).
_FOOTNOTE_SUFFIX_RE = re.compile(r"^([a-z]{4,})[1-9]$")


def _lexical_variants(term: str) -> list[tuple[str, float]]:
    """Return exact term (1.0) plus light English singular/plural variants (0.85)."""
    out: list[tuple[str, float]] = [(term, 1.0)]
    if not term.isalpha() or len(term) < 4:
        return out
    seen = {term}
    candidates: list[str] = []
    if term.endswith("ies") and len(term) >= 5:
        candidates.append(term[:-3] + "y")
    elif term.endswith("y") and len(term) >= 4 and term[-2] not in "aeiou":
        candidates.append(term[:-1] + "ies")
    if term.endswith("s") and not term.endswith("ss") and len(term) >= 4:
        candidates.append(term[:-1])
    elif not term.endswith("s") and len(term) >= 4:
        candidates.append(term + "s")
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            out.append((cand, 0.85))
    return out


def tokenize_lexical(text: str) -> list[str]:
    """Deterministic lowercase tokenizer preserving technical identifiers, acronyms, Big-O, and numbers."""
    raw_toks = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    out: list[str] = []
    for tok in raw_toks:
        out.append(tok)
        m_fn = _FOOTNOTE_SUFFIX_RE.fullmatch(tok)
        if m_fn:
            out.append(m_fn.group(1))
    for m in _BIG_O_RE.finditer(text):
        inner = re.sub(r"\s+", "", m.group(1)).lower()
        if inner:
            out.append(f"o({inner})")
    return out


@dataclass(frozen=True)
class BM25Hit:
    chunk_id: str
    workspace_id: str
    source_id: str
    source_version: str
    generation: str
    score: float
    trust_level: TrustLevel
    kind: str


class BM25IndexStore:
    """Zero-dependency Okapi BM25 index persisted per (workspace_id, generation) as atomic JSON.

    Layout: <store_dir>/workspaces/<workspace_id>/generations/<generation>/bm25_index.json
    """

    def __init__(self, store_dir: Path, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.store_dir = store_dir
        self.k1 = k1
        self.b = b
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _index_path(self, workspace_id: str, generation: str) -> Path:
        return self.store_dir / "workspaces" / workspace_id / "generations" / generation / "bm25_index.json"

    def _load(self, workspace_id: str, generation: str) -> dict[str, Any]:
        key = (workspace_id, generation)
        if key not in self._cache:
            path = self._index_path(workspace_id, generation)
            if not path.is_file():
                return {"docs": {}, "postings": {}}
            self._cache[key] = read_json(path, {"docs": {}, "postings": {}})
        return self._cache[key]

    def _save(self, workspace_id: str, generation: str, data: dict[str, Any]) -> None:
        atomic_write_json(self._index_path(workspace_id, generation), data)
        self._cache[(workspace_id, generation)] = data

    def invalidate_cache(self, workspace_id: str | None = None, generation: str | None = None) -> None:
        if workspace_id is None:
            self._cache.clear()
        elif generation is None:
            for k in [k for k in self._cache if k[0] == workspace_id]:
                self._cache.pop(k, None)
        else:
            self._cache.pop((workspace_id, generation), None)

    def _remove_source_entries(self, data: dict[str, Any], source_id: str) -> None:
        docs: dict[str, Any] = data.get("docs", {})
        postings: dict[str, list[list[Any]]] = data.get("postings", {})
        dead_cids = {cid for cid, meta in docs.items() if meta.get("source_id") == source_id}
        if not dead_cids:
            return
        for cid in dead_cids:
            docs.pop(cid, None)
        empty_terms: list[str] = []
        for term, plist in postings.items():
            filtered = [p for p in plist if p[0] not in dead_cids]
            if filtered:
                postings[term] = filtered
            else:
                empty_terms.append(term)
        for term in empty_terms:
            postings.pop(term, None)

    def index_chunks(
        self,
        *,
        workspace_id: str,
        generation: str,
        chunks: Sequence[EvidenceChunk],
        replace_source_id: str | None = None,
    ) -> int:
        """Write eligible non-rejected chunks into a specific workspace generation atomically."""
        eligible = [c for c in chunks if c.trust_level is not TrustLevel.REJECTED]
        for c in eligible:
            if c.workspace_id != workspace_id:
                raise ValueError(
                    f"Cross-workspace chunk rejected: chunk.workspace_id={c.workspace_id!r} != {workspace_id!r}"
                )

        data = self._load(workspace_id, generation)
        if replace_source_id is not None:
            self._remove_source_entries(data, replace_source_id)

        docs: dict[str, Any] = data.setdefault("docs", {})
        postings: dict[str, list[list[Any]]] = data.setdefault("postings", {})
        written = 0
        for chunk in eligible:
            tokens = tokenize_lexical(chunk.contextual_text)
            if not tokens:
                continue
            counts = Counter(tokens)
            # Clear prior postings for this chunk_id if re-written inside same generation.
            if chunk.chunk_id in docs:
                for term in list(postings.keys()):
                    filtered = [p for p in postings[term] if p[0] != chunk.chunk_id]
                    if filtered:
                        postings[term] = filtered
                    else:
                        postings.pop(term, None)
            docs[chunk.chunk_id] = {
                "source_id": chunk.source_id,
                "source_version": chunk.source_version,
                "kind": str(chunk.kind),
                "trust_level": str(chunk.trust_level),
                "doc_len": len(tokens),
            }
            for term, tf in counts.items():
                postings.setdefault(term, []).append([chunk.chunk_id, int(tf)])
            written += 1

        self._save(workspace_id, generation, data)
        return written

    def copy_generation(
        self,
        *,
        workspace_id: str,
        src_generation: str,
        dst_generation: str,
        exclude_source_id: str | None = None,
    ) -> int:
        """Clone existing docs/postings into a new staged generation for atomic swap."""
        src_data = self._load(workspace_id, src_generation)
        docs = dict(src_data.get("docs", {}))
        postings = {t: [list(p) for p in plist] for t, plist in src_data.get("postings", {}).items()}
        cloned: dict[str, Any] = {"docs": docs, "postings": postings}
        if exclude_source_id is not None:
            self._remove_source_entries(cloned, exclude_source_id)
        self._save(workspace_id, dst_generation, cloned)
        return len(cloned["docs"])

    def delete_generation(self, *, workspace_id: str, generation: str) -> None:
        path = self._index_path(workspace_id, generation)
        path.unlink(missing_ok=True)
        self._cache.pop((workspace_id, generation), None)

    def count_docs(self, *, workspace_id: str, generation: str) -> int:
        return len(self._load(workspace_id, generation).get("docs", {}))

    def search(
        self,
        *,
        workspace_id: str,
        generation: str,
        query: str,
        top_k: int = 10,
        source_ids: Sequence[str] | None = None,
        include_uncertain: bool = True,
    ) -> list[BM25Hit]:
        """Search a single pinned workspace generation with strict workspace isolation."""
        query_terms = list(dict.fromkeys(tokenize_lexical(query)))
        if not query_terms or top_k <= 0:
            return []

        data = self._load(workspace_id, generation)
        docs: dict[str, Any] = data.get("docs", {})
        postings: dict[str, list[list[Any]]] = data.get("postings", {})
        n_docs = len(docs)
        if n_docs == 0:
            return []
        avg_dl = sum(float(m["doc_len"]) for m in docs.values()) / n_docs
        if avg_dl <= 0.0:
            return []

        allowed_sources = set(source_ids) if source_ids is not None else None
        scores: dict[str, float] = {}
        for term in query_terms:
            # Query-time morphological variants keep existing persisted BM25 snapshots compatible.
            for qterm, weight in _lexical_variants(term):
                plist = postings.get(qterm, [])
                df = len(plist)
                if df == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) * weight
                for entry in plist:
                    cid, tf_raw = str(entry[0]), float(entry[1])
                    meta = docs.get(cid)
                    if meta is None:
                        continue
                    if allowed_sources is not None and meta["source_id"] not in allowed_sources:
                        continue
                    trust = TrustLevel(meta["trust_level"])
                    if trust is TrustLevel.REJECTED:
                        continue
                    if not include_uncertain and trust is TrustLevel.UNCERTAIN:
                        continue
                    dl = float(meta["doc_len"])
                    denom = tf_raw + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                    scores[cid] = scores.get(cid, 0.0) + idf * ((tf_raw * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            BM25Hit(
                chunk_id=cid,
                workspace_id=workspace_id,
                source_id=str(docs[cid]["source_id"]),
                source_version=str(docs[cid]["source_version"]),
                generation=generation,
                score=round(score, 6),
                trust_level=TrustLevel(docs[cid]["trust_level"]),
                kind=str(docs[cid]["kind"]),
            )
            for cid, score in ranked
        ]
