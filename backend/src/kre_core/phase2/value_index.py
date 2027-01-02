"""Bounded, stdlib-only deterministic column-value discovery index for structured datasets.

Maps exact and normalized cell values (categorical, codes, identifiers) to
(workspace_id, source_id, source_version, dataset_id, sheet_id, column_id).
Handles high-cardinality columns with explicit truncation flags and bounded fallback scans.
Never treats absence from a truncated index as proof that a value does not exist.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

from .structured import ColumnType, TabularDataset

__all__ = [
    "DatasetValueIndex",
    "ValueCandidate",
    "ValueDiscoveryResult",
    "normalize_lookup_value",
]

_QUERY_WORD_RE = re.compile(r"[a-z0-9][a-z0-9._&-]{1,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "what", "how", "many", "all", "are", "was", "were",
    "that", "this", "have", "has", "not", "into", "over", "under", "between", "total", "count",
    "sum", "average", "avg", "min", "max", "round", "decimals", "csv", "xlsx", "xls", "pdf",
    "dataset", "table", "sheet", "data", "file", "record", "records", "row", "rows", "in",
    "of", "to", "by", "on", "at", "is", "or", "as", "an", "be", "it", "per", "each", "which",
    "where", "give", "show", "find", "get", "value", "number", "percentage", "percent",
    "change", "difference", "across", "exactly", "both", "separately",
})
_INDEXABLE_TYPES = frozenset({
    ColumnType.STRING.value,
    ColumnType.ID_STRING.value,
    ColumnType.BOOL.value,
})


def normalize_lookup_value(text: str) -> str:
    """Normalize for matching only; original value is always preserved separately."""
    return re.sub(r"\s+", " ", text.strip().lower()).strip(".,;:!?\"'()")


def _query_terms(query: str) -> list[str]:
    norm_q = normalize_lookup_value(query)
    toks = [t.strip(".,;:!?\"'()") for t in _QUERY_WORD_RE.findall(norm_q)]
    return [t for t in toks if t not in _STOPWORDS and (t.isdigit() or len(t) >= 3)]


@dataclass(frozen=True)
class ValueCandidate:
    workspace_id: str
    source_id: str
    source_version: str
    dataset_id: str
    sheet_id: str
    column_id: str
    original_header: str
    original_value: str
    normalized_value: str
    count: int
    match_kind: str  # "exact" | "normalized" | "phrase" | "fallback_scan"

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_id": self.workspace_id,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "dataset_id": self.dataset_id,
            "sheet_id": self.sheet_id,
            "column_id": self.column_id,
            "original_header": self.original_header,
            "original_value": self.original_value,
            "normalized_value": self.normalized_value,
            "count": self.count,
            "match_kind": self.match_kind,
        }


@dataclass(frozen=True)
class ValueDiscoveryResult:
    candidates: tuple[ValueCandidate, ...]
    dataset_scores: dict[str, int]
    matched_values_by_dataset: dict[str, tuple[dict[str, Any], ...]]
    truncated_columns_seen: tuple[str, ...] = ()
    fallback_scan_used: bool = False
    elapsed_ms: float = 0.0


@dataclass
class DatasetValueIndex:
    """In-memory, JSON-serializable, bounded value-to-column/dataset index."""

    max_unique_per_col: int = 500
    max_value_len: int = 96
    max_total_entries: int = 20_000
    # norm_value -> list of posting tuples (ws, src, ver, ds, sh, col, hdr, orig, count)
    _postings: dict[str, list[tuple[str, str, str, str, str, str, str, str, int]]] = field(default_factory=dict)
    _truncated_cols: set[tuple[str, str, str, str, str]] = field(default_factory=set)
    _total_entries: int = 0
    _build_ms: float = 0.0

    @property
    def entry_count(self) -> int:
        return self._total_entries

    @property
    def truncated_column_count(self) -> int:
        return len(self._truncated_cols)

    @property
    def build_ms(self) -> float:
        return self._build_ms

    def add_dataset(self, dataset: TabularDataset) -> int:
        """Index categorical/code/id values of one dataset within strict cardinality bounds."""
        t0 = time.perf_counter()
        d = dataset.descriptor
        added = 0
        for col in d.columns:
            # Index string, id_string, bool, and non-numeric tokens from mixed columns
            # (e.g., suppression markers or embedded codes), plus low-cardinality int code columns.
            col_type = str(col.data_type)
            is_mixed = col_type == ColumnType.MIXED.value
            if col_type not in _INDEXABLE_TYPES and not is_mixed and not (
                col_type == ColumnType.INT.value and (col.distinct_count or 0) <= 120
            ):
                continue
            freq: Counter[str] = Counter()
            int_code_freq: Counter[str] = Counter()
            int_overflow = False
            overflow = False
            max_int_code_unique = min(120, self.max_unique_per_col)
            for rec in dataset.records:
                cell = rec.values.get(col.column_id) or {}
                ctype = str(cell.get("type", ColumnType.NULL.value))
                if ctype in {ColumnType.NULL.value, ColumnType.EMPTY.value, ColumnType.INVALID.value}:
                    continue
                val = cell.get("value")
                if val is None:
                    continue
                # Preserve exact leading-zero raw text when indexing IDs or numeric codes.
                raw_val = cell.get("raw")
                orig = str(raw_val if (ctype == ColumnType.ID_STRING.value and raw_val is not None) else val).strip()
                if not orig or len(orig) > self.max_value_len:
                    continue
                if is_mixed and ctype == ColumnType.INT.value:
                    if orig in int_code_freq or len(int_code_freq) < max_int_code_unique:
                        int_code_freq[orig] += 1
                    else:
                        int_overflow = True
                    continue
                if is_mixed and ctype not in _INDEXABLE_TYPES:
                    continue
                if orig in freq or len(freq) < self.max_unique_per_col:
                    freq[orig] += 1
                else:
                    overflow = True
            # Inside MIXED columns, index bounded low-cardinality integer identifiers (e.g. code "40120")
            # ONLY when string/id values are the majority of the column (code column, not numeric measurement).
            if is_mixed and int_code_freq and not int_overflow:
                str_total = sum(freq.values())
                int_total = sum(int_code_freq.values())
                if str_total > int_total:
                    for orig, cnt in int_code_freq.items():
                        if orig in freq or len(freq) < self.max_unique_per_col:
                            freq[orig] += cnt
                        else:
                            overflow = True
            elif is_mixed and int_overflow:
                overflow = True
            if overflow:
                self._truncated_cols.add((d.workspace_id, d.source_id, d.dataset_id, d.sheet_id, col.column_id))
            for orig, cnt in freq.most_common(self.max_unique_per_col):
                if self._total_entries >= self.max_total_entries:
                    self._truncated_cols.add((d.workspace_id, d.source_id, d.dataset_id, d.sheet_id, col.column_id))
                    break
                norm = normalize_lookup_value(orig)
                if not norm:
                    continue
                self._postings.setdefault(norm, []).append(
                    (d.workspace_id, d.source_id, d.source_version, d.dataset_id, d.sheet_id, col.column_id, col.original_header, orig, cnt)
                )
                self._total_entries += 1
                added += 1
        self._build_ms = round(self._build_ms + (time.perf_counter() - t0) * 1000.0, 3)
        return added

    def lookup_exact_value(
        self,
        value: str,
        *,
        workspace_id: str,
        allowed_source_ids: Sequence[str] | None = None,
    ) -> list[ValueCandidate]:
        """Return workspace-authorized exact matches preserving distinct original values."""
        norm = normalize_lookup_value(value)
        allowed = set(allowed_source_ids) if allowed_source_ids is not None else None
        out: list[ValueCandidate] = []
        for ws, sid, ver, did, sh, cid, hdr, orig, cnt in self._postings.get(norm, ()):
            if ws != workspace_id:
                continue
            if allowed is not None and sid not in allowed:
                continue
            mk = "exact" if orig.strip() == value.strip() else "normalized"
            out.append(ValueCandidate(ws, sid, ver, did, sh, cid, hdr, orig, norm, cnt, mk))
        return out

    def discover_for_query(
        self,
        query: str,
        *,
        workspace_id: str,
        allowed_source_ids: Sequence[str] | None = None,
        datasets: Sequence[TabularDataset] = (),
        max_candidates: int = 16,
        max_fallback_rows: int = 20_000,
    ) -> ValueDiscoveryResult:
        """Match query terms and multi-word phrases against indexed column values with isolation."""
        t0 = time.perf_counter()
        allowed = set(allowed_source_ids) if allowed_source_ids is not None else None
        q_norm = normalize_lookup_value(query)
        terms = _query_terms(query)
        term_set = set(terms)
        seen_keys: set[tuple[str, str, str, str, str]] = set()
        hits: list[tuple[int, ValueCandidate]] = []

        # 1. Indexed lookup: exact value/phrase containment inside normalized query.
        # Only iterate postings matching query tokens or bounded multi-word phrases.
        for norm_val, plist in self._postings.items():
            if len(norm_val) < 2 or norm_val in _STOPWORDS:
                continue
            matched_kind = ""
            score = 0
            if norm_val in term_set:
                matched_kind = "exact"
                # Codes/digits and rare multi-char identifiers carry stronger signal than common words.
                score = 4 if (any(ch.isdigit() for ch in norm_val) and any(ch.isalpha() for ch in norm_val)) else 2
            elif (
                " " in norm_val
                and len(norm_val) >= 5
                and norm_val in q_norm
                and re.search(rf"(?<![a-z0-9]){re.escape(norm_val)}(?![a-z0-9])", q_norm)
            ):
                matched_kind = "phrase"
                score = 5
            else:
                continue
            for ws, sid, ver, did, sh, cid, hdr, orig, cnt in plist:
                if ws != workspace_id:
                    continue
                if allowed is not None and sid not in allowed:
                    continue
                key = (sid, did, sh, cid, orig)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                # Prefer exact case match subtly without mutating base score across postings.
                entry_score = score + (1 if orig in query else 0)
                hits.append((entry_score, ValueCandidate(ws, sid, ver, did, sh, cid, hdr, orig, norm_val, cnt, matched_kind)))

        # 2. Bounded fallback scan on truncated columns when index misses or is incomplete.
        trunc_seen = sorted(
            f"{sid}:{sh}:{cid}"
            for ws, sid, _, sh, cid in self._truncated_cols
            if ws == workspace_id and (allowed is None or sid in allowed)
        )
        fb_used = False
        if datasets and trunc_seen and term_set:
            trunc_set = {(ws, sid, did, sh, cid) for ws, sid, did, sh, cid in self._truncated_cols if ws == workspace_id}
            for ds in datasets:
                d = ds.descriptor
                if d.workspace_id != workspace_id or (allowed is not None and d.source_id not in allowed):
                    continue
                tcols = [c for c in d.columns if (d.workspace_id, d.source_id, d.dataset_id, d.sheet_id, c.column_id) in trunc_set]
                if not tcols:
                    continue
                fb_used = True
                found_vals: Counter[tuple[str, str, str]] = Counter()
                for rec in ds.records[:max_fallback_rows]:
                    for c in tcols:
                        raw_v = (rec.values.get(c.column_id) or {}).get("value")
                        if raw_v is None:
                            continue
                        orig = str(raw_v).strip()
                        nv = normalize_lookup_value(orig)
                        if nv in term_set or (" " in nv and len(nv) >= 5 and nv in q_norm):
                            found_vals[(c.column_id, c.original_header, orig)] += 1
                for (cid, hdr, orig), cnt in found_vals.most_common(8):
                    key = (d.source_id, d.dataset_id, d.sheet_id, cid, orig)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        hits.append((4, ValueCandidate(d.workspace_id, d.source_id, d.source_version, d.dataset_id, d.sheet_id, cid, hdr, orig, normalize_lookup_value(orig), cnt, "fallback_scan")))

        hits.sort(key=lambda x: (-x[0], -len(x[1].normalized_value), x[1].source_id, x[1].column_id))
        top_cands = tuple(c for _, c in hits[:max_candidates])
        ds_scores: dict[str, int] = {}
        by_ds: dict[str, list[dict[str, Any]]] = {}
        for sc, c in hits:
            ds_scores[c.source_id] = ds_scores.get(c.source_id, 0) + sc
            if len(by_ds.get(c.source_id, ())) < 8:
                by_ds.setdefault(c.source_id, []).append({
                    "column_id": c.column_id,
                    "header": c.original_header,
                    "value": c.original_value,
                    "count": c.count,
                    "match": c.match_kind,
                })
        return ValueDiscoveryResult(
            candidates=top_cands,
            dataset_scores=ds_scores,
            matched_values_by_dataset={k: tuple(v) for k, v in by_ds.items()},
            truncated_columns_seen=tuple(trunc_seen),
            fallback_scan_used=fb_used,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_unique_per_col": self.max_unique_per_col,
            "max_value_len": self.max_value_len,
            "max_total_entries": self.max_total_entries,
            "total_entries": self._total_entries,
            "truncated_columns": [list(t) for t in sorted(self._truncated_cols)],
            "postings": {k: [list(p) for p in v] for k, v in self._postings.items()},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DatasetValueIndex":
        idx = cls(
            max_unique_per_col=int(raw.get("max_unique_per_col", 500)),
            max_value_len=int(raw.get("max_value_len", 96)),
            max_total_entries=int(raw.get("max_total_entries", 20_000)),
        )
        idx._total_entries = int(raw.get("total_entries", 0))
        idx._truncated_cols = {tuple(x) for x in raw.get("truncated_columns", ())}  # type: ignore[misc]
        idx._postings = {str(k): [tuple(p) for p in v] for k, v in (raw.get("postings") or {}).items()}  # type: ignore[misc]
        return idx
