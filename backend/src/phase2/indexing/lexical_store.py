"""Generation-isolated BM25Plus lexical index store with process-local concurrency safety."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from threading import Lock, RLock

from rank_bm25 import BM25Plus

from phase2.embedding.persistence import atomic_write_json
from phase2.indexing.lexical_contracts import (
    LexicalIndexConfig,
    LexicalIndexRecord,
    LexicalSearchHit,
)
from phase2.indexing.lexical_tokenizer import tokenize_lexical


def _record_from_dict(raw: dict) -> LexicalIndexRecord:
    return LexicalIndexRecord(
        doc_key=str(raw["doc_key"]),
        workspace_id=str(raw["workspace_id"]),
        document=str(raw["document"]),
        input_id=str(raw["input_id"]),
        evidence_type=str(raw["evidence_type"]),
        admission_tier=str(raw["admission_tier"]),
        original_content_sha256=str(raw["original_content_sha256"]),
        payload_sha256=str(raw["payload_sha256"]),
        sanitized=bool(raw.get("sanitized", False)),
        source_version=str(raw["source_version"]),
        published_version=str(raw["published_version"]),
        heading_path=tuple(str(h) for h in (raw.get("heading_path") or ())),
        page_refs=tuple(int(p) for p in (raw.get("page_refs") or ())),
        text=str(raw["text"]),
        searchable_text=str(raw["searchable_text"]),
        index_generation=str(raw.get("index_generation", "")),
    )


class BM25LexicalIndexStore:
    """BM25Plus lexical store with atomic generation switching (process-local thread safety)."""

    def __init__(self, *, path: Path | str | None = None) -> None:
        self._base_dir: Path | None = Path(path) if path is not None else None
        self._registry_path: Path | None = None
        if self._base_dir is not None:
            self._base_dir.mkdir(parents=True, exist_ok=True)
            (self._base_dir / "generations").mkdir(parents=True, exist_ok=True)
            self._registry_path = self._base_dir / "active_lexical_generations.json"

        self._lock = RLock()
        self._doc_locks: dict[tuple[str, str], RLock] = {}
        self._active_generations: dict[tuple[str, str], str] = {}
        # (workspace_id, document, generation) -> (records, tokenized_docs)
        self._staged: dict[tuple[str, str, str], tuple[list[LexicalIndexRecord], list[list[str]]]] = {}
        # workspace_id -> (cfg_key, BM25Plus, records, token_sets)
        self._bm25_cache: dict[str, tuple[tuple[str, float, float, float], BM25Plus | None, list[LexicalIndexRecord], list[frozenset[str]]]] = {}
        # (workspace_id, sorted_gen_pairs, cfg_key) -> (BM25Plus, records, token_sets)
        self._gen_bm25_cache: dict[
            tuple[str, tuple[tuple[str, str], ...], tuple[str, float, float, float]],
            tuple[BM25Plus, list[LexicalIndexRecord], list[frozenset[str]]],
        ] = {}

        if self._registry_path is not None and self._registry_path.is_file():
            raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
            for row in raw.get("active_generations", []):
                ws, doc, gen = str(row["workspace_id"]), str(row["document"]), str(row["generation"])
                gen_file = self._gen_path(ws, doc, gen)
                if gen_file is not None and gen_file.is_file():
                    payload = json.loads(gen_file.read_text(encoding="utf-8"))
                    recs = [_record_from_dict(r) for r in payload.get("records", [])]
                    toks = [list(t) for t in payload.get("tokens", [])]
                    self._staged[(ws, doc, gen)] = (recs, toks)
                    self._active_generations[(ws, doc)] = gen

    def _gen_path(self, workspace_id: str, document: str, generation_id: str) -> Path | None:
        if self._base_dir is None:
            return None
        safe_ws = workspace_id.replace("/", "_")
        safe_doc = document.replace("/", "_")
        return self._base_dir / "generations" / f"{safe_ws}__{safe_doc}__{generation_id}.json"

    def document_lock(self, workspace_id: str, document: str) -> RLock:
        with self._lock:
            key = (workspace_id, document)
            if key not in self._doc_locks:
                self._doc_locks[key] = RLock()
            return self._doc_locks[key]

    def _save_registry(self) -> None:
        if self._registry_path is None:
            return
        rows = [
            {"workspace_id": ws, "document": doc, "generation": gen}
            for (ws, doc), gen in sorted(self._active_generations.items())
        ]
        atomic_write_json(self._registry_path, {"schema_version": "1.0", "active_generations": rows})

    def get_active_generation(self, workspace_id: str, document: str) -> str | None:
        with self._lock:
            return self._active_generations.get((workspace_id, document))

    def stage_generation(
        self,
        workspace_id: str,
        document: str,
        generation_id: str,
        records: list[LexicalIndexRecord],
    ) -> None:
        """Stage a new generation without making it visible to readers."""
        tokenized = [tokenize_lexical(r.searchable_text) for r in records]
        gen_path = self._gen_path(workspace_id, document, generation_id)
        if gen_path is not None:
            atomic_write_json(gen_path, {
                "workspace_id": workspace_id,
                "document": document,
                "generation": generation_id,
                "records": [asdict(r) for r in records],
                "tokens": tokenized,
            })
        with self._lock:
            self._staged[(workspace_id, document, generation_id)] = (list(records), tokenized)

    def activate_generation(self, workspace_id: str, document: str, generation_id: str) -> None:
        """Atomically flip the active generation for (workspace_id, document)."""
        with self._lock:
            if (workspace_id, document, generation_id) not in self._staged:
                raise ValueError(f"Cannot activate un-staged generation {generation_id}")
            self._active_generations[(workspace_id, document)] = generation_id
            self._save_registry()
            self._bm25_cache.pop(workspace_id, None)

    def delete_stale_generations(
        self,
        workspace_id: str,
        document: str,
        keep_generation_id: str,
        *,
        protected_generations: set[str] | frozenset[str] = frozenset(),
        claim_generation: Callable[[str], bool] | None = None,
        release_generation: Callable[[str], None] | None = None,
    ) -> int:
        """Remove unreachable superseded generations for (workspace_id, document)."""
        keep = {keep_generation_id, *protected_generations}
        with self._lock:
            stale_keys = [
                k for k in list(self._staged)
                if k[0] == workspace_id and k[1] == document and k[2] not in keep
            ]
            deleted = 0
            for k in stale_keys:
                gen = k[2]
                if claim_generation is not None and not claim_generation(gen):
                    continue
                try:
                    self._staged.pop(k, None)
                    gp = self._gen_path(*k)
                    if gp is not None:
                        gp.unlink(missing_ok=True)
                    deleted += 1
                finally:
                    if release_generation is not None:
                        release_generation(gen)
            return deleted

    def deactivate_and_delete(self, workspace_id: str, document: str) -> int:
        """Atomically deactivate (workspace_id, document) and remove all its generations."""
        with self._lock:
            self._active_generations.pop((workspace_id, document), None)
            self._save_registry()
            self._bm25_cache.pop(workspace_id, None)
            keys = [k for k in list(self._staged) if k[0] == workspace_id and k[1] == document]
            removed = 0
            for k in keys:
                recs, _ = self._staged.pop(k)
                removed += len(recs)
                gp = self._gen_path(*k)
                if gp is not None:
                    gp.unlink(missing_ok=True)
            return removed

    def list_generation_records(
        self,
        workspace_id: str,
        document: str,
        generation_id: str,
    ) -> list[LexicalIndexRecord]:
        with self._lock:
            recs, _ = self._staged.get((workspace_id, document, generation_id), ([], []))
            return list(recs)

    def delete_generation(self, workspace_id: str, document: str, generation_id: str) -> int:
        """Delete a single staged/abandoned generation without affecting active generations."""
        with self._lock:
            removed = self._staged.pop((workspace_id, document, generation_id), None)
            if self._base_dir is not None:
                p = self._gen_path(workspace_id, document, generation_id)
                if p is not None:
                    p.unlink(missing_ok=True)
            return len(removed[0]) if removed else 0

    def list_active_records(self, workspace_id: str, *, document: str | None = None) -> list[LexicalIndexRecord]:
        with self._lock:
            out: list[LexicalIndexRecord] = []
            for (ws, doc), gen in sorted(self._active_generations.items()):
                if ws != workspace_id:
                    continue
                if document is not None and doc != document:
                    continue
                recs, _ = self._staged.get((ws, doc, gen), ([], []))
                out.extend(recs)
            return out

    def _get_or_build_bm25(
        self,
        workspace_id: str,
        config: LexicalIndexConfig,
    ) -> tuple[BM25Plus | None, list[LexicalIndexRecord], list[frozenset[str]]]:
        cfg_key = (config.index_name, config.k1, config.b, config.delta)
        with self._lock:
            cached = self._bm25_cache.get(workspace_id)
            if cached is not None and cached[0] == cfg_key:
                return cached[1], cached[2], cached[3]

            all_recs: list[LexicalIndexRecord] = []
            all_toks: list[list[str]] = []
            for (ws, doc), gen in sorted(self._active_generations.items()):
                if ws != workspace_id:
                    continue
                recs, toks = self._staged.get((ws, doc, gen), ([], []))
                all_recs.extend(recs)
                all_toks.extend(toks)

            if not all_recs:
                self._bm25_cache[workspace_id] = (cfg_key, None, [], [])
                return None, [], []

            bm25 = BM25Plus(all_toks, k1=config.k1, b=config.b, delta=config.delta)
            tok_sets = [frozenset(t) for t in all_toks]
            self._bm25_cache[workspace_id] = (cfg_key, bm25, all_recs, tok_sets)
            return bm25, all_recs, tok_sets

    def search(
        self,
        config: LexicalIndexConfig,
        workspace_id: str,
        query: str,
        *,
        limit: int = 10,
        document: str | None = None,
        evidence_type: str | None = None,
        generation_by_document: dict[str, str] | None = None,
        allowed_input_ids: frozenset[str] | None = None,
    ) -> list[LexicalSearchHit]:
        """Run deterministic workspace-isolated BM25Plus search over active or committed generations."""
        if not workspace_id:
            raise ValueError("workspace_id is required for lexical search")
        q_tokens = tokenize_lexical(query)
        if not q_tokens:
            return []
        q_unique = list(dict.fromkeys(q_tokens))

        if generation_by_document is not None:
            gen_key = tuple(sorted(generation_by_document.items()))
            cfg_key = (config.index_name, config.k1, config.b, config.delta)
            cache_id = (workspace_id, gen_key, cfg_key)
            with self._lock:
                cached_gen = self._gen_bm25_cache.get(cache_id)
                if cached_gen is not None:
                    bm25, records, tok_sets = cached_gen
                else:
                    records = []
                    toks_list: list[list[str]] = []
                    for doc, gen in gen_key:
                        recs, toks = self._staged.get((workspace_id, doc, gen), ([], []))
                        records.extend(recs)
                        toks_list.extend(toks)
                    if not records:
                        return []
                    bm25 = BM25Plus(toks_list, k1=config.k1, b=config.b, delta=config.delta)
                    tok_sets = [frozenset(t) for t in toks_list]
                    self._gen_bm25_cache[cache_id] = (bm25, records, tok_sets)
        else:
            bm25, records, tok_sets = self._get_or_build_bm25(workspace_id, config)
            if bm25 is None or not records:
                return []

        scores = bm25.get_scores(q_unique)
        scored: list[tuple[float, str, str, LexicalIndexRecord, tuple[str, ...]]] = []
        for idx, rec in enumerate(records):
            if allowed_input_ids is not None and rec.input_id not in allowed_input_ids:
                continue
            if document is not None and rec.document != document:
                continue
            if evidence_type is not None and rec.evidence_type != evidence_type:
                continue
            matched = tuple(t for t in q_unique if t in tok_sets[idx])
            if not matched:
                continue
            score = float(scores[idx])
            if score <= 0.0:
                continue
            scored.append((score, rec.document, rec.input_id, rec, matched))

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [
            LexicalSearchHit(
                doc_key=rec.doc_key,
                score=score,
                workspace_id=rec.workspace_id,
                document=rec.document,
                input_id=rec.input_id,
                evidence_type=rec.evidence_type,
                source_version=rec.source_version,
                published_version=rec.published_version,
                original_content_sha256=rec.original_content_sha256,
                payload_sha256=rec.payload_sha256,
                heading_path=rec.heading_path,
                page_refs=rec.page_refs,
                text=rec.text,
                matched_terms=matched,
                index_generation=rec.index_generation,
            )
            for score, _doc, _iid, rec, matched in scored[: max(1, limit)]
        ]
