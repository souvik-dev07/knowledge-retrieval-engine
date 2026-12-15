"""Reproducible pre-Phase-3 offline audit and Scorer v2 benchmark implementation.

Verifies frozen benchmark SHA-256, canonical page/locator validation,
duplicate-hit deduplication, multi-evidence coverage, and per-route denominators
against an existing persistent qualification directory.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from shutil import copytree
from tempfile import TemporaryDirectory
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.indexing.lexical_store import BM25LexicalIndexStore, LexicalIndexConfig
from phase2.indexing.store import DenseIndexConfig, QdrantDenseIndexStore
from phase2.pipeline import PublicationCommitStore

FROZEN_BENCHMARK_SHA256 = "cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156"
SCORER_VERSION = "2.0"


def normalize_text(text: str) -> str:
    return " ".join((text or "").lower().replace("ﬂ", "fl").replace("ﬁ", "fi").split())


def build_canonical_locator_map(pdf_artifacts_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Map (document_id, input_id) to canonical source pages and anchor IDs."""
    locator_map: dict[tuple[str, str], dict[str, Any]] = {}
    if not pdf_artifacts_dir.is_dir():
        return locator_map
    for doc_dir in sorted(pdf_artifacts_dir.iterdir()):
        chunked_path = doc_dir / "chunked.json"
        inputs_path = doc_dir / "embedding_inputs.json"
        if not chunked_path.is_file() or not inputs_path.is_file():
            continue
        doc_id = doc_dir.name
        chunked = json.loads(chunked_path.read_text(encoding="utf-8"))
        chunks_by_id = {str(c["id"]): c for c in chunked.get("chunks", [])}
        raw_blocks = chunked.get("blocks", {})
        blocks_by_id = {str(k): v for k, v in raw_blocks.items()} if isinstance(raw_blocks, dict) else {}
        emb_inputs = json.loads(inputs_path.read_text(encoding="utf-8")).get("inputs", [])
        for inp in emb_inputs:
            iid = str(inp["id"])
            src = inp.get("source", {})
            aid = str(src.get("anchor_id") or "")
            pages: set[int] = set()
            if isinstance(src.get("page"), int):
                pages.add(src["page"])
            for p in src.get("page_refs") or ():
                if isinstance(p, int):
                    pages.add(p)
            if aid in chunks_by_id:
                for p in chunks_by_id[aid].get("page_refs") or ():
                    if isinstance(p, int):
                        pages.add(p)
            if aid in blocks_by_id and isinstance(blocks_by_id[aid].get("page"), int):
                pages.add(blocks_by_id[aid]["page"])
            locator_map[(doc_id, iid)] = {"pages": sorted(pages), "anchor_id": aid}
    return locator_map


def matches_exact_evidence_v2(
    doc_id: str,
    input_id: str,
    text: str,
    target: dict[str, Any],
    locator_map: dict[tuple[str, str], dict[str, Any]],
) -> int:
    """Return target relevance grade (1 or 2) only when doc, canonical page, and anchors all match."""
    if doc_id != target["document_id"]:
        return 0
    if target.get("evidence_type") == "dataset_row":
        return 0
    if target.get("page") is not None:
        loc = locator_map.get((doc_id, input_id))
        if not loc or not loc.get("pages") or target["page"] not in loc["pages"]:
            return 0
    norm_t = normalize_text(text)
    anchors = [normalize_text(a) for a in target.get("anchors", [])]
    if anchors and all(a in norm_t for a in anchors):
        return int(target.get("grade", 2))
    return 0


def _dcg(rels: list[int], k: int) -> float:
    return sum((2**r - 1) / math.log2(idx + 2) for idx, r in enumerate(rels[:k]) if r > 0)


def score_ranked_items(
    items: list[tuple[str, str, str, float]],
    targets: list[dict[str, Any]],
    locator_map: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Score ranked (doc_id, input_id, text, score) items with duplicate-hit deduplication."""
    matched_all: set[int] = set()
    matched_by_k: dict[int, set[int]] = {1: set(), 3: set(), 5: set(), 10: set()}
    doc_by_k: dict[int, set[str]] = {1: set(), 3: set(), 5: set(), 10: set()}
    expected_docs = {t["document_id"] for t in targets}
    grades_raw: list[int] = []
    grades_dedup: list[int] = []
    first_ev: int | None = None
    first_doc: int | None = None

    for rank_idx, (doc_id, iid, text, _sc) in enumerate(items[:10], start=1):
        if doc_id in expected_docs:
            if first_doc is None:
                first_doc = rank_idx
            for k in (1, 3, 5, 10):
                if rank_idx <= k:
                    doc_by_k[k].add(doc_id)
        best_raw, best_dedup = 0, 0
        for t_idx, target in enumerate(targets):
            grade = matches_exact_evidence_v2(doc_id, iid, text, target, locator_map)
            if grade > 0:
                best_raw = max(best_raw, grade)
                if t_idx not in matched_all:
                    best_dedup = max(best_dedup, grade)
                    matched_all.add(t_idx)
                for k in (1, 3, 5, 10):
                    if rank_idx <= k:
                        matched_by_k[k].add(t_idx)
        grades_raw.append(best_raw)
        grades_dedup.append(best_dedup)
        if best_raw > 0 and first_ev is None:
            first_ev = rank_idx

    total_t = len(targets)
    ideal = sorted([int(t.get("grade", 2)) for t in targets], reverse=True)
    return {
        "ev_recall": {k: (len(matched_by_k[k]) / total_t if total_t else 0.0) for k in (1, 3, 5, 10)},
        "doc_recall": {k: (len(doc_by_k[k]) / len(expected_docs) if expected_docs else 0.0) for k in (1, 3, 5, 10)},
        "ev_precision": {k: sum(1 for g in grades_raw[:k] if g > 0) / k for k in (1, 3, 5, 10)},
        "ev_mrr": round((1.0 / first_ev) if first_ev else 0.0, 4),
        "doc_mrr": round((1.0 / first_doc) if first_doc else 0.0, 4),
        "ev_ndcg": {
            k: round(min(1.0, (_dcg(grades_dedup, k) / _dcg(ideal, k))) if _dcg(ideal, k) > 0 else 0.0, 4)
            for k in (1, 3, 5, 10)
        },
        "first_ev_rank": first_ev,
    }


def aggregate_metrics(subset: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    n = len(subset)
    if n == 0:
        return {"count": 0}
    return {
        "count": n,
        "ev_recall_at_1": round(sum(r[mode]["ev_recall"][1] for r in subset) / n, 4),
        "ev_recall_at_3": round(sum(r[mode]["ev_recall"][3] for r in subset) / n, 4),
        "ev_recall_at_5": round(sum(r[mode]["ev_recall"][5] for r in subset) / n, 4),
        "ev_recall_at_10": round(sum(r[mode]["ev_recall"][10] for r in subset) / n, 4),
        "ev_mrr": round(sum(r[mode]["ev_mrr"] for r in subset) / n, 4),
        "ev_ndcg_at_10": round(sum(r[mode]["ev_ndcg"][10] for r in subset) / n, 4),
        "doc_recall_at_1": round(sum(r[mode]["doc_recall"][1] for r in subset) / n, 4),
    }


def _ranked_items(hits, documents):
    return [(documents[h.document], str(h.input_id), h.text or "", h.score) for h in hits]


def _hybrid(bm25, dense):
    scores = {}
    items = {}
    for ranked in (bm25, dense):
        for rank, item in enumerate(ranked, 1):
            key = item[:2]
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
            items.setdefault(key, item)
    return [(*items[key][:3], score) for key, score in
            sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:10]]


def _structured_match(provider, pointer, target):
    if not pointer.dataset_id or not pointer.dataset_artifact_id:
        return False
    rows = provider.stream_records(
        pointer.workspace_id, pointer.dataset_id,
        expected_source_version=pointer.source_version, expected_artifact_id=pointer.dataset_artifact_id,
    )
    try:
        for index, row in enumerate(rows, 1):
            if index == target["row"]:
                values = {normalize_text(str(cell.value)) for cell in row.cells if cell.value is not None}
                return all(normalize_text(anchor) in values for anchor in target["anchors"])
    finally:
        rows.close()
    return False


def replay(qual_dir: Path, workspace_id: str) -> dict[str, Any]:
    raw = (qual_dir / "benchmark_cases.json").read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != FROZEN_BENCHMARK_SHA256:
        raise ValueError(f"Benchmark SHA-256 mismatch: expected {FROZEN_BENCHMARK_SHA256}, got {actual_sha}")
    cases = json.loads(raw)["cases"]
    store = qual_dir / "store"
    vectors = json.loads((store / "query_vectors.json").read_bytes())
    if set(vectors) != {case["case_id"] for case in cases}:
        raise ValueError("Saved query vectors must cover exactly the frozen case IDs")
    locators = build_canonical_locator_map(qual_dir / "artifacts/pdfs")

    # SQLite and local Qdrant may open writable sidecars even for read workloads.
    with TemporaryDirectory(prefix="kre-scorer-v2-") as scratch:
        work = Path(scratch) / "store"
        copytree(store, work)
        with (closing(PublicationCommitStore(work / "commits.sqlite")) as commits,
              closing(QdrantDenseIndexStore(path=work / "qdrant")) as dense,
              closing(DatasetRegistry(work / "datasets.sqlite")) as registry):
            bm25 = BM25LexicalIndexStore(path=work / "bm25")
            provider = JsonlDatasetProvider(registry)
            pointers = commits.list_active_pointers(workspace_id)
            documents = {p.search_key: p.document_id for p in pointers}
            by_doc = {p.document_id: p for p in pointers}
            bm25_generations = {p.search_key: p.bm25_generation for p in pointers if p.bm25_generation}
            dense_generations = [p.dense_generation for p in pointers if p.dense_generation]
            if not pointers or not bm25_generations or not dense_generations or not locators:
                raise ValueError("Saved committed indexes or canonical locators are missing")
            lex_cfg, dense_cfg = LexicalIndexConfig(), DenseIndexConfig()
            reports = []
            for case in cases:
                cid, query, targets = case["case_id"], case["query"], case["expected_targets"]
                lexical = _ranked_items(bm25.search(
                    lex_cfg, workspace_id, query, limit=10, generation_by_document=bm25_generations,
                ), documents)
                semantic = _ranked_items(dense.search(
                    dense_cfg, workspace_id, vectors[cid], limit=10, allowed_generations=dense_generations,
                ), documents)
                routes = {"bm25": lexical, "dense": semantic, "hybrid": _hybrid(lexical, semantic)}
                row = {"case_id": cid, "category": case["category"], "unanswerable": case["unanswerable"]}
                if case["unanswerable"]:
                    row["candidate_counts"] = {key: len(items) for key, items in routes.items()}
                else:
                    row.update({key: score_ranked_items(items, targets, locators) for key, items in routes.items()})
                    exact = [t for t in targets if t["evidence_type"] == "dataset_row"]
                    if exact:
                        row["structured_exact"] = all(_structured_match(provider, by_doc[t["document_id"]], t)
                                                      for t in exact)
                reports.append(row)

    answerable = [r for r in reports if not r["unanswerable"]]
    indexed = [r for r in answerable if "structured_exact" not in r]
    structured = [r for r in answerable if "structured_exact" in r]
    pdf = [r for r in indexed if r["category"] in {"narrative_paraphrase", "exact_table_value", "formula", "figure"}]
    schema = [r for r in indexed if r["category"] == "csv_schema_or_row"]
    slices = {"pdf_only_40": pdf, "index_eligible_54": indexed, "csv_schema_6": schema, "all_60_answerable": answerable}
    return {
        "scorer_version": SCORER_VERSION, "benchmark_cases_sha256": actual_sha,
        **{name: {mode: aggregate_metrics(rows, mode) for mode in ("bm25", "dense", "hybrid")}
           for name, rows in slices.items()},
        "structured_exact": {"count": len(structured), "matched": sum(r["structured_exact"] for r in structured)},
        "per_case": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qual-dir", type=Path, default=Path.home() / "kre-pre-phase3-qual-ccea806")
    parser.add_argument("--workspace", default="pre-phase3-qual-ccea806")
    args = parser.parse_args()
    try:
        result = replay(args.qual_dir.resolve(), args.workspace)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Scorer replay failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
