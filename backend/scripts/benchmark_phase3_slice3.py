"""Offline Slice 3 benchmark comparing bm25, dense, hybrid_rrf, and adaptive over saved vectors."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from aws.payroll import Usage
from qualify_pre_phase3_evidence import FROZEN_BENCHMARK_SHA256, normalize_text
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.embedding.batch import embed_document
from phase2.embedding.cache import EmbeddingCache, EmbeddingCacheEntry, embedding_cache_key
from phase2.embedding.sanitization import sanitize_admitted_record
from phase2.embedding.titan import TITAN_V2_DIMENSIONS, TITAN_V2_MODEL_ID
from phase2.indexing.contracts import DenseIndexConfig
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.store import QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase2.pipeline.service import _OfflineCacheOnlyClient
from phase3.contracts import RetrievalRoute, Slice3QueryRequest
from phase3.embedding_seam import SavedVectorQueryEmbedder
from phase3.hydration import verify_canonical_passage
from phase3.slice3_retrieval import Slice3Retriever
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext

SAVED_WORKSPACE = "pre-phase3-qual-ccea806"
WORKSPACE = "ws_slice3_bench"
ROUTES: tuple[RetrievalRoute, ...] = ("bm25", "dense", "hybrid_rrf", "adaptive")


def _matches(target, document_id, kind, page, text) -> bool:
    return (
        page is not None
        and page == target["page"]
        and document_id == target["document_id"]
        and kind == target["evidence_type"]
        and bool(target["anchors"])
        and all(normalize_text(anchor) in normalize_text(text) for anchor in target["anchors"])
    )


def _canonical_match(target, evidence) -> bool:
    for candidate in evidence:
        on_page = [part.text for part in candidate.passages if part.citation.page == target["page"]]
        if _matches(target, candidate.document_id, candidate.evidence_type, target["page"], "\n".join(on_page)):
            return True
    return False


def _candidate_mrr(targets, candidate_hits, records) -> float:
    if not targets:
        return 0.0
    reciprocals = []
    for target in targets:
        rr = 0.0
        for rank, hit in enumerate(candidate_hits, 1):
            rec = records.get((hit.document_id, hit.input_id))
            if rec is not None and any(
                _matches(target, hit.document_id, rec.evidence_type, page, rec.text)
                for page in (rec.page_refs or (None,))
            ):
                rr = 1.0 / rank
                break
        reciprocals.append(rr)
    return sum(reciprocals) / len(reciprocals)


def _canonical_mrr(targets, evidence) -> float:
    if not targets:
        return 0.0
    reciprocals = []
    for target in targets:
        rr = 0.0
        for rank, candidate in enumerate(evidence, 1):
            on_page = [part.text for part in candidate.passages if part.citation.page == target["page"]]
            if _matches(target, candidate.document_id, candidate.evidence_type, target["page"], "\n".join(on_page)):
                rr = 1.0 / rank
                break
        reciprocals.append(rr)
    return sum(reciprocals) / len(reciprocals)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _unsupported_claims(result, canonical) -> int:
    claims = {
        f"{ev.document_id}:{ev.evidence_id}"
        for ev in result.claim_evidence
        if ev.passages and all(verify_canonical_passage(part, canonical) for part in ev.passages)
    }
    requirements = {req.id: req for req in result.plan.requirements}
    supported = [cov for cov in result.coverage if cov.status == "supported"]
    invalid_coverage = sum(
        (
            not cov.evidence_ids
            or not set(cov.evidence_ids) <= claims
            or requirements[cov.requirement_id].planning_reason is not None
        )
        for cov in supported
    )
    supported_ids = {cov.requirement_id for cov in supported}
    unattached = sum(ev.requirement_id not in supported_ids for ev in result.claim_evidence)
    return invalid_coverage + unattached


def _summarize(rows: list[dict]) -> dict:
    targets = sum(len(r["canonical_target_matches"]) for r in rows)
    eligible = sum(sum(r["eligible_targets"]) for r in rows)
    eligible_rows = [r for r in rows if any(r["eligible_targets"])]

    def recall(key: str) -> dict:
        matched = sum(sum(r[key]) for r in rows)
        return {
            "matched": matched,
            "all_target_recall": round(matched / targets, 4) if targets else None,
            "pdf_target_recall": round(matched / eligible, 4) if eligible else None,
        }

    elapsed = [r["elapsed_ms"] for r in rows]
    bm25_times = [r["bm25_ms"] for r in rows]
    dense_times = [r["dense_ms"] for r in rows]
    ctx_bytes = [r["context_bytes"] for r in rows]
    return {
        "cases": len(rows),
        "frozen_targets": targets,
        "eligible_pdf_targets": eligible,
        "candidate_evidence": recall("candidate_target_matches"),
        "canonical_evidence": recall("canonical_target_matches"),
        "claim_evidence": recall("claim_target_matches"),
        "candidate_mrr_eligible": round(
            sum(r["candidate_mrr"] for r in eligible_rows) / len(eligible_rows), 4
        ) if eligible_rows else 0.0,
        "canonical_mrr_eligible": round(
            sum(r["canonical_mrr"] for r in eligible_rows) / len(eligible_rows), 4
        ) if eligible_rows else 0.0,
        "unsupported_claims": sum(r["unsupported_claims"] for r in rows),
        "oracle_false_abstentions": sum(r["oracle_false_abstention"] for r in rows),
        "mean_context_bytes": round(sum(ctx_bytes) / len(ctx_bytes), 1) if ctx_bytes else 0.0,
        "max_context_bytes": max(ctx_bytes) if ctx_bytes else 0,
        "p50_ms": _percentile(elapsed, 50),
        "p95_ms": _percentile(elapsed, 95),
        "p50_bm25_ms": _percentile(bm25_times, 50),
        "p50_dense_ms": _percentile(dense_times, 50),
        "embedding_attempts": sum(r["embedding_attempts"] for r in rows),
        "provider_calls": sum(r["provider_calls"] for r in rows),
        "lexical_fallbacks": sum(1 for r in rows if r["lexical_fallback_used"]),
        "route_counts": {
            rt: sum(1 for r in rows for used in r["effective_routes"].values() if used == rt)
            for rt in ("bm25", "dense", "hybrid_rrf", "dataset_discovery_only")
        },
    }


def _load_saved_vectors_by_input(archive: Path, pointers) -> dict[tuple[str, str], list[float]]:
    saved_qdrant = QdrantDenseIndexStore(path=archive / "store/qdrant")
    by_gen = {p.dense_generation: p.search_key for p in pointers if p.dense_generation}
    vectors: dict[tuple[str, str], list[float]] = {}
    points, _ = saved_qdrant.client.scroll(
        collection_name=DenseIndexConfig().collection_name,
        with_payload=True,
        with_vectors=True,
        limit=10000,
    )
    for pt in points:
        payload = pt.payload or {}
        gen = str(payload.get("index_generation", ""))
        if gen in by_gen:
            vectors[(str(payload["document"]), str(payload["input_id"]))] = list(pt.vector)
    return vectors


def benchmark(archive: Path) -> dict:
    raw = (archive / "benchmark_cases.json").read_bytes()
    if sha256(raw).hexdigest() != FROZEN_BENCHMARK_SHA256:
        raise ValueError("Frozen benchmark hash mismatch")
    cases = json.loads(raw)["cases"]
    query_vectors = json.loads((archive / "store/query_vectors.json").read_text(encoding="utf-8"))

    with TemporaryDirectory() as folder, ExitStack() as stack:
        root = Path(folder)
        copy2(archive / "store/commits.sqlite", root / "saved.sqlite")
        saved = stack.enter_context(closing(PublicationCommitStore(root / "saved.sqlite")))
        saved_pointers = saved.list_active_pointers(SAVED_WORKSPACE)
        if {t["document_id"] for c in cases for t in c["expected_targets"]} - {p.document_id for p in saved_pointers}:
            raise ValueError("Missing frozen commit pointers")
        saved_doc_vectors = _load_saved_vectors_by_input(archive, saved_pointers)

        commits = stack.enter_context(closing(PublicationCommitStore(root / "commits.sqlite")))
        knowledge = stack.enter_context(closing(KnowledgeMapStore(root / "map.sqlite")))
        lexical = BM25LexicalIndexStore(path=root / "bm25")
        dense = QdrantDenseIndexStore(path=root / "qdrant")
        cache_path = root / "titan_cache.json"
        datasets = stack.enter_context(closing(DatasetRegistry(root / "datasets.sqlite")))
        provider = JsonlDatasetProvider(datasets)
        boundary = SQLiteWorkspaceBoundaryRepository(root / "boundary.sqlite")
        boundary.create_workspace("Offline bench", "offline-owner", workspace_id=WORKSPACE)
        pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=knowledge,
            lexical_store=lexical,
            dense_store=dense,
            embedding_cache_path=cache_path,
            dataset_registry=datasets,
            dataset_provider=provider,
        )

        canonical: dict[str, dict] = {}
        for pointer in saved_pointers:
            if pointer.kind == "dataset":
                source = archive / "sources" / f"{pointer.document_id}.csv"
                if sha256(source.read_bytes()).hexdigest() != pointer.source_version:
                    raise ValueError(f"Saved dataset source digest mismatch: {pointer.document_id}")
                outcome = pipeline.publish_dataset(
                    workspace_id=WORKSPACE,
                    document_id=pointer.document_id,
                    source_path=source,
                    artifact_output_root=root / "datasets",
                    header_policy="first_row",
                )
            else:
                source = archive / "artifacts/pdfs" / pointer.search_key
                target = root / "pdfs" / pointer.search_key
                target.mkdir(parents=True, exist_ok=True)
                for name in ("blocks.json", "chunked.json", "repaired.md", "embedding_inputs.json"):
                    copy2(source / name, target / name)

                emb_inputs = json.loads((target / "embedding_inputs.json").read_text(encoding="utf-8"))
                cache = EmbeddingCache.load(cache_path)
                for rec in emb_inputs["inputs"]:
                    vec = saved_doc_vectors.get((pointer.search_key, rec["id"]))
                    if vec is None:
                        continue
                    _, psha, *_ = sanitize_admitted_record(rec)
                    sver = str(rec.get("source", {}).get("source_version", ""))
                    ck = embedding_cache_key(
                        workspace_id=WORKSPACE,
                        model_id=TITAN_V2_MODEL_ID,
                        dimensions=TITAN_V2_DIMENSIONS,
                        normalize=True,
                        content_sha256=psha,
                        source_version=sver,
                    )
                    cache.put(
                        EmbeddingCacheEntry(
                            cache_key=ck,
                            workspace_id=WORKSPACE,
                            model_id=TITAN_V2_MODEL_ID,
                            dimensions=TITAN_V2_DIMENSIONS,
                            normalize=True,
                            content_sha256=psha,
                            source_version=sver,
                            vector=tuple(vec),
                            input_tokens=16,
                        )
                    )
                cache.save(cache_path)
                embed_document(
                    target,
                    workspace_id=WORKSPACE,
                    cache=cache,
                    cache_path=cache_path,
                    execute=True,
                    client=_OfflineCacheOnlyClient(),
                    doc_budget=Usage(calls=1, input_tokens=100000, output_tokens=0, cost_usd=Decimal("0.05")),
                    readiness_dir=target.parent,
                )
                outcome = pipeline.publish_document(target, workspace_id=WORKSPACE)
                canonical[pointer.document_id] = json.loads((target / "chunked.json").read_bytes())["blocks"]
            if outcome.failure_reason or not outcome.commit_pointer:
                raise ValueError(f"Offline publication failed for {pointer.document_id}: {outcome.failure_reason}")

        records = {
            (p.document_id, record.input_id): record
            for p in commits.list_active_pointers(WORKSPACE)
            if p.kind == "document"
            for record in lexical.list_generation_records(WORKSPACE, p.search_key, p.bm25_generation)
        }
        embedder = SavedVectorQueryEmbedder(query_vectors)
        retriever = Slice3Retriever(commits, knowledge, lexical, boundary, dense=dense, embedder=embedder)
        caller = TrustedAuthContext(
            authorized_workspace_id=WORKSPACE,
            principal_id="offline-owner",
            access_policy_version="v1",
        )

        by_route: dict[str, list[dict]] = {rt: [] for rt in ROUTES}
        for case in cases:
            targets = case["expected_targets"]
            eligible_flags = [
                t["page"] is not None and t["document_id"] in canonical
                for t in targets
            ]
            eligible_targets = [t for t, flag in zip(targets, eligible_flags) if flag]
            for route in ROUTES:
                result = retriever.execute(
                    caller,
                    Slice3QueryRequest(query=case["query"], route=route),
                    query_id=case["case_id"],
                )
                candidate_matches = [
                    any(
                        (t["document_id"], hit.input_id) in records
                        and _matches(
                            t,
                            hit.document_id,
                            records[(hit.document_id, hit.input_id)].evidence_type,
                            page,
                            records[(hit.document_id, hit.input_id)].text,
                        )
                        for hit in result.candidate_hits
                        if hit.document_id == t["document_id"]
                        for page in (records[(hit.document_id, hit.input_id)].page_refs or (None,))
                    )
                    for t in targets
                ]
                canonical_matches = [_canonical_match(t, result.evidence) for t in targets]
                claim_matches = [_canonical_match(t, result.claim_evidence) for t in targets]
                by_route[route].append({
                    "case_id": case["case_id"],
                    "status": result.status,
                    "eligible_targets": eligible_flags,
                    "candidate_target_matches": candidate_matches,
                    "canonical_target_matches": canonical_matches,
                    "claim_target_matches": claim_matches,
                    "candidate_mrr": _candidate_mrr(eligible_targets, result.candidate_hits, records),
                    "canonical_mrr": _canonical_mrr(eligible_targets, result.evidence),
                    "unsupported_claims": _unsupported_claims(result, canonical),
                    "oracle_false_abstention": bool(eligible_targets) and result.status == "insufficient_evidence",
                    "elapsed_ms": result.telemetry.elapsed_ms,
                    "bm25_ms": result.telemetry.bm25_ms,
                    "dense_ms": result.telemetry.dense_ms,
                    "context_bytes": result.telemetry.context_bytes,
                    "embedding_attempts": result.telemetry.embedding_attempts,
                    "provider_calls": result.telemetry.provider_calls,
                    "lexical_fallback_used": result.telemetry.lexical_fallback_used,
                    "effective_routes": result.telemetry.effective_routes,
                })

        return {
            "benchmark_sha256": FROZEN_BENCHMARK_SHA256,
            "routes": {rt: _summarize(rows) for rt, rows in by_route.items()},
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = benchmark(args.archive)
    encoded = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
