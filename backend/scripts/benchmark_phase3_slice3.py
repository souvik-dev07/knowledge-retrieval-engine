"""Offline Slice 3 benchmark comparing bm25, dense, hybrid_rrf, and adaptive over saved vectors."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory

from aws.payroll import Usage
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
from phase2.pipeline.canonical import CanonicalPublication
from phase2.pipeline.contracts import CommitPointer
from phase2.pipeline.service import _OfflineCacheOnlyClient
from phase3.contracts import RetrievalRoute, Slice3QueryRequest, Slice3QueryResult
from phase3.embedding_seam import SavedVectorQueryEmbedder
from phase3.hydration import verify_canonical_passage
from phase3.slice3_retrieval import Slice3Retriever
from scripts.qualify_pre_phase3_evidence import FROZEN_BENCHMARK_SHA256, normalize_text
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext

SAVED_WORKSPACE = "pre-phase3-qual-ccea806"
WORKSPACE = "ws_slice3_bench"
ROUTES: tuple[RetrievalRoute, ...] = ("bm25", "dense", "hybrid_rrf", "adaptive")


def _matches(target, document_id, page, text) -> bool:
    return (
        page is not None and page == target["page"] and document_id == target["document_id"]
        and bool(target["anchors"])
        and all(normalize_text(anchor) in normalize_text(text) for anchor in target["anchors"])
    )


def _target_rank(target, entries, *, strict: bool) -> int | None:
    for rank, (document_id, kind, pages) in enumerate(entries, 1):
        if strict and kind != target["evidence_type"]:
            continue
        if any(_matches(target, document_id, page, text) for page, text in pages.items()):
            return rank
    return None


def _canonical_entries(evidence, *, primary_only: bool):
    entries = []
    for candidate in evidence:
        pages: dict[int, list[str]] = {}
        for part in candidate.passages:
            if primary_only and part.role != "primary":
                continue
            pages.setdefault(part.citation.page, []).append(part.text)
        entries.append((candidate.document_id, candidate.evidence_type, {
            page: "\n".join(parts) for page, parts in pages.items()
        }))
    return entries


def _audit_passages(
    result: Slice3QueryResult, canonical: dict[str, dict], filenames: dict[str, str],
    pointers: dict[str, CommitPointer],
) -> int:
    passages = 0
    for evidence in (*result.evidence, *result.claim_evidence):
        pointer = pointers[evidence.document_id]
        if (not evidence.passages or tuple(part.citation for part in evidence.passages) != evidence.citations
                or "\n".join(part.text for part in evidence.passages) != evidence.text
                or {part.citation.page for part in evidence.passages} != set(evidence.pages)):
            raise ValueError(f"Unbound hydrated evidence in {result.execution_id}")
        for part in evidence.passages:
            citation = part.citation
            if (citation.document_id != evidence.document_id
                    or (citation.publication_id, citation.source_version, citation.published_version,
                        citation.artifact_sha256)
                    != (pointer.publication_id, pointer.source_version, pointer.published_version,
                        pointer.canonical_digest)
                    or not verify_canonical_passage(part, canonical, filenames[evidence.document_id])):
                raise ValueError(f"Unbound canonical passage in {result.execution_id}")
            passages += 1
    if {c for ev in result.claim_evidence for c in ev.citations} != set(result.citations):
        raise ValueError(f"Unbound delivered citations in {result.execution_id}")
    return passages


def _oracle_abstention(case: dict, matches: list[bool], status: str) -> bool:
    return not case["unanswerable"] and bool(matches) and all(matches) and status == "insufficient_evidence"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _unsupported_claims(result: Slice3QueryResult) -> int:
    claims = {(ev.requirement_id, f"{ev.document_id}:{ev.evidence_id}") for ev in result.claim_evidence}
    requirements = {req.id: req for req in result.plan.requirements}
    supported = [cov for cov in result.coverage if cov.status == "supported"]
    invalid_coverage = sum(
        (
            not cov.evidence_ids
            or not set(cov.evidence_ids) <= {
                evidence_id for rid, evidence_id in claims
                if rid == cov.requirement_id or rid in requirements[cov.requirement_id].dependencies
            }
            or requirements[cov.requirement_id].planning_reason is not None
        )
        for cov in supported
    )
    supported_ids = {cov.requirement_id for cov in supported}
    unattached = sum(ev.requirement_id not in supported_ids for ev in result.claim_evidence)
    return invalid_coverage + unattached


def _summarize(rows: list[dict]) -> dict:
    targets = sum(len(r["canonical_typed_ranks"]) for r in rows)
    eligible = sum(sum(r["eligible_targets"]) for r in rows)
    def mrr(key: str) -> float:
        ranks = [rank for row in rows for rank, eligible in zip(row[key], row["eligible_targets"], strict=True)
                 if eligible]
        return round(sum(1 / rank for rank in ranks if rank) / len(ranks), 4) if ranks else 0.0

    def recall(key: str) -> dict:
        matched = sum(rank is not None for row in rows for rank in row[key])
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
        "strict_typed": {stage: recall(f"{stage}_typed_ranks") for stage in ("candidate", "canonical", "claim")},
        "content_grounded": {
            stage: recall(f"{stage}_content_ranks") for stage in ("candidate", "canonical", "claim")
        },
        "strict_candidate_mrr_eligible": mrr("candidate_typed_ranks"),
        "strict_canonical_mrr_eligible": mrr("canonical_typed_ranks"),
        "content_candidate_mrr_eligible": mrr("candidate_content_ranks"),
        "content_canonical_mrr_eligible": mrr("canonical_content_ranks"),
        "unsupported_claims": sum(r["unsupported_claims"] for r in rows),
        "supported_requirements": sum(r["supported_requirements"] for r in rows),
        "independently_verified_passages": sum(r["independently_verified_passages"] for r in rows),
        "oracle_false_abstentions": sum(r["oracle_false_abstention"] for r in rows),
        "content_oracle_false_abstentions": sum(r["content_oracle_false_abstention"] for r in rows),
        "mean_context_bytes": round(sum(ctx_bytes) / len(ctx_bytes), 1) if ctx_bytes else 0.0,
        "max_context_bytes": max(ctx_bytes) if ctx_bytes else 0,
        "p50_ms": _percentile(elapsed, 50),
        "p95_ms": _percentile(elapsed, 95),
        "p50_bm25_ms": _percentile(bm25_times, 50),
        "p50_dense_ms": _percentile(dense_times, 50),
        "embedding_attempts": sum(r["embedding_attempts"] for r in rows),
        "provider_calls": sum(r["provider_calls"] for r in rows),
        "lexical_fallbacks": sum(1 for r in rows if r["lexical_fallback_used"]),
        "route_counts": dict(Counter(decision["effective_route"] for row in rows for decision in row["routes"])),
        "fallback_reasons": dict(Counter(
            reason for row in rows for decision in row["routes"] for reason in decision["fallback_reasons"]
        )),
    }


def _load_saved_vectors_by_input(path: Path, pointers) -> dict[tuple[str, str], tuple[list[float], dict]]:
    by_gen = {p.dense_generation: p for p in pointers if p.dense_generation}
    vectors: dict[tuple[str, str], tuple[list[float], dict]] = {}
    with closing(QdrantDenseIndexStore(path=path)) as saved_qdrant:
        offset = None
        while True:
            points, offset = saved_qdrant.client.scroll(
                collection_name=DenseIndexConfig().collection_name, with_payload=True, with_vectors=True,
                limit=256, offset=offset,
            )
            for point in points:
                payload = point.payload or {}
                pointer = by_gen.get(payload.get("index_generation"))
                if pointer is not None:
                    if (payload.get("workspace_id"), payload.get("document"), payload.get("source_version"),
                        payload.get("published_version")) != (
                        pointer.workspace_id, pointer.search_key, pointer.source_version, pointer.published_version,
                    ):
                        raise ValueError(f"Saved Dense point identity mismatch for {pointer.document_id}")
                    key = (pointer.search_key, payload["input_id"])
                    if key in vectors:
                        raise ValueError(f"Duplicate saved vector for {key}")
                    vectors[key] = (list(point.vector), payload)
            if offset is None:
                return vectors


def _differences(route: dict, bm25: dict) -> dict:
    differences = {
        key.removesuffix("_ranks"): {
            "gained": [i for i, (rank, base) in enumerate(zip(ranks, bm25[key], strict=True))
                       if rank is not None and base is None],
            "lost": [i for i, (rank, base) in enumerate(zip(ranks, bm25[key], strict=True))
                     if rank is None and base is not None],
            "reranked": [{"target": i, "bm25_rank": base, "rank": rank}
                         for i, (rank, base) in enumerate(zip(ranks, bm25[key], strict=True))
                         if rank is not None and base is not None and rank != base],
        }
        for key, ranks in route.items() if key.endswith("_ranks")
    }
    for key in ("candidate_inputs", "canonical_inputs"):
        differences[key] = {
            "gained_count": len(route[key] - bm25[key]),
            "lost_count": len(bm25[key] - route[key]),
        }
    return differences


def _frozen_cases(archive: Path) -> list[dict]:
    raw = (archive / "benchmark_cases.json").read_bytes()
    if sha256(raw).hexdigest() != FROZEN_BENCHMARK_SHA256:
        raise ValueError("Frozen benchmark hash mismatch")
    return json.loads(raw)["cases"]


@contextmanager
def dense_replay_workspace(archive: Path):
    with TemporaryDirectory() as folder, ExitStack() as stack:
        root = Path(folder)
        copy2(archive / "store/commits.sqlite", root / "saved.sqlite")
        saved = stack.enter_context(closing(PublicationCommitStore(root / "saved.sqlite")))
        saved_pointers = saved.list_active_pointers(SAVED_WORKSPACE)
        saved_doc_vectors = _load_saved_vectors_by_input(
            copytree(archive / "store/qdrant", root / "saved-qdrant"), saved_pointers,
        )

        commits = stack.enter_context(closing(PublicationCommitStore(root / "commits.sqlite")))
        knowledge = stack.enter_context(closing(KnowledgeMapStore(root / "map.sqlite")))
        lexical = BM25LexicalIndexStore(path=root / "bm25")
        dense = stack.enter_context(closing(QdrantDenseIndexStore(path=root / "qdrant")))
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
        filenames: dict[str, str] = {}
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
                retained = CanonicalPublication.capture(
                    source, (pointer.document_id, pointer.source_version, pointer.published_version),
                )
                if pointer.canonical_digest and retained.digest != pointer.canonical_digest:
                    raise ValueError(f"Saved canonical digest mismatch for {pointer.document_id}")
                target = root / "pdfs" / pointer.search_key
                target.mkdir(parents=True, exist_ok=True)
                for name in ("blocks.json", "chunked.json", "repaired.md", "embedding_inputs.json"):
                    copy2(source / name, target / name)

                if ((target / "chunked.json").read_bytes(), (target / "embedding_inputs.json").read_bytes()) != (
                    retained.chunked, retained.manifest,
                ):
                    raise ValueError(f"Saved canonical bytes differ from committed artifacts for {pointer.document_id}")
                emb_inputs = json.loads(retained.manifest)
                cache = EmbeddingCache.load(cache_path)
                for rec in emb_inputs["inputs"]:
                    cached = saved_doc_vectors.pop((pointer.search_key, rec["id"]), None)
                    if cached is None:
                        continue
                    vec, payload = cached
                    _, psha, *_ = sanitize_admitted_record(rec)
                    if (payload["payload_sha256"], payload["original_content_sha256"]) != (psha, rec["content_sha256"]):
                        raise ValueError(f"Saved Dense payload mismatch for {pointer.document_id}/{rec['id']}")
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
                artifact = json.loads(retained.chunked)
                canonical[pointer.document_id] = artifact["blocks"]
                filenames[pointer.document_id] = artifact["filename"]
            if outcome.failure_reason or not outcome.commit_pointer:
                raise ValueError(f"Offline publication failed for {pointer.document_id}: {outcome.failure_reason}")

        if saved_doc_vectors:
            raise ValueError("Saved committed Dense vectors lack canonical inputs")
        pointers = {p.document_id: p for p in commits.list_active_pointers(WORKSPACE)}
        records = {
            (p.document_id, record.input_id): record
            for p in pointers.values()
            if p.kind == "document"
            for record in lexical.list_generation_records(WORKSPACE, p.search_key, p.bm25_generation)
        }
        yield commits, knowledge, lexical, boundary, dense, provider, pointers, canonical, filenames, records


def benchmark(archive: Path) -> dict:
    cases = _frozen_cases(archive)
    raw_vectors = json.loads((archive / "store/query_vectors.json").read_text(encoding="utf-8"))
    vectors_by_query = {case["query"]: raw_vectors[case["case_id"]] for case in cases if case["case_id"] in raw_vectors}
    with dense_replay_workspace(archive) as environment:
        commits, knowledge, lexical, boundary, dense, _, pointers, canonical, filenames, records = environment
        if {target["document_id"] for case in cases for target in case["expected_targets"]} - pointers.keys():
            raise ValueError("Missing frozen commit pointers")
        embedder = SavedVectorQueryEmbedder(vectors_by_query)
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
            for route in ROUTES:
                result = retriever.execute(
                    caller, Slice3QueryRequest(query=case["query"], route=route), query_id=case["case_id"],
                )
                if result.telemetry.provider_calls or result.telemetry.hydrated_anchors > 24:
                    raise ValueError(f"Replay exceeded provider or hydration limit for {case['case_id']}")
                audited = _audit_passages(result, canonical, filenames, pointers)
                candidate_entries = []
                for hit in result.candidate_hits:
                    record = records[(hit.document_id, hit.input_id)]
                    candidate_entries.append((hit.document_id, record.evidence_type, {
                        page: record.text for page in record.page_refs
                    }))
                scores = {}
                for metric, strict in (("typed", True), ("content", False)):
                    entries = {
                        "candidate": candidate_entries,
                        "canonical": _canonical_entries(result.evidence, primary_only=strict),
                        "claim": _canonical_entries(result.claim_evidence, primary_only=strict),
                    }
                    for stage, ranked in entries.items():
                        scores[f"{stage}_{metric}_ranks"] = [_target_rank(t, ranked, strict=strict) for t in targets]
                by_route[route].append({
                    "case_id": case["case_id"],
                    "status": result.status,
                    "eligible_targets": eligible_flags,
                    **scores,
                    "unsupported_claims": _unsupported_claims(result),
                    "supported_requirements": sum(cov.status == "supported" for cov in result.coverage),
                    "independently_verified_passages": audited,
                    "oracle_false_abstention": _oracle_abstention(
                        case, [rank is not None for rank in scores["canonical_typed_ranks"]], result.status,
                    ),
                    "content_oracle_false_abstention": _oracle_abstention(
                        case, [rank is not None for rank in scores["canonical_content_ranks"]], result.status,
                    ),
                    "elapsed_ms": result.telemetry.elapsed_ms,
                    "bm25_ms": result.telemetry.bm25_ms,
                    "dense_ms": result.telemetry.dense_ms,
                    "context_bytes": result.telemetry.context_bytes,
                    "embedding_attempts": result.telemetry.embedding_attempts,
                    "embedding_status": result.telemetry.embedding_status,
                    "provider_calls": result.telemetry.provider_calls,
                    "lexical_fallback_used": result.telemetry.lexical_fallback_used,
                    "anchors": result.telemetry.hydrated_anchors,
                    "candidate_inputs": {(hit.document_id, hit.input_id) for hit in result.candidate_hits},
                    "canonical_inputs": {(ev.document_id, ev.input_id) for ev in result.evidence},
                    "routes": [decision.model_dump() for decision in result.route_decisions],
                })

        private_fields = {"elapsed_ms", "bm25_ms", "dense_ms", "case_id", "candidate_inputs", "canonical_inputs"}
        return {
            "benchmark_sha256": FROZEN_BENCHMARK_SHA256,
            "routes": {rt: _summarize(rows) for rt, rows in by_route.items()},
            "cases": [
                {
                    "case_id": case["case_id"],
                    "targets": [
                        {key: target[key] for key in ("document_id", "page", "evidence_type")}
                        for target in case["expected_targets"]
                    ],
                    "routes": {
                        rt: {
                            **{key: value for key, value in by_route[rt][i].items() if key not in private_fields},
                            **({"vs_bm25": _differences(by_route[rt][i], by_route["bm25"][i])} if rt != "bm25" else {}),
                        }
                        for rt in ROUTES
                    },
                }
                for i, case in enumerate(cases)
            ],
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
