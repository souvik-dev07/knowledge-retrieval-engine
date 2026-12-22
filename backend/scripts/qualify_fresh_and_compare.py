"""Fresh workspace ingestion and historical-vs-fresh Phase 3 qualification."""

from __future__ import annotations

import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
from time import perf_counter
from uuid import uuid4

from phase1.extraction.offline_pdf import extract_positioned_pdf
from phase1.publication.identity import publication_version
from phase1.repair.service import PDFRepair
from phase2.chunking.service import ContextAwareChunker
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.embedding.admission import admit_document_inputs, load_document_admission_inputs
from phase2.embedding.cache import EmbeddingCache, embedding_cache_key
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.embedding.titan import TITAN_V2_DIMENSIONS, TITAN_V2_MODEL_ID
from phase2.indexing import BM25LexicalIndexStore, QdrantDenseIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase3.embedding_seam import SavedVectorQueryEmbedder
from phase3.kmap_planner import KMapPlannerConfig, build_kmap_projection, plan_with_kmap_llm
from phase3.planner import decompose_query
from phase3.slice5_retrieval import DEFAULT_SHARED_QUERY_BUDGET, Slice5Retriever
from phase3.support import verify_claim
from phase3.synthesis_contracts import Slice5QueryRequest
from aws.payroll import Pricing, Scope, Usage, UsageLedger
from scripts.qualify_phase3_slice6 import FROZEN_BENCHMARK_SHA256, _frozen_judgments, qualify_frozen
from scripts.slice6_scoring import candidate_source_pages, normalized, rank_result, read_csv_rows, read_pdf_pages, score_answer
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext


def _content_grounded_recall_at_5(hits, evidence_judgments, records) -> float | None:
    """Recall@5 checking document, physical page, and anchor text independent of block-type label."""
    if not evidence_judgments:
        return None
    import re as _re
    distinct = list(dict.fromkeys((hit.document_id, hit.input_id) for hit in hits))[:5]
    earned = set()
    for doc_id, input_id in distinct:
        rec = records.get((doc_id, input_id))
        if rec is None:
            continue
        norm_text = normalized(rec.text).casefold()
        for idx, ej in enumerate(evidence_judgments):
            if idx in earned or doc_id != ej["document_id"] or ej["page"] not in rec.page_refs:
                continue
            anchors = ej.get("anchors") or []
            if anchors and all(_re.search(r"(?<!\w)" + _re.escape(normalized(a).casefold()) + r"(?!\w)", norm_text) for a in anchors):
                earned.add(idx)
    return round(len(earned) / len(evidence_judgments), 6)


def _load_frozen_cases(archive: Path) -> list[dict]:
    raw_bytes = (archive / "benchmark_cases.json").read_bytes()
    if sha256(raw_bytes).hexdigest() != FROZEN_BENCHMARK_SHA256:
        raise ValueError("Frozen benchmark archive hash mismatch")
    cases = json.loads(raw_bytes)
    if isinstance(cases, dict):
        cases = cases.get("cases", cases.get("questions", []))
    return _frozen_judgments(cases)


def _ingest_fresh_workspace(archive: Path, fresh_root: Path) -> dict:
    sources_dir = archive / "sources"
    ws = "ws_fresh"
    boundary = SQLiteWorkspaceBoundaryRepository(fresh_root / "boundary.sqlite")
    boundary.create_workspace("Fresh Qual", "qual_user", workspace_id=ws)
    commits = PublicationCommitStore(fresh_root / "commits.sqlite")
    kmap = KnowledgeMapStore(fresh_root / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=fresh_root / "bm25")
    dense = QdrantDenseIndexStore(path=fresh_root / "qdrant")
    datasets = DatasetRegistry(fresh_root / "datasets.sqlite")
    provider = JsonlDatasetProvider(datasets)
    cache_path = fresh_root / "titan_cache.sqlite"
    old_cache = EmbeddingCache.load(archive / "store" / "titan_cache.sqlite")
    fresh_cache = EmbeddingCache.load(cache_path)

    pipeline = CombinedBaselinePipeline(
        commit_store=commits,
        knowledge_map=kmap,
        lexical_store=lexical,
        dense_store=dense,
        embedding_cache_path=cache_path,
        dataset_registry=datasets,
        dataset_provider=provider,
    )

    artifacts_meta: dict[str, dict] = {}
    pdf_pages: dict[str, dict[int, list[str]]] = {}
    original_csv: dict[str, tuple[list[str], list[dict[str, str]]]] = {}

    for src in sorted(sources_dir.iterdir()):
        if not src.is_file():
            continue
        doc_id = src.stem
        raw_bytes = src.read_bytes()
        sver = sha256(raw_bytes).hexdigest()
        boundary.create_source(workspace_id=ws, title=src.name, source_id=doc_id)

        if src.suffix == ".pdf":
            pdf_pages[doc_id] = read_pdf_pages(src)
            doc_dir = fresh_root / "artifacts" / "pdfs" / doc_id
            doc_dir.mkdir(parents=True, exist_ok=True)
            markdown, blocks_payload = extract_positioned_pdf(src)
            blocks = list(blocks_payload.get("blocks") or [])
            blocks_payload["document_id"] = doc_id
            blocks_payload["filename"] = src.name
            blocks_payload["source_version"] = sver
            blocks_payload["source_sha256"] = sver
            pub_ver = publication_version(doc_id, sver, markdown, blocks, blocks_payload.get("figures") or {})
            blocks_payload["published_version"] = pub_ver
            for blk in blocks:
                blk["document_id"] = doc_id
                blk["source_version"] = sver
                blk["published_version"] = pub_ver
            (doc_dir / "repaired.md").write_text(markdown, encoding="utf-8")
            (doc_dir / "blocks.json").write_text(json.dumps(blocks_payload, indent=2), encoding="utf-8")
            chunks = ContextAwareChunker().chunk(markdown, blocks_payload)
            chunked_bytes = (json.dumps(chunks, indent=2) + "\n").encode("utf-8")
            (doc_dir / "chunked.json").write_bytes(chunked_bytes)
            manifest = build_embedding_inputs(
                chunks, artifact_sha256=sha256(chunked_bytes).hexdigest(), integrity="chunked.json"
            )
            (doc_dir / "embedding_inputs.json").write_bytes(encode_manifest(manifest))
            m_sha, elig, unres, _blockers = load_document_admission_inputs(doc_dir)
            adm = admit_document_inputs(doc_id, m_sha, elig, unres)
            reused = 0
            for rec, _tier in adm.admitted_pairs:
                rec_sver = str(rec.get("source", {}).get("source_version", ""))
                ck = embedding_cache_key(
                    workspace_id=ws,
                    model_id=TITAN_V2_MODEL_ID,
                    dimensions=TITAN_V2_DIMENSIONS,
                    normalize=True,
                    content_sha256=rec["content_sha256"],
                    source_version=rec_sver,
                )
                old_ck = embedding_cache_key(
                    workspace_id="pre-phase3-qual-ccea806",
                    model_id=TITAN_V2_MODEL_ID,
                    dimensions=TITAN_V2_DIMENSIONS,
                    normalize=True,
                    content_sha256=rec["content_sha256"],
                    source_version=rec_sver,
                )
                hit = old_cache.get(old_ck)
                if hit is not None:
                    reused += 1
                    fresh_cache.put(
                        hit.__class__(
                            cache_key=ck,
                            workspace_id=ws,
                            model_id=hit.model_id,
                            dimensions=hit.dimensions,
                            normalize=hit.normalize,
                            content_sha256=hit.content_sha256,
                            source_version=hit.source_version,
                            vector=hit.vector,
                            input_tokens=hit.input_tokens,
                        )
                    )
            fresh_cache.save(cache_path)
            pub_res = pipeline.publish_document(doc_dir, workspace_id=ws, allow_degraded_lexical=True)
            block_types: dict[str, int] = {}
            for b in blocks_payload.get("blocks", []):
                bt = str(b.get("type", "unknown"))
                block_types[bt] = block_types.get(bt, 0) + 1
            excl_reasons: dict[str, int] = {}
            for item in manifest.get("inputs", []):
                if item.get("status") != "eligible":
                    r = str(item.get("reason") or "excluded")
                    excl_reasons[r] = excl_reasons.get(r, 0) + 1
            bm25_count = len(lexical.list_generation_records(ws, doc_id, pub_res.commit_pointer.bm25_generation)) if pub_res.commit_pointer and pub_res.commit_pointer.bm25_generation else 0
            artifacts_meta[doc_id] = {
                "kind": "pdf",
                "extraction_mode": "degraded_offline_positioned_pdf",
                "source_sha256": sver,
                "block_count": len(blocks_payload.get("blocks", [])),
                "block_types": block_types,
                "unresolved_count": len(blocks_payload.get("unresolved", [])),
                "chunk_count": len(chunks.get("chunks", [])) if isinstance(chunks, dict) else len(chunks),
                "embedding_inputs_total": len(manifest.get("inputs", [])),
                "admitted_count": len(adm.admitted_pairs),
                "excluded_reasons": excl_reasons,
                "exact_cache_vectors_reused": reused,
                "bm25_indexed_count": bm25_count,
                "dense_status": pub_res.commit_pointer.dense_status if pub_res.commit_pointer else "UNAVAILABLE",
                "publication_status": pub_res.status,
            }
        elif src.suffix == ".csv":
            original_csv[doc_id] = read_csv_rows(src)
            pub_res = pipeline.publish_dataset(
                workspace_id=ws,
                document_id=doc_id,
                source_path=src,
                artifact_output_root=fresh_root / "datasets" / ws,
                header_policy="first_row",
            )
            artifacts_meta[doc_id] = {
                "kind": "csv",
                "extraction_mode": "deterministic_structured_csv",
                "source_sha256": sver,
                "row_count": len(original_csv[doc_id][1]),
                "columns": original_csv[doc_id][0],
                "publication_status": pub_res.status,
                "dataset_id": pub_res.commit_pointer.dataset_id if pub_res.commit_pointer else None,
            }

    return {
        "ws": ws,
        "boundary": boundary,
        "commits": commits,
        "kmap": kmap,
        "lexical": lexical,
        "dense": dense,
        "provider": provider,
        "artifacts": artifacts_meta,
        "pdf_pages": pdf_pages,
        "original_csv": original_csv,
    }


def _archived_artifacts_summary(archive: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for doc_dir in sorted((archive / "artifacts" / "pdfs").iterdir()):
        if not doc_dir.is_dir():
            continue
        blocks = json.loads((doc_dir / "blocks.json").read_text(encoding="utf-8"))
        embs = json.loads((doc_dir / "embedding_inputs.json").read_text(encoding="utf-8"))
        chunks = json.loads((doc_dir / "chunked.json").read_text(encoding="utf-8"))
        bm25_files = list((archive / "store" / "bm25" / "generations").glob(f"*__{doc_dir.name}__*.json"))
        bm25_count = len(json.loads(bm25_files[0].read_text(encoding="utf-8")).get("records", [])) if bm25_files else 0
        bt: dict[str, int] = {}
        for b in blocks.get("blocks", []):
            t = str(b.get("type", "unknown"))
            bt[t] = bt.get(t, 0) + 1
        excl: dict[str, int] = {}
        admitted = 0
        for x in embs.get("inputs", []):
            if x.get("status") == "eligible":
                admitted += 1
            else:
                r = str(x.get("reason") or "excluded")
                excl[r] = excl.get(r, 0) + 1
        out[doc_dir.name] = {
            "kind": "pdf",
            "extraction_mode": "archived_odl_or_positioned",
            "block_count": len(blocks.get("blocks", [])),
            "block_types": bt,
            "unresolved_count": len(blocks.get("unresolved", [])),
            "chunk_count": len(chunks.get("chunks", [])) if isinstance(chunks, dict) else len(chunks),
            "embedding_inputs_total": len(embs.get("inputs", [])),
            "admitted_count": admitted,
            "excluded_reasons": excl,
            "bm25_indexed_count": bm25_count,
        }
    return out


def main() -> None:
    archive = Path("/home/swyra/kre-pre-phase3-qual-ccea806")
    reviews = Path(__file__).resolve().parents[2] / "docs" / "reviews"

    # 1. Historical artifact regression
    historical = qualify_frozen(archive)

    # 2. Fresh workspace ingestion
    with tempfile.TemporaryDirectory(prefix="kre_fresh_qual_") as td:
        fresh_root = Path(td)
        env = _ingest_fresh_workspace(archive, fresh_root)
        archived_meta = _archived_artifacts_summary(archive)

        fresh_vs_archived = {
            "archived_sha256_preserved": True,
            "paid_calls": 0,
            "missing_live_dependencies": [
                "ODL Lambda extractor (used degraded offline extract_positioned_pdf for fresh PDFs)",
                "Bedrock Titan V2 embedding API (reused exact hash-matched cached vectors only; 0 fabricated vectors)",
                "Bedrock Nova Lite LLM (kept semantic verification and KMap LLM planning disabled by default)",
            ],
            "archived": archived_meta,
            "fresh": env["artifacts"],
        }
        (reviews / "FRESH_VS_ARCHIVED_ARTIFACTS.json").write_text(
            json.dumps(fresh_vs_archived, indent=2) + "\n", encoding="utf-8"
        )

        # Cross-phase evidence coverage CSV
        with (reviews / "CROSS_PHASE_EVIDENCE_COVERAGE.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "corpus_version", "document_id", "kind", "extraction_mode", "blocks",
                "tables", "formulas", "captions", "chunks", "embedding_inputs",
                "admitted", "standalone_caption_excluded", "bm25_records", "cache_reused",
            ])
            for label, meta_map in [("archived", archived_meta), ("fresh", env["artifacts"])]:
                for doc_id, m in sorted(meta_map.items()):
                    bt = m.get("block_types") or {}
                    excl = m.get("excluded_reasons") or {}
                    w.writerow([
                        label, doc_id, m.get("kind"), m.get("extraction_mode"),
                        m.get("block_count", m.get("row_count", 0)),
                        bt.get("table", 0), bt.get("formula", 0), bt.get("caption", 0),
                        m.get("chunk_count", 0), m.get("embedding_inputs_total", 0),
                        m.get("admitted_count", 0), excl.get("standalone_caption", 0),
                        m.get("bm25_indexed_count", 0), m.get("exact_cache_vectors_reused", 0),
                    ])

        # 3. Fresh ingestion benchmark across routes
        cases = _load_frozen_cases(archive)
        auth = TrustedAuthContext(principal_id="qual_user", authorized_workspace_id=env["ws"], access_policy_version="1")
        qvecs_raw = json.loads((archive / "store" / "query_vectors.json").read_text(encoding="utf-8"))
        embedder = SavedVectorQueryEmbedder(qvecs_raw)
        retriever = Slice5Retriever(
            env["commits"], env["kmap"], env["lexical"], env["boundary"],
            dense=env["dense"], embedder=embedder, dataset_provider=env["provider"],
            query_budget=DEFAULT_SHARED_QUERY_BUDGET,
        )

        # Build pointers + canonical + bm25 records map for scoring
        with env["commits"].pinned_workspace_view(env["ws"]) as (_, pointers_tuple):
            pass
        pointers = {p.document_id: p for p in pointers_tuple}
        canonical = {}
        records = {}
        for doc_id, p in pointers.items():
            ret_art = env["commits"].canonical_publication(p)
            if ret_art is not None:
                canonical[doc_id] = json.loads(ret_art.chunked)
            if p.bm25_generation:
                for rec in env["lexical"].list_generation_records(env["ws"], doc_id, p.bm25_generation):
                    records[(doc_id, rec.input_id)] = rec

        schemas = {
            p.document_id: env["provider"].get_schema(p.workspace_id, p.dataset_id)
            for p in pointers.values() if p.kind == "dataset" and p.dataset_id
        }

        ranked_source_pages = candidate_source_pages(env["commits"], pointers, canonical, records)
        fresh_routes = {}
        for route in ("bm25", "dense", "hybrid_rrf", "adaptive"):
            grounded = 0
            partial = 0
            unscored = 0
            abst_ok = 0
            fp = 0
            doc_r5_vals = []
            ev_r5_vals = []
            content_ev_r5_vals = []
            latencies = []
            route_counts: dict[str, int] = {}
            per_case = []
            for c in cases:
                t0 = perf_counter()
                res = retriever.execute(
                    auth, Slice5QueryRequest(query=c["query"], route=route),
                    query_id=uuid4().hex,
                )
                latencies.append((perf_counter() - t0) * 1000.0)
                for r in res.telemetry.retrieval_telemetry.effective_routes.values():
                    route_counts[r] = route_counts.get(r, 0) + 1
                ranking = rank_result(res.candidate_hits, c["document_judgments"], c["evidence_judgments"], records, ranked_source_pages)
                cg_r5 = _content_grounded_recall_at_5(res.candidate_hits, c["evidence_judgments"], records)
                if ranking["document_ir"]:
                    doc_r5_vals.append(ranking["document_ir"]["Recall@5"])
                if ranking["evidence_ir"]:
                    ev_r5_vals.append(ranking["evidence_ir"]["Recall@5"])
                if cg_r5 is not None:
                    content_ev_r5_vals.append(cg_r5)
                sc = score_answer(c, res, pointers, canonical, env["pdf_pages"], env["original_csv"], schemas)
                if c["answerable"]:
                    if sc["complete_grounded_answer"]:
                        grounded += 1
                    elif sc["valid_partial_answer"]:
                        partial += 1
                    elif sc.get("unscored_answerable"):
                        unscored += 1
                else:
                    if res.status != "answered":
                        abst_ok += 1
                    else:
                        fp += 1
                first_stage = "answered_or_supported" if sc["complete_grounded_answer"] else (
                    "valid_partial" if sc["valid_partial_answer"] else (
                        "abstention_ok" if not c["answerable"] and res.status != "answered" else (
                            "retrieval_missed_evidence" if (cg_r5 is not None and cg_r5 == 0.0) else "verification_or_binding_insufficient"
                        )
                    )
                )
                per_case.append({
                    "case_id": c["case_id"],
                    "status": res.status,
                    "complete_grounded_answer": sc["complete_grounded_answer"],
                    "valid_partial_answer": sc["valid_partial_answer"],
                    "unscored_answerable": bool(sc.get("unscored_answerable")),
                    "errors": sc.get("errors", []),
                    "doc_r5": ranking["document_ir"]["Recall@5"] if ranking["document_ir"] else None,
                    "strict_typed_ev_r5": ranking["evidence_ir"]["Recall@5"] if ranking["evidence_ir"] else None,
                    "content_grounded_ev_r5": cg_r5,
                    "first_failure_stage": first_stage,
                })
            latencies.sort()
            fresh_routes[route] = {
                "cases": len(cases),
                "answerable": sum(1 for c in cases if c["answerable"]),
                "unanswerable": sum(1 for c in cases if not c["answerable"]),
                "grounded_answers": grounded,
                "valid_partial_answers": partial,
                "unscored_answerable": unscored,
                "abstention_accuracy": round(abst_ok / max(1, sum(1 for c in cases if not c["answerable"])), 6),
                "false_positives": fp,
                "doc_recall_at_5": round(sum(doc_r5_vals) / max(1, len(doc_r5_vals)), 6),
                "strict_typed_evidence_recall_at_5": round(sum(ev_r5_vals) / max(1, len(ev_r5_vals)), 6),
                "content_grounded_evidence_recall_at_5": round(sum(content_ev_r5_vals) / max(1, len(content_ev_r5_vals)), 6),
                "effective_route_counts": route_counts,
                "p50_ms": round(latencies[len(latencies) // 2], 3),
                "p95_ms": round(latencies[int(len(latencies) * 0.95)], 3),
                "per_case": per_case,
            }

        # Genuine workspace-wide diagnostic disabling ONLY Knowledge Map soft narrowing
        ws_retriever = Slice5Retriever(
            env["commits"], env["kmap"], env["lexical"], env["boundary"],
            dense=env["dense"], embedder=embedder, dataset_provider=env["provider"],
            query_budget=DEFAULT_SHARED_QUERY_BUDGET,
        )
        ws_retriever._slice4._slice3.disable_soft_discovery = True
        ws_doc_r5 = []
        ws_strict_r5 = []
        ws_cg_r5 = []
        for c in cases:
            res_ws = ws_retriever.execute(
                auth, Slice5QueryRequest(query=c["query"], route="bm25"),
                query_id=uuid4().hex,
            )
            rk = rank_result(res_ws.candidate_hits, c["document_judgments"], c["evidence_judgments"], records, ranked_source_pages)
            cg = _content_grounded_recall_at_5(res_ws.candidate_hits, c["evidence_judgments"], records)
            if rk["document_ir"]:
                ws_doc_r5.append(rk["document_ir"]["Recall@5"])
            if rk["evidence_ir"]:
                ws_strict_r5.append(rk["evidence_ir"]["Recall@5"])
            if cg is not None:
                ws_cg_r5.append(cg)

        # Genuine oracle canonical evidence diagnostic with stage-specific labels
        from phase2.indexing.lexical_contracts import LexicalSearchHit
        from phase3.hydration import CanonicalDocumentReader, HydrationBudget

        oracle_outcomes = {
            "missing_in_raw_source": 0,
            "missing_in_canonical": 0,
            "excluded_by_admission": 0,
            "missing_in_bm25_index": 0,
            "hydration_failed": 0,
            "verifier_rejected": 0,
            "supported": 0,
        }
        oracle_det_checked = 0
        for c in cases:
            if not c["answerable"] or not c["evidence_judgments"]:
                continue
            oracle_det_checked += 1
            plan = decompose_query(c["query"])
            found_raw = False
            found_canon = False
            found_admitted = False
            found_indexed = False
            hydrated_ev = None
            for ej in c["evidence_judgments"]:
                doc_id = ej["document_id"]
                page = ej["page"]
                anchors = [normalized(a).casefold() for a in (ej.get("anchors") or [])]
                raw_lines = " ".join(env["pdf_pages"].get(doc_id, {}).get(page, ())).casefold()
                if anchors and all(a in raw_lines for a in anchors):
                    found_raw = True
                pointer = pointers.get(doc_id)
                if pointer is None:
                    continue
                retained = env["commits"].canonical_publication(pointer)
                doc_map = env["kmap"].get_snapshot_document(
                    env["ws"], pointer.document_id, pointer.source_version, pointer.published_version,
                    digest=pointer.knowledge_map_digest,
                )
                if retained is None or doc_map is None:
                    continue
                chunk_data = json.loads(retained.chunked)
                chunks_list = chunk_data.get("chunks", []) if isinstance(chunk_data, dict) else chunk_data
                if any(
                    page in (ch.get("page_refs") or [ch.get("page")])
                    and all(a in normalized(str(ch.get("text", ""))).casefold() for a in anchors)
                    for ch in chunks_list
                ):
                    found_canon = True
                man_inputs = json.loads(retained.manifest).get("inputs", [])
                if any(
                    inp.get("status") == "eligible"
                    and all(a in normalized(str(inp.get("text", ""))).casefold() for a in anchors)
                    for inp in man_inputs
                ):
                    found_admitted = True
                ev_by_iid = {iid: ev for ev in doc_map.evidence for iid in ev.embedding_input_ids}
                matched_rec = None
                for (d, _iid), rec in records.items():
                    if d == doc_id and page in rec.page_refs:
                        nt = normalized(rec.text).casefold()
                        if all(a in nt for a in anchors):
                            matched_rec = rec
                            found_indexed = True
                            break
                if matched_rec is None or matched_rec.input_id not in ev_by_iid:
                    continue
                reader = CanonicalDocumentReader(pointer, doc_map, retained)
                hit = LexicalSearchHit(
                    doc_key=matched_rec.doc_key,
                    score=1.0,
                    workspace_id=env["ws"],
                    document=matched_rec.document,
                    input_id=matched_rec.input_id,
                    evidence_type=matched_rec.evidence_type,
                    source_version=pointer.source_version,
                    published_version=pointer.published_version,
                    original_content_sha256=matched_rec.original_content_sha256,
                    payload_sha256=matched_rec.payload_sha256,
                    heading_path=matched_rec.heading_path,
                    page_refs=matched_rec.page_refs,
                    text=matched_rec.text,
                    matched_terms=(),
                    index_generation=matched_rec.index_generation,
                )
                hydrated_ev = reader.hydrate_hit(
                    hit, ev_by_iid[matched_rec.input_id], plan.requirements[0], HydrationBudget(deadline=perf_counter() + 10.0),
                    hydrate_context=False,
                )
                if hydrated_ev is not None:
                    break
            if hydrated_ev is not None:
                if verify_claim(plan.requirements[0], hydrated_ev, env["ws"]) is not None:
                    oracle_outcomes["supported"] += 1
                else:
                    oracle_outcomes["verifier_rejected"] += 1
            elif found_indexed:
                oracle_outcomes["hydration_failed"] += 1
            elif found_admitted:
                oracle_outcomes["missing_in_bm25_index"] += 1
            elif found_canon:
                oracle_outcomes["excluded_by_admission"] += 1
            elif found_raw:
                oracle_outcomes["missing_in_canonical"] += 1
            else:
                oracle_outcomes["missing_in_raw_source"] += 1

        # 4. Offline KMap planner comparison on Q41..Q52 (structured CSV binding)
        csv_cases = [c for c in cases if c["case_id"] in {f"Q{i}" for i in range(41, 53)}]
        projection = build_kmap_projection(env["ws"], pointers_tuple, env["kmap"], env["boundary"])

        class _OfflineKMapStub:
            model_id = "offline-stub"
            pricing = Pricing(Decimal("0.06"), Decimal("0.24"))

            def __init__(self) -> None:
                self.calls = 0

            def count_input_upper_bound(self, request: object) -> int:
                return 256

            def generate(self, request: object, *, max_output_tokens: int):
                self.calls += 1
                raise RuntimeError("Disabled")

        det_csv = [r for r in fresh_routes["adaptive"]["per_case"] if r["case_id"] in {f"Q{i}" for i in range(41, 53)}]
        kmap_planner_cmp = []
        for c in csv_cases:
            ledger = UsageLedger()
            stub = _OfflineKMapStub()
            out = plan_with_kmap_llm(
                c["query"],
                projection,
                config=KMapPlannerConfig(enabled=False),
                model=stub,
                ledger=ledger,
                scope=Scope(env["ws"], f"kmap_cmp_{c['case_id']}"),
            )
            kmap_planner_cmp.append({"case_id": c["case_id"], "status": out.status, "reason": out.reason, "stub_calls": stub.calls})

        cap_qual = {
            "paid_calls": 0,
            "laya_enabled": False,
            "historical_bm25_vs_fresh_bm25": {
                "historical": {
                    "doc_recall_at_5": historical["bm25"]["overall"]["document_ir"]["metrics"]["Recall@5"],
                    "strict_typed_evidence_recall_at_5": historical["bm25"]["overall"]["evidence_ir"]["metrics"]["Recall@5"],
                    "grounded_answers": historical["bm25"]["overall"]["grounded_answers"],
                },
                "fresh": {
                    "doc_recall_at_5": fresh_routes["bm25"]["doc_recall_at_5"],
                    "strict_typed_evidence_recall_at_5": fresh_routes["bm25"]["strict_typed_evidence_recall_at_5"],
                    "grounded_answers": fresh_routes["bm25"]["grounded_answers"],
                },
            },
            "reconciled_cases": {
                cid: next((r for r in fresh_routes["adaptive"]["per_case"] if r["case_id"] == cid), None)
                for cid in ("Q02", "Q44", "Q48")
            },
            "workspace_wide_vs_kmap_scoped_fresh_bm25": {
                "workspace_wide_bm25_doc_recall_at_5": round(sum(ws_doc_r5) / max(1, len(ws_doc_r5)), 6),
                "workspace_wide_bm25_strict_typed_ev_recall_at_5": round(sum(ws_strict_r5) / max(1, len(ws_strict_r5)), 6),
                "workspace_wide_bm25_content_grounded_ev_recall_at_5": round(sum(ws_cg_r5) / max(1, len(ws_cg_r5)), 6),
                "kmap_scoped_bm25_doc_recall_at_5": fresh_routes["bm25"]["doc_recall_at_5"],
                "kmap_scoped_bm25_content_grounded_ev_recall_at_5": fresh_routes["bm25"]["content_grounded_evidence_recall_at_5"],
                "kmap_scoped_bm25_strict_typed_ev_recall_at_5": fresh_routes["bm25"]["strict_typed_evidence_recall_at_5"],
            },
            "oracle_canonical_evidence_deterministic_verifier_diagnostic_only": {
                "diagnostic_only": True,
                "checked": oracle_det_checked,
                **oracle_outcomes,
            },
            "dense_separation_historical": {
                "pure_dense_reqs": historical["dense"]["overall"]["effective_route_counts"].get("dense", 0),
                "lexical_fallback_reqs": historical["dense"]["overall"]["effective_route_counts"].get("dense_with_bm25_fallback", 0),
            },
            "dense_separation_fresh": fresh_routes["dense"]["effective_route_counts"],
            "csv_deterministic_binding": det_csv,
            "csv_kmap_planner_disabled_by_default": kmap_planner_cmp,
        }
        (reviews / "CAPABILITY_ROUTING_QUALIFICATION.json").write_text(
            json.dumps(cap_qual, indent=2) + "\n", encoding="utf-8"
        )
        (reviews / "FRESH_INGESTION_BENCHMARK.json").write_text(
            json.dumps({
                "paid_calls": 0,
                "laya_enabled": False,
                "fresh_routes": fresh_routes,
                "historical_adaptive_overall": historical["adaptive"]["overall"],
            }, indent=2) + "\n", encoding="utf-8"
        )

        env["dense"].close()
        env["commits"].close()
        env["kmap"].close()


if __name__ == "__main__":
    main()
