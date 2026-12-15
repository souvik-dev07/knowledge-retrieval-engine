"""Reproducible 5-arm ablation runner for Phase 3 Slice 2 retrieval and hydration."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qualify_pre_phase3_evidence import FROZEN_BENCHMARK_SHA256, normalize_text
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.indexing.lexical_contracts import LexicalIndexConfig
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase3.contracts import Slice2QueryRequest
from phase3.discovery import discover_candidates
from phase3.planner import decompose_query
from phase3.retrieval import Slice2Retriever
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext

SAVED_WORKSPACE = "pre-phase3-qual-ccea806"
WORKSPACE = "ws_slice2_ablation"


def _strict_type_match(target: dict, doc_id: str, kind: str, page: int | None, text: str) -> bool:
    return (
        page is not None and page == target["page"] and doc_id == target["document_id"]
        and kind == target["evidence_type"]
        and bool(target["anchors"])
        and all(normalize_text(a) in normalize_text(text) for a in target["anchors"])
    )


def _content_match(target: dict, doc_id: str, _kind: str, page: int | None, text: str) -> bool:
    return (
        page is not None and page == target["page"] and doc_id == target["document_id"]
        and bool(target["anchors"])
        and all(normalize_text(a) in normalize_text(text) for a in target["anchors"])
    )


def _eval_ranked(ranked_pairs, targets, records_map, matcher):
    first_ranks = []
    for t in targets:
        best_r = None
        for rank_idx, (doc_id, iid) in enumerate(ranked_pairs[:12], start=1):
            rec = records_map.get((doc_id, iid))
            if rec is None:
                continue
            if any(matcher(t, doc_id, rec.evidence_type, p, rec.text) for p in rec.page_refs):
                best_r = rank_idx
                break
        first_ranks.append(best_r)
    return first_ranks


def _metrics_from_ranks(per_target_ranks: list[int | None], eligible_flags: list[bool]) -> dict:
    elig_idx = [i for i, ok in enumerate(eligible_flags) if ok]

    def _calc(idxs: list[int]) -> dict:
        if not idxs:
            return {}
        n = len(idxs)
        return {
            "count": n,
            "recall_at_1": round(sum(1 for i in idxs if per_target_ranks[i] is not None and per_target_ranks[i] <= 1) / n, 4),
            "recall_at_5": round(sum(1 for i in idxs if per_target_ranks[i] is not None and per_target_ranks[i] <= 5) / n, 4),
            "recall_at_10": round(sum(1 for i in idxs if per_target_ranks[i] is not None and per_target_ranks[i] <= 10) / n, 4),
            "recall_at_12": round(sum(1 for i in idxs if per_target_ranks[i] is not None and per_target_ranks[i] <= 12) / n, 4),
            "mrr": round(sum((1.0 / per_target_ranks[i]) if per_target_ranks[i] is not None else 0.0 for i in idxs) / n, 4),
        }

    return {"all_targets": _calc(list(range(len(per_target_ranks)))), "eligible_pdf_targets": _calc(elig_idx)}


def run_ablation(archive: Path) -> dict:
    raw = (archive / "benchmark_cases.json").read_bytes()
    if sha256(raw).hexdigest() != FROZEN_BENCHMARK_SHA256:
        raise ValueError("Frozen benchmark SHA-256 mismatch")
    cases = json.loads(raw)["cases"]

    with TemporaryDirectory() as folder, ExitStack() as stack:
        root = Path(folder)
        copy2(archive / "store/commits.sqlite", root / "saved.sqlite")
        saved = stack.enter_context(closing(PublicationCommitStore(root / "saved.sqlite")))
        pointers = saved.list_active_pointers(SAVED_WORKSPACE)
        commits = stack.enter_context(closing(PublicationCommitStore(root / "commits.sqlite")))
        knowledge = stack.enter_context(closing(KnowledgeMapStore(root / "map.sqlite")))
        lexical = BM25LexicalIndexStore(path=root / "bm25")
        datasets = stack.enter_context(closing(DatasetRegistry(root / "datasets.sqlite")))
        provider = JsonlDatasetProvider(datasets)
        boundary = SQLiteWorkspaceBoundaryRepository(root / "boundary.sqlite")
        boundary.create_workspace("Offline ablation", "offline-owner", workspace_id=WORKSPACE)
        pipeline = CombinedBaselinePipeline(
            commit_store=commits, knowledge_map=knowledge, lexical_store=lexical,
            dataset_registry=datasets, dataset_provider=provider,
        )
        canonical = {}
        for pointer in pointers:
            if pointer.kind == "dataset":
                source = archive / "sources" / f"{pointer.document_id}.csv"
                pipeline.publish_dataset(
                    workspace_id=WORKSPACE, document_id=pointer.document_id, source_path=source,
                    artifact_output_root=root / "datasets", header_policy="first_row",
                )
            else:
                source = archive / "artifacts/pdfs" / pointer.search_key
                target = root / pointer.search_key
                target.mkdir()
                for name in ("blocks.json", "chunked.json", "repaired.md", "embedding_inputs.json"):
                    copy2(source / name, target / name)
                pipeline.publish_document(target, workspace_id=WORKSPACE)
                canonical[pointer.document_id] = json.loads((target / "chunked.json").read_bytes())["blocks"]

        active_ptrs = commits.list_active_pointers(WORKSPACE)
        all_gen_map = {p.search_key: p.bm25_generation for p in active_ptrs if p.bm25_generation}
        records_map = {
            (p.document_id, rec.input_id): rec
            for p in active_ptrs if p.bm25_generation
            for rec in lexical.list_generation_records(WORKSPACE, p.search_key, p.bm25_generation)
        }
        retriever = Slice2Retriever(commits, knowledge, lexical, boundary)
        caller = TrustedAuthContext(authorized_workspace_id=WORKSPACE, principal_id="offline-owner", access_policy_version="v1")
        lex_cfg = LexicalIndexConfig()

        arms = {k: {"strict_ranks": [], "content_ranks": [], "elig": [], "lat_ms": [], "ctx_bytes": []} for k in ("A", "B", "C", "D", "E")}
        canonical_e_strict, canonical_e_content = [], []
        arm_e_details = []
        per_target_rows = []

        for case in cases:
            targets = case["expected_targets"]
            elig = [t.get("page") is not None and t["document_id"] in canonical for t in targets]
            for arm_k in arms:
                arms[arm_k]["elig"].extend(elig)

            t0 = time.perf_counter()
            hits_a = lexical.search(lex_cfg, WORKSPACE, case["query"], limit=12, generation_by_document=all_gen_map)
            ms_a = (time.perf_counter() - t0) * 1000.0
            pairs_a = [(h.document, h.input_id) for h in hits_a]
            arms["A"]["strict_ranks"].extend(_eval_ranked(pairs_a, targets, records_map, _strict_type_match))
            arms["A"]["content_ranks"].extend(_eval_ranked(pairs_a, targets, records_map, _content_match))
            arms["A"]["lat_ms"].append(ms_a)
            arms["A"]["ctx_bytes"].append(sum(len((h.text or "").encode("utf-8")) for h in hits_a))

            t0 = time.perf_counter()
            plan = decompose_query(case["query"], max_requirements=6)
            pairs_b, seen_b, bytes_b = [], set(), 0
            for req in plan.requirements:
                if req.kind == "compare":
                    continue
                for h in lexical.search(lex_cfg, WORKSPACE, req.text, limit=12, generation_by_document=all_gen_map):
                    if (h.document, h.input_id) not in seen_b:
                        seen_b.add((h.document, h.input_id))
                        pairs_b.append((h.document, h.input_id))
                        bytes_b += len((h.text or "").encode("utf-8"))
            ms_b = (time.perf_counter() - t0) * 1000.0
            arms["B"]["strict_ranks"].extend(_eval_ranked(pairs_b, targets, records_map, _strict_type_match))
            arms["B"]["content_ranks"].extend(_eval_ranked(pairs_b, targets, records_map, _content_match))
            arms["B"]["lat_ms"].append(ms_b)
            arms["B"]["ctx_bytes"].append(bytes_b)

            t0 = time.perf_counter()
            eligible_kmap, soft_by_req, _ = discover_candidates(WORKSPACE, active_ptrs, knowledge, boundary, plan)
            pairs_c, seen_c, bytes_c = [], set(), 0
            for req in plan.requirements:
                if req.kind == "compare":
                    continue
                skeys = soft_by_req.get(req.id, [])
                gmap = {sk: eligible_kmap[sk][0].bm25_generation for sk in skeys if eligible_kmap[sk][0].bm25_generation}
                for h in (lexical.search(lex_cfg, WORKSPACE, req.text, limit=12, generation_by_document=gmap) if gmap else []):
                    if (h.document, h.input_id) not in seen_c:
                        seen_c.add((h.document, h.input_id))
                        pairs_c.append((h.document, h.input_id))
                        bytes_c += len((h.text or "").encode("utf-8"))
            ms_c = (time.perf_counter() - t0) * 1000.0
            arms["C"]["strict_ranks"].extend(_eval_ranked(pairs_c, targets, records_map, _strict_type_match))
            arms["C"]["content_ranks"].extend(_eval_ranked(pairs_c, targets, records_map, _content_match))
            arms["C"]["lat_ms"].append(ms_c)
            arms["C"]["ctx_bytes"].append(bytes_c)

            res_d = retriever.execute(caller, Slice2QueryRequest(query=case["query"], hydrate_context=False))
            pairs_d = [(h.document_id, h.input_id) for h in res_d.candidate_hits]
            arms["D"]["strict_ranks"].extend(_eval_ranked(pairs_d, targets, records_map, _strict_type_match))
            arms["D"]["content_ranks"].extend(_eval_ranked(pairs_d, targets, records_map, _content_match))
            arms["D"]["lat_ms"].append(res_d.telemetry.elapsed_ms)
            arms["D"]["ctx_bytes"].append(res_d.telemetry.context_bytes)

            res_e = retriever.execute(caller, Slice2QueryRequest(query=case["query"], hydrate_context=True))
            pairs_e = [(h.document_id, h.input_id) for h in res_e.candidate_hits]
            arms["E"]["strict_ranks"].extend(_eval_ranked(pairs_e, targets, records_map, _strict_type_match))
            arms["E"]["content_ranks"].extend(_eval_ranked(pairs_e, targets, records_map, _content_match))
            arms["E"]["lat_ms"].append(res_e.telemetry.elapsed_ms)
            arms["E"]["ctx_bytes"].append(res_e.telemetry.context_bytes)
            arm_e_details.append((case, res_e))

            for t in targets:
                m_strict = any(
                    _strict_type_match(t, ev.document_id, ev.evidence_type, t.get("page"), "\n".join(p.text for p in ev.passages if p.citation.page == t.get("page")))
                    for ev in res_e.evidence
                )
                m_content = any(
                    _content_match(t, ev.document_id, ev.evidence_type, t.get("page"), "\n".join(p.text for p in ev.passages if p.citation.page == t.get("page")))
                    for ev in res_e.evidence
                )
                canonical_e_strict.append(m_strict)
                canonical_e_content.append(m_content)

        arm_summary = {
            k: {
                "strict_type_metrics": _metrics_from_ranks(data["strict_ranks"], data["elig"]),
                "content_metrics": _metrics_from_ranks(data["content_ranks"], data["elig"]),
                "avg_latency_ms": round(sum(data["lat_ms"]) / len(data["lat_ms"]), 2),
                "avg_context_bytes": round(sum(data["ctx_bytes"]) / len(data["ctx_bytes"]), 1),
            }
            for k, data in arms.items()
        }
        elig_flags = arms["E"]["elig"]
        arm_summary["E_canonical_evidence"] = {
            "strict_all": round(sum(canonical_e_strict) / len(canonical_e_strict), 4),
            "strict_pdf": round(sum(v for v, ok in zip(canonical_e_strict, elig_flags) if ok) / sum(elig_flags), 4),
            "content_all": round(sum(canonical_e_content) / len(canonical_e_content), 4),
            "content_pdf": round(sum(v for v, ok in zip(canonical_e_content, elig_flags) if ok) / sum(elig_flags), 4),
            "strict_matched_count": sum(canonical_e_strict),
            "content_matched_count": sum(canonical_e_content),
        }

        failure_classes = Counter()
        abstentions = []
        t_idx = 0
        for case, res_e in arm_e_details:
            cid = case["case_id"]
            case_canon_all = True
            for t in case["expected_targets"]:
                cand_rank = arms["E"]["strict_ranks"][t_idx]
                cand_content_rank = arms["E"]["content_ranks"][t_idx]
                canon_ok = canonical_e_strict[t_idx]
                is_pdf = (t.get("page") is not None and t["document_id"] in canonical)
                if not canon_ok:
                    case_canon_all = False
                    if not is_pdf:
                        fc = "unsupported_route_capabilities"
                    elif cand_rank is None and cand_content_rank is not None:
                        fc = "scorer_mismatch"
                    elif cand_rank is not None:
                        fc = "hydration"
                    elif any(_content_match(t, doc_id, rec.evidence_type, p, rec.text) for (doc_id, _), rec in records_map.items() for p in rec.page_refs):
                        fc = "ranking"
                    else:
                        fc = "extraction_or_admission"
                    failure_classes[fc] += 1
                else:
                    fc = None
                per_target_rows.append({
                    "case_id": cid, "document_id": t["document_id"], "page": t.get("page"),
                    "evidence_type": t["evidence_type"], "eligible_pdf": is_pdf,
                    "strict_candidate_rank": cand_rank, "content_candidate_rank": cand_content_rank,
                    "canonical_strict_match": canon_ok, "canonical_content_match": canonical_e_content[t_idx],
                    "failure_class": fc,
                })
                t_idx += 1
            if not case["unanswerable"] and case["expected_targets"] and case_canon_all and res_e.status == "insufficient_evidence":
                abstentions.append({"case_id": cid, "category": case["category"], "planning_reasons": [r.planning_reason for r in res_e.plan.requirements]})

        return {
            "benchmark_sha256": FROZEN_BENCHMARK_SHA256,
            "provider_calls": 0,
            "arms": arm_summary,
            "failure_classes": dict(failure_classes),
            "evidence_conditioned_abstentions_count": len(abstentions),
            "evidence_conditioned_abstentions": abstentions,
            "per_target": per_target_rows,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / "kre-pre-phase3-qual-ccea806")
    args = parser.parse_args()
    print(json.dumps(run_ablation(args.archive.resolve()), indent=2))


if __name__ == "__main__":
    main()
