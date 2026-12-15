"""Replay the frozen Phase 3 benchmark against temporary BM25 publications."""

import argparse
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from qualify_pre_phase3_evidence import FROZEN_BENCHMARK_SHA256, normalize_text
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase3.contracts import Slice2QueryRequest
from phase3.retrieval import Slice2Retriever
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext

SAVED_WORKSPACE = "pre-phase3-qual-ccea806"
WORKSPACE = "ws_slice2_replay"



def _matches(target, document_id, kind, page, text):
    return (
        page is not None and page == target["page"] and document_id == target["document_id"]
        and kind == target["evidence_type"]
        and bool(target["anchors"])
        and all(normalize_text(anchor) in normalize_text(text) for anchor in target["anchors"])
    )


def _canonical_match(target, evidence):
    for candidate in evidence:
        on_page = [part.text for part in candidate.passages if part.citation.page == target["page"]]
        if _matches(target, candidate.document_id, candidate.evidence_type, target["page"], "\n".join(on_page)):
            return True
    return False


def _valid_passage(part, canonical):
    citation = part.citation
    block = canonical.get(citation.document_id, {}).get(citation.block_id)
    if not block or block.get("status") != "evidence":
        return False
    digest_ok = sha256(part.text.encode()).hexdigest() == citation.passage_sha256
    if citation.start is None and citation.end is None and citation.row_index is not None:
        return (
            block.get("type") == "table"
            and block.get("grid_verified") is not False
            and block.get("page") == citation.page
            and digest_ok
        )
    if not isinstance(block.get("content"), str) or citation.start is None or citation.end is None:
        return False
    start, end = citation.start, citation.end
    content = block["content"]
    ranges = block.get("source_spans")
    physical = (
        any(span["page"] == citation.page and span["start"] <= start < end <= span["end"] for span in ranges)
        if ranges is not None else block["page"] == citation.page
    )
    return physical and 0 <= start < end <= len(content) and content[start:end] == part.text and digest_ok


def _unsupported_claims(result, canonical):
    """Audit asserted coverage for missing, extraneous, or unbound claim sources."""
    claims = {f"{ev.document_id}:{ev.evidence_id}" for ev in result.claim_evidence
              if ev.passages and all(_valid_passage(part, canonical) for part in ev.passages)}
    requirements = {req.id: req for req in result.plan.requirements}
    supported = [cov for cov in result.coverage if cov.status == "supported"]
    invalid_coverage = sum(
        (not cov.evidence_ids or not set(cov.evidence_ids) <= claims
         or requirements[cov.requirement_id].planning_reason is not None)
        for cov in supported
    )
    supported_ids = {cov.requirement_id for cov in supported}
    unattached = sum(ev.requirement_id not in supported_ids for ev in result.claim_evidence)
    return invalid_coverage + unattached


def _summary(rows, mode):
    runs = [row[mode] for row in rows]
    targets = sum(len(run["canonical_target_matches"]) for run in runs)
    eligible = sum(sum(run["eligible_targets"]) for run in runs)

    def recall(key):
        return {
            "matched": sum(sum(run[key]) for run in runs),
            "all_target_recall": round(sum(sum(run[key]) for run in runs) / targets, 4) if targets else None,
            "pdf_target_recall": round(sum(sum(run[key]) for run in runs) / eligible, 4) if eligible else None,
        }

    return {
        "cases": len(rows), "frozen_targets": targets, "eligible_pdf_targets": eligible,
        "candidate_evidence": recall("candidate_target_matches"),
        "canonical_evidence": recall("canonical_target_matches"),
        "claim_evidence": recall("claim_target_matches"),
        "supported_requirements": sum(sum(cov["status"] == "supported" for cov in run["coverage"]) for run in runs),
        "requirements": sum(len(run["coverage"]) for run in runs),
        "unsupported_claims": sum(run["unsupported_claims"] for run in runs),
        "unanswerable_with_supported_requirements": sum(run["unanswerable_with_support"] for run in runs),
        "answerable_cases": sum(not row["unanswerable"] for row in rows),
        "label_false_abstentions": sum(not row["unanswerable"] and row[mode]["status"] == "insufficient_evidence"
                                       for row in rows),
        "oracle_false_abstentions": sum(run["oracle_false_abstention"] for run in runs),
        "max_hydrated_anchors": max(run["anchors"] for run in runs),
        "structurally_expanded_passages": sum(run["structurally_expanded_passages"] for run in runs),
    }

def replay(archive: Path) -> dict:
    raw = (archive / "benchmark_cases.json").read_bytes()
    if sha256(raw).hexdigest() != FROZEN_BENCHMARK_SHA256:
        raise ValueError("Frozen benchmark hash mismatch")
    cases = json.loads(raw)["cases"]
    with TemporaryDirectory() as folder, ExitStack() as stack:
        root = Path(folder)
        copy2(archive / "store/commits.sqlite", root / "saved.sqlite")
        saved = stack.enter_context(closing(PublicationCommitStore(root / "saved.sqlite")))
        pointers = saved.list_active_pointers(SAVED_WORKSPACE)
        if {t["document_id"] for c in cases for t in c["expected_targets"]} - {p.document_id for p in pointers}:
            raise ValueError("Missing frozen commit pointers")
        commits = stack.enter_context(closing(PublicationCommitStore(root / "commits.sqlite")))
        knowledge = stack.enter_context(closing(KnowledgeMapStore(root / "map.sqlite")))
        lexical = BM25LexicalIndexStore(path=root / "bm25")
        datasets = stack.enter_context(closing(DatasetRegistry(root / "datasets.sqlite")))
        provider = JsonlDatasetProvider(datasets)
        boundary = SQLiteWorkspaceBoundaryRepository(root / "boundary.sqlite")
        boundary.create_workspace("Offline replay", "offline-owner", workspace_id=WORKSPACE)
        pipeline = CombinedBaselinePipeline(
            commit_store=commits, knowledge_map=knowledge, lexical_store=lexical,
            dataset_registry=datasets, dataset_provider=provider,
        )
        canonical = {}
        for pointer in pointers:
            if pointer.kind == "dataset":
                source = archive / "sources" / f"{pointer.document_id}.csv"
                if sha256(source.read_bytes()).hexdigest() != pointer.source_version:
                    raise ValueError(f"Saved dataset source digest mismatch: {pointer.document_id}")
                outcome = pipeline.publish_dataset(
                    workspace_id=WORKSPACE, document_id=pointer.document_id, source_path=source,
                    artifact_output_root=root / "datasets", header_policy="first_row",
                )
            else:
                source = archive / "artifacts/pdfs" / pointer.search_key
                target = root / pointer.search_key
                target.mkdir()
                for name in ("blocks.json", "chunked.json", "repaired.md", "embedding_inputs.json"):
                    copy2(source / name, target / name)
                outcome = pipeline.publish_document(target, workspace_id=WORKSPACE)
                canonical[pointer.document_id] = json.loads((target / "chunked.json").read_bytes())["blocks"]
            if outcome.failure_reason or not outcome.commit_pointer:
                raise ValueError(f"Offline publication failed for {pointer.document_id}: {outcome.failure_reason}")
        retriever = Slice2Retriever(commits, knowledge, lexical, boundary)
        caller = TrustedAuthContext(authorized_workspace_id=WORKSPACE, principal_id="offline-owner",
                                    access_policy_version="v1")
        records = {
            (p.document_id, record.input_id): record
            for p in commits.list_active_pointers(WORKSPACE) if p.bm25_generation
            for record in lexical.list_generation_records(WORKSPACE, p.search_key, p.bm25_generation)
        }
        rows = []
        for case in cases:
            modes = {}
            for label, hydrate in (("literal", False), ("expanded", True)):
                result = retriever.execute(caller, Slice2QueryRequest(query=case["query"], hydrate_context=hydrate))
                assert result.telemetry.provider_calls == 0
                targets = case["expected_targets"]
                ranked = [(hit.document_id, records[(hit.document_id, hit.input_id)])
                          for hit in result.candidate_hits]
                candidates = [any(
                    _matches(target, document, rec.evidence_type, page, rec.text)
                    for document, rec in ranked
                    for page in rec.page_refs
                ) for target in targets]
                canonical_matches = [_canonical_match(target, result.evidence) for target in targets]
                claim_matches = [_canonical_match(target, result.claim_evidence) for target in targets]
                unsupported = _unsupported_claims(result, canonical)
                if any(not _valid_passage(part, canonical) for ev in result.evidence for part in ev.passages):
                    raise ValueError(f"Unbound canonical evidence in {case['case_id']}")
                canonical_citations = {c.citation_id: c for ev in result.evidence for c in ev.citations}
                pages = {}
                for citation in canonical_citations.values():
                    pages.setdefault((citation.document_id, citation.page), citation)
                sampled = set([(t["document_id"], t["page"]) for t in targets])
                if pages:
                    sampled.add(next(iter(pages)))
                modes[label] = {
                    "status": result.status, "reason": result.reason,
                    "coverage": [{"status": c.status, "reason": c.reason} for c in result.coverage],
                    "eligible_targets": [t["page"] is not None and t["document_id"] in canonical for t in targets],
                    "candidate_target_matches": candidates, "canonical_target_matches": canonical_matches,
                    "claim_target_matches": claim_matches, "anchors": result.telemetry.hydrated_anchors,
                    "candidate_target_pages": [any(
                        doc == t["document_id"] and t["page"] in rec.page_refs for doc, rec in ranked
                    ) for t in targets],
                    "canonical_target_pages": [(t["document_id"], t["page"]) in pages for t in targets],
                    "canonical_passages": len(canonical_citations),
                    "structurally_expanded_passages": len({
                        part.citation.citation_id for ev in result.evidence for part in ev.passages
                        if part.role != "primary"
                    }),
                    "unsupported_claims": unsupported,
                    "unanswerable_with_support": case["unanswerable"] and any(
                        c.status == "supported" for c in result.coverage
                    ),
                    "oracle_false_abstention": (
                        not case["unanswerable"] and bool(canonical_matches) and all(canonical_matches)
                        and result.status == "insufficient_evidence"
                    ),
                    "page_locator_samples": [{"document_id": c.document_id, "page": c.page, "block_id": c.block_id,
                                   "start": c.start, "end": c.end, "passage_sha256": c.passage_sha256}
                                             for key, c in pages.items() if key in sampled],
                }
            rows.append({"case_id": case["case_id"], "category": case["category"],
                         "unanswerable": case["unanswerable"], **modes})
    return {
        "benchmark_sha256": FROZEN_BENCHMARK_SHA256, "provider_calls": 0,
        "summary": {mode: _summary(rows, mode) for mode in ("literal", "expanded")}, "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / "kre-pre-phase3-qual-ccea806")
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.archive.resolve()), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Slice 2 replay failed: {error}\n")


if __name__ == "__main__":
    main()
