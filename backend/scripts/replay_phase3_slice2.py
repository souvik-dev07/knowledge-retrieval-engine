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
            if outcome.failure_reason or not outcome.commit_pointer:
                raise ValueError(f"Offline publication failed for {pointer.document_id}: {outcome.failure_reason}")
        retriever = Slice2Retriever(commits, knowledge, lexical, boundary)
        caller = TrustedAuthContext(authorized_workspace_id=WORKSPACE, principal_id="offline-owner",
                                    access_policy_version="v1")
        rows = []
        for case in cases:
            modes = {}
            for label, hydrate in (("literal", False), ("expanded", True)):
                result = retriever.execute(caller, Slice2QueryRequest(query=case["query"], hydrate_context=hydrate))
                assert result.telemetry.provider_calls == 0
                matched = []
                for target in case["expected_targets"]:
                    eligible = [
                        ev for ev in result.evidence if ev.document_id == target["document_id"]
                        and ev.evidence_type == target["evidence_type"]
                        and target["page"] is not None and ev.pages == (target["page"],)
                    ]
                    matched.append(any(
                        all(normalize_text(anchor) in normalize_text(ev.text) for anchor in target["anchors"])
                        for ev in eligible
                    ))
                modes[label] = {
                    "status": result.status, "reason": result.reason,
                    "coverage": [{"status": c.status, "reason": c.reason} for c in result.coverage],
                    "matched_targets": matched, "anchors": result.telemetry.hydrated_anchors,
                    "citations": [{"document_id": c.document_id, "page": c.page, "block_id": c.block_id,
                                   "start": c.start, "end": c.end, "passage_sha256": c.passage_sha256}
                                  for c in result.citations],
                }
            rows.append({"case_id": case["case_id"], "category": case["category"], **modes})
    return {"benchmark_sha256": FROZEN_BENCHMARK_SHA256, "provider_calls": 0, "cases": rows}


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
