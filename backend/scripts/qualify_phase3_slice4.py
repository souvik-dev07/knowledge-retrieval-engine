"""Offline Slice 4 qualification over previously withheld CSV and IRS PDF table cases."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing, contextmanager
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from scripts.qualify_pre_phase3_evidence import FROZEN_BENCHMARK_SHA256
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase2.pipeline.canonical import CanonicalPublication
from phase3.hydration import verify_canonical_passage
from phase3.slice4_retrieval import Slice4QueryRequest, Slice4Retriever
from phase3.structured_contracts import ArithmeticPlan, ColumnPredicate, StructuredPlan
from phase3.structured_executor import execute_arithmetic_plan, execute_dataset_plan, execute_pdf_grid_plan
from scripts.benchmark_phase3_slice3 import _canonical_entries, _target_rank
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext

SAVED_WORKSPACE = "pre-phase3-qual-ccea806"
WORKSPACE = "ws_slice4_qual"


def _independent_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def frozen_cases(archive: Path) -> list[dict]:
    raw = (archive / "benchmark_cases.json").read_bytes()
    if sha256(raw).hexdigest() != FROZEN_BENCHMARK_SHA256:
        raise ValueError("Frozen benchmark hash mismatch")

    return json.loads(raw)["cases"]


@contextmanager
def replay_workspace(archive: Path):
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
        boundary.create_workspace("Slice 4 Qual", "offline-owner", workspace_id=WORKSPACE)
        pipeline = CombinedBaselinePipeline(
            commit_store=commits,
            knowledge_map=knowledge,
            lexical_store=lexical,
            dataset_registry=datasets,
            dataset_provider=provider,
        )

        csv_sources: dict[str, Path] = {}
        pinned = {}
        canonical = {}
        for pointer in pointers:
            if pointer.kind == "dataset":
                source = archive / "sources" / f"{pointer.document_id}.csv"
                if sha256(source.read_bytes()).hexdigest() != pointer.source_version:
                    raise ValueError(f"Saved dataset source digest mismatch: {pointer.document_id}")
                csv_sources[pointer.document_id] = source
                out = pipeline.publish_dataset(
                    workspace_id=WORKSPACE,
                    document_id=pointer.document_id,
                    source_path=source,
                    artifact_output_root=root / "datasets",
                    header_policy="first_row",
                )
            else:
                source = archive / "artifacts/pdfs" / pointer.search_key
                publication = CanonicalPublication.capture(
                    source, (pointer.document_id, pointer.source_version, pointer.published_version),
                )
                if pointer.canonical_digest and publication.digest != pointer.canonical_digest:
                    raise ValueError(f"Saved PDF digest mismatch for {pointer.document_id}")
                canonical[pointer.document_id] = json.loads(publication.chunked)
                target = root / "pdfs" / pointer.search_key
                target.mkdir(parents=True, exist_ok=True)
                for name in ("blocks.json", "chunked.json", "repaired.md", "embedding_inputs.json"):
                    copy2(source / name, target / name)
                out = pipeline.publish_document(target, workspace_id=WORKSPACE, allow_degraded_lexical=True)
            if out.failure_reason or not out.commit_pointer:
                raise ValueError(f"Publication failed for {pointer.document_id}: {out.failure_reason}")
            pinned[pointer.document_id] = out.commit_pointer

        yield root, commits, knowledge, lexical, provider, boundary, pipeline, csv_sources, pinned, canonical


def qualify(archive: Path) -> dict:
    cases = frozen_cases(archive)
    with replay_workspace(archive) as environment:
        _, commits, knowledge, lexical, provider, boundary, _, csv_sources, pinned, canonical = environment
        retriever = Slice4Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider)
        caller = TrustedAuthContext(
            authorized_workspace_id=WORKSPACE,
            principal_id="offline-owner",
            access_policy_version="v1",
        )

        pop_source = csv_sources["world_bank_population"]
        population = _independent_csv_rows(pop_source)
        count = StructuredPlan(plan_id="population-count", source_kind="dataset",
                               document_id="world_bank_population", operation="count")

        def manual_query(plan: StructuredPlan):
            pointer = pinned[plan.document_id]
            if plan.source_kind == "dataset":
                return execute_dataset_plan(provider, WORKSPACE, pointer, plan, requirement_id="manual")
            return execute_pdf_grid_plan(commits, pointer, plan, requirement_id="manual")

        def count_lineage_matches(result) -> bool:
            # Independent COUNT(*) replay from Python CSV record numbers, without executor helpers.
            digest = sha256()
            with pop_source.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                next(reader)
                for _ in reader:
                    row = [None, reader.line_num, None, [], []]
                    encoded = json.dumps(row, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
                    digest.update(sha256(encoded).digest())
            return (
                result.status == "supported" and result.complete and result.scalar_value == str(len(population))
                and len(result.lineage) == 1 and result.lineage[0].selection_sha256 == digest.hexdigest()
                and result.lineage[0].matched_rows == len(population)
            )

        manual = []

        def record(name, passed, result):
            manual.append({"fixture": name, "passed": passed, "status": result.status, "reason": result.reason,
                           "scanned_rows": result.scanned_rows, "matched_rows": result.matched_rows,
                           "scalar": result.scalar_value, "ratio": result.exact_ratio})

        total = manual_query(count)
        record("population count and independent lineage", count_lineage_matches(total), total)

        for document, filters, column in (
            ("world_bank_population", {"Country Code": "ABW", "Year": "1960"}, "Value"),
            ("world_bank_population", {"Country Code": "ZWE", "Year": "2025"}, "Value"),
            ("unseen_gdp", {"Country Code": "ABW", "Year": "1986"}, "Value"),
            ("unseen_gdp", {"Country Code": "ZWE", "Year": "2025"}, "Value"),
            ("unseen_sp500", {"Date": "1871-01-01"}, "Consumer Price Index"),
            ("unseen_sp500", {"Date": "2026-12-01"}, "PE10"),
        ):
            plan = StructuredPlan(
                plan_id=f"record-{len(manual)}", source_kind="dataset", document_id=document, operation="select",
                select_columns=(column,), predicates=tuple(ColumnPredicate(column=key, op="eq", value=value)
                                                         for key, value in filters.items()),
            )
            rows = _independent_csv_rows(csv_sources[document])
            expected = [Decimal(row[column]) for row in rows if all(row[k] == v for k, v in filters.items())]
            result = manual_query(plan)
            actual = [Decimal(row[column]) for row in result.rows]
            record(f"{document} projected selection {len(manual)}", result.complete and expected == actual, result)

        left = StructuredPlan(plan_id="gdp", source_kind="dataset", document_id="unseen_gdp", operation="sum",
                              target_column="Value", predicates=(ColumnPredicate(column="Country Code", op="eq", value="ZWE"),))
        right = left.model_copy(update={"plan_id": "population", "document_id": "world_bank_population"})
        ratio = execute_arithmetic_plan(
            requirement_id="manual", plan=ArithmeticPlan(plan_id="ratio", op="ratio", left=left, right=right),
            left_result=manual_query(left), right_result=manual_query(right),
        )
        record("unknown units across datasets", ratio.status == "unsupported" and ratio.reason == "unknown_operand_unit", ratio)

        root_block, next_block = "panel-table-3-3960-6216", "panel-table-4-420-7590"
        for block, lower, continuations in (
            (root_block, "2975", ()), (next_block, "3000", ()),
            ("panel-table-6-2190-7590", "25300", ()),
            ("panel-table-6-2190-7590", "25200", ()),
            (root_block, "3000", (next_block,)),
        ):
            plan = StructuredPlan(
                plan_id=f"grid-{len(manual)}", source_kind="pdf_table", document_id="irs_tax_tables",
                block_id=block, continuation_block_ids=continuations, operation="select",
                select_columns=("At least", "Single"),
                predicates=(ColumnPredicate(column="At least", op="eq", value=lower),),
            )
            result = manual_query(plan)
            if continuations:
                passed = result.reason == "table_continuation_identity_or_coverage_mismatch"
            else:
                source_block = canonical[plan.document_id]["blocks"][block]
                expected_rows = []
                for row in source_block["rows"]:
                    cells = row["cells"] if isinstance(row, dict) else row
                    texts = [cell.get("text", cell.get("content", "")) if isinstance(cell, dict) else cell for cell in cells]
                    if texts[0].replace(",", "") == lower:
                        expected_rows.append({"At least": texts[0], "Single": texts[2]})
                passed = result.complete and bool(expected_rows) and list(result.rows) == expected_rows and all(
                    citation.block_id == block and citation.page == source_block["page"]
                    for citation in result.row_citations
                )
            record(f"PDF grid {block} at {lower}" + (" rejected unbound join" if continuations else ""), passed, result)

        original = []
        for case in cases:
            result = retriever.execute(caller, Slice4QueryRequest(query=case["query"]), query_id=case["case_id"])
            if result.telemetry.retrieval_telemetry.provider_calls:
                raise ValueError("Provider call in offline original-question replay")
            for evidence in (*result.evidence, *result.claim_evidence):
                artifact = canonical[evidence.document_id]
                pointer = pinned[evidence.document_id]
                if not evidence.passages or any(
                    part.citation.artifact_sha256 != pointer.canonical_digest
                    or part.citation.publication_id != pointer.publication_id
                    or not verify_canonical_passage(part, {evidence.document_id: artifact["blocks"]}, artifact["filename"])
                    for part in evidence.passages
                ):
                    raise ValueError(f"Unbound canonical passage in {case['case_id']}")
            checked = [count_lineage_matches(sr) if sr.document_id == count.document_id and sr.operation == "count"
                       else None for sr in result.structured_results]
            entries = _canonical_entries(result.evidence, primary_only=True)
            # The frozen answers are first consulted here, after execution has finished.
            target_matches = [
                (_target_rank(target, entries, strict=True) is not None) if target["page"] is not None else any(
                    check is True and sr.document_id == target["document_id"]
                    and bool(target["anchors"]) and all(anchor == sr.scalar_value for anchor in target["anchors"])
                    for sr, check in zip(result.structured_results, checked, strict=True)
                )
                for target in case["expected_targets"]
            ]
            original.append({
                "case_id": case["case_id"], "status": result.status, "reason": result.reason,
                "coverage": [
                    {"requirement_id": item.requirement_id, "status": item.status, "reason": item.reason,
                     "verified_support_count": len(item.evidence_ids)}
                    for item in result.coverage
                ],
                "structured": [
                    {"status": sr.status, "reason": sr.reason, "document_id": sr.document_id, "operation": sr.operation,
                     "matched_rows": sr.matched_rows, "scanned_rows": sr.scanned_rows, "scalar": sr.scalar_value,
                     "lineage_verified_by_csv": check}
                    for sr, check in zip(result.structured_results, checked, strict=True)
                ],
                "candidate_hits": len(result.candidate_hits),
                "canonical_passages": sum(len(ev.passages) for ev in result.evidence),
                "frozen_target_matches": target_matches,
                "provider_calls": result.telemetry.retrieval_telemetry.provider_calls,
            })

        return {
            "benchmark_sha256": FROZEN_BENCHMARK_SHA256,
            "manual_plan_executor": {"checks": manual, "passed": sum(item["passed"] for item in manual)},
            "original_question_end_to_end": {
                "cases": original, "answered": sum(item["status"] == "answered" for item in original),
                "partial": sum(item["status"] == "partial" for item in original),
                "frozen_targets_matched": sum(sum(item["frozen_target_matches"]) for item in original),
                "independently_verified_structured_results": sum(
                    row["lineage_verified_by_csv"] is True for item in original for row in item["structured"]
                ),
                "unanswerable_answered": [case["case_id"] for case, item in zip(cases, original, strict=True)
                                         if case["unanswerable"] and item["status"] in ("answered", "partial")],
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = qualify(args.archive)
    encoded = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
