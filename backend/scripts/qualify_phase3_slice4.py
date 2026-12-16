"""Offline Slice 4 qualification over previously withheld CSV and IRS PDF table cases."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from qualify_pre_phase3_evidence import FROZEN_BENCHMARK_SHA256
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase3.slice4_retrieval import Slice4QueryRequest, Slice4Retriever
from phase3.structured_contracts import ArithmeticPlan, ColumnPredicate, StructuredPlan
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext

SAVED_WORKSPACE = "pre-phase3-qual-ccea806"
WORKSPACE = "ws_slice4_qual"


def _independent_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def qualify(archive: Path) -> dict:
    raw = (archive / "benchmark_cases.json").read_bytes()
    if sha256(raw).hexdigest() != FROZEN_BENCHMARK_SHA256:
        raise ValueError("Frozen benchmark hash mismatch")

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
                target = root / "pdfs" / pointer.search_key
                target.mkdir(parents=True, exist_ok=True)
                for name in ("blocks.json", "chunked.json", "repaired.md", "embedding_inputs.json"):
                    copy2(source / name, target / name)
                out = pipeline.publish_document(target, workspace_id=WORKSPACE, allow_degraded_lexical=True)
            if out.failure_reason or not out.commit_pointer:
                raise ValueError(f"Publication failed for {pointer.document_id}: {out.failure_reason}")

        retriever = Slice4Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider)
        caller = TrustedAuthContext(
            authorized_workspace_id=WORKSPACE,
            principal_id="offline-owner",
            access_policy_version="v1",
        )

        pop_rows = _independent_csv_rows(csv_sources["world_bank_population"])
        gdp_rows = _independent_csv_rows(csv_sources["unseen_gdp"])
        sp_rows = _independent_csv_rows(csv_sources["unseen_sp500"])

        checks: list[dict] = []

        def record(case_id: str, passed: bool, detail: dict) -> None:
            checks.append({"case_id": case_id, "passed": passed, **detail})

        # CSV row lookups & aggregates
        q42 = retriever.execute(
            caller,
            Slice4QueryRequest(
                query="population dataset Aruba ABW 1960",
                structured_plans={
                    "req-1": StructuredPlan(
                        plan_id="q42",
                        source_kind="dataset",
                        document_id="world_bank_population",
                        operation="select",
                        select_columns=("Country Name", "Country Code", "Year", "Value"),
                        predicates=(
                            ColumnPredicate(column="Country Code", op="eq", value="ABW"),
                            ColumnPredicate(column="Year", op="eq", value="1960"),
                        ),
                    )
                },
            ),
        )
        exp_q42 = [r for r in pop_rows if r["Country Code"] == "ABW" and r["Year"] == "1960"][0]
        got_q42 = q42.structured_results[0].rows[0]
        record("Q42", got_q42["Value"] == exp_q42["Value"] and q42.structured_results[0].complete, {
            "expected": exp_q42["Value"], "actual": got_q42["Value"], "scanned": q42.structured_results[0].scanned_rows,
        })

        q43 = retriever.execute(
            caller,
            Slice4QueryRequest(
                query="population Zimbabwe ZWE 2025",
                structured_plans={
                    "req-1": StructuredPlan(
                        plan_id="q43",
                        source_kind="dataset",
                        document_id="world_bank_population",
                        operation="select",
                        select_columns=("Country Name", "Country Code", "Year", "Value"),
                        predicates=(
                            ColumnPredicate(column="Country Code", op="eq", value="ZWE"),
                            ColumnPredicate(column="Year", op="eq", value="2025"),
                        ),
                    )
                },
            ),
        )
        exp_q43 = [r for r in pop_rows if r["Country Code"] == "ZWE" and r["Year"] == "2025"][0]
        got_q43 = q43.structured_results[0].rows[0]
        record("Q43", got_q43["Value"] == exp_q43["Value"], {"expected": exp_q43["Value"], "actual": got_q43["Value"]})

        q44 = retriever.execute(
            caller,
            Slice4QueryRequest(
                query="Count rows in world_bank_population",
                structured_plans={
                    "req-1": StructuredPlan(
                        plan_id="q44", source_kind="dataset", document_id="world_bank_population", operation="count"
                    )
                },
            ),
        )
        record("Q44", q44.structured_results[0].scalar_value == str(len(pop_rows)), {
            "expected": str(len(pop_rows)), "actual": q44.structured_results[0].scalar_value,
        })

        q46 = retriever.execute(
            caller,
            Slice4QueryRequest(
                query="gdp Aruba ABW 1986",
                structured_plans={
                    "req-1": StructuredPlan(
                        plan_id="q46",
                        source_kind="dataset",
                        document_id="unseen_gdp",
                        operation="select",
                        select_columns=("Country Name", "Country Code", "Year", "Value"),
                        predicates=(
                            ColumnPredicate(column="Country Code", op="eq", value="ABW"),
                            ColumnPredicate(column="Year", op="eq", value="1986"),
                        ),
                    )
                },
            ),
        )
        exp_q46 = [r for r in gdp_rows if r["Country Code"] == "ABW" and r["Year"] == "1986"][0]
        got_q46 = q46.structured_results[0].rows[0]
        record("Q46", Decimal(got_q46["Value"]) == Decimal(exp_q46["Value"]), {
            "expected": exp_q46["Value"], "actual": got_q46["Value"],
        })

        q47 = retriever.execute(
            caller,
            Slice4QueryRequest(
                query="gdp Zimbabwe ZWE 2025",
                structured_plans={
                    "req-1": StructuredPlan(
                        plan_id="q47",
                        source_kind="dataset",
                        document_id="unseen_gdp",
                        operation="select",
                        select_columns=("Country Name", "Country Code", "Year", "Value"),
                        predicates=(
                            ColumnPredicate(column="Country Code", op="eq", value="ZWE"),
                            ColumnPredicate(column="Year", op="eq", value="2025"),
                        ),
                    )
                },
            ),
        )
        exp_q47 = [r for r in gdp_rows if r["Country Code"] == "ZWE" and r["Year"] == "2025"][0]
        got_q47 = q47.structured_results[0].rows[0]
        record("Q47", Decimal(got_q47["Value"]) == Decimal(exp_q47["Value"]), {
            "expected": exp_q47["Value"], "actual": got_q47["Value"],
        })

        q50 = retriever.execute(
            caller,
            Slice4QueryRequest(
                query="sp500 1871-01-01",
                structured_plans={
                    "req-1": StructuredPlan(
                        plan_id="q50",
                        source_kind="dataset",
                        document_id="unseen_sp500",
                        operation="select",
                        select_columns=("Date", "SP500", "Dividend", "Earnings", "Consumer Price Index"),
                        predicates=(ColumnPredicate(column="Date", op="eq", value="1871-01-01"),),
                    )
                },
            ),
        )
        exp_q50 = [r for r in sp_rows if r["Date"] == "1871-01-01"][0]
        got_q50 = q50.structured_results[0].rows[0]
        record("Q50", got_q50["SP500"] == exp_q50["SP500"] and got_q50["Consumer Price Index"] == exp_q50["Consumer Price Index"], {
            "expected": exp_q50["SP500"], "actual": got_q50["SP500"],
        })

        q51 = retriever.execute(
            caller,
            Slice4QueryRequest(
                query="sp500 2026-12-01 PE10",
                structured_plans={
                    "req-1": StructuredPlan(
                        plan_id="q51",
                        source_kind="dataset",
                        document_id="unseen_sp500",
                        operation="select",
                        select_columns=("Date", "SP500", "PE10"),
                        predicates=(ColumnPredicate(column="Date", op="eq", value="2026-12-01"),),
                    )
                },
            ),
        )
        exp_q51 = [r for r in sp_rows if r["Date"] == "2026-12-01"][0]
        got_q51 = q51.structured_results[0].rows[0]
        record("Q51", got_q51["SP500"] == exp_q51["SP500"] and got_q51["PE10"] == exp_q51["PE10"], {
            "expected": exp_q51["PE10"], "actual": got_q51["PE10"],
        })

        # Cross-dataset arithmetic (Q57-style): ZWE 2025 GDP / ZWE 2025 Population
        exp_zwe_gdp = Decimal([r for r in gdp_rows if r["Country Code"] == "ZWE" and r["Year"] == "2025"][0]["Value"])
        exp_zwe_pop = Decimal([r for r in pop_rows if r["Country Code"] == "ZWE" and r["Year"] == "2025"][0]["Value"])
        exp_ratio = (exp_zwe_gdp / exp_zwe_pop).quantize(Decimal("0.01"))
        q57 = retriever.execute(
            caller,
            Slice4QueryRequest(
                query="Compare Zimbabwe 2025 GDP per capita",
                structured_plans={
                    "req-1": ArithmeticPlan(
                        plan_id="q57_zwe",
                        op="ratio",
                        display_scale=2,
                        left=StructuredPlan(
                            plan_id="gdp_zwe",
                            source_kind="dataset",
                            document_id="unseen_gdp",
                            operation="sum",
                            target_column="Value",
                            predicates=(
                                ColumnPredicate(column="Country Code", op="eq", value="ZWE"),
                                ColumnPredicate(column="Year", op="eq", value="2025"),
                            ),
                        ),
                        right=StructuredPlan(
                            plan_id="pop_zwe",
                            source_kind="dataset",
                            document_id="world_bank_population",
                            operation="sum",
                            target_column="Value",
                            predicates=(
                                ColumnPredicate(column="Country Code", op="eq", value="ZWE"),
                                ColumnPredicate(column="Year", op="eq", value="2025"),
                            ),
                        ),
                    )
                },
            ),
        )
        record("Q57_ZWE_RATIO", q57.structured_results[0].scalar_value == str(exp_ratio), {
            "expected": str(exp_ratio), "actual": q57.structured_results[0].scalar_value,
        })

        # Verified IRS PDF grid lookups (Q13, Q14, Q15, Q16, Q55)
        irs_cases = [
            ("Q13", "panel-table-3-3960-6216", (), "At least", "2,975", "Single", "299"),
            ("Q14", "panel-table-3-3960-6216", ("panel-table-4-420-7590",), "At least", "3,000", "Single", "303"),
            ("Q15", "panel-table-6-2190-7590", (), "At least", "25,300", "Single", "2,807"),
            ("Q16", "panel-table-6-2190-7590", (), "At least", "25,200", "Single", "2,795"),
            ("Q55", "panel-table-6-2190-7590", (), "At least", "25,300", "Single", "2,807"),
        ]
        for cid, bid, cont_ids, filter_col, filter_val, target_col, expected in irs_cases:
            res = retriever.execute(
                caller,
                Slice4QueryRequest(
                    query=f"Tax Table {filter_val}",
                    structured_plans={
                        "req-1": StructuredPlan(
                            plan_id=cid.lower(),
                            source_kind="pdf_table",
                            document_id="irs_tax_tables",
                            block_id=bid,
                            continuation_block_ids=cont_ids,
                            operation="select",
                            select_columns=(filter_col, target_col),
                            predicates=(ColumnPredicate(column=filter_col, op="eq", value=filter_val),),
                        )
                    },
                ),
            )
            sr = res.structured_results[0]
            actual = sr.rows[0][target_col] if sr.rows else None
            has_coords = bool(sr.row_citations and sr.row_citations[0].cell_coordinates)
            record(cid, sr.status == "supported" and actual == expected and has_coords, {
                "expected": expected, "actual": actual, "page": sr.row_citations[0].page if sr.row_citations else None,
            })

        # Zero-row delivery fence check after tombstone
        zero_req = Slice4QueryRequest(
            query="Filter missing country",
            structured_plans={
                "req-1": StructuredPlan(
                    plan_id="zero_fence",
                    source_kind="dataset",
                    document_id="world_bank_population",
                    operation="select",
                    predicates=(ColumnPredicate(column="Country Code", op="eq", value="ZZZ"),),
                )
            },
        )
        zero_ok = retriever.execute(caller, zero_req)
        boundary.record_source_tombstone(WORKSPACE, "world_bank_population", "offline-owner")
        zero_revoked = retriever.execute(caller, zero_req)
        record("ZERO_ROW_FENCE", zero_ok.status == "answered" and zero_ok.structured_results[0].matched_rows == 0 and zero_revoked.status == "unavailable", {
            "active_status": zero_ok.status, "revoked_status": zero_revoked.status,
        })

        return {
            "benchmark_sha256": FROZEN_BENCHMARK_SHA256,
            "total_checks": len(checks),
            "passed_checks": sum(1 for c in checks if c["passed"]),
            "checks": checks,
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
