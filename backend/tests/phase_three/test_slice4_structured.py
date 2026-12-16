"""Offline tests for Phase 3 Slice 4 typed structured execution and mixed retrieval."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from phase1.datasets.contracts import Cell, ColumnProfile, DatasetManifest, RowRecord, SheetProfile
from phase2.chunking.service import ContextAwareChunker
from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline import CombinedBaselinePipeline, PublicationCommitStore
from phase3.slice4_retrieval import Slice4QueryRequest, Slice4Retriever
from phase3.structured_contracts import (
    ArithmeticPlan,
    ColumnPredicate,
    SortKey,
    StructuredPlan,
)
from phase3.structured_executor import (
    execute_arithmetic_plan,
    execute_dataset_plan,
    execute_pdf_grid_plan,
)
from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext


def _auth(workspace_id: str, principal_id: str = "user-1") -> TrustedAuthContext:
    return TrustedAuthContext(
        principal_id=principal_id,
        authorized_workspace_id=workspace_id,
        access_policy_version="1",
    )


def _setup(tmp_path: Path):
    commits = PublicationCommitStore(tmp_path / "commits.sqlite")
    kmap = KnowledgeMapStore(tmp_path / "kmap.sqlite")
    lexical = BM25LexicalIndexStore(path=tmp_path / "bm25")
    datasets = DatasetRegistry(tmp_path / "datasets.sqlite")
    provider = JsonlDatasetProvider(datasets)
    boundary = SQLiteWorkspaceBoundaryRepository(tmp_path / "boundary.sqlite")
    boundary.create_workspace("WS 1", "user-1", workspace_id="ws_1")
    boundary.create_workspace("WS Foreign", "user-2", workspace_id="ws_foreign")
    pipeline = CombinedBaselinePipeline(
        commit_store=commits,
        knowledge_map=kmap,
        lexical_store=lexical,
        dataset_registry=datasets,
        dataset_provider=provider,
    )
    retriever = Slice4Retriever(commits, kmap, lexical, boundary, dataset_provider=provider)
    return commits, kmap, lexical, datasets, provider, boundary, pipeline, retriever


def _publish_csv(pipeline: CombinedBaselinePipeline, tmp_path: Path, *, workspace_id: str, doc_id: str, csv_text: str):
    csv_path = tmp_path / f"{doc_id}.csv"
    csv_path.write_text(csv_text, encoding="utf-8")
    res = pipeline.publish_dataset(
        workspace_id=workspace_id,
        document_id=doc_id,
        source_path=csv_path,
        artifact_output_root=tmp_path / "ds_out",
        header_policy="first_row",
    )
    assert res.commit_pointer is not None
    return res.commit_pointer


def _publish_pdf(pipeline: CombinedBaselinePipeline, base_dir: Path, *, workspace_id: str, doc_id: str, md: str, blocks: list[dict]):
    doc_dir = base_dir / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    sv = sha256(f"{doc_id}:{md}".encode()).hexdigest()
    pv = sha256(f"pub:{doc_id}:{md}".encode()).hexdigest()[:16]
    payload = {
        "schema_version": "2.0",
        "document_id": doc_id,
        "source_version": sv,
        "published_version": pv,
        "filename": f"{doc_id}.pdf",
        "status": "PARTIAL",
        "blocks": blocks,
        "unresolved": [],
    }
    (doc_dir / "repaired.md").write_text(md, encoding="utf-8")
    (doc_dir / "blocks.json").write_text(json.dumps(payload), encoding="utf-8")
    chunks = ContextAwareChunker().chunk(md, payload)
    cb = (json.dumps(chunks) + "\n").encode("utf-8")
    (doc_dir / "chunked.json").write_bytes(cb)
    (doc_dir / "embedding_inputs.json").write_bytes(
        encode_manifest(build_embedding_inputs(chunks, artifact_sha256=sha256(cb).hexdigest(), integrity="chunked.json"))
    )
    res = pipeline.publish_document(doc_dir, workspace_id=workspace_id, allow_degraded_lexical=True)
    assert res.commit_pointer is not None
    return res.commit_pointer


def test_slice4_dataset_filter_sort_aggregates_groupby_and_pagination(tmp_path: Path):
    commits, kmap, _lex, _ds, provider, _bnd, pipeline, _ret = _setup(tmp_path)
    try:
        ptr = _publish_csv(
            pipeline,
            tmp_path,
            workspace_id="ws_1",
            doc_id="sales",
            csv_text=(
                "Region,Year,Revenue\n"
                "North,2024,0.1\n"
                "North,2024,0.2\n"
                "South,2024,\n"
                "South,2024,9.7\n"
                "North,2023,5.0\n"
            ),
        )

        # 1. Exact Decimal SUM (0.1 + 0.2 + 9.7 = 10, no float 9.999999999999998)
        sum_res = execute_dataset_plan(
            provider,
            "ws_1",
            ptr,
            StructuredPlan(
                plan_id="p_sum",
                source_kind="dataset",
                document_id="sales",
                operation="sum",
                target_column="Revenue",
                predicates=(ColumnPredicate(column="Year", op="eq", value="2024"),),
            ),
            requirement_id="req-1",
        )
        assert sum_res.status == "supported"
        assert sum_res.complete is True
        assert sum_res.scanned_rows == 5
        assert sum_res.matched_rows == 4
        assert sum_res.non_null_count == 3
        assert sum_res.null_count == 1
        assert sum_res.scalar_value == "10"

        # 2. AVG keeps exact fraction (10/3) and rounds with ROUND_HALF_EVEN only at display
        avg_res = execute_dataset_plan(
            provider,
            "ws_1",
            ptr,
            StructuredPlan(
                plan_id="p_avg",
                source_kind="dataset",
                document_id="sales",
                operation="avg",
                target_column="Revenue",
                predicates=(ColumnPredicate(column="Year", op="eq", value="2024"),),
                display_scale=2,
            ),
            requirement_id="req-1",
        )
        assert avg_res.exact_ratio == ("10", "3")
        assert avg_res.scalar_value == "3.33"

        # 3. COUNT(*) vs COUNT(Revenue)
        cnt_all = execute_dataset_plan(
            provider,
            "ws_1",
            ptr,
            StructuredPlan(
                plan_id="p_cnt_all",
                source_kind="dataset",
                document_id="sales",
                operation="count",
                predicates=(ColumnPredicate(column="Year", op="eq", value="2024"),),
            ),
            requirement_id="req-1",
        )
        assert cnt_all.scalar_value == "4"

        cnt_rev = execute_dataset_plan(
            provider,
            "ws_1",
            ptr,
            StructuredPlan(
                plan_id="p_cnt_rev",
                source_kind="dataset",
                document_id="sales",
                operation="count",
                target_column="Revenue",
                predicates=(ColumnPredicate(column="Year", op="eq", value="2024"),),
            ),
            requirement_id="req-1",
        )
        assert cnt_rev.scalar_value == "3"

        # 4. MIN / MAX
        min_res = execute_dataset_plan(
            provider, "ws_1", ptr,
            StructuredPlan(plan_id="p_min", source_kind="dataset", document_id="sales", operation="min", target_column="Revenue"),
            requirement_id="req-1",
        )
        max_res = execute_dataset_plan(
            provider, "ws_1", ptr,
            StructuredPlan(plan_id="p_max", source_kind="dataset", document_id="sales", operation="max", target_column="Revenue"),
            requirement_id="req-1",
        )
        assert min_res.scalar_value == "0.1"
        assert max_res.scalar_value == "9.7"

        # 5. GROUP BY Region
        gb_res = execute_dataset_plan(
            provider, "ws_1", ptr,
            StructuredPlan(
                plan_id="p_gb", source_kind="dataset", document_id="sales",
                operation="group_by", target_column="Revenue", group_by_columns=("Region",),
            ),
            requirement_id="req-1",
        )
        assert [(g.group_key, g.value, g.non_null_count, g.null_count) for g in gb_res.groups] == [
            (("North",), "5.3", 3, 0),
            (("South",), "9.7", 1, 1),
        ]

        # 6. SELECT + SORT + bound cursor pagination
        p1 = StructuredPlan(
            plan_id="p_sel", source_kind="dataset", document_id="sales",
            operation="select", select_columns=("Region", "Revenue"),
            sort_keys=(SortKey(column="Revenue", order="desc"),), limit=2,
        )
        page1 = execute_dataset_plan(provider, "ws_1", ptr, p1, requirement_id="req-1")
        assert page1.has_more is True and page1.next_cursor is not None
        assert len(page1.rows) == 2
        assert page1.rows[0]["Revenue"] == "9.7"
        assert page1.row_citations[0].row_number == 5

        p2 = p1.model_copy(update={"cursor": page1.next_cursor})
        page2 = execute_dataset_plan(provider, "ws_1", ptr, p2, requirement_id="req-1")
        assert len(page2.rows) == 2

        # Tampered cursor rejected
        bad_cursor = execute_dataset_plan(
            provider, "ws_1", ptr, p1.model_copy(update={"cursor": "bad_cursor"}), requirement_id="req-1",
        )
        assert bad_cursor.status == "unsupported"
        assert bad_cursor.reason == "invalid_or_mismatched_cursor"
    finally:
        commits.close()
        kmap.close()


def test_slice4_multipage_pdf_grid_continuity_and_rejection_cases(tmp_path: Path):
    commits, kmap, _lex, _ds, provider, _bnd, pipeline, retriever = _setup(tmp_path)
    try:
        ptr = _publish_pdf(
            pipeline,
            tmp_path / "pdfs",
            workspace_id="ws_1",
            doc_id="tax",
            md="# Tax\n\n| Income | Tax |\n|---|---|\n| 1000 | $100 |\n\n| Income | Tax |\n|---|---|\n| 2000 | $250 |",
            blocks=[
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Tax", "status": "evidence"},
                {
                    "id": "t1",
                    "type": "table",
                    "page": 1,
                    "status": "evidence",
                    "grid_verified": True,
                    "headers": ["Income", "Tax"],
                    "rows": [
                        {
                            "row number": 1,
                            "cells": [
                                {"text": "1000", "row number": 1, "column number": 1, "page number": 1},
                                {"text": "$100", "row number": 1, "column number": 2, "page number": 1},
                            ],
                        }
                    ],
                },
                {
                    "id": "t2",
                    "type": "table",
                    "continues_block_id": "t1",
                    "page": 2,
                    "status": "evidence",
                    "grid_verified": True,
                    "headers": ["Income", "Tax"],
                    "rows": [
                        {
                            "row number": 2,
                            "cells": [
                                {"text": "2000", "row number": 2, "column number": 1, "page number": 2},
                                {"text": "$250", "row number": 2, "column number": 2, "page number": 2},
                            ],
                        }
                    ],
                },
                {
                    "id": "t_bad_headers",
                    "type": "table",
                    "page": 3,
                    "status": "evidence",
                    "grid_verified": True,
                    "headers": ["Income", "Fee"],
                    "rows": [["3000", "$300"]],
                },
                {
                    "id": "t_unverified",
                    "type": "table",
                    "page": 4,
                    "status": "evidence",
                    "grid_verified": False,
                    "headers": ["Income", "Tax"],
                    "rows": [["4000", "$400"]],
                },
                {"id": "t_pct", "type": "table", "page": 5, "status": "evidence",
                 "grid_verified": True, "headers": ["Rate"], "rows": [["10%"]]},
            ],
        )

        # 1. Multi-page continuation with matching headers sums both pages & preserves coordinates
        res = execute_pdf_grid_plan(
            commits,
            ptr,
            StructuredPlan(
                plan_id="p_grid",
                source_kind="pdf_table",
                document_id="tax",
                block_id="t1",
                continuation_block_ids=("t2",),
                operation="sum",
                target_column="Tax",
            ),
            requirement_id="req-1",
        )
        assert res.status == "supported"
        assert res.scanned_rows == 2
        assert res.scalar_value == "350"
        assert res.unit == "$"
        bound = retriever.execute(_auth("ws_1"), Slice4QueryRequest(query="Sum Tax from tax table t1"))
        assert bound.structured_results[0].scalar_value == "350"
        assert bound.structured_results[0].lineage[0].grid_block_ids == ("t1", "t2")

        sel = execute_pdf_grid_plan(
            commits,
            ptr,
            StructuredPlan(
                plan_id="p_grid_sel",
                source_kind="pdf_table",
                document_id="tax",
                block_id="t1",
                continuation_block_ids=("t2",),
                operation="select",
            ),
            requirement_id="req-1",
        )
        assert [(c.row_number, c.page, c.cell_coordinates) for c in sel.row_citations] == [
            (1, 1, ((1, 1, 1), (1, 2, 1))),
            (2, 2, ((2, 1, 2), (2, 2, 2))),
        ]

        # 2. An unrelated grid cannot be attached as a continuation
        bad_cont = execute_pdf_grid_plan(
            commits,
            ptr,
            StructuredPlan(
                plan_id="p_bad_cont",
                source_kind="pdf_table",
                document_id="tax",
                block_id="t1",
                continuation_block_ids=("t_bad_headers",),
                operation="sum",
                target_column="Tax",
            ),
            requirement_id="req-1",
        )
        assert bad_cont.status == "unsupported"
        assert bad_cont.reason == "table_continuation_identity_or_coverage_mismatch"
        for continuations in ((), ("t2", "t2"), ("t_unverified", "t2")):
            bad = execute_pdf_grid_plan(
                commits, ptr, res.execution_plan.model_copy(update={"continuation_block_ids": continuations}),
                requirement_id="req-1",
            )
            assert bad.reason == "table_continuation_identity_or_coverage_mismatch"
            assert not bad.complete

        # 3. Unverified grid rejected
        unverified = execute_pdf_grid_plan(
            commits,
            ptr,
            StructuredPlan(
                plan_id="p_unv",
                source_kind="pdf_table",
                document_id="tax",
                block_id="t_unverified",
                operation="sum",
                target_column="Tax",
            ),
            requirement_id="req-1",
        )
        assert unverified.status == "unsupported"
        assert unverified.reason == "table_grid_unverified"

        dataset = _publish_csv(pipeline, tmp_path, workspace_id="ws_1", doc_id="rates", csv_text="Rate\n10%\n")
        left_plan = StructuredPlan(plan_id="pdf-rate", source_kind="pdf_table", document_id="tax",
                                   operation="sum", block_id="t_pct", target_column="Rate")
        right_plan = StructuredPlan(plan_id="dataset-rate", source_kind="dataset", document_id="rates",
                                    operation="sum", target_column="Rate")
        left = execute_pdf_grid_plan(commits, ptr, left_plan, requirement_id="left")
        right = execute_dataset_plan(provider, "ws_1", dataset, right_plan, requirement_id="right")
        assert left.unit == right.unit == "%"
        incompatible = execute_arithmetic_plan(
            requirement_id="req-1", plan=ArithmeticPlan(plan_id="rate-delta", op="delta", left=left_plan, right=right_plan),
            left_result=left, right_result=right,
        )
        assert incompatible.reason == "incompatible_unit_representation"
    finally:
        commits.close()
        kmap.close()


def test_slice4_arithmetic_units_ambiguous_budget_and_mixed_delivery_fence(tmp_path: Path):
    commits, kmap, _lex, _ds, provider, boundary, pipeline, retriever = _setup(tmp_path)
    try:
        _publish_csv(
            pipeline,
            tmp_path,
            workspace_id="ws_1",
            doc_id="pop",
            csv_text="Country,Year,Value\nAruba,2020,100\nAruba,2024,125\n",
        )
        _publish_csv(
            pipeline,
            tmp_path,
            workspace_id="ws_1",
            doc_id="dup_cols",
            csv_text="Val,Val\n1,2\n3,4\n",
        )
        _publish_pdf(
            pipeline,
            tmp_path / "pdfs",
            workspace_id="ws_1",
            doc_id="notes",
            md="# Population Notes\n\nAruba census methodology uses midyear estimates.",
            blocks=[
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Population Notes", "status": "evidence"},
                {"id": "p1", "type": "paragraph", "page": 1, "content": "Aruba census methodology uses midyear estimates.", "status": "evidence"},
            ],
        )

        # 1. Mixed query: req-1 narrative/lookup + req-2 cross-row pct_change arithmetic
        mixed = retriever.execute(
            _auth("ws_1"),
            Slice4QueryRequest(
                query=("Aruba census methodology uses midyear estimates; "
                       "percentage change from sum of Value in pop where Year is 2020 "
                       "to sum of Value in pop where Year is 2024"),
            ),
        )
        assert mixed.status == "answered"
        assert mixed.structured_results[0].scalar_value == "25"
        assert mixed.structured_results[0].unit == "%"
        assert any("midyear estimates" in ev.text for ev in mixed.claim_evidence)

        # 2. Ambiguous duplicate column rejected from the original requirement.
        dup_res = retriever.execute(_auth("ws_1"), Slice4QueryRequest(query="Sum Val in dup_cols"))
        assert dup_res.coverage[0].status == "ambiguous"
        assert dup_res.coverage[0].reason == "ambiguous_column"

        # 3. An execution control can tighten the independently bound plan.
        baseline = retriever.execute(_auth("ws_1"), Slice4QueryRequest(query="Count pop"))
        bound = baseline.structured_results[0].execution_plan
        budget_res = retriever.execute(_auth("ws_1"), Slice4QueryRequest(
            query="Count pop", structured_plans={"req-1": bound.model_copy(update={"max_scanned_rows": 1})},
        ))
        assert budget_res.structured_results[0].status == "over_budget"
        assert budget_res.structured_results[0].reason == "scan_row_budget_exceeded"

        # 4. A requested unit is a check and cannot provide source metadata.
        no_unit = execute_dataset_plan(
            provider, "ws_1", commits.get_pointer("ws_1", "pop"),
            StructuredPlan(plan_id="lu", source_kind="dataset", document_id="pop",
                           operation="sum", target_column="Value", expected_unit="USD"),
            requirement_id="l",
        )
        assert no_unit.status == "unsupported"
        assert no_unit.reason == "unknown_unit"

        # 5. Zero-row selection succeeds when active and is withheld after revocation.
        zero_req = Slice4QueryRequest(query="Select Country from pop where Country is Atlantis")
        zero_ok = retriever.execute(_auth("ws_1"), zero_req)
        assert zero_ok.status == "answered"
        assert zero_ok.structured_results[0].matched_rows == 0
        assert zero_ok.structured_results[0].complete is True

        boundary.record_source_tombstone("ws_1", "pop", "user-1")
        zero_revoked = retriever.execute(_auth("ws_1"), zero_req)
        assert zero_revoked.status == "unavailable"
        assert not zero_revoked.structured_results
    finally:
        commits.close()
        kmap.close()


def test_slice4_question_binding_and_predicate_types(tmp_path: Path):
    commits, kmap, _, _, provider, _, pipeline, retriever = _setup(tmp_path)
    try:
        pointer = _publish_csv(
            pipeline, tmp_path, workspace_id="ws_1", doc_id="inventory",
            csv_text="Region,Units\nEast,9\nWest,12\n",
        )
        result = retriever.execute(_auth("ws_1"), Slice4QueryRequest(
            query="What is the total of Units in inventory where Region is East?",
        ))
        assert result.status == "answered"
        answer = result.structured_results[0]
        assert answer.scalar_value == "9"
        recorded = answer.lineage[0]
        row = [None, 2, None, [], [["text", False, "East", None], ["number", False, "9", None]]]
        row_sha = sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).digest()
        assert recorded.selection_sha256 == sha256(row_sha).hexdigest()
        assert recorded.column_ids == (answer.execution_plan.predicates[0].column, answer.execution_plan.target_column)
        assert recorded.artifact_id == pointer.dataset_artifact_id
        assert recorded.publication_id == pointer.publication_id
        assert recorded.scanned_rows == 2 and recorded.matched_rows == 1
        invalid = execute_dataset_plan(provider, "ws_1", pointer, StructuredPlan(
            plan_id="invalid", source_kind="dataset", document_id="inventory", operation="count",
            predicates=(ColumnPredicate(column="Units", op="gt", value="East"),),
        ), requirement_id="req-1")
        assert invalid.status == "unsupported"
        assert invalid.reason == "invalid_predicate_type"
        _publish_csv(pipeline, tmp_path, workspace_id="ws_1", doc_id="mixed_types",
                     csv_text="Units\n2\nunknown\n")
        ambiguous = retriever.execute(_auth("ws_1"), Slice4QueryRequest(
            query="Count rows in mixed_types where Units greater than 3",
        ))
        assert not ambiguous.structured_results or ambiguous.structured_results[0].scalar_value is None
        assert ambiguous.coverage[0].status == "ambiguous"
        assert ambiguous.coverage[0].reason == "mixed_predicate_column_types"
    finally:
        commits.close()
        kmap.close()


def test_slice4_exact_fraction_plan_binding_and_shared_budget(tmp_path: Path):
    from time import monotonic

    from phase3.structured_executor import StructuredBudget

    commits, kmap, _, _, provider, _, pipeline, retriever = _setup(tmp_path)
    try:
        pointer = _publish_csv(
            pipeline, tmp_path, workspace_id="ws_1", doc_id="readings",
            csv_text="Group,Reading\nA,1\nA,1\nA,2\nB,1\n",
        )
        query = "Difference between average Reading in readings where Group is A and sum Reading in readings where Group is B"
        result = retriever.execute(_auth("ws_1"), Slice4QueryRequest(query=query))
        value = result.structured_results[0]
        assert result.status == "answered"
        assert value.scalar_value == "1/3"
        assert value.exact_ratio == ("1", "3")
        assert [item.matched_rows for item in value.lineage] == [3, 1]
        left, right = value.execution_plan.left, value.execution_plan.right
        rounded = execute_dataset_plan(provider, "ws_1", pointer, left.model_copy(update={"display_scale": 0}),
                                       requirement_id="left")
        other = execute_dataset_plan(provider, "ws_1", pointer, right, requirement_id="right")
        assert rounded.scalar_value == "1"
        exact = execute_arithmetic_plan(
            requirement_id="req-1", plan=ArithmeticPlan(
                plan_id="control", op="delta", left=rounded.execution_plan, right=right,
            ), left_result=rounded, right_result=other,
        )
        assert exact.exact_ratio == ("1", "3")
        mismatched = retriever.execute(_auth("ws_1"), Slice4QueryRequest(
            query=query, structured_plans={"req-1": ArithmeticPlan(plan_id="mismatch", op="delta", left=right, right=left)},
        ))
        assert mismatched.coverage[0].reason == "structured_plan_mismatch"
        assert not mismatched.structured_results
        unknown = retriever.execute(_auth("ws_1"), Slice4QueryRequest(
            query="Count readings", structured_plans={"req-99": right},
        ))
        assert unknown.reason == "unknown_structured_requirement"
        budget = StructuredBudget(deadline=monotonic() + 10, rows_left=5)
        assert execute_dataset_plan(provider, "ws_1", pointer, left, requirement_id="left", budget=budget).complete
        stopped = execute_dataset_plan(provider, "ws_1", pointer, right, requirement_id="right", budget=budget)
        assert stopped.reason == "query_scan_row_budget_exceeded"
        assert stopped.scanned_rows == 1 and not stopped.complete
        _publish_csv(pipeline, tmp_path, workspace_id="ws_1", doc_id="oversized",
                     csv_text="Reading\n1e-10000000\n")
        oversized = retriever.execute(_auth("ws_1"), Slice4QueryRequest(query="Sum Reading in oversized"))
        assert oversized.coverage[0].reason == "numeric_precision_budget_exceeded"
        counted = retriever.execute(_auth("ws_1"), Slice4QueryRequest(query="Count Reading in oversized"))
        assert counted.structured_results[0].scalar_value == "1"
    finally:
        commits.close()
        kmap.close()


def test_slice4_stable_sort_lineage_cursor_and_nonnumeric_group(tmp_path: Path):
    commits, kmap, _, _, provider, _, pipeline, _ = _setup(tmp_path)
    try:
        csv = ("Group,Rank,Value\nA,1,first\nA,3,second\nB,9,third\n"
               "A,3,fourth\nA,,fifth\nB,1,sixth\n")
        ptr = _publish_csv(pipeline, tmp_path, workspace_id="ws_1", doc_id="orderings", csv_text=csv)
        plan = StructuredPlan(
            plan_id="sort", source_kind="dataset", document_id="orderings", operation="select",
            select_columns=("Value",), sort_keys=(SortKey(column="Group"), SortKey(column="Rank", order="desc")),
            limit=3,
        )
        page = execute_dataset_plan(provider, "ws_1", ptr, plan, requirement_id="req-1")
        assert [r["Value"] for r in page.rows] == ["second", "fourth", "first"]
        assert page.next_cursor
        second = execute_dataset_plan(provider, "ws_1", ptr, plan.model_copy(update={"cursor": page.next_cursor}),
                                      requirement_id="req-1")
        assert [r["Value"] for r in second.rows] == ["fifth", "third", "sixth"]
        assert page.lineage == second.lineage
        assert page.lineage[0].matched_rows == 6
        replaced = _publish_csv(
            pipeline, tmp_path, workspace_id="ws_1", doc_id="orderings", csv_text=csv.replace("sixth", "replacement"),
        )
        stale = execute_dataset_plan(provider, "ws_1", replaced, plan.model_copy(update={"cursor": page.next_cursor}),
                                     requirement_id="req-1")
        assert stale.reason == "invalid_or_mismatched_cursor"
        grouped = execute_dataset_plan(provider, "ws_1", ptr, StructuredPlan(
            plan_id="group", source_kind="dataset", document_id="orderings",
            operation="group_by", target_column="Value", group_by_columns=("Group",),
        ), requirement_id="req-1")
        assert grouped.reason == "non_numeric_target_cell"
        assert not grouped.groups
    finally:
        commits.close()
        kmap.close()


def test_slice4_mixed_execution_reuses_pin_and_preserves_withheld_usage(tmp_path: Path, monkeypatch):
    from contextlib import contextmanager

    commits, kmap, lexical, _, _, boundary, pipeline, retriever = _setup(tmp_path)
    try:
        _publish_csv(pipeline, tmp_path, workspace_id="ws_1", doc_id="inventory",
                     csv_text="Units\n3\n8\n")
        sentence = "Cooling vents remain open during operation"
        _publish_pdf(
            pipeline, tmp_path / "pdfs", workspace_id="ws_1", doc_id="notes",
            md=f"# Cooling\n\n{sentence}.", blocks=[
                {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Cooling", "status": "evidence"},
                {"id": "p1", "type": "paragraph", "page": 1, "content": f"{sentence}.", "status": "evidence"},
            ],
        )
        original_view = commits.pinned_workspace_view
        original_search = lexical.search
        pins = []
        searches = []

        @contextmanager
        def observed_view(workspace):
            pins.append(workspace)
            with original_view(workspace) as view:
                yield view

        def observed_search(config, workspace, query, **kwargs):
            searches.append(query)
            return original_search(config, workspace, query, **kwargs)

        monkeypatch.setattr(commits, "pinned_workspace_view", observed_view)
        monkeypatch.setattr(lexical, "search", observed_search)
        query = f"How many rows are in the inventory CSV dataset?; {sentence}"
        result = retriever.execute(_auth("ws_1"), Slice4QueryRequest(query=query, route="bm25"))
        assert result.status == "answered"
        assert result.structured_results[0].scalar_value == "2"
        assert pins == ["ws_1"]
        assert searches == [sentence]
        assert {hit.requirement_id for hit in result.candidate_hits} == {"req-2"}

        retrieve = retriever._slice3._execute

        def revoking_retrieval(*args, **kwargs):
            observed = retrieve(*args, **kwargs)
            boundary.record_source_tombstone("ws_1", "inventory", "user-1")
            # Simulate usage already settled by an upstream provider adapter.
            telemetry = observed.telemetry.model_copy(update={
                "provider_calls": 1, "embedding_attempts": 1, "input_tokens": 9, "cost_usd": "0.000001",
            })
            return observed.model_copy(update={"telemetry": telemetry})

        monkeypatch.setattr(retriever._slice3, "_execute", revoking_retrieval)
        withheld = retriever.execute(_auth("ws_1"), Slice4QueryRequest(query=query, route="bm25"))
        assert withheld.reason == "publication_changed"
        assert not withheld.structured_results and not withheld.evidence and not withheld.candidate_hits
        assert withheld.telemetry.retrieval_telemetry.provider_calls == 1
        assert withheld.telemetry.retrieval_telemetry.input_tokens == 9
        assert withheld.telemetry.retrieval_telemetry.cost_usd == "0.000001"
    finally:
        commits.close()
        kmap.close()
