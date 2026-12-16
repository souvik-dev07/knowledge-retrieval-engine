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
    commits, kmap, _lex, _ds, _prov, _bnd, pipeline, _ret = _setup(tmp_path)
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

        # 2. Header mismatch on continuation rejected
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
        assert bad_cont.reason == "table_continuation_header_mismatch"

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
        arith = ArithmeticPlan(
            plan_id="p_pct",
            op="pct_change",
            left=StructuredPlan(
                plan_id="p_2024", source_kind="dataset", document_id="pop",
                operation="sum", target_column="Value",
                predicates=(ColumnPredicate(column="Year", op="eq", value="2024"),),
            ),
            right=StructuredPlan(
                plan_id="p_2020", source_kind="dataset", document_id="pop",
                operation="sum", target_column="Value",
                predicates=(ColumnPredicate(column="Year", op="eq", value="2020"),),
            ),
        )
        mixed = retriever.execute(
            _auth("ws_1"),
            Slice4QueryRequest(
                query="Aruba census methodology uses midyear estimates; and how much did Aruba grow?",
                structured_plans={"req-2": arith},
            ),
        )
        assert mixed.status == "answered"
        assert mixed.structured_results[0].scalar_value == "25"
        assert mixed.structured_results[0].unit == "%"
        assert any("midyear estimates" in ev.text for ev in mixed.claim_evidence)

        # 2. Ambiguous duplicate column rejected
        dup_res = retriever.execute(
            _auth("ws_1"),
            Slice4QueryRequest(
                query="Sum Val",
                structured_plans={
                    "req-1": StructuredPlan(
                        plan_id="p_dup", source_kind="dataset", document_id="dup_cols",
                        operation="sum", target_column="Val",
                    )
                },
            ),
        )
        assert dup_res.structured_results[0].status == "ambiguous"
        assert dup_res.structured_results[0].reason == "ambiguous_column"

        # 3. Exhausted scan budget rejected
        budget_res = retriever.execute(
            _auth("ws_1"),
            Slice4QueryRequest(
                query="Count pop",
                structured_plans={
                    "req-1": StructuredPlan(
                        plan_id="p_b", source_kind="dataset", document_id="pop",
                        operation="count", max_scanned_rows=1,
                    )
                },
            ),
        )
        assert budget_res.structured_results[0].status == "over_budget"
        assert budget_res.structured_results[0].reason == "scan_row_budget_exceeded"

        # 4. Incompatible units on delta rejected
        left_usd = execute_dataset_plan(
            provider, "ws_1", commits.get_pointer("ws_1", "pop"),
            StructuredPlan(plan_id="lu", source_kind="dataset", document_id="pop", operation="sum", target_column="Value", expected_unit="USD"),
            requirement_id="l",
        )
        right_pct = execute_dataset_plan(
            provider, "ws_1", commits.get_pointer("ws_1", "pop"),
            StructuredPlan(plan_id="rp", source_kind="dataset", document_id="pop", operation="sum", target_column="Value", expected_unit="%"),
            requirement_id="r",
        )
        bad_unit = execute_arithmetic_plan(
            requirement_id="req-1",
            plan=ArithmeticPlan(plan_id="a_bad", op="delta", left=arith.left, right=arith.right),
            left_result=left_usd,
            right_result=right_pct,
        )
        assert bad_unit.status == "conflicting"
        assert bad_unit.reason == "incompatible_units"

        # 5. Zero-row selection succeeds when active, and is blocked by tombstone on delivery fence
        zero_req = Slice4QueryRequest(
            query="Filter missing country",
            structured_plans={
                "req-1": StructuredPlan(
                    plan_id="p_zero", source_kind="dataset", document_id="pop",
                    operation="select", predicates=(ColumnPredicate(column="Country", op="eq", value="Atlantis"),),
                )
            },
        )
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
