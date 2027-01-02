"""Offline closure tests: AND contradiction detection and exact CSV citations without cell_locators."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (  # noqa: E402
    AggregateSpec,
    PredicateNode,
    StructuredPlan,
    execute_structured_plan,
    ingest_csv_streaming,
)
from src.kre_core.phase3 import (  # noqa: E402
    RegisteredDatasetEntry,
    build_authorized_schema_context,
    build_request_dataset_ref_map,
    format_direct_structured_result,
    validate_llm_structured_plan,
)


class Phase3ClosureTests(unittest.TestCase):
    def _csv_ds(self, tmp: str, name: str, text: str):
        p = Path(tmp) / f"{name}.csv"
        p.write_text(text, encoding="utf-8")
        return p, ingest_csv_streaming(p, workspace_id="ws_c", source_id=name, source_version="v1")

    def test_contradictory_conjunction_rejected_while_valid_or_and_agg_filters_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, ds = self._csv_ds(
                tmp,
                "series",
                "code,period,flag,val\n"
                "S1,2025.03,true,100\n"
                "S1,2026.03,false,120\n"
                "0042,2025.03,true,50\n",
            )
            reg = (RegisteredDatasetEntry("ws_c", "series", "v1", "csv", ds),)
            ref = build_request_dataset_ref_map(build_authorized_schema_context(workspace_id="ws_c", registered_datasets=reg))

            # 1. Nested contradictory AND equality rejected fail closed (semantic_plan_valid=False).
            vr_bad = validate_llm_structured_plan(
                {
                    "dataset_ref": "d1",
                    "predicate": {
                        "op": "and",
                        "children": [
                            {"op": "eq", "column_id": "c001", "value": "S1"},
                            {
                                "op": "and",
                                "children": [
                                    {"op": "eq", "column_id": "c002", "value": 2025.03},
                                    {"op": "eq", "column_id": "c002", "value": 2026.03},
                                ],
                            },
                        ],
                    },
                    "aggregates": [],
                },
                workspace_id="ws_c",
                registered_datasets=reg,
                dataset_ref_map=ref,
                query="Compare S1 between March 2025 and March 2026",
            )
            self.assertEqual(vr_bad.status, "rejected")
            self.assertFalse(vr_bad.semantic_plan_valid)
            self.assertIn("contradictory_equality_predicate:c002:2025.03,2026.03", vr_bad.error)

            # 2. Global predicate contradicting one aggregate's independent filter rejected.
            vr_scope = validate_llm_structured_plan(
                {
                    "dataset_ref": "d1",
                    "predicate": {"op": "eq", "column_id": "c002", "value": 2025.03},
                    "aggregates": [
                        {"alias": "v2", "fn": "sum", "column_id": "c004", "filter": {"op": "eq", "column_id": "c002", "value": 2026.03}},
                    ],
                },
                workspace_id="ws_c",
                registered_datasets=reg,
                dataset_ref_map=ref,
                query="Check March 2025 and March 2026",
            )
            self.assertEqual(vr_scope.status, "rejected")
            self.assertIn("contradictory_equality_predicate:c002", vr_scope.error)

            # 3. Valid OR branch passes!
            vr_or = validate_llm_structured_plan(
                {
                    "dataset_ref": "d1",
                    "predicate": {
                        "op": "and",
                        "children": [
                            {"op": "eq", "column_id": "c001", "value": "S1"},
                            {"op": "or", "children": [{"op": "eq", "column_id": "c002", "value": 2025.03}, {"op": "eq", "column_id": "c002", "value": 2026.03}]},
                        ],
                    },
                    "aggregates": [
                        {"alias": "v1", "fn": "sum", "column_id": "c004", "filter": {"op": "eq", "column_id": "c002", "value": 2025.03}},
                        {"alias": "v2", "fn": "sum", "column_id": "c004", "filter": {"op": "eq", "column_id": "c002", "value": 2026.03}},
                    ],
                    "derived_metrics": [{"alias": "d", "op": "delta", "left_alias": "v2", "right_alias": "v1"}],
                },
                workspace_id="ws_c",
                registered_datasets=reg,
                dataset_ref_map=ref,
                query="How much did S1 change between March 2025 and March 2026?",
            )
            self.assertEqual(vr_or.status, "valid")
            assert vr_or.plan and vr_or.dataset
            self.assertEqual(execute_structured_plan(vr_or.dataset, vr_or.plan).aggregates["d"], "20")

            # 4. Equivalent typed equality (2025.03 vs "2025.03") is NOT contradictory!
            vr_equiv = validate_llm_structured_plan(
                {
                    "dataset_ref": "d1",
                    "predicate": {"op": "and", "children": [{"op": "eq", "column_id": "c002", "value": 2025.03}, {"op": "eq", "column_id": "c002", "value": "2025.03"}]},
                    "aggregates": [],
                },
                workspace_id="ws_c",
                registered_datasets=reg,
                dataset_ref_map=ref,
                query="Find S1 in March 2025",
            )
            self.assertEqual(vr_equiv.status, "valid")

            # 5. Distinct valid AND containing nested OR (c == 2025.03 AND (c == 2026.03 OR c == 2025.03)) passes!
            vr_sat = validate_llm_structured_plan(
                {
                    "dataset_ref": "d1",
                    "predicate": {
                        "op": "and",
                        "children": [
                            {"op": "eq", "column_id": "c002", "value": 2025.03},
                            {"op": "or", "children": [{"op": "eq", "column_id": "c002", "value": 2026.03}, {"op": "eq", "column_id": "c002", "value": 2025.03}]},
                        ],
                    },
                    "aggregates": [],
                },
                workspace_id="ws_c",
                registered_datasets=reg,
                dataset_ref_map=ref,
                query="Find March 2025 or March 2026",
            )
            self.assertEqual(vr_sat.status, "valid")

            # 6. Typed mismatch: bool True vs bool False -> contradictory; leading-zero "0042" vs 42 -> contradictory.
            vr_bool = validate_llm_structured_plan(
                {
                    "dataset_ref": "d1",
                    "predicate": {"op": "and", "children": [{"op": "eq", "column_id": "c003", "value": True}, {"op": "eq", "column_id": "c003", "value": False}]},
                    "aggregates": [],
                },
                workspace_id="ws_c",
                registered_datasets=reg,
                dataset_ref_map=ref,
                query="Check true and false",
            )
            self.assertEqual(vr_bool.status, "rejected")
            self.assertIn("contradictory_equality_predicate:c003", vr_bool.error)

            # 7. Legitimate EMPTY selection (nonexistent single value) remains valid -> EMPTY.
            vr_empty = validate_llm_structured_plan(
                {"dataset_ref": "d1", "predicate": {"op": "eq", "column_id": "c001", "value": "NO_SUCH"}, "aggregates": []},
                workspace_id="ws_c",
                registered_datasets=reg,
                dataset_ref_map=ref,
                query="Find NO_SUCH",
            )
            self.assertEqual(vr_empty.status, "valid")
            assert vr_empty.plan and vr_empty.dataset
            self.assertEqual(execute_structured_plan(vr_empty.dataset, vr_empty.plan).status, "EMPTY")

    def test_exact_csv_citations_multiline_reordered_filtered_and_grouped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Quoted multiline CSV + reordered columns.
            p = Path(tmp) / "multiline.csv"
            with p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["amount", "region", "note"])
                w.writerow(["10", "north", "first line\nsecond line, with comma"])
                w.writerow(["25", "north", "plain"])
                w.writerow(["40", "south", "multi\nline\nthree"])
            ds = ingest_csv_streaming(p, workspace_id="ws_c", source_id="multiline", source_version="v1")

            # Verify no redundant cell_locators dicts allocated.
            for rec in ds.records:
                self.assertEqual(rec.cell_locators, {})
                self.assertEqual(rec.row_locator["kind"], "csv_row")
                self.assertEqual(rec.row_locator["file"], str(p))

            # Check exact logical row_number and physical line_end for multiline records.
            self.assertEqual((ds.records[0].row_locator["row_number"], ds.records[0].row_locator["line_end"]), (2, 3))
            self.assertEqual((ds.records[1].row_locator["row_number"], ds.records[1].row_locator["line_end"]), (3, 4))
            self.assertEqual((ds.records[2].row_locator["row_number"], ds.records[2].row_locator["line_end"]), (4, 7))

            # Filtered selection citation accuracy.
            ex_f = execute_structured_plan(
                ds,
                StructuredPlan("ws_c", "multiline", "s001", "v1",
                               predicate=PredicateNode("eq", "c002", "south"),
                               aggregates=(AggregateSpec("s", "sum", "c001"),)),
            )
            self.assertEqual(ex_f.status, "COMPLETE")
            self.assertEqual(ex_f.aggregates["s"], "40")
            self.assertEqual(len(ex_f.record_locators), 1)
            self.assertEqual(ex_f.record_locators[0]["row_number"], 4)
            self.assertEqual(ex_f.record_locators[0]["line_end"], 7)

            # Grouped calculation citations include all underlying rows with exact physical line_end.
            ex_g = execute_structured_plan(
                ds,
                StructuredPlan("ws_c", "multiline", "s001", "v1",
                               group_by=("c002",),
                               aggregates=(AggregateSpec("s", "sum", "c001"),)),
            )
            dr_g = format_direct_structured_result(ex_g, source_id="multiline", source_version="v1", planning_mode="deterministic_zero_llm")
            self.assertTrue(dr_g.direct_answer_eligible)
            self.assertEqual(sorted(loc["row_number"] for loc in dr_g.record_locators), [2, 3, 4])
            self.assertEqual(sorted(loc["line_end"] for loc in dr_g.record_locators), [3, 4, 7])


if __name__ == "__main__":
    unittest.main()
