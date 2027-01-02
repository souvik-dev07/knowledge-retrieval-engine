"""Offline tests for per-aggregate filters, mixed-column subset validation, and smart conjunction splitting."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (  # noqa: E402
    AggregateSpec,
    ColumnType,
    DerivedMetricSpec,
    PredicateNode,
    StructuredPlan,
    execute_structured_plan,
    ingest_csv_streaming,
)
from src.kre_core.phase3 import (  # noqa: E402
    RegisteredDatasetEntry,
    decompose_query,
    validate_llm_structured_plan,
)


class Phase3RemainingBlockersTests(unittest.TestCase):
    def _write_csv(self, tmp: str, name: str, text: str, *, ws: str = "ws_t"):
        p = Path(tmp) / name
        p.write_text(text, encoding="utf-8")
        return p, ingest_csv_streaming(p, workspace_id=ws, source_id=p.stem, source_version="v1")

    def test_per_aggregate_filters_period_category_delta_ratio_percent_pct_change_and_empty_subset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p, ds = self._write_csv(
                tmp,
                "unseen_metrics.csv",
                "series_id,period,category,metric_val\n"
                "S01,2024.06,north,100\n"
                "S01,2025.06,north,130\n"
                "S01,2024.06,south,50\n"
                "S01,2025.06,south,40\n"
                "S02,2025.06,north,999\n",
            )
            # Independent stdlib csv.DictReader + Decimal reference.
            with p.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            n24 = sum(Decimal(r["metric_val"]) for r in rows if r["series_id"] == "S01" and r["category"] == "north" and r["period"] == "2024.06")
            n25 = sum(Decimal(r["metric_val"]) for r in rows if r["series_id"] == "S01" and r["category"] == "north" and r["period"] == "2025.06")
            s25 = sum(Decimal(r["metric_val"]) for r in rows if r["series_id"] == "S01" and r["category"] == "south" and r["period"] == "2025.06")

            plan = StructuredPlan(
                workspace_id="ws_t",
                dataset_id=ds.descriptor.dataset_id,
                sheet_id=ds.descriptor.sheet_id,
                source_version="v1",
                predicate=PredicateNode("eq", "c001", "S01"),
                aggregates=(
                    AggregateSpec("north_24", "sum", "c004", filter=PredicateNode("and", children=(PredicateNode("eq", "c002", "2024.06"), PredicateNode("eq", "c003", "north")))),
                    AggregateSpec("north_25", "sum", "c004", filter=PredicateNode("and", children=(PredicateNode("eq", "c002", "2025.06"), PredicateNode("eq", "c003", "north")))),
                    AggregateSpec("south_25", "sum", "c004", filter=PredicateNode("and", children=(PredicateNode("eq", "c002", "2025.06"), PredicateNode("eq", "c003", "south")))),
                    AggregateSpec("missing_p", "sum", "c004", filter=PredicateNode("eq", "c002", "2029.06")),
                ),
                derived_metrics=(
                    DerivedMetricSpec("abs_delta", "delta", "north_25", "north_24", scale=2),
                    DerivedMetricSpec("pct_chg", "percentage_change", "north_25", "north_24", scale=2),
                    DerivedMetricSpec("cat_ratio", "ratio", "north_25", "south_25", scale=4),
                    DerivedMetricSpec("north_share_pct", "percent", "north_25", "south_25", scale=2),
                ),
            )
            ex = execute_structured_plan(ds, plan)
            self.assertEqual(ex.status, "INCOMPLETE_EXECUTION")
            self.assertEqual(ex.aggregate_matched_counts["missing_p"], 0)
            self.assertEqual(ex.aggregates["abs_delta"], str(n25 - n24))
            self.assertEqual(ex.aggregates["pct_chg"], str((((n25 - n24) / abs(n24)) * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)))
            self.assertEqual(ex.aggregates["cat_ratio"], str((n25 / s25).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)))
            self.assertEqual(ex.aggregates["north_share_pct"], str((n25 / s25 * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)))
            self.assertIsNone(ex.aggregates["missing_p"])
            self.assertIn("empty_aggregate_subset:missing_p", ex.warnings)
            self.assertEqual(len(ex.record_locators), 3)

    def test_validator_per_aggregate_filters_tautology_and_delta_vs_percent_intent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, ds = self._write_csv(tmp, "emp_syn.csv", "code,period,val\nM10,2025.03,100\nM10,2026.03,125\n")
            reg = (RegisteredDatasetEntry("ws_t", ds.descriptor.source_id, "v1", "csv", ds),)

            # Valid distinct per-aggregate filters for absolute delta.
            v_delta = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": "c001", "value": "M10"},
                    "aggregates": [
                        {"alias": "v25", "fn": "sum", "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2025.03"}},
                        {"alias": "v26", "fn": "sum", "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2026.03"}},
                    ],
                    "derived_metrics": [{"alias": "d", "op": "delta", "left_alias": "v26", "right_alias": "v25"}],
                },
                workspace_id="ws_t",
                registered_datasets=reg,
                query="How much did M10 change from 2025.03 to 2026.03?",
            )
            self.assertEqual(v_delta.status, "valid")

            # Reject percentage_change when user asked for absolute change!
            v_wrong_op = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": "c001", "value": "M10"},
                    "aggregates": [
                        {"alias": "v25", "fn": "sum", "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2025.03"}},
                        {"alias": "v26", "fn": "sum", "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2026.03"}},
                    ],
                    "derived_metrics": [{"alias": "d", "op": "percentage_change", "left_alias": "v26", "right_alias": "v25"}],
                },
                workspace_id="ws_t",
                registered_datasets=reg,
                query="How much did M10 change from 2025.03 to 2026.03?",
            )
            self.assertEqual(v_wrong_op.status, "rejected")
            self.assertIn("derived_op_intent_mismatch:d:expected_delta_got_percentage_change", v_wrong_op.error)

            # Reject delta when user explicitly asked for percentage change!
            v_wrong_pct = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": "c001", "value": "M10"},
                    "aggregates": [
                        {"alias": "v25", "fn": "sum", "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2025.03"}},
                        {"alias": "v26", "fn": "sum", "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2026.03"}},
                    ],
                    "derived_metrics": [{"alias": "d", "op": "delta", "left_alias": "v26", "right_alias": "v25"}],
                },
                workspace_id="ws_t",
                registered_datasets=reg,
                query="What was the percentage change in M10 from 2025.03 to 2026.03?",
            )
            self.assertEqual(v_wrong_pct.status, "rejected")
            self.assertIn("derived_op_intent_mismatch:d:expected_percent_got_delta", v_wrong_pct.error)

            # Reject identical per-aggregate filters as tautological!
            v_taut = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "aggregates": [
                        {"alias": "a", "fn": "sum", "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2025.03"}},
                        {"alias": "b", "fn": "sum", "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2025.03"}},
                    ],
                    "derived_metrics": [{"alias": "d", "op": "delta", "left_alias": "a", "right_alias": "b"}],
                },
                workspace_id="ws_t",
                registered_datasets=reg,
                query="Change from 2025.03 to 2026.03",
            )
            self.assertEqual(v_taut.status, "rejected")
            self.assertIn("tautological_derived_metric", v_taut.error)

            # Reject ungrounded filter literal hidden inside aggregate.filter!
            v_ungr = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "aggregates": [
                        {"alias": "a", "fn": "sum", "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2019.01"}},
                    ],
                },
                workspace_id="ws_t",
                registered_datasets=reg,
                query="Sum val in 2025.03",
            )
            self.assertEqual(v_ungr.status, "rejected")
            self.assertIn("ungrounded_filter_literal", v_ungr.error)

    def test_mixed_column_row_lookup_and_filtered_subset_numeric_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, ds = self._write_csv(
                tmp,
                "mixed_obs.csv",
                "yr,tag,amt\n"
                "2020,clean,100\n"
                "2020,clean,0\n"
                "2020,clean,\n"
                "2020,clean,N/A\n"
                "2020,supp,C\n"
                "2020,supp,25\n"
                "2020,inv,NaN\n"
                "2021,cur,$10\n"
                "2021,cur,€20\n",
            )
            self.assertEqual(ds.descriptor.columns[2].data_type, ColumnType.MIXED)

            # 1. Clean subset with zero, empty, null (no suppression/invalid): sum SUCCEEDS with provenance warning!
            ex_clean = execute_structured_plan(
                ds,
                StructuredPlan(
                    "ws_t", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1",
                    predicate=PredicateNode("eq", "c002", "clean"),
                    aggregates=(AggregateSpec("s", "sum", "c003"),),
                ),
            )
            self.assertEqual(ex_clean.status, "COMPLETE")
            self.assertEqual(ex_clean.aggregates["s"], "100")
            self.assertEqual(ex_clean.null_counts["c003"], 2)
            self.assertTrue(any("mixed_column_subset_verified_numeric:c003:rows=2:zeros=1:nulls=1:empties=1" in w for w in ex_clean.warnings))

            # 2. Suppression marker 'C' inside subset: sum FAILS CLOSED (never silently discarded)!
            ex_supp = execute_structured_plan(
                ds,
                StructuredPlan(
                    "ws_t", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1",
                    predicate=PredicateNode("eq", "c002", "supp"),
                    aggregates=(AggregateSpec("s", "sum", "c003"),),
                ),
            )
            self.assertEqual(ex_supp.status, "REJECTED_PLAN")
            self.assertIn("non_numeric_values_in_selected_subset:c003:markers=C", ex_supp.error or "")

            # 3. Invalid value 'NaN' inside subset: sum FAILS CLOSED!
            ex_inv = execute_structured_plan(
                ds,
                StructuredPlan(
                    "ws_t", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1",
                    predicate=PredicateNode("eq", "c002", "inv"),
                    aggregates=(AggregateSpec("s", "sum", "c003"),),
                ),
            )
            self.assertEqual(ex_inv.status, "REJECTED_PLAN")
            self.assertIn("invalid_values_in_selected_subset:c003", ex_inv.error or "")

            # 4. Mixed currencies inside subset: sum FAILS CLOSED!
            ex_cur = execute_structured_plan(
                ds,
                StructuredPlan(
                    "ws_t", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1",
                    predicate=PredicateNode("eq", "c002", "cur"),
                    aggregates=(AggregateSpec("s", "sum", "c003"),),
                ),
            )
            self.assertEqual(ex_cur.status, "REJECTED_PLAN")
            self.assertIn("mixed_currencies_in_selected_subset:c003:currencies=EUR,USD", ex_cur.error or "")

            # 5. Row lookup preserves raw values, cell types, and exact locators for 0, 1, and multiple rows!
            ex_zero = execute_structured_plan(ds, StructuredPlan("ws_t", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1", predicate=PredicateNode("eq", "c002", "none")))
            self.assertEqual(ex_zero.status, "EMPTY")
            ex_one = execute_structured_plan(ds, StructuredPlan("ws_t", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1", predicate=PredicateNode("and", children=(PredicateNode("eq", "c002", "supp"), PredicateNode("eq", "c003", "C")))))
            self.assertEqual(ex_one.status, "COMPLETE")
            self.assertEqual(ex_one.rows[0]["raw_values"]["c003"], "C")
            self.assertEqual(ex_one.rows[0]["cell_types"]["c003"], "string")
            ex_multi = execute_structured_plan(ds, StructuredPlan("ws_t", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1", predicate=PredicateNode("eq", "c002", "clean")))
            self.assertEqual(ex_multi.matched_rows, 4)
            types = [r["cell_types"]["c003"] for r in ex_multi.rows]
            self.assertEqual(sorted(types), ["empty", "int", "int", "null"])

    def test_smart_conjunction_splitting_preserves_unseen_headings_and_quotes(self) -> None:
        # Unseen headings WITHOUT any KM metadata stay intact!
        for heading in (
            "Risks and Mitigations Overview",
            "Background and Related Work",
            "Security and Privacy Guarantees Summary",
        ):
            res = decompose_query(heading, workspace_id="ws_u", pinned_generation="g1", available_sources=[], km={})
            self.assertEqual(len(res.planned_requirements), 1, f"Should not split heading: {heading!r}")

        # Authorized KM heading phrase spanning 'and' stays intact even with action verbs!
        km = {"routing_phrases": {"supply and demand forecasting": ["s1"]}, "sections": [{"heading_path": ["Ch 1", "Supply and Demand Forecasting"]}]}
        res_km = decompose_query("Supply and Demand Forecasting", workspace_id="ws_u", pinned_generation="g1", available_sources=[], km=km)
        self.assertEqual(len(res_km.planned_requirements), 1)

        # Quoted reference with 'and' stays intact!
        res_q = decompose_query('"Terms and Conditions" summary', workspace_id="ws_u", pinned_generation="g1", available_sources=[], km={})
        self.assertEqual(len(res_q.planned_requirements), 1)

        # Genuine multi-part queries DO split!
        for mp_query, expected_min in (
            ("Explain attention scaling and list optimizer hyperparameters", 2),
            ("Summarize Table 1 and Equation 2", 2),
            ("Total cost in Q1 and count rows in Q2", 2),
            ("Give the 2025 total revenue and March 2026 active users separately", 2),
            ("Describe cache invalidation policy and retry backoff configuration", 2),
        ):
            res_mp = decompose_query(mp_query, workspace_id="ws_u", pinned_generation="g1", available_sources=[], km={})
            self.assertGreaterEqual(len(res_mp.planned_requirements), expected_min, f"Should split multi-part: {mp_query!r}")

        # Structured clause keeps full qualifiers in requirement.target (no silent prefix truncation)!
        r_qual = decompose_query("2025 All regions total sales", workspace_id="ws_u", pinned_generation="g1", available_sources=[], km={})
        self.assertIn("2025 All regions", r_qual.planned_requirements[0].requirement.target)


if __name__ == "__main__":
    unittest.main()
