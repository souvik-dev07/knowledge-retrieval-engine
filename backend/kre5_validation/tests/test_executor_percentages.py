"""Offline regression tests for exact Decimal percentage derived metrics."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (
    AggregateSpec,
    DerivedMetricSpec,
    PredicateNode,
    StructuredPlan,
    execute_structured_plan,
    ingest_csv_streaming,
)
from src.kre_core.phase3 import (
    RegisteredDatasetEntry,
    format_direct_structured_result,
    validate_llm_structured_plan,
)


class ExecutorPercentageTests(unittest.TestCase):
    def _make_csv_dataset(self, tmp: str, name: str, text: str, *, source_id: str | None = None):
        p = Path(tmp) / name
        p.write_text(text, encoding="utf-8")
        return ingest_csv_streaming(p, workspace_id="ws_pct", source_id=source_id or p.stem, source_version="v1")

    def test_percent_avoids_premature_fraction_rounding(self) -> None:
        """Exact Decimal: divide -> multiply by 100 -> round ONLY at final boundary."""
        with tempfile.TemporaryDirectory() as tmp:
            rows = ["grp,num,den"]
            rows.append("a,46,105")
            rows.append("b,11,30")
            rows.append("c,1,3")
            ds = self._make_csv_dataset(tmp, "pct.csv", "\n".join(rows) + "\n")
            for grp, expected_raw, expected_r2 in (("a", "43.809524", "43.81"), ("b", "36.666667", "36.67"), ("c", "33.333333", "33.33")):
                plan = StructuredPlan(
                    workspace_id="ws_pct",
                    dataset_id=ds.descriptor.dataset_id,
                    sheet_id=ds.descriptor.sheet_id,
                    source_version="v1",
                    predicate=PredicateNode(op="eq", column_id="c001", value=grp),
                    aggregates=(
                        AggregateSpec("num_sum", "sum", "c002"),
                        AggregateSpec("den_sum", "sum", "c003"),
                    ),
                    derived_metrics=(DerivedMetricSpec("pct", "percent", "num_sum", "den_sum", scale=6),),
                )
                ex = execute_structured_plan(ds, plan)
                self.assertEqual(ex.status, "COMPLETE")
                self.assertEqual(ex.aggregates["pct"], expected_raw)
                self.assertEqual(ex.units["pct"], "percent")
                direct = format_direct_structured_result(
                    ex,
                    source_id=ds.descriptor.source_id,
                    source_version="v1",
                    planning_mode="deterministic_zero_llm",
                    rounding_decimals=2,
                )
                self.assertEqual(direct.computed_values["pct"], expected_r2)

    def test_percentage_change_positive_negative_and_negative_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = self._make_csv_dataset(
                tmp,
                "chg.csv",
                "case,curr,prev\n"
                "pos,150,100\n"
                "neg,75,100\n"
                "neg_base,-50,-100\n"
                "zero_base,40,0\n",
            )
            cases = (
                ("pos", "50.000000"),
                ("neg", "-25.000000"),
                ("neg_base", "50.000000"),
            )
            for label, expected in cases:
                plan = StructuredPlan(
                    "ws_pct", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1",
                    predicate=PredicateNode("eq", "c001", label),
                    aggregates=(AggregateSpec("c", "sum", "c002"), AggregateSpec("p", "sum", "c003")),
                    derived_metrics=(DerivedMetricSpec("pc", "percentage_change", "c", "p", scale=6),),
                )
                ex = execute_structured_plan(ds, plan)
                self.assertEqual(ex.aggregates["pc"], expected)
                self.assertEqual(ex.units["pc"], "percent_change")

            # Zero denominator: undefined returns INCOMPLETE_EXECUTION + None + warning; error rejects plan.
            for policy, expected_status in (("undefined", "INCOMPLETE_EXECUTION"), ("error", "REJECTED_PLAN")):
                plan_z = StructuredPlan(
                    "ws_pct", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1",
                    predicate=PredicateNode("eq", "c001", "zero_base"),
                    aggregates=(AggregateSpec("c", "sum", "c002"), AggregateSpec("p", "sum", "c003")),
                    derived_metrics=(DerivedMetricSpec("pc", "percentage_change", "c", "p", scale=6, zero_denominator_policy=policy),),
                )
                ex_z = execute_structured_plan(ds, plan_z)
                self.assertEqual(ex_z.status, expected_status)
                if policy == "undefined":
                    self.assertIsNone(ex_z.aggregates["pc"])
                    self.assertIn("zero_denominator_undefined:pc", ex_z.warnings)
                else:
                    self.assertIn("zero_denominator:pc", ex_z.error or "")

    def test_percentage_point_diff_and_unit_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = self._make_csv_dataset(
                tmp,
                "pp.csv",
                "rate_a (%),rate_b (%),amount (USD)\n"
                "52.5,40.25,100\n",
            )
            ok_plan = StructuredPlan(
                "ws_pct", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1",
                aggregates=(AggregateSpec("a", "sum", "c001"), AggregateSpec("b", "sum", "c002")),
                derived_metrics=(DerivedMetricSpec("diff_pp", "percentage_point_diff", "a", "b", scale=2),),
            )
            ex_ok = execute_structured_plan(ds, ok_plan)
            self.assertEqual(ex_ok.status, "COMPLETE")
            self.assertEqual(ex_ok.aggregates["diff_pp"], "12.25")
            self.assertEqual(ex_ok.units["diff_pp"], "percentage_points")

            bad_plan = StructuredPlan(
                "ws_pct", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1",
                aggregates=(AggregateSpec("a", "sum", "c001"), AggregateSpec("amt", "sum", "c003")),
                derived_metrics=(DerivedMetricSpec("bad_pp", "percentage_point_diff", "a", "amt", scale=2),),
            )
            ex_bad = execute_structured_plan(ds, bad_plan)
            self.assertEqual(ex_bad.status, "REJECTED_PLAN")
            self.assertIn("incompatible_units", ex_bad.error or "")

    def test_validator_supports_percent_ops_and_rejects_bad_zero_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = self._make_csv_dataset(tmp, "valpct.csv", "a,b\n46,105\n")
            reg = (RegisteredDatasetEntry("ws_pct", ds.descriptor.source_id, "v1", "csv", ds),)
            v_ok = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "aggregates": [
                        {"alias": "num", "fn": "sum", "column_id": "c001"},
                        {"alias": "den", "fn": "sum", "column_id": "c002"},
                    ],
                    "derived_metrics": [
                        {"alias": "p", "op": "percent", "left_alias": "num", "right_alias": "den", "scale": 6, "zero_denominator_policy": "error"}
                    ],
                    "rounding_decimals": 2,
                },
                workspace_id="ws_pct",
                registered_datasets=reg,
            )
            self.assertEqual(v_ok.status, "valid")
            assert v_ok.plan is not None
            self.assertEqual(v_ok.plan.derived_metrics[0].op, "percent")
            self.assertEqual(v_ok.plan.derived_metrics[0].zero_denominator_policy, "error")

            v_bad = validate_llm_structured_plan(
                {
                    "dataset_id": ds.descriptor.dataset_id,
                    "aggregates": [
                        {"alias": "num", "fn": "sum", "column_id": "c001"},
                        {"alias": "den", "fn": "sum", "column_id": "c002"},
                    ],
                    "derived_metrics": [
                        {"alias": "p", "op": "percent", "left_alias": "num", "right_alias": "den", "zero_denominator_policy": "ignore"}
                    ],
                },
                workspace_id="ws_pct",
                registered_datasets=reg,
            )
            self.assertEqual(v_bad.status, "rejected")
            self.assertIn("invalid_zero_denominator_policy", v_bad.error)


if __name__ == "__main__":
    unittest.main()
