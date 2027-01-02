"""Offline regression tests for final bounded Phase 3 planner qualification (v6)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (  # noqa: E402
    LLM_ALLOWED_PLAN_FIELDS,
    execute_structured_plan,
    ingest_csv_streaming,
)
from src.kre_core.phase3 import (  # noqa: E402
    PLANNER_CONTRACT_VERSION,
    RegisteredDatasetEntry,
    build_authorized_schema_context,
    build_planner_cache_key,
    build_request_dataset_ref_map,
    validate_llm_structured_plan,
)
from src.kre_core.phase3.bedrock_planner import COMPACT_PLANNER_PROMPT_VERSION, _compact_output_contract  # noqa: E402


class FinalPlannerQualificationTests(unittest.TestCase):
    def _csv_ds(self, tmp: str, name: str, text: str, *, ws: str = "ws_q", sid: str | None = None, ver: str = "v1"):
        p = Path(tmp) / f"{name}.csv"
        p.write_text(text, encoding="utf-8")
        return ingest_csv_streaming(p, workspace_id=ws, source_id=sid or name, source_version=ver)

    def test_output_contract_contains_zero_fake_fields(self) -> None:
        contract = _compact_output_contract()
        self.assertNotIn("or_status", contract)
        self.assertTrue(set(contract.keys()).issubset(LLM_ALLOWED_PLAN_FIELDS))

    def test_unambiguous_alias_binding_and_ambiguous_or_unauthorized_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dsa = self._csv_ds(tmp, "alpha", "grp,val\nA,10\n", sid="alpha_src")
            dsb = self._csv_ds(tmp, "beta", "grp,val\nB,25\n", sid="beta_src")
            reg = (
                RegisteredDatasetEntry("ws_q", "alpha_src", "v1", "csv", dsa),
                RegisteredDatasetEntry("ws_q", "beta_src", "v1", "csv", dsb),
            )
            schemas = build_authorized_schema_context(workspace_id="ws_q", registered_datasets=reg)
            ref_map = build_request_dataset_ref_map(schemas)

            # Unique exact alias "beta_src" binds safely inside authorized set.
            vr_ok = validate_llm_structured_plan(
                {"dataset_ref": "beta_src", "aggregates": [{"alias": "s", "fn": "sum", "column_id": "c002"}]},
                workspace_id="ws_q", registered_datasets=reg, dataset_ref_map=ref_map,
            )
            self.assertEqual(vr_ok.status, "valid")
            assert vr_ok.plan is not None and vr_ok.dataset is not None
            self.assertEqual(execute_structured_plan(vr_ok.dataset, vr_ok.plan).aggregates["s"], "25")

            # Unknown alias fails closed.
            vr_unk = validate_llm_structured_plan(
                {"dataset_ref": "gamma_src", "aggregates": []},
                workspace_id="ws_q", registered_datasets=reg, dataset_ref_map=ref_map,
            )
            self.assertEqual(vr_unk.status, "rejected")
            self.assertEqual(vr_unk.error, "unknown_or_unauthorized_dataset_ref:gamma_src")

            # Duplicate sheet_name ("alpha") across two entries in ref_map -> ambiguous fails closed.
            ds_dup_a = self._csv_ds(tmp, "shared_sheet", "grp,val\nA,1\n", sid="src_x")
            ds_dup_b = self._csv_ds(tmp, "shared_sheet", "grp,val\nB,2\n", sid="src_y")
            reg_dup = (
                RegisteredDatasetEntry("ws_q", "src_x", "v1", "csv", ds_dup_a),
                RegisteredDatasetEntry("ws_q", "src_y", "v1", "csv", ds_dup_b),
            )
            ref_dup = build_request_dataset_ref_map(
                build_authorized_schema_context(workspace_id="ws_q", registered_datasets=reg_dup)
            )
            vr_amb = validate_llm_structured_plan(
                {"dataset_ref": "shared_sheet", "aggregates": []},
                workspace_id="ws_q", registered_datasets=reg_dup, dataset_ref_map=ref_dup,
            )
            self.assertEqual(vr_amb.status, "clarification_required")
            self.assertEqual(vr_amb.error, "ambiguous_dataset_ref:shared_sheet")

            # Revoked alias fails closed.
            vr_rev = validate_llm_structured_plan(
                {"dataset_ref": "beta_src", "aggregates": []},
                workspace_id="ws_q", registered_datasets=reg, explicit_source_ids=("alpha_src",), dataset_ref_map=ref_map,
            )
            self.assertEqual(vr_rev.status, "rejected")
            self.assertEqual(vr_rev.error, "unauthorized_source:beta_src")

    def test_multi_row_period_comparison_sum_vs_avg_intent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = self._csv_ds(
                tmp, "trials",
                "cohort,qtr,dose\n"
                "beta,2024Q2,40\n"
                "beta,2024Q2,50\n"
                "beta,2025Q1,60\n"
                "beta,2025Q1,60\n",
            )
            reg = (RegisteredDatasetEntry("ws_q", "trials", "v1", "csv", ds),)
            ref = build_request_dataset_ref_map(build_authorized_schema_context(workspace_id="ws_q", registered_datasets=reg))

            def _make(fn: str) -> dict:
                return {
                    "dataset_ref": "d1",
                    "predicate": {"op": "and", "children": [{"op": "eq", "column_id": "c001", "value": "beta"}, {"op": "in", "column_id": "c002", "value": ["2024Q2", "2025Q1"]}]},
                    "aggregates": [
                        {"alias": "v1", "fn": fn, "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2024Q2"}},
                        {"alias": "v2", "fn": fn, "column_id": "c003", "filter": {"op": "eq", "column_id": "c002", "value": "2025Q1"}},
                    ],
                    "derived_metrics": [{"alias": "chg", "op": "delta", "left_alias": "v2", "right_alias": "v1"}],
                }

            # Sum delta = 120 - 90 = 30; Avg delta = 60 - 45 = 15.
            v_sum = validate_llm_structured_plan(_make("sum"), workspace_id="ws_q", registered_datasets=reg, dataset_ref_map=ref, query="How much did total dose for cohort beta change from 2024Q2 to 2025Q1?")
            self.assertEqual(v_sum.status, "valid")
            assert v_sum.plan and v_sum.dataset
            self.assertEqual(execute_structured_plan(v_sum.dataset, v_sum.plan).aggregates["chg"], "30")

            v_avg = validate_llm_structured_plan(_make("avg"), workspace_id="ws_q", registered_datasets=reg, dataset_ref_map=ref, query="How much did average dose for cohort beta change from 2024Q2 to 2025Q1?")
            self.assertEqual(v_avg.status, "valid")
            assert v_avg.plan and v_avg.dataset
            self.assertEqual(execute_structured_plan(v_avg.dataset, v_avg.plan).aggregates["chg"], "15.000000")

            # Explicit mismatch rejected fail closed (never silently rewritten!).
            self.assertIn(
                "agg_fn_intent_mismatch",
                validate_llm_structured_plan(_make("avg"), workspace_id="ws_q", registered_datasets=reg, dataset_ref_map=ref, query="How much did total dose for cohort beta change from 2024Q2 to 2025Q1?").error,
            )
            self.assertIn(
                "agg_fn_intent_mismatch",
                validate_llm_structured_plan(_make("sum"), workspace_id="ws_q", registered_datasets=reg, dataset_ref_map=ref, query="How much did average dose for cohort beta change from 2024Q2 to 2025Q1?").error,
            )

    def test_dataset_ref_ordering_changes_cache_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dsa = self._csv_ds(tmp, "a", "k,v\n1,10\n", sid="s_a")
            dsb = self._csv_ds(tmp, "b", "k,v\n2,20\n", sid="s_b")
            sa = build_authorized_schema_context(workspace_id="ws_q", registered_datasets=(RegisteredDatasetEntry("ws_q", "s_a", "v1", "csv", dsa),))
            sb = build_authorized_schema_context(workspace_id="ws_q", registered_datasets=(RegisteredDatasetEntry("ws_q", "s_b", "v1", "csv", dsb),))
            ref_ab = build_request_dataset_ref_map([sa[0], sb[0]])
            ref_ba = build_request_dataset_ref_map([sb[0], sa[0]])
            base = dict(
                model_id="apac.amazon.nova-lite-v1:0",
                contract_version=PLANNER_CONTRACT_VERSION,
                prompt_version=COMPACT_PLANNER_PROMPT_VERSION,
                workspace_id="ws_q",
                source_generation="gen_1",
                explicit_source_ids=None,
                schema_fingerprint="fp1",
                sample_mode="selective",
                query="Sum v",
            )
            self.assertNotEqual(
                build_planner_cache_key(**base, dataset_ref_map=ref_ab),
                build_planner_cache_key(**base, dataset_ref_map=ref_ba),
            )

    def test_csv_records_omit_redundant_cell_locators_while_keeping_row_locator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = self._csv_ds(tmp, "lean", "a,b\n1,hello\n2,world\n")
            for rec in ds.records:
                self.assertEqual(rec.cell_locators, {})
                self.assertEqual(rec.row_locator["kind"], "csv_row")
                self.assertIn("row_number", rec.row_locator)
                self.assertIn("line_end", rec.row_locator)


if __name__ == "__main__":
    unittest.main()
