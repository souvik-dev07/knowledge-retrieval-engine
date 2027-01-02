"""Final safety hardening tests: metric binding, windowing, schema normalization, and collisions.

Zero benchmark names, question IDs, or expected answers. Uses fresh synthetic schemas and controls.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import ingest_csv_streaming, normalize_identifier_tokens  # noqa: E402
from src.kre_core.phase3 import RegisteredDatasetEntry  # noqa: E402
from src.kre_core.phase3.hybrid_planner import _build_column_alias_map, _resolve_column_id, validate_llm_structured_plan  # noqa: E402
from src.kre_core.phase4 import BedrockSemanticVerifierProvider, SemanticVerificationRequest  # noqa: E402
from src.kre_core.phase4.verifier import _extract_relevant_window  # noqa: E402


class FinalSafetyHardeningTests(unittest.TestCase):
    def test_generic_identifier_normalization_and_collision_rejection(self) -> None:
        self.assertEqual(normalize_identifier_tokens("passesIssued"), ("passes", "issued"))
        self.assertEqual(normalize_identifier_tokens("PassesIssued"), ("passes", "issued"))
        self.assertEqual(normalize_identifier_tokens("passes_issued"), ("passes", "issued"))
        self.assertEqual(normalize_identifier_tokens("passes-issued"), ("passes", "issued"))
        self.assertEqual(normalize_identifier_tokens("HTTPResponseCode"), ("http", "response", "code"))
        self.assertEqual(normalize_identifier_tokens("GrantUSD"), ("grant", "usd"))
        self.assertEqual(normalize_identifier_tokens("Q2FY2026Revenue"), ("q2", "fy", "2026", "revenue"))
        self.assertEqual(normalize_identifier_tokens("Café_Revenue"), ("cafe", "revenue"))
        self.assertEqual(normalize_identifier_tokens("Three Months Ended / June 27, 2026"), ("three", "months", "ended", "june", "27", "2026"))

        # Ambiguous normalized header collision MUST fail closed with ambiguous_column_reference.
        class _Col:
            def __init__(self, oh: str, nn: str) -> None:
                self.original_header = oh
                self.normalized_name = nn

        col_map = {
            "c001": _Col("passesIssued", "passesissued"),
            "c002": _Col("passes_issued", "passes_issued"),
            "c003": _Col("uniqueMetric", "uniquemetric"),
        }
        amap, amb = _build_column_alias_map(col_map)
        cid_bad, err_bad = _resolve_column_id("passes issued", col_map, amap, amb, [])
        self.assertIsNone(cid_bad)
        self.assertEqual(err_bad, "ambiguous_column_reference:passes issued")

        # Unique normalized alias resolves cleanly to canonical column_id.
        cid_ok, err_ok = _resolve_column_id("unique metric", col_map, amap, amb, [])
        self.assertEqual(cid_ok, "c003")
        self.assertEqual(err_ok, "")

    def test_metric_binding_closes_dataset_name_filter_currency_period_and_subset_loopholes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1. Dataset-name loophole closed: summing Age in attention_study.csv for "average attention score" REJECTED!
            p1 = td / "attention_study.csv"
            p1.write_text("Subject,Age,AttentionScore\nS1,24,0.8\nS2,31,0.9\n", encoding="utf-8")
            ds1 = ingest_csv_streaming(p1, workspace_id="ws_s", source_id="attention_study", source_version="v1")
            cm1 = {c.original_header: c.column_id for c in ds1.descriptor.columns}
            r1 = validate_llm_structured_plan(
                {"dataset_id": ds1.descriptor.dataset_id, "aggregates": [{"alias": "a", "fn": "avg", "column_id": cm1["Age"]}]},
                workspace_id="ws_s", registered_datasets=(RegisteredDatasetEntry("ws_s", "attention_study", "v1", "csv", ds1),),
                query="What is the average attention score?",
            )
            self.assertEqual(r1.status, "rejected")
            self.assertIn("ungrounded_metric_column", r1.error)

            # 2. Filter-literal loophole closed: summing Humidity with Region==North for "total revenue in North" REJECTED!
            p2 = td / "warehouse.csv"
            p2.write_text("Region,Humidity,RevenueUSD\nNorth,60,1200\nSouth,45,800\n", encoding="utf-8")
            ds2 = ingest_csv_streaming(p2, workspace_id="ws_s", source_id="warehouse", source_version="v1")
            cm2 = {c.original_header: c.column_id for c in ds2.descriptor.columns}
            reg2 = (RegisteredDatasetEntry("ws_s", "warehouse", "v1", "csv", ds2),)
            r2 = validate_llm_structured_plan(
                {
                    "dataset_id": ds2.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": cm2["Region"], "value": "North"},
                    "aggregates": [{"alias": "rev", "fn": "sum", "column_id": cm2["Humidity"]}],
                },
                workspace_id="ws_s", registered_datasets=reg2,
                query="What is total revenue in North?",
            )
            self.assertEqual(r2.status, "rejected")
            self.assertIn("ungrounded_metric_column", r2.error)

            # 3. Positive control: matching named metric column with matching currency PASSES.
            p3 = td / "sales_inr.csv"
            p3.write_text("Region,Revenue\nNorth,₹1200\nSouth,₹800\n", encoding="utf-8")
            ds3 = ingest_csv_streaming(p3, workspace_id="ws_s", source_id="sales_inr", source_version="v1")
            cm3 = {c.original_header: c.column_id for c in ds3.descriptor.columns}
            reg3 = (RegisteredDatasetEntry("ws_s", "sales_inr", "v1", "csv", ds3),)
            r3_ok = validate_llm_structured_plan(
                {"dataset_id": ds3.descriptor.dataset_id, "aggregates": [{"alias": "rev", "fn": "sum", "column_id": cm3["Revenue"]}]},
                workspace_id="ws_s", registered_datasets=reg3,
                query="What is total revenue in INR?",
            )
            self.assertEqual(r3_ok.status, "valid", r3_ok.error)

            # 4. Currency mismatch REJECTED (asking USD against INR column).
            r3_bad_cur = validate_llm_structured_plan(
                {"dataset_id": ds3.descriptor.dataset_id, "aggregates": [{"alias": "rev", "fn": "sum", "column_id": cm3["Revenue"]}]},
                workspace_id="ws_s", registered_datasets=reg3,
                query="What is total revenue in USD?",
            )
            self.assertEqual(r3_bad_cur.status, "rejected")
            self.assertIn("currency_mismatch", r3_bad_cur.error)

            # 5. Period column mismatch REJECTED (asking 2026 against 2025 header).
            p4 = td / "yearly.csv"
            p4.write_text("line_item,Revenue 2025,Revenue 2026\nTotal revenue,100,150\n", encoding="utf-8")
            ds4 = ingest_csv_streaming(p4, workspace_id="ws_s", source_id="yearly", source_version="v1")
            cm4 = {c.original_header: c.column_id for c in ds4.descriptor.columns}
            reg4 = (RegisteredDatasetEntry("ws_s", "yearly", "v1", "csv", ds4),)
            r4_bad_yr = validate_llm_structured_plan(
                {"dataset_id": ds4.descriptor.dataset_id, "aggregates": [{"alias": "rev", "fn": "sum", "column_id": cm4["Revenue 2025"]}]},
                workspace_id="ws_s", registered_datasets=reg4,
                query="What was total revenue in 2026?",
            )
            self.assertEqual(r4_bad_yr.status, "rejected")
            self.assertIn("period_column_mismatch", r4_bad_yr.error)

            # 6. Structural subset rejection (zero domain vocabulary list!): "Total rural households" != "total households".
            p5 = td / "census.csv"
            p5.write_text("Category,Households2026\nTotal rural households,400\n", encoding="utf-8")
            ds5 = ingest_csv_streaming(p5, workspace_id="ws_s", source_id="census", source_version="v1")
            cm5 = {c.original_header: c.column_id for c in ds5.descriptor.columns}
            r5 = validate_llm_structured_plan(
                {
                    "dataset_id": ds5.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": cm5["Category"], "value": "Total rural households"},
                    "aggregates": [{"alias": "h", "fn": "sum", "column_id": cm5["Households2026"]}],
                },
                workspace_id="ws_s", registered_datasets=(RegisteredDatasetEntry("ws_s", "census", "v1", "csv", ds5),),
                query="What are total households in 2026?",
            )
            self.assertEqual(r5.status, "rejected")
            self.assertIn("ungrounded_filter_literal", r5.error)

            # 7. Synonym without verified alias/mapping fails closed cleanly (never guesses).
            r6 = validate_llm_structured_plan(
                {"dataset_id": ds2.descriptor.dataset_id, "aggregates": [{"alias": "x", "fn": "sum", "column_id": cm2["RevenueUSD"]}]},
                workspace_id="ws_s", registered_datasets=reg2,
                query="What is total turnover?",
            )
            self.assertEqual(r6.status, "rejected")
            self.assertIn("ungrounded_metric_column", r6.error)

    def test_requirement_aware_windowing_and_separate_estimated_tokens(self) -> None:
        # Answer buried past char 1200 MUST be retained by _extract_relevant_window (not blind prefix slice).
        long_text = ("Background filler sentence about general context. " * 32) + "Target turbine efficiency reached 47.8% in winter trials." + (" Trailing note." * 10)
        self.assertGreater(len(long_text), 1500)
        win = _extract_relevant_window(long_text, {"turbine", "efficiency", "winter"}, max_chars=300)
        self.assertIn("47.8%", win)
        self.assertIn("turbine efficiency", win)
        self.assertLessEqual(len(win), 320)

        # Zero-attempt pre-call rejection records estimated_input_tokens separately from billed input_tokens=0.
        prov = BedrockSemanticVerifierProvider(client=object(), max_calls=1)
        resp = prov.verify(SemanticVerificationRequest(
            query="q", requirement_target="q",
            evidence_snippets=({"evidence_id": "e1", "text": "x" * 1000},),
            max_input_tokens=50,
        ))
        self.assertEqual(resp.attempts, 0)
        self.assertEqual(resp.input_tokens, 0)
        self.assertGreater(resp.estimated_input_tokens, 50)
        self.assertEqual(resp.usage_source, "none")


if __name__ == "__main__":
    unittest.main()
