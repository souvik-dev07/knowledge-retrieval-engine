"""Offline regression tests covering every proven defect from the structured planner audit."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (  # noqa: E402
    ALLOWED_AGG_FNS,
    ALLOWED_DERIVED_OPS,
    ALLOWED_PRED_OPS,
    AggregateSpec,
    DatasetValueIndex,
    DerivedMetricSpec,
    ExecutionResult,
    LLM_RESTRICTED_EXECUTOR_FIELDS,
    PredicateNode,
    StructuredPlan,
    execute_structured_plan,
    ingest_csv_streaming,
)
from src.kre_core.phase3 import (  # noqa: E402
    PLANNER_CONTRACT_VERSION,
    RegisteredDatasetEntry,
    build_authorized_schema_context,
    build_compact_schema_payload,
    format_direct_structured_result,
    should_include_sample_rows,
    validate_llm_structured_plan,
)
from src.kre_core.phase3.bedrock_planner import (  # noqa: E402
    COMPACT_PLANNER_PROMPT_VERSION,
    COMPACT_PLANNER_SYSTEM_PROMPT,
    BedrockStructuredPlanProvider,
    redact_sensitive_text,
)


class _FakeConverseClient:
    def __init__(self, text: str) -> None:
        self._text = text
        self.last_kwargs: dict = {}

    def converse(self, **kwargs):
        self.last_kwargs = kwargs
        return {
            "stopReason": "end_turn",
            "output": {"message": {"content": [{"text": self._text}]}},
            "usage": {"inputTokens": 321, "outputTokens": 77},
        }


class PlannerAuditFixesTests(unittest.TestCase):
    def _csv_ds(self, tmp: str, name: str, text: str, *, ws: str = "ws_a"):
        p = Path(tmp) / f"{name}.csv"
        p.write_text(text, encoding="utf-8")
        return ingest_csv_streaming(p, workspace_id=ws, source_id=name, source_version="v1")

    def test_execution_safety_empty_subset_partial_null_zero_and_count_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = self._csv_ds(
                tmp,
                "ledger",
                "grp,code,val\n"
                "A,X1,0\n"
                "B,X2,\n"
                "C,X3,10\n",
            )
            # 1. Global matched > 0, per-aggregate filter matches 0 rows (Q116 pattern).
            p_empty_sub = StructuredPlan(
                "ws_a", "ledger", "s001", "v1",
                aggregates=(
                    AggregateSpec("total_v", "sum", "c003", filter=PredicateNode("eq", "c002", "NO_SUCH")),
                ),
            )
            ex_es = execute_structured_plan(ds, p_empty_sub)
            self.assertEqual(ex_es.status, "EMPTY")
            self.assertEqual(ex_es.matched_rows, 3)
            self.assertEqual(ex_es.aggregate_matched_counts, {"total_v": 0})
            self.assertIn("empty_aggregate_subset:total_v", ex_es.warnings)
            dr_es = format_direct_structured_result(
                ex_es, source_id="ledger", source_version="v1", planning_mode="llm_plan_then_deterministic_exec"
            )
            self.assertFalse(dr_es.direct_answer_eligible)
            self.assertTrue(dr_es.ineligibility_reasons)

            # 2. All-null operand -> EMPTY and not eligible.
            p_null = StructuredPlan(
                "ws_a", "ledger", "s001", "v1",
                predicate=PredicateNode("eq", "c001", "B"),
                aggregates=(AggregateSpec("sum_b", "sum", "c003"),),
            )
            ex_n = execute_structured_plan(ds, p_null)
            self.assertEqual(ex_n.status, "EMPTY")
            self.assertEqual(ex_n.aggregate_matched_counts, {"sum_b": 1})
            self.assertIn("all_null_operand:sum_b", ex_n.warnings)
            dr_n = format_direct_structured_result(
                ex_n, source_id="ledger", source_version="v1", planning_mode="deterministic_zero_llm"
            )
            self.assertFalse(dr_n.direct_answer_eligible)

            # 3. Undefined derived calculation (division by zero) -> INCOMPLETE_EXECUTION, not eligible.
            p_zdiv = StructuredPlan(
                "ws_a", "ledger", "s001", "v1",
                aggregates=(
                    AggregateSpec("num", "sum", "c003", filter=PredicateNode("eq", "c001", "C")),
                    AggregateSpec("den", "sum", "c003", filter=PredicateNode("eq", "c001", "A")),
                ),
                derived_metrics=(DerivedMetricSpec("pct", "percent", "num", "den", zero_denominator_policy="undefined"),),
            )
            ex_zd = execute_structured_plan(ds, p_zdiv)
            self.assertEqual(ex_zd.status, "INCOMPLETE_EXECUTION")
            self.assertEqual(ex_zd.aggregate_matched_counts, {"num": 1, "den": 1})
            self.assertIsNone(ex_zd.aggregates["pct"])
            dr_zd = format_direct_structured_result(
                ex_zd, source_id="ledger", source_version="v1", planning_mode="deterministic_zero_llm"
            )
            self.assertFalse(dr_zd.direct_answer_eligible)

            # 4. Missing record locators on numeric result -> not eligible.
            fake_no_loc = ExecutionResult(
                status="COMPLETE", schema_version="v1", dataset_id="ledger", sheet_id="s001",
                source_version="v1", examined_rows=3, eligible_rows=3, matched_rows=1, rejected_rows=0,
                aggregates={"total": "10"}, aggregate_matched_counts={"total": 1},
                units={"total": None}, record_locators=(),
            )
            dr_nl = format_direct_structured_result(
                fake_no_loc, source_id="ledger", source_version="v1", planning_mode="deterministic_zero_llm"
            )
            self.assertFalse(dr_nl.direct_answer_eligible)
            self.assertIn("missing_record_locators", dr_nl.ineligibility_reasons)

            # 5. Legitimate COUNT=0 -> COMPLETE and eligible.
            p_cnt0 = StructuredPlan(
                "ws_a", "ledger", "s001", "v1",
                predicate=PredicateNode("eq", "c001", "ZZZ"),
                aggregates=(AggregateSpec("n", "count_rows"),),
            )
            ex_c0 = execute_structured_plan(ds, p_cnt0)
            self.assertEqual(ex_c0.status, "COMPLETE")
            self.assertEqual(ex_c0.aggregates["n"], 0)
            dr_c0 = format_direct_structured_result(
                ex_c0, source_id="ledger", source_version="v1", planning_mode="deterministic_zero_llm"
            )
            self.assertTrue(dr_c0.direct_answer_eligible)

            # 6. Legitimate numeric zero (group A value=0) -> COMPLETE and eligible.
            p_zero = StructuredPlan(
                "ws_a", "ledger", "s001", "v1",
                predicate=PredicateNode("eq", "c001", "A"),
                aggregates=(AggregateSpec("s", "sum", "c003"),),
            )
            ex_z0 = execute_structured_plan(ds, p_zero)
            self.assertEqual(ex_z0.status, "COMPLETE")
            self.assertEqual(ex_z0.aggregates["s"], "0")
            dr_z0 = format_direct_structured_result(
                ex_z0, source_id="ledger", source_version="v1", planning_mode="deterministic_zero_llm"
            )
            self.assertTrue(dr_z0.direct_answer_eligible)

    def test_unified_contract_restricted_fields_and_boolean_arity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = self._csv_ds(tmp, "items", "grp,val\nwest,10\neast,20\n")
            reg = (RegisteredDatasetEntry("ws_a", "items", "v1", "csv", ds),)

            # Internal execution bounds/controls rejected in LLM plans.
            for field_name, val in (
                ("max_groups", 10),
                ("max_seconds", 99.0),
                ("top_k", 1),
                ("bottom_k", 1),
                ("cursor", "abc"),
                ("fail_on_rejected_rows", True),
            ):
                vr = validate_llm_structured_plan(
                    {"workspace_id": "ws_a", "dataset_id": "items", "sheet_id": "s001", "source_version": "v1", field_name: val},
                    workspace_id="ws_a",
                    registered_datasets=reg,
                )
                self.assertEqual(vr.status, "rejected", field_name)
                self.assertIn(f"unknown_plan_field:{field_name}", vr.error)

            # Boolean arity enforced identically in validator and executor.
            for op in ("and", "or"):
                vr = validate_llm_structured_plan(
                    {
                        "workspace_id": "ws_a",
                        "dataset_id": "items",
                        "sheet_id": "s001",
                        "source_version": "v1",
                        "predicate": {"op": op, "children": [{"op": "eq", "column_id": "c001", "value": "west"}]},
                    },
                    workspace_id="ws_a",
                    registered_datasets=reg,
                )
                self.assertEqual(vr.status, "rejected")
                self.assertEqual(vr.error, f"{op}_requires_two_or_more_children")
                ex = execute_structured_plan(
                    ds,
                    StructuredPlan("ws_a", "items", "s001", "v1", predicate=PredicateNode(op, children=(PredicateNode("eq", "c001", "west"),))),
                )
                self.assertEqual(ex.status, "REJECTED_PLAN")
                self.assertEqual(ex.error, vr.error)

            # Every derived op rejected in aggregates[].fn.
            for dop in sorted(ALLOWED_DERIVED_OPS):
                vr_d = validate_llm_structured_plan(
                    {
                        "workspace_id": "ws_a",
                        "dataset_id": "items",
                        "sheet_id": "s001",
                        "source_version": "v1",
                        "aggregates": [{"alias": "m", "fn": dop, "column_id": "c002"}],
                    },
                    workspace_id="ws_a",
                    registered_datasets=reg,
                )
                self.assertEqual(vr_d.status, "rejected")
                self.assertIn(f"invalid_aggregate:{dop}:m", vr_d.error)

            # Compact payload separates aggregate vs derived rules and uses canonical constants.
            schemas = build_authorized_schema_context(workspace_id="ws_a", registered_datasets=reg)
            env = build_compact_schema_payload(schemas, include_sample_rows=None, query_text="Sum val")
            self.assertEqual(env["contract_version"], PLANNER_CONTRACT_VERSION)
            self.assertEqual(set(env["supported_operators"]), set(ALLOWED_PRED_OPS))
            self.assertEqual(set(env["supported_aggregates"]), set(ALLOWED_AGG_FNS))
            self.assertEqual(set(env["supported_derived_ops"]), set(ALLOWED_DERIVED_OPS))
            self.assertEqual(set(env["restricted_executor_fields"]), set(LLM_RESTRICTED_EXECUTOR_FIELDS))
            self.assertIn("aggregate_fn_rules", env)
            self.assertIn("derived_metric_rules", env)
            self.assertNotIn("aggregation_rules", env)
            self.assertNotIn("sample_rows", env["datasets"][0])  # selective skipped simple 2-col clean schema

    def test_prompt_uses_question_key_root_rules_and_observability_redacts_secrets(self) -> None:
        self.assertIn("NEVER wrap", COMPACT_PLANNER_SYSTEM_PROMPT)
        self.assertIn("STRICT SEPARATION", COMPACT_PLANNER_SYSTEM_PROMPT)
        self.assertIn('{"op":"and"|"or","children":', COMPACT_PLANNER_SYSTEM_PROMPT)
        for banned in ("MO_Post", "survay", "BDCQ", "AYURVEDA", "UNANI", "HOMEOPATHY"):
            self.assertNotIn(banned, COMPACT_PLANNER_SYSTEM_PROMPT)

        raw = '```json\n{"workspace_id":"w","dataset_id":"items","sheet_id":"s1","source_version":"v1","aggregates":[]}\n```'
        client = _FakeConverseClient(raw)
        prov = BedrockStructuredPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=client)
        self.assertFalse(hasattr(prov, "prefill_json_brace"))
        resp = prov.propose_structured_plan(
            query="Find item",
            schemas=[{"workspace_id": "w", "dataset_id": "items"}],
            explicit_source_ids=None,
            max_input_tokens=4000,
            max_output_tokens=600,
        )
        sent = json.loads(client.last_kwargs["messages"][0]["content"][0]["text"])
        self.assertIn("question", sent)
        self.assertNotIn("query", sent)
        self.assertEqual(resp.prompt_version, COMPACT_PLANNER_PROMPT_VERSION)
        self.assertEqual(len(resp.schema_fingerprint), 16)
        self.assertEqual(resp.raw_response_text, raw)
        self.assertEqual(resp.request_config["mode"], "compact_json")
        self.assertEqual(resp.request_config["temperature"], 0.0)
        self.assertIn("[REDACTED]", redact_sensitive_text("api_key=supersecret123 AKIAIOSFODNN7EXAMPLE"))

    def test_value_index_mixed_code_column_and_strict_identifier_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = self._csv_ds(
                tmp,
                "codes",
                "level_col,code_col,dup_a,dup_b,measure\n"
                "Level 1,AA10,Z09,Z09,10\n"
                "Level 2,BB20,Z10,Z11,20\n"
                "Level 1,99999,Z12,Z13,30\n"
                "Level 3,0042,Z14,Z15,C\n",
            )
            vidx = DatasetValueIndex()
            vidx.add_dataset(ds)
            # Majority-string mixed code column indexes numeric code "99999" and leading-zero "0042".
            self.assertEqual(len(vidx.lookup_exact_value("99999", workspace_id="ws_a")), 1)
            self.assertEqual(len(vidx.lookup_exact_value("0042", workspace_id="ws_a")), 1)
            # Majority-numeric mixed measurement column does NOT index measurements like "10" / "20".
            self.assertEqual(len(vidx.lookup_exact_value("10", workspace_id="ws_a")), 0)
            self.assertEqual(len(vidx.lookup_exact_value("C", workspace_id="ws_a")), 1)

            reg = (RegisteredDatasetEntry("ws_a", "codes", "v1", "csv", ds),)
            # Wrong column for unique identifier -> rejected fail closed, never auto-moved.
            vr_mis = validate_llm_structured_plan(
                {
                    "workspace_id": "ws_a", "dataset_id": "codes", "sheet_id": "s001", "source_version": "v1",
                    "predicate": {"op": "eq", "column_id": "c001", "value": "99999"},
                    "aggregates": [],
                },
                workspace_id="ws_a",
                registered_datasets=reg,
                query="Find record for code 99999",
            )
            self.assertEqual(vr_mis.status, "rejected")
            self.assertEqual(vr_mis.error, "identifier_column_mismatch:c001:99999:candidate=c002")

            # Duplicate value across dup_a & dup_b targeted at wrong col -> ambiguous_identifier_column.
            vr_amb = validate_llm_structured_plan(
                {
                    "workspace_id": "ws_a", "dataset_id": "codes", "sheet_id": "s001", "source_version": "v1",
                    "predicate": {"op": "eq", "column_id": "c001", "value": "Z09"},
                    "aggregates": [],
                },
                workspace_id="ws_a",
                registered_datasets=reg,
                query="Find record for Z09",
            )
            self.assertEqual(vr_amb.status, "rejected")
            self.assertEqual(vr_amb.error, "ambiguous_identifier_column:c001:Z09")

            # Truly nonexistent code -> valid plan executing to EMPTY (not falsely rejected).
            vr_none = validate_llm_structured_plan(
                {
                    "workspace_id": "ws_a", "dataset_id": "codes", "sheet_id": "s001", "source_version": "v1",
                    "predicate": {"op": "eq", "column_id": "c002", "value": "88888"},
                    "aggregates": [],
                },
                workspace_id="ws_a",
                registered_datasets=reg,
                query="Find record for code 88888",
            )
            self.assertEqual(vr_none.status, "valid")

    def test_selective_samples_and_wide_sheet_4096_byte_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            simple = self._csv_ds(tmp, "simple", "sys,sanctioned,vacant\nA,100,20\nB,50,10\n")
            s_simple = build_authorized_schema_context(
                workspace_id="ws_a", registered_datasets=(RegisteredDatasetEntry("ws_a", "simple", "v1", "csv", simple),)
            )
            self.assertFalse(should_include_sample_rows(s_simple, "What percentage of A is vacant?"))

            hdrs = [f"col_measurement_{i:03d}" for i in range(120)]
            vals = ["long_text_value_" + ("x" * 30) for _ in range(120)]
            wide = self._csv_ds(tmp, "wide120", ",".join(hdrs) + "\n" + ",".join(vals) + "\n")
            total_bytes = sum(len(json.dumps(sr.to_dict(), ensure_ascii=False).encode("utf-8")) for sr in wide.descriptor.sample_rows)
            self.assertLessEqual(total_bytes, 4096)
            self.assertTrue(wide.descriptor.sample_rows_truncated)
            s_wide = build_authorized_schema_context(
                workspace_id="ws_a", registered_datasets=(RegisteredDatasetEntry("ws_a", "wide120", "v1", "csv", wide),)
            )
            self.assertTrue(should_include_sample_rows(s_wide, "Find col_measurement_001"))


if __name__ == "__main__":
    unittest.main()
