"""Offline independent controls for HybridStructuredPlanner, validator, direct delivery, and BudgetLedger."""

from __future__ import annotations

import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (
    BudgetLedger,
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    ingest_csv_streaming,
)
from src.kre_core.phase3 import (
    HybridStructuredPlanner,
    LLMStructuredPlanResponse,
    RegisteredDatasetEntry,
    build_authorized_schema_context,
    build_compact_schema_payload,
    discover_relevant_schemas,
    validate_llm_structured_plan,
)


class _FakeSingleShotLLM:
    def __init__(self, payload: dict | None, *, failures: int = 0, error: str = "") -> None:
        self.payload = payload
        self.failures = failures
        self.error = error
        self.calls = 0
        self.last_schemas: list[dict] = []

    def propose_structured_plan(self, *, query, schemas, explicit_source_ids, max_input_tokens, max_output_tokens):
        self.calls += 1
        self.last_schemas = list(schemas)
        return LLMStructuredPlanResponse(
            payload=self.payload,
            model_id="mock-planner-v1",
            attempts=1,
            failures=self.failures,
            retries=0,
            input_tokens=180,
            output_tokens=65,
            usage_source="provider_reported",
            latency_ms=42.5,
            cost_usd=0.0,
            error=self.error,
        )


class HybridStructuredPlannerControlsTests(unittest.TestCase):
    def _setup_unseen_workspace(self, tmp: str):
        t = Path(tmp)
        csv_a = t / "clinic_visits.csv"
        csv_a.write_text(
            "region,clinic,patient_count,cost_usd,status\n"
            "north,c1,10,100.50,completed\n"
            "north,c2,20,200.50,completed\n"
            "north,c3,5,50.00,cancelled\n"
            "south,c4,,80.00,completed\n"
            "south,c5,15,120.00,completed\n",
            encoding="utf-8",
        )
        csv_mixed = t / "mixed_fees.csv"
        csv_mixed.write_text("item,fee\na,$10\nb,€20\n", encoding="utf-8")

        pipe = Phase2Pipeline(t / "store")
        ds_a = ingest_csv_streaming(csv_a, workspace_id="ws_unseen_ctrl", source_id="clinic_a", source_version="v1")
        ds_m = ingest_csv_streaming(csv_mixed, workspace_id="ws_unseen_ctrl", source_id="mixed_m", source_version="v1")
        for ds in (ds_a, ds_m):
            d = ds.descriptor
            pipe.ingest_document(
                CanonicalDocument(
                    "ws_unseen_ctrl", d.source_id, d.source_version, d.content_hash, "csv", d.source_id, 1, True, True, (),
                    (CanonicalRegion(f"ev_{d.source_id}", "ws_unseen_ctrl", d.source_id, d.source_version, d.content_hash, EvidenceKind.DATASET_SCHEMA, 1, d.source_id, d.source_id, (d.source_id,), SourceLocator(kind="tabular_sheet", sheet_id=d.sheet_id, sheet_name=d.sheet_name), TrustLevel.VERIFIED, RegionDisposition.INDEXED),),
                    {},
                )
            )
        reg = (
            RegisteredDatasetEntry("ws_unseen_ctrl", "clinic_a", "v1", "csv", ds_a),
            RegisteredDatasetEntry("ws_unseen_ctrl", "mixed_m", "v1", "csv", ds_m),
        )
        # Foreign workspace entry must never leak into schema context.
        foreign = RegisteredDatasetEntry("ws_foreign", "secret_ds", "v1", "csv", ds_a)
        return pipe, pipe.reader("ws_unseen_ctrl"), reg, ds_a, ds_m, foreign

    def test_schema_context_excludes_foreign_workspace_and_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, reg, _, _, foreign = self._setup_unseen_workspace(tmp)
            ctx = build_authorized_schema_context(workspace_id="ws_unseen_ctrl", registered_datasets=(*reg, foreign))
            sids = {c.source_id for c in ctx}
            self.assertEqual(sids, {"clinic_a", "mixed_m"})
            self.assertNotIn("secret_ds", sids)
            # Safe bounded profiling metadata only: no raw row dumps or numeric cell listings.
            d_c = next(c for c in ctx if c.source_id == "clinic_a")
            cost_col = next(c for c in d_c.columns if c["original_header"] == "cost_usd")
            self.assertEqual(cost_col["min_value"], "50.00")
            self.assertEqual(cost_col["max_value"], "200.50")
            self.assertEqual(cost_col["frequent_values"], [])
            status_col = next(c for c in d_c.columns if c["original_header"] == "status")
            self.assertEqual(status_col["frequent_values"], [["completed", 4], ["cancelled", 1]])
            self.assertLessEqual(len(d_c.sample_rows), 7)
            self.assertTrue(bool(d_c.sample_rows_seed))
            serialized = str([c.to_dict() for c in ctx])
            self.assertNotIn('"records"', serialized)
            # When sample rows are disabled in compact payload, raw row values like 100.50 are omitted.
            env_no_samples = build_compact_schema_payload(ctx, include_sample_rows=False)
            self.assertNotIn("100.50", str(env_no_samples))
            # Multi-currency column reports mixed currencies clearly (not misleading 100% decimal).
            d_m = next(c for c in ctx if c.source_id == "mixed_m")
            fee_col = next(c for c in d_m.columns if c["original_header"] == "fee")
            self.assertEqual(fee_col["data_type"], "mixed")
            self.assertEqual(fee_col["mixed_composition"], "mixed_currencies: EUR, USD")
            self.assertLess(fee_col["type_confidence"], 1.0)

    def test_validator_rejects_hallucinations_sql_injection_types_stale_and_ambiguity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, reg, ds_a, _, _ = self._setup_unseen_workspace(tmp)
            d = ds_a.descriptor
            cm = {c.original_header: c.column_id for c in d.columns}

            # Forbidden code/SQL key
            r_sql = validate_llm_structured_plan({"dataset_id": d.dataset_id, "sql": "SELECT * FROM x"}, workspace_id="ws_unseen_ctrl", registered_datasets=reg)
            self.assertEqual(r_sql.status, "rejected")
            self.assertIn("forbidden_code_or_sql_key:sql", r_sql.error)

            # Hallucinated column
            r_col = validate_llm_structured_plan(
                {"dataset_id": d.dataset_id, "aggregates": [{"alias": "t", "fn": "sum", "column_id": "c999"}]},
                workspace_id="ws_unseen_ctrl", registered_datasets=reg,
            )
            self.assertEqual(r_col.status, "rejected")
            self.assertIn("unknown_aggregate_column", r_col.error)

            # Non-numeric sum rejected
            r_type = validate_llm_structured_plan(
                {"dataset_id": d.dataset_id, "aggregates": [{"alias": "t", "fn": "sum", "column_id": cm["clinic"]}]},
                workspace_id="ws_unseen_ctrl", registered_datasets=reg,
            )
            self.assertEqual(r_type.status, "rejected")
            self.assertIn("non_numeric_column_for_sum", r_type.error)

            # count_rows forbids column_id
            r_cr = validate_llm_structured_plan(
                {"dataset_id": d.dataset_id, "aggregates": [{"alias": "c", "fn": "count_rows", "column_id": cm["clinic"]}]},
                workspace_id="ws_unseen_ctrl", registered_datasets=reg,
            )
            self.assertEqual(r_cr.status, "rejected")

            # Stale source version rejected
            r_st = validate_llm_structured_plan(
                {"dataset_id": d.dataset_id, "source_version": "v99", "aggregates": [{"alias": "c", "fn": "count_rows"}]},
                workspace_id="ws_unseen_ctrl", registered_datasets=reg,
            )
            self.assertEqual(r_st.status, "rejected")
            self.assertIn("stale_source_version", r_st.error)

            # Unauthorized explicit source rejected
            r_un = validate_llm_structured_plan(
                {"dataset_id": d.dataset_id, "aggregates": [{"alias": "c", "fn": "count_rows"}]},
                workspace_id="ws_unseen_ctrl", registered_datasets=reg, explicit_source_ids=("mixed_m",),
            )
            self.assertEqual(r_un.status, "rejected")
            self.assertIn("unauthorized_source", r_un.error)

            # Ambiguous duplicate dataset registration returns clarification_required
            dup_reg = (*reg, RegisteredDatasetEntry("ws_unseen_ctrl", "clinic_a", "v1", "csv", ds_a))
            r_amb = validate_llm_structured_plan(
                {"dataset_id": d.dataset_id, "aggregates": [{"alias": "c", "fn": "count_rows"}]},
                workspace_id="ws_unseen_ctrl", registered_datasets=dup_reg,
            )
            self.assertEqual(r_amb.status, "clarification_required")

    def test_llm_plan_executes_negation_multi_filter_multi_op_nulls_empty_mixed_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe, reader, reg, ds_a, ds_m, _ = self._setup_unseen_workspace(tmp)
            ledger = BudgetLedger(Path(tmp) / "ledger")
            d = ds_a.descriptor
            cm = {c.original_header: c.column_id for c in d.columns}

            # 1. Negation + multiple filters + multiple ops (SUM + AVG + MIN + MAX + COUNT_ROWS + COUNT_NON_NULL) + derived ratio + rounding!
            llm_ok = _FakeSingleShotLLM({
                "workspace_id": "ws_unseen_ctrl",
                "dataset_id": d.dataset_id,
                "sheet_id": d.sheet_id,
                "source_version": "v1",
                "predicate": {
                    "op": "and",
                    "children": [
                        {"op": "eq", "column_id": cm["region"], "value": "north"},
                        {"op": "not", "children": [{"op": "eq", "column_id": cm["status"], "value": "cancelled"}]},
                        {"op": "not_null", "column_id": cm["patient_count"]},
                    ],
                },
                "aggregates": [
                    {"alias": "total_cost", "fn": "sum", "column_id": cm["cost_usd"]},
                    {"alias": "avg_cost", "fn": "avg", "column_id": cm["cost_usd"]},
                    {"alias": "min_pat", "fn": "min", "column_id": cm["patient_count"]},
                    {"alias": "max_pat", "fn": "max", "column_id": cm["patient_count"]},
                    {"alias": "rows", "fn": "count_rows"},
                    {"alias": "pat_non_null", "fn": "count_non_null", "column_id": cm["patient_count"]},
                ],
                "derived_metrics": [
                    {"alias": "cost_per_avg", "op": "ratio", "left_alias": "total_cost", "right_alias": "avg_cost", "scale": 2},
                ],
                "rounding_decimals": 2,
            })
            planner = HybridStructuredPlanner(llm_provider=llm_ok, budget_ledger=ledger)
            out = planner.plan_and_execute(
                query="Total and average cost for non-cancelled north clinics with non-null patients",
                workspace_id="ws_unseen_ctrl", reader=reader, registered_datasets=reg, allow_llm=True,
            )
            self.assertEqual(out.status, "executed")
            self.assertEqual(out.planning_mode, "llm_plan_then_deterministic_exec")
            self.assertEqual(out.llm_calls, 1)
            self.assertEqual(llm_ok.calls, 1)
            dr = out.direct_result
            assert dr is not None
            self.assertTrue(dr.direct_answer_eligible)
            self.assertEqual(Decimal(str(dr.computed_values["total_cost"])), Decimal("301.00"))
            self.assertEqual(Decimal(str(dr.computed_values["avg_cost"])), Decimal("150.50"))
            self.assertEqual(Decimal(str(dr.computed_values["min_pat"])), Decimal("10"))
            self.assertEqual(Decimal(str(dr.computed_values["max_pat"])), Decimal("20"))
            self.assertEqual(dr.computed_values["rows"], "2.00")
            self.assertEqual(dr.computed_values["pat_non_null"], "2.00")
            self.assertEqual(dr.matched_rows, 2)
            self.assertEqual(dr.examined_rows, 5)
            self.assertEqual(ledger.usage("ws_unseen_ctrl")["calls"], 1)
            self.assertEqual(ledger.usage("ws_unseen_ctrl")["tokens"], 245)

            # 2. Grouping + null counting across full table
            llm_grp = _FakeSingleShotLLM({
                "dataset_id": d.dataset_id,
                "group_by": [cm["region"]],
                "aggregates": [{"alias": "non_null_pat", "fn": "count_non_null", "column_id": cm["patient_count"]}],
            })
            out_grp = HybridStructuredPlanner(llm_provider=llm_grp).plan_and_execute(
                query="Count non-null patients per region", workspace_id="ws_unseen_ctrl", reader=reader, registered_datasets=reg, allow_llm=True,
            )
            self.assertEqual(out_grp.status, "executed")
            assert out_grp.direct_result is not None
            by_reg = {r[cm["region"]]: r["non_null_pat"] for r in out_grp.direct_result.rows}
            self.assertEqual(by_reg, {"north": 3, "south": 1})

            # 3. Empty selection returns EMPTY cleanly (never fabricated zero)
            llm_emp = _FakeSingleShotLLM({
                "dataset_id": d.dataset_id,
                "predicate": {"op": "eq", "column_id": cm["region"], "value": "west"},
                "aggregates": [{"alias": "total_cost", "fn": "sum", "column_id": cm["cost_usd"]}],
            })
            out_emp = HybridStructuredPlanner(llm_provider=llm_emp).plan_and_execute(
                query="Total cost in west region", workspace_id="ws_unseen_ctrl", reader=reader, registered_datasets=reg, allow_llm=True,
            )
            assert out_emp.direct_result is not None
            self.assertEqual(out_emp.direct_result.status, "EMPTY")

            # 4. Mixed units dataset rejected by executor
            dm = ds_m.descriptor
            cmm = {c.original_header: c.column_id for c in dm.columns}
            llm_mix = _FakeSingleShotLLM({
                "dataset_id": dm.dataset_id,
                "aggregates": [{"alias": "s", "fn": "sum", "column_id": cmm["fee"]}],
            })
            out_mix = HybridStructuredPlanner(llm_provider=llm_mix).plan_and_execute(
                query="Sum fee", workspace_id="ws_unseen_ctrl", reader=reader, registered_datasets=reg, allow_llm=True,
            )
            self.assertEqual(out_mix.status, "rejected")

            # 5. LLM failure does NOT retry (strictly 1 attempt) and returns explicit unresolved
            llm_fail = _FakeSingleShotLLM(None, failures=1, error="provider_timeout")
            out_fail = HybridStructuredPlanner(llm_provider=llm_fail, budget_ledger=ledger).plan_and_execute(
                query="Complex ambiguous calc", workspace_id="ws_unseen_ctrl", reader=reader, registered_datasets=reg, allow_llm=True,
            )
            self.assertEqual(out_fail.status, "unresolved")
            self.assertEqual(llm_fail.calls, 1)

            # 6. Deterministic-first zero-LLM path
            out_det = HybridStructuredPlanner(llm_provider=llm_fail).plan_and_execute(
                query="sum of cost_usd", workspace_id="ws_unseen_ctrl", reader=reader, registered_datasets=reg, allow_llm=True,
            )
            self.assertEqual(out_det.planning_mode, "deterministic_zero_llm")
            self.assertEqual(out_det.llm_calls, 0)
            self.assertEqual(llm_fail.calls, 1)  # still 1, not invoked!

    def test_unambiguous_column_alias_binding_and_collision_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, reg, ds_a, _, _ = self._setup_unseen_workspace(tmp)
            d = ds_a.descriptor
            # Unambiguous normalized_name/header binds cleanly to canonical column_id.
            res = validate_llm_structured_plan(
                {
                    "workspace_id": "ws_unseen_ctrl",
                    "dataset_id": d.dataset_id,
                    "predicate": {"op": "eq", "column_id": "REGION", "value": "north"},
                    "aggregates": [{"alias": "total", "fn": "sum", "column_id": "cost_usd"}],
                },
                workspace_id="ws_unseen_ctrl",
                registered_datasets=reg,
            )
            self.assertEqual(res.status, "valid")
            self.assertEqual(res.column_binding_mode, "alias_resolved")
            self.assertTrue(len(res.resolved_aliases) >= 1)

            # Ambiguous duplicate header MUST fail closed with ambiguous_column_reference.
            dup_csv = Path(tmp) / "dup_headers.csv"
            dup_csv.write_text("score,Score,val\n1,2,3\n", encoding="utf-8")
            ds_dup = ingest_csv_streaming(dup_csv, workspace_id="ws_unseen_ctrl", source_id="dup_s", source_version="v1")
            dup_reg = (RegisteredDatasetEntry("ws_unseen_ctrl", "dup_s", "v1", "csv", ds_dup),)
            res_amb = validate_llm_structured_plan(
                {
                    "workspace_id": "ws_unseen_ctrl",
                    "dataset_id": ds_dup.descriptor.dataset_id,
                    "aggregates": [{"alias": "t", "fn": "sum", "column_id": "score"}],
                },
                workspace_id="ws_unseen_ctrl",
                registered_datasets=dup_reg,
            )
            self.assertEqual(res_amb.status, "rejected")
            self.assertIn("ambiguous_column_reference:score", res_amb.error)

    def test_discover_relevant_schemas_handles_underscores_plurals_and_reduces_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, reg, _, _, _ = self._setup_unseen_workspace(tmp)
            full_len = len(str([s.to_dict() for s in build_authorized_schema_context(workspace_id="ws_unseen_ctrl", registered_datasets=reg)]))
            disc = discover_relevant_schemas(
                "What is the total clinic visits cost in dollars?",
                workspace_id="ws_unseen_ctrl",
                registered_datasets=reg,
                max_datasets=1,
            )
            self.assertEqual([s.source_id for s in disc], ["clinic_a"])
            compact = build_compact_schema_payload(disc)
            self.assertLess(len(str(compact)), full_len)
            self.assertIn("supported_operators", compact)
            self.assertEqual(compact["datasets"][0]["columns"][0]["id"], "c001")
            self.assertNotIn("normalized_name", compact["datasets"][0]["columns"][0])

    def test_intent_validation_rejects_hallucinated_filters_nulls_tautology_and_missing_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, reader, reg, ds_a, _, _ = self._setup_unseen_workspace(tmp)
            d = ds_a.descriptor
            cm = {c.original_header: c.column_id for c in d.columns}

            # 1. Unrequested is_null predicate rejected (never treated as legitimate EMPTY!)
            r_null = validate_llm_structured_plan(
                {
                    "dataset_id": d.dataset_id,
                    "predicate": {"op": "and", "children": [
                        {"op": "eq", "column_id": cm["region"], "value": "north"},
                        {"op": "is_null", "column_id": cm["patient_count"]},
                    ]},
                    "aggregates": [{"alias": "s", "fn": "sum", "column_id": cm["cost_usd"]}],
                },
                workspace_id="ws_unseen_ctrl",
                registered_datasets=reg,
                query="Total cost in north region",
            )
            self.assertEqual(r_null.status, "rejected")
            self.assertFalse(r_null.semantic_plan_valid)
            self.assertIn("unrequested_null_predicate", r_null.error)

            # 2. Explicit null request IS allowed!
            r_null_ok = validate_llm_structured_plan(
                {
                    "dataset_id": d.dataset_id,
                    "predicate": {"op": "is_null", "column_id": cm["patient_count"]},
                    "aggregates": [{"alias": "c", "fn": "count_rows"}],
                },
                workspace_id="ws_unseen_ctrl",
                registered_datasets=reg,
                query="How many rows have missing patient_count?",
            )
            self.assertEqual(r_null_ok.status, "valid")
            self.assertTrue(r_null_ok.semantic_plan_valid)

            # 3. Hallucinated filter literal NOT in query rejected!
            r_hal = validate_llm_structured_plan(
                {
                    "dataset_id": d.dataset_id,
                    "predicate": {"op": "in", "column_id": cm["region"], "value": ["Zone A", "Zone B"]},
                    "aggregates": [{"alias": "s", "fn": "sum", "column_id": cm["cost_usd"]}],
                },
                workspace_id="ws_unseen_ctrl",
                registered_datasets=reg,
                query="Total cost across all regions",
            )
            self.assertEqual(r_hal.status, "rejected")
            self.assertFalse(r_hal.semantic_plan_valid)
            self.assertIn("ungrounded_filter_literal", r_hal.error)

            # 4. Explicit user literal not in dataset is ALLOWED and yields legitimate_empty_selection!
            llm_west = _FakeSingleShotLLM({
                "dataset_id": d.dataset_id,
                "predicate": {"op": "eq", "column_id": cm["region"], "value": "west"},
                "aggregates": [{"alias": "s", "fn": "sum", "column_id": cm["cost_usd"]}],
            })
            out_west = HybridStructuredPlanner(llm_provider=llm_west).plan_and_execute(
                query="Total cost in west region",
                workspace_id="ws_unseen_ctrl",
                reader=reader,
                registered_datasets=reg,
                allow_llm=True,
            )
            assert out_west.direct_result is not None
            self.assertEqual(out_west.direct_result.status, "EMPTY")
            self.assertEqual(out_west.direct_result.empty_reason, "legitimate_empty_selection")

            # 5. Tautological derived metric sum(x) - sum(x) rejected!
            r_taut = validate_llm_structured_plan(
                {
                    "dataset_id": d.dataset_id,
                    "aggregates": [
                        {"alias": "a", "fn": "sum", "column_id": cm["cost_usd"]},
                        {"alias": "b", "fn": "sum", "column_id": cm["cost_usd"]},
                    ],
                    "derived_metrics": [{"alias": "diff", "op": "delta", "left_alias": "a", "right_alias": "b"}],
                },
                workspace_id="ws_unseen_ctrl",
                registered_datasets=reg,
                query="Change in cost between 2024 and 2025",
            )
            self.assertEqual(r_taut.status, "rejected")
            self.assertIn("tautological_derived_metric", r_taut.error)

            # 6. Omitted explicit code filter present in dataset rejected!
            code_csv = Path(tmp) / "metrics.csv"
            code_csv.write_text("year,metric_code,amount\n2021,X09,100\n2021,X10,200\n", encoding="utf-8")
            ds_code = ingest_csv_streaming(code_csv, workspace_id="ws_unseen_ctrl", source_id="metrics_c", source_version="v1")
            reg_code = (RegisteredDatasetEntry("ws_unseen_ctrl", "metrics_c", "v1", "csv", ds_code),)
            r_miss = validate_llm_structured_plan(
                {
                    "dataset_id": ds_code.descriptor.dataset_id,
                    "predicate": {"op": "eq", "column_id": "c001", "value": 2021},
                    "aggregates": [{"alias": "c", "fn": "count_rows"}],
                },
                workspace_id="ws_unseen_ctrl",
                registered_datasets=reg_code,
                query="Count rows for metric (X09) in 2021",
            )
            self.assertEqual(r_miss.status, "rejected")
            self.assertIn("missing_explicit_query_code_filter:X09", r_miss.error)

    def test_independent_schema_lane_respects_top_k_and_preserves_schema_rank(self) -> None:
        from src.kre_core.phase3 import Phase3Slice3Engine, Slice3QueryRequest

        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp) / "store")
            # 1 dataset_schema chunk matching "budget alpha" + 6 narrative PDF chunks.
            pipe.ingest_document(
                CanonicalDocument(
                    "ws_lane", "alpha_csv", "v1", "h_csv", "csv", "alpha_budget.csv", 1, True, True, (),
                    (CanonicalRegion("ev_s1", "ws_lane", "alpha_csv", "v1", "h_csv", EvidenceKind.DATASET_SCHEMA, 1, "CSV dataset alpha_budget columns budget alpha total", "CSV dataset alpha_budget columns budget alpha total", ("alpha_budget.csv",), SourceLocator(kind="tabular_sheet", sheet_id="s001", sheet_name="Sheet1"), TrustLevel.VERIFIED, RegionDisposition.INDEXED),),
                    {},
                )
            )
            regs = tuple(
                CanonicalRegion(f"ev_n{i}", "ws_lane", "pdf_n", "v1", "h_pdf", EvidenceKind.NARRATIVE, i, f"Narrative paragraph {i} about budget alpha planning.", f"Narrative paragraph {i} about budget alpha planning.", ("Sec 1",), SourceLocator(kind="pdf_region", pdf_page_number=i), TrustLevel.VERIFIED, RegionDisposition.INDEXED, embed_eligible=True)
                for i in range(1, 7)
            )
            pipe.ingest_document(CanonicalDocument("ws_lane", "pdf_n", "v1", "h_pdf", "pdf", "report.pdf", 6, True, True, (), regs, {}))
            eng = Phase3Slice3Engine(pipe.reader)
            res = eng.execute(Slice3QueryRequest("ws_lane", "budget alpha total", top_k=4, independent_schema_lane=True))
            rr = res.requirement_results[0]
            self.assertLessEqual(len(rr.primary_evidence), 4)
            self.assertEqual(rr.dropped_primary_count, 0)
            self.assertTrue(any(ev.citation.source_id == "alpha_csv" for ev in rr.primary_evidence))


if __name__ == "__main__":
    unittest.main()
