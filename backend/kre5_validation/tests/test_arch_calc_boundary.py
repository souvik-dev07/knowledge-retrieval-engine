"""Offline generalization tests for calculation boundary, routing disambiguation, and Phase 5 preservation.

Uses strictly fresh synthetic fixtures (zero benchmark IDs, filenames, or expected answers hardcoded in src/).
"""

from __future__ import annotations

import sys
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.kre_core.phase2 import (
    AggregateSpec,
    DerivedMetricSpec,
    PredicateNode,
    ScalarCalculationPlan,
    StructuredPlan,
    TrustLevel,
    bind_scalar_operand,
    execute_scalar_calculation,
    execute_structured_plan,
    ingest_csv_streaming,
)
from src.kre_core.phase3.planner import decompose_query
from src.kre_core.phase3.router import RegisteredDatasetEntry, _collect_pdf_table_datasets, route_requirements
from src.kre_core.phase4.contracts import (
    CitationCheckStatus,
    EvidencePacket,
    RecoveryTrace,
    StructuredVerificationResult,
    VerificationDecision,
    VerificationTelemetry,
    VerifiedEvidenceItem,
)
from src.kre_core.phase5.citation_validator import check_authoritative_values_preserved


class ScalarCalculationBoundaryTests(unittest.TestCase):
    def test_percent_preserves_exact_precision_and_explicit_half_up_rounding(self) -> None:
        ev_text = "Quarterly services revenue reached $30,739 million out of total net sales of $109,417 million."
        b1, e1 = bind_scalar_operand(
            alias="part", raw_text_span="$30,739", evidence_id="ev_a", source_id="doc_alpha",
            source_version="v1", evidence_text=ev_text, locator={"kind": "pdf_region", "pdf_page_number": 4},
            trust_level="verified",
        )
        b2, e2 = bind_scalar_operand(
            alias="whole", raw_text_span="$109,417", evidence_id="ev_a", source_id="doc_alpha",
            source_version="v1", evidence_text=ev_text, locator={"kind": "pdf_region", "pdf_page_number": 4},
            trust_level="verified",
        )
        self.assertEqual((e1, e2), ("", ""))
        assert b1 is not None and b2 is not None
        res = execute_scalar_calculation(
            ScalarCalculationPlan(operation="percent", left_alias="part", right_alias="whole", scale=2, rounding="ROUND_HALF_UP"),
            (b1, b2),
        )
        self.assertEqual(res.status, "COMPLETE")
        self.assertTrue(res.is_rounded)
        self.assertEqual(res.formatted_value, "28.09")
        self.assertNotEqual(res.formatted_value, "28.10")
        assert res.exact_value is not None and res.exact_value.startswith("28.09344")
        self.assertEqual(res.unit, "percent")
        self.assertEqual(res.rounding_policy, "ROUND_HALF_UP")

    def test_rejects_fabricated_or_unverified_operand(self) -> None:
        ev_text = "Operating profit was $410 million."
        b_fab, err_fab = bind_scalar_operand(
            alias="x", raw_text_span="$999", evidence_id="ev_1", source_id="doc_x",
            source_version="v1", evidence_text=ev_text, locator={"pdf_page_number": 1}, trust_level="verified",
        )
        self.assertIsNone(b_fab)
        self.assertIn("operand_span_not_found_in_evidence", err_fab)

        b_unc, err_unc = bind_scalar_operand(
            alias="x", raw_text_span="$410", evidence_id="ev_1", source_id="doc_x",
            source_version="v1", evidence_text=ev_text, locator={"pdf_page_number": 1}, trust_level="uncertain",
        )
        self.assertIsNone(b_unc)
        self.assertIn("operand_evidence_not_verified", err_unc)

    def test_cross_document_difference_and_accounting_negatives(self) -> None:
        b_curr, e1 = bind_scalar_operand(
            alias="curr", raw_text_span="$520", evidence_id="ev_r2", source_id="ledger_2026",
            source_version="v1", evidence_text="Net cash flow: $520.", locator={"pdf_page_number": 2},
            trust_level="verified",
        )
        b_prev, e2 = bind_scalar_operand(
            alias="prev", raw_text_span="(171)", evidence_id="ev_r1", source_id="ledger_2025",
            source_version="v1", evidence_text="Prior adjustment: (171) million.", locator={"pdf_page_number": 7},
            trust_level="verified", explicit_unit="USD",
        )
        self.assertEqual((e1, e2), ("", ""))
        assert b_curr is not None and b_prev is not None
        self.assertEqual(b_prev.value, Decimal("-171"))
        res = execute_scalar_calculation(ScalarCalculationPlan(operation="delta", left_alias="curr", right_alias="prev", scale=2), (b_curr, b_prev))
        self.assertEqual(res.status, "COMPLETE")
        self.assertFalse(res.is_rounded)
        self.assertEqual(res.exact_value, "691")
        self.assertEqual(res.formatted_value, "691.00")
        self.assertEqual(res.unit, "USD")

    def test_unit_mismatch_and_zero_denominator_policies(self) -> None:
        b_usd, _ = bind_scalar_operand(
            alias="a", raw_text_span="$100", evidence_id="e1", source_id="s1",
            source_version="v1", evidence_text="Revenue $100", locator={}, trust_level="verified",
        )
        b_inr, _ = bind_scalar_operand(
            alias="b", raw_text_span="₹50", evidence_id="e2", source_id="s2",
            source_version="v1", evidence_text="Fee ₹50", locator={}, trust_level="verified",
        )
        b_zero, _ = bind_scalar_operand(
            alias="z", raw_text_span="$0", evidence_id="e3", source_id="s1",
            source_version="v1", evidence_text="Base $0", locator={}, trust_level="verified",
        )
        assert b_usd and b_inr and b_zero
        mm = execute_scalar_calculation(ScalarCalculationPlan(operation="add", left_alias="a", right_alias="b"), (b_usd, b_inr))
        self.assertEqual(mm.status, "REJECTED_PLAN")
        self.assertIn("incompatible_units", mm.error)

        z_undef = execute_scalar_calculation(ScalarCalculationPlan(operation="ratio", left_alias="a", right_alias="z", zero_denominator_policy="undefined"), (b_usd, b_zero))
        self.assertEqual(z_undef.status, "EMPTY")
        self.assertTrue(any("zero_denominator_undefined" in w for w in z_undef.warnings))

        z_err = execute_scalar_calculation(ScalarCalculationPlan(operation="percent", left_alias="a", right_alias="z", zero_denominator_policy="error"), (b_usd, b_zero))
        self.assertEqual(z_err.status, "REJECTED_PLAN")
        self.assertIn("zero_denominator", z_err.error)

    def test_percentage_change_and_percentage_point_diff(self) -> None:
        b_old, _ = bind_scalar_operand(alias="old", raw_text_span="200", evidence_id="e1", source_id="s1", source_version="v1", evidence_text="200 units", locator={}, trust_level="verified")
        b_new, _ = bind_scalar_operand(alias="new", raw_text_span="250", evidence_id="e2", source_id="s1", source_version="v1", evidence_text="250 units", locator={}, trust_level="verified")
        assert b_old and b_new
        pc = execute_scalar_calculation(ScalarCalculationPlan(operation="percentage_change", left_alias="new", right_alias="old", scale=2), (b_old, b_new))
        self.assertEqual(pc.status, "COMPLETE")
        self.assertEqual(pc.formatted_value, "25.00")
        self.assertEqual(pc.unit, "percent_change")

        p1, _ = bind_scalar_operand(alias="p1", raw_text_span="18.5%", evidence_id="e1", source_id="s1", source_version="v1", evidence_text="Share 18.5%", locator={}, trust_level="verified")
        p2, _ = bind_scalar_operand(alias="p2", raw_text_span="12.0%", evidence_id="e2", source_id="s1", source_version="v1", evidence_text="Share 12.0%", locator={}, trust_level="verified")
        assert p1 and p2
        pp = execute_scalar_calculation(ScalarCalculationPlan(operation="percentage_point_diff", left_alias="p1", right_alias="p2", scale=1), (p1, p2))
        self.assertEqual(pp.status, "COMPLETE")
        self.assertEqual(pp.formatted_value, "6.5")
        self.assertEqual(pp.unit, "percentage_points")


class TabularGeneralizationAndRoutingTests(unittest.TestCase):
    def test_leading_zeros_reordered_columns_suppressed_and_nulls(self) -> None:
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "renamed_alpha_report.csv"
            csv_path.write_text(
                "Amount (USD),AccountCode,Period,Note\n"
                "120.50,00123,2026-01,ok\n"
                "(20.50),00123,2026-02,adj\n"
                "C,00123,2026-03,suppressed\n"
                ",00456,2026-01,empty\n",
                encoding="utf-8",
            )
            ds = ingest_csv_streaming(csv_path, workspace_id="ws_t", source_id="renamed_source_xyz", source_version="v1")
            col_by_hdr = {c.original_header: c.column_id for c in ds.descriptor.columns}
            plan_lookup = StructuredPlan(
                workspace_id="ws_t", dataset_id=ds.descriptor.dataset_id, sheet_id=ds.descriptor.sheet_id,
                source_version="v1",
                predicate=PredicateNode(op="eq", column_id=col_by_hdr["AccountCode"], value="00123"),
            )
            res = execute_structured_plan(ds, plan_lookup)
            self.assertEqual(res.status, "COMPLETE")
            self.assertEqual(len(res.rows), 3)
            self.assertEqual(res.rows[0]["values"][col_by_hdr["AccountCode"]], "00123")
            self.assertEqual(res.rows[1]["values"][col_by_hdr["Amount (USD)"]], "-20.50")

            plan_sup = StructuredPlan(
                workspace_id="ws_t", dataset_id=ds.descriptor.dataset_id, sheet_id=ds.descriptor.sheet_id,
                source_version="v1",
                predicate=PredicateNode(op="eq", column_id=col_by_hdr["AccountCode"], value="00123"),
                aggregates=(AggregateSpec(alias="total", fn="sum", column_id=col_by_hdr["Amount (USD)"]),),
            )
            res_sup = execute_structured_plan(ds, plan_sup)
            # Mixed column with suppressed marker 'C' must never silently drop 'C' and report fake complete sum.
            self.assertIn(res_sup.status, {"REJECTED_PLAN", "INCOMPLETE_EXECUTION"})

    def test_planner_does_not_create_false_sheet_hints_from_english_prepositions(self) -> None:
        sources = [{"source_id": "doc_a", "title": "Quarterly Report", "source_format": "pdf"}]
        for q in (
            "What is the change in active accounts between March 2025 and March 2026?",
            "What share of June 2026 net bookings came from renewals?",
            "What was quarterly revenue increase from June 2025 to June 2026, in USD millions?",
        ):
            pr = decompose_query(q, workspace_id="ws_t", pinned_generation="g1", available_sources=sources, km={})
            for req in pr.planned_requirements:
                if req.structured_spec is not None:
                    self.assertIsNone(req.structured_spec.sheet_hint, f"Unexpected sheet_hint for {q!r}: {req.structured_spec}")

        q_tab = "What is the total amount in sheet Summary?"
        pr_tab = decompose_query(q_tab, workspace_id="ws_t", pinned_generation="g1", available_sources=sources, km={})
        self.assertEqual(pr_tab.planned_requirements[0].structured_spec.sheet_hint, "Summary")  # type: ignore[union-attr]

    def test_collect_pdf_table_datasets_skips_registered_dups_and_docx_rows_tables(self) -> None:
        called: list[str] = []

        class FakeReader:
            def get_regions(self):
                return [
                    {"kind": "table", "trust_level": str(TrustLevel.VERIFIED), "source_id": "pdf1", "evidence_id": "ev_dup", "structured_data": {"records": [{"a": 1}]}},
                    {"kind": "table", "trust_level": str(TrustLevel.VERIFIED), "source_id": "docx1", "evidence_id": "ev_docx", "structured_data": {"rows": [["h1", "h2"], ["1", "2"]], "row_count": 2}},
                    {"kind": "table", "trust_level": str(TrustLevel.VERIFIED), "source_id": "pdf2", "evidence_id": "ev_empty", "structured_data": {"records": []}},
                ]

            def get_table_dataset(self, ev_id: str):
                called.append(ev_id)
                raise RuntimeError("no_structured_records")

        out, errs = _collect_pdf_table_datasets(FakeReader(), {"pdf1", "docx1", "pdf2"}, {("pdf1", "ev_dup", "ev_dup")})  # type: ignore[arg-type]
        self.assertEqual(out, [])
        self.assertEqual(called, ["ev_empty"])
        self.assertEqual(len(errs), 1)
        self.assertIn("ev_empty", errs[0])

    def test_phase5_preserves_authoritative_computed_values(self) -> None:
        sr = StructuredVerificationResult(
            requirement_id="R1", verified=True, direct_answer_eligible=True, status="COMPLETE",
            planning_mode="llm_json",
            source_id="sec_doc", source_version="v1", dataset_id="ev_tbl", sheet_id="ev_tbl",
            computed_values={"services_share": "28.09", "row_count": 5},
            rows=(),
            units={"services_share": "percent"},
            aggregate_matched_counts={"services_share": 1, "row_count": 5},
            null_counts={},
            selection_digest="abc123",
            record_locators=(),
            locator_kind="pdf_table_row",
        )
        pkt = EvidencePacket(
            workspace_id="ws_t", pinned_generation="g1", live_generation="g1", query="share?",
            decision=VerificationDecision.VERIFIED, ready_for_phase5=True,
            abstention_reason="", clarification_prompt="",
            verified_evidence=(), dependency_context=(), inspection_only_evidence=(),
            rejected_or_excluded=(), structured_results=(sr,),
            requirement_verifications=(), contradictions=(), citation_manifest=(),
            unmet_requirement_ids=(), warnings=(),
            estimated_tokens=0, token_budget=4000, truncated=False, truncated_evidence_ids=(),
            recovery=RecoveryTrace(attempted=False, strategy="none", triggers=(), additional_candidates_examined=0, recovered_evidence_ids=(), elapsed_ms=0.0, budget_capped=False, reason=""),
            telemetry=VerificationTelemetry(),
        )
        self.assertEqual(
            check_authoritative_values_preserved("Services represented 28.09% across 5 rows [cite:ev_tbl:ev_tbl].", pkt),
            (),
        )
        mismatches = check_authoritative_values_preserved("Services represented 28.10% across 5 rows [cite:ev_tbl:ev_tbl].", pkt)
        self.assertEqual(mismatches, ("services_share:28.09",))
        missing_cnt = check_authoritative_values_preserved("Services represented 28.09% [cite:ev_tbl:ev_tbl].", pkt)
        self.assertEqual(missing_cnt, ("row_count:5",))

    def test_unanchored_count_rows_delegates_instead_of_unfiltered_scan(self) -> None:
        from src.kre_core.phase2 import DatasetValueIndex
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "events.csv"
            p.write_text("SeriesCode,Period,Val\nSER.X1,2026.01,10\nSER.X1,2026.02,20\nSER.Y2,2026.01,30\n", encoding="utf-8")
            ds = ingest_csv_streaming(p, workspace_id="ws_u", source_id="src_events", source_version="v1")
            vidx = DatasetValueIndex()
            vidx.add_dataset(ds)
            reg = RegisteredDatasetEntry("ws_u", "src_events", "v1", "csv", ds)

            class FakeReader:
                workspace_id = "ws_u"

                def list_sources(self):
                    return [{"source_id": "src_events", "source_version": "v1", "content_hash": ds.descriptor.content_hash, "source_format": "csv", "title": "Events"}]

                def get_regions(self):
                    return []

                def score_map_boost(self, text: str):
                    return {}

            pr = decompose_query("For series SER.X1, what is the Val for period 2026.01?", workspace_id="ws_u", pinned_generation="g1", available_sources=FakeReader().list_sources(), km={})
            rds = route_requirements(pr, FakeReader(), registered_datasets=(reg,), value_index=vidx)  # type: ignore[arg-type]
            self.assertEqual(len(rds), 1)
            self.assertEqual(rds[0].status, "ambiguous")
            self.assertEqual(rds[0].reason, "unanchored_structured_query_requires_planner")
            self.assertIsNone(rds[0].structured_plan)
            self.assertEqual(rds[0].candidate_source_ids, ("src_events",))


if __name__ == "__main__":
    unittest.main()
