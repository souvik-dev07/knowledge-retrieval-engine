"""Offline regression tests for scalar operand parsing, planner budgeting, comparison coverage, and token accounting."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.kre_core.phase2 import (
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    ScalarCalculationPlan,
    SourceLocator,
    TrustLevel,
    bind_scalar_operand,
    execute_scalar_calculation,
    ingest_csv_streaming,
)
from src.kre_core.phase3 import (
    AuthorizedSchemaEntry,
    build_compact_schema_payload,
    build_request_dataset_ref_map,
    decompose_query,
    validate_llm_structured_plan,
)
from src.kre_core.phase3.bedrock_planner import BedrockStructuredPlanProvider
from src.kre_core.phase3.router import RegisteredDatasetEntry
from src.kre_core.phase3.scalar_planner import BedrockScalarCalcPlanProvider, ScalarCalcPlanRequest
from src.kre_core.phase4 import Phase4VerificationRequest, Phase4VerifierEngine, SemanticVerificationResponse
from src.kre_core.phase5 import AnswerGenerationRequest, BedrockAnswerGenerator


class _NeverCallClient:
    def converse(self, **kwargs):  # pragma: no cover - must never be invoked
        raise AssertionError("Provider must not be called when pre-call budget check rejects")


class ScalarOperandParsingTests(unittest.TestCase):
    def _bind(self, alias: str, span: str, text: str | None = None, **kw):
        return bind_scalar_operand(
            alias=alias,
            raw_text_span=span,
            evidence_id="ev_1",
            source_id="src_1",
            source_version="v1",
            evidence_text=text if text is not None else f"Measured value was {span} in report.",
            locator={"kind": "pdf_region", "pdf_page_number": 1},
            trust_level="verified",
            **kw,
        )

    def test_currency_prefix_suffix_accounting_negative_delta(self) -> None:
        b_init, err1 = self._bind("initial_value", "$1,250.50 USD", role="initial_value")
        b_final, err2 = self._bind("final_value", "(349.50) USD", role="final_value")
        self.assertEqual((err1, err2), ("", ""))
        assert b_init is not None and b_final is not None
        self.assertEqual(b_init.value, Decimal("1250.50"))
        self.assertEqual(b_init.currency, "USD")
        self.assertEqual(b_init.raw_text_span, "$1,250.50 USD")
        self.assertEqual(b_final.value, Decimal("-349.50"))
        self.assertEqual(b_final.currency, "USD")
        res = execute_scalar_calculation(
            ScalarCalculationPlan(operation="delta", left_alias="final_value", right_alias="initial_value"),
            (b_final, b_init),
        )
        self.assertEqual(res.status, "COMPLETE")
        self.assertEqual(res.exact_value, "-1600")
        self.assertEqual(res.unit, "USD")

    def test_unicode_spaces_minus_scientific_and_percent(self) -> None:
        b_nbsp, err1 = self._bind("addend_a", "1\u00a0200.5\u202fkg")
        b_neg, err2 = self._bind("addend_b", "\u22120.5 kg")
        self.assertEqual((err1, err2), ("", ""))
        assert b_nbsp is not None and b_neg is not None
        res_kg = execute_scalar_calculation(
            ScalarCalculationPlan(operation="add", left_alias="addend_a", right_alias="addend_b"),
            (b_nbsp, b_neg),
        )
        self.assertEqual(res_kg.status, "COMPLETE")
        self.assertEqual(res_kg.exact_value, "1200")
        self.assertEqual(res_kg.unit, "kg")

        b_sci, err3 = self._bind("factor_a", "2.5e-3 s")
        self.assertEqual(err3, "")
        assert b_sci is not None
        self.assertEqual(b_sci.value, Decimal("0.0025"))
        self.assertEqual(b_sci.unit, "s")

        b_pct, err4 = self._bind("final_value", "14.2 percentage points", role="final_value")
        self.assertEqual(err4, "")
        assert b_pct is not None
        self.assertEqual(b_pct.unit, "percentage_points")

    def test_incompatible_physical_and_currency_units_reach_executor_gate(self) -> None:
        b_nm, err1 = self._bind("addend_a", "480 nm")
        b_bar, err2 = self._bind("addend_b", "15 bar")
        self.assertEqual((err1, err2), ("", ""))
        assert b_nm is not None and b_bar is not None
        res_phys = execute_scalar_calculation(
            ScalarCalculationPlan(operation="add", left_alias="addend_a", right_alias="addend_b"),
            (b_nm, b_bar),
        )
        self.assertEqual(res_phys.status, "REJECTED_PLAN")
        self.assertEqual(res_phys.error, "incompatible_units:nm!=bar")

        b_eur, err3 = self._bind("addend_a", "EUR 200")
        b_inr, err4 = self._bind("addend_b", "₹500")
        self.assertEqual((err3, err4), ("", ""))
        assert b_eur is not None and b_inr is not None
        res_cur = execute_scalar_calculation(
            ScalarCalculationPlan(operation="add", left_alias="addend_a", right_alias="addend_b"),
            (b_eur, b_inr),
        )
        self.assertEqual(res_cur.status, "REJECTED_PLAN")
        self.assertEqual(res_cur.error, "incompatible_units:EUR!=INR")

    def test_rejects_conflicting_currency_expressions_and_ambiguous_spans(self) -> None:
        for span, expected_prefix in [
            ("$100 EUR", "conflicting_currency_indicators"),
            ("100 USD kg", "unrecognized_trailing_unit"),
            ("10 + 5", "unsupported_numeric_expression"),
            ("350 nm / 12 bar", "ambiguous_numeric_span"),
            ("(42.5", "unbalanced_accounting_parentheses"),
            ("99 apples", "unrecognized_trailing_unit"),
            ("1,23 USD", "unparseable_numeric_span"),
        ]:
            b, err = self._bind("x", span)
            self.assertIsNone(b, msg=f"Should reject {span!r}")
            self.assertTrue(err.startswith(expected_prefix), msg=f"span={span!r} got err={err!r}")

    def test_rejects_fabricated_or_explicit_unit_conflict(self) -> None:
        b_fab, err_fab = self._bind("x", "999 USD", text="Measured value was 100 USD.")
        self.assertIsNone(b_fab)
        self.assertTrue(err_fab.startswith("operand_span_not_found_in_evidence"))

        b_conf, err_conf = self._bind("x", "100 USD", explicit_unit="EUR")
        self.assertIsNone(b_conf)
        self.assertTrue(err_conf.startswith("operand_unit_conflict"))


class PlannerBudgetAndAccountingTests(unittest.TestCase):
    def test_compact_schema_payload_sheds_low_priority_context_within_budget(self) -> None:
        def _mk_schema(idx: int) -> AuthorizedSchemaEntry:
            cols = tuple(
                {
                    "column_id": f"c{c:03d}",
                    "original_header": f"Metric_{idx}_{c}",
                    "normalized_name": f"metric_{idx}_{c}",
                    "data_type": "decimal" if c > 1 else "string",
                    "frequent_values": [[f"val_{idx}_{c}_{k}", 10] for k in range(6)],
                }
                for c in range(1, 16)
            )
            samples = tuple(
                {"row_number": r, "values": {f"c{c:03d}": f"sample_text_{idx}_{r}_{c}" for c in range(1, 16)}}
                for r in range(1, 6)
            )
            return AuthorizedSchemaEntry(
                workspace_id="ws_x", source_id=f"src_{idx}", source_version="v1",
                dataset_id=f"ds_{idx}", sheet_id="s001", sheet_name=f"Sheet{idx}",
                columns=cols, row_count=500, col_count=len(cols), sample_rows=samples,
                sample_rows_seed="seed123", query_matched_values=({"column_id": "c001", "value": "alpha"},),
            )

        env = build_compact_schema_payload(
            [_mk_schema(1), _mk_schema(2), _mk_schema(3)],
            include_sample_rows=True,
            max_payload_chars=3500,
        )
        self.assertLessEqual(len(json.dumps(env, ensure_ascii=False)), 3500)
        self.assertGreaterEqual(len(env["datasets"]), 1)
        first = env["datasets"][0]
        self.assertTrue(first["columns"])
        self.assertEqual(first["query_matched_values"], [{"column_id": "c001", "value": "alpha"}])

    def test_pre_call_budget_rejections_record_zero_billed_tokens(self) -> None:
        client = _NeverCallClient()
        p_plan = BedrockStructuredPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=client)
        r_plan = p_plan.propose_structured_plan(
            query="sum metric?",
            schemas=[{"dataset": "d1", "blob": "x" * 2000}],
            explicit_source_ids=None,
            max_input_tokens=100,
            max_output_tokens=100,
        )
        self.assertEqual(r_plan.attempts, 0)
        self.assertEqual(r_plan.input_tokens, 0)
        self.assertGreater(r_plan.estimated_input_tokens, 100)
        self.assertEqual(r_plan.usage_source, "none")

        p_sc = BedrockScalarCalcPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=client)
        r_sc = p_sc.propose_scalar_plan(
            ScalarCalcPlanRequest(
                query="delta?",
                evidence_items=({"evidence_id": "e1", "text": "y" * 2000},),
                max_input_tokens=100,
                max_output_tokens=100,
            )
        )
        self.assertEqual(r_sc.attempts, 0)
        self.assertEqual(r_sc.input_tokens, 0)
        self.assertGreater(r_sc.estimated_input_tokens, 100)

        p_gen = BedrockAnswerGenerator(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=client)
        r_gen = p_gen.generate(
            AnswerGenerationRequest(
                query="explain?",
                evidence_items=({"evidence_id": "e1", "text": "z" * 2000},),
                max_input_tokens=100,
                max_output_tokens=100,
            )
        )
        self.assertEqual(r_gen.attempts, 0)
        self.assertEqual(r_gen.input_tokens, 0)
        self.assertGreater(r_gen.estimated_input_tokens, 100)
        self.assertEqual(r_gen.usage_source, "none")


class MultiDocComparisonAndColumnBindingTests(unittest.TestCase):
    def test_symmetric_attribute_distribution_on_contrast_query(self) -> None:
        res = decompose_query(
            "Contrast the cooling architecture of NodeAmber and NodeCobalt.",
            workspace_id="ws_cmp",
            pinned_generation="gen_1",
            available_sources=[],
            km={},
        )
        self.assertTrue(res.is_comparison)
        self.assertEqual(len(res.plan.requirements), 2)
        self.assertIn("cooling architecture of nodeamber", res.plan.requirements[0].target.lower())
        self.assertIn("cooling architecture of nodecobalt", res.plan.requirements[1].target.lower())

    def test_distinctive_token_requirement_selection_prevents_operand_crowding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            pipe = Phase2Pipeline(store, vector_store=JsonVectorStore(store))
            # Six noise docs matching shared phrasing ("reduce thermal load") plus one doc for AlphaCore and one for BetaCore.
            for idx in range(1, 7):
                reg = CanonicalRegion(
                    evidence_id=f"ev_noise_{idx}", workspace_id="ws_c", source_id=f"beta_doc_{idx}", source_version="v1",
                    content_hash=f"hb{idx}", kind=EvidenceKind.NARRATIVE, order_index=1,
                    raw_text=f"BetaCore reduces thermal load using microchannel liquid loops variant {idx}.",
                    repaired_text=f"BetaCore reduces thermal load using microchannel liquid loops variant {idx}.",
                    heading_path=("Thermal",), locator=SourceLocator(kind="pdf_region", pdf_page_number=idx),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
                )
                pipe.ingest_document(CanonicalDocument(
                    workspace_id="ws_c", source_id=f"beta_doc_{idx}", source_version="v1", content_hash=f"hb{idx}",
                    source_format="pdf", title=f"BetaCore Report {idx}", total_pages=10,
                    doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
                    regions=(reg,), source_artifacts={},
                ))
            alpha_reg = CanonicalRegion(
                evidence_id="ev_alpha_1", workspace_id="ws_c", source_id="alpha_doc", source_version="v1",
                content_hash="ha1", kind=EvidenceKind.NARRATIVE, order_index=1,
                raw_text="AlphaCore reduces thermal load via passive phase-change graphite fins.",
                repaired_text="AlphaCore reduces thermal load via passive phase-change graphite fins.",
                heading_path=("Design",), locator=SourceLocator(kind="pdf_region", pdf_page_number=2),
                trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
            )
            pipe.ingest_document(CanonicalDocument(
                workspace_id="ws_c", source_id="alpha_doc", source_version="v1", content_hash="ha1",
                source_format="pdf", title="AlphaCore Design", total_pages=5,
                doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
                regions=(alpha_reg,), source_artifacts={},
            ))

            captured = []

            class _Cap:
                def verify(self, req):
                    captured.append(req)
                    return SemanticVerificationResponse(supported=True, contradiction_confirmed=False, decision="supported", reason="ok", model_id="cap", attempts=1)

            veng = Phase4VerifierEngine(pipe.reader, semantic_verifier=_Cap())
            veng.verify(Phase4VerificationRequest(
                workspace_id="ws_c",
                query="How do AlphaCore and BetaCore reduce thermal load differently?",
                top_k=10,
                token_budget=4000,
                enable_semantic_verifier=True,
                force_semantic_review=True,
            ))
            self.assertEqual(len(captured), 1)
            sent_ids = {s["evidence_id"] for s in captured[0].evidence_snippets}
            self.assertIn("ev_alpha_1", sent_ids)
            self.assertTrue(any(eid.startswith("ev_noise_") for eid in sent_ids))

    def test_identifier_column_mismatch_rejects_wrong_column_without_rewriting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "facilities.csv"
            p.write_text("Tier,FacilityCode,OutputMW\nPrimary,F8821,120\nSecondary,F9930,85\n", encoding="utf-8")
            ds = ingest_csv_streaming(p, workspace_id="ws_f", source_id="fac", source_version="v1")
            reg = RegisteredDatasetEntry(workspace_id="ws_f", source_id="fac", source_version="v1", source_format="csv", dataset=ds)
            s_entry = AuthorizedSchemaEntry(
                workspace_id="ws_f", source_id="fac", source_version="v1",
                dataset_id=ds.descriptor.dataset_id, sheet_id=ds.descriptor.sheet_id, sheet_name=ds.descriptor.sheet_name,
                columns=tuple({"column_id": c.column_id, "original_header": c.original_header} for c in ds.descriptor.columns),
            )
            rmap = build_request_dataset_ref_map([s_entry])
            vr = validate_llm_structured_plan(
                {
                    "dataset_ref": "d1",
                    "predicate": {"op": "eq", "column_id": "c001", "value": "F8821"},
                    "aggregates": [{"alias": "mw", "fn": "sum", "column_id": "c003"}],
                },
                workspace_id="ws_f",
                registered_datasets=[reg],
                query="Total OutputMW for facility F8821?",
                dataset_ref_map=rmap,
            )
            self.assertEqual(vr.status, "rejected")
            self.assertEqual(vr.error, "identifier_column_mismatch:c001:F8821:candidate=c002")

            # Legitimate absent literal still passes as valid empty selection rather than mismatch.
            vr_empty = validate_llm_structured_plan(
                {
                    "dataset_ref": "d1",
                    "predicate": {"op": "eq", "column_id": "c002", "value": "F0000"},
                    "aggregates": [{"alias": "mw", "fn": "sum", "column_id": "c003"}],
                },
                workspace_id="ws_f",
                registered_datasets=[reg],
                query="Total OutputMW for facility F0000?",
                dataset_ref_map=rmap,
            )
            self.assertEqual(vr_empty.status, "valid")


if __name__ == "__main__":
    unittest.main()
