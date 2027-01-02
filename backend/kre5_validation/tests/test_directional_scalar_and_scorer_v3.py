"""Tests for directional operand roles, signed Decimal scoring (v3), direct executor safety, and Suite C replay."""

from __future__ import annotations

import json
import sys
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from benchmarks.scorer_v3 import score_signed_scalar_answer  # noqa: E402
from src.kre_core.phase2 import (  # noqa: E402
    ScalarCalculationPlan,
    bind_scalar_operand,
    execute_scalar_calculation,
)
from src.kre_core.phase3.scalar_planner import parse_scalar_calc_json_plan  # noqa: E402


def _bind(alias: str, span: str, eid: str, text: str, unit: str | None = None, role=None):
    b, err = bind_scalar_operand(
        alias=alias, raw_text_span=span, evidence_id=eid, source_id=f"src_{eid}",
        source_version="v1", evidence_text=text, locator={"pdf_page_number": 1},
        trust_level="verified", explicit_unit=unit, role=role,
    )
    assert b is not None and not err, err
    return b


class DirectionalScalarCalcTests(unittest.TestCase):
    def test_all_signed_directional_cases(self) -> None:
        # 1. Positive to negative: 100 -> -40 => -140
        r1 = execute_scalar_calculation(
            ScalarCalculationPlan("delta", "final_value", "initial_value", scale=0),
            (_bind("final_value", "-40", "e2", "-40 USD", role="final_value"), _bind("initial_value", "100", "e1", "100 USD", role="initial_value")),
        )
        self.assertEqual(r1.exact_value, "-140")

        # 2. Negative to positive: (240) -> $615 => +855
        r2 = execute_scalar_calculation(
            ScalarCalculationPlan("delta", "final_value", "initial_value", scale=0),
            (_bind("final_value", "$615", "e2", "Invoice B $615", role="final_value"), _bind("initial_value", "(240)", "e1", "Invoice A (240)", unit="USD", role="initial_value")),
        )
        self.assertEqual(r2.exact_value, "855")

        # 3. Negative to negative: -500 -> -200 => +300
        r3 = execute_scalar_calculation(
            ScalarCalculationPlan("delta", "final_value", "initial_value", scale=0),
            (_bind("final_value", "-200", "e2", "end -200", role="final_value"), _bind("initial_value", "-500", "e1", "start -500", role="initial_value")),
        )
        self.assertEqual(r3.exact_value, "300")

        # 4. Decreasing: 250 -> 200 => -50; Increasing: 200 -> 250 => +50
        r_dec = execute_scalar_calculation(
            ScalarCalculationPlan("delta", "final_value", "initial_value", scale=0),
            (_bind("final_value", "200", "e2", "200", role="final_value"), _bind("initial_value", "250", "e1", "250", role="initial_value")),
        )
        self.assertEqual(r_dec.exact_value, "-50")

        # 5. Subtract A from B: subtract 120 from 500 => 380
        r_sub = execute_scalar_calculation(
            ScalarCalculationPlan("subtract", "minuend", "subtrahend", scale=0),
            (_bind("minuend", "500", "e2", "500", role="minuend"), _bind("subtrahend", "120", "e1", "120", role="subtrahend")),
        )
        self.assertEqual(r_sub.exact_value, "380")

        # 6. Percentage change: 200 -> 150 => -25.00%; -100 -> -50 => +50.00%
        r_pc = execute_scalar_calculation(
            ScalarCalculationPlan("percentage_change", "final_value", "initial_value", scale=2),
            (_bind("final_value", "150", "e2", "150", role="final_value"), _bind("initial_value", "200", "e1", "200", role="initial_value")),
        )
        self.assertEqual(r_pc.formatted_value, "-25.00")
        r_pc_neg = execute_scalar_calculation(
            ScalarCalculationPlan("percentage_change", "final_value", "initial_value", scale=2),
            (_bind("final_value", "-50", "e2", "-50", role="final_value"), _bind("initial_value", "-100", "e1", "-100", role="initial_value")),
        )
        self.assertEqual(r_pc_neg.formatted_value, "50.00")

        # 7. Percentage-point diff: 18.5% -> 12.0% => -6.5 pp
        r_pp = execute_scalar_calculation(
            ScalarCalculationPlan("percentage_point_diff", "final_value", "initial_value", scale=1),
            (_bind("final_value", "12.0%", "e2", "12.0%", role="final_value"), _bind("initial_value", "18.5%", "e1", "18.5%", role="initial_value")),
        )
        self.assertEqual(r_pp.formatted_value, "-6.5")

        # 8. Absolute difference (abs_delta) vs signed delta
        r_abs = execute_scalar_calculation(
            ScalarCalculationPlan("abs_delta", "final_value", "initial_value", scale=0),
            (_bind("final_value", "-500", "e2", "-500", role="final_value"), _bind("initial_value", "200", "e1", "200", role="initial_value")),
        )
        self.assertEqual(r_abs.exact_value, "700")

        # 9. Executor directly rejects inverted roles (never auto-flips sign).
        r_inv = execute_scalar_calculation(
            ScalarCalculationPlan("delta", "final_value", "initial_value", scale=0),
            (_bind("final_value", "100", "e1", "100", role="initial_value"), _bind("initial_value", "200", "e2", "200", role="final_value")),
        )
        self.assertEqual(r_inv.status, "REJECTED_PLAN")
        self.assertIn("operand_role_direction_mismatch", r_inv.error)

    def test_suite_c_c04_replay_and_subtract_reversal_rejected(self) -> None:
        # Exact reversed-operand shape emitted during Suite C C-04 (legacy left/right keys):
        legacy_reversed = json.dumps({
            "status": "plan", "operation": "delta",
            "left": {"evidence_id": "ev_c_inva", "raw_text_span": "(240)", "unit": "USD"},
            "right": {"evidence_id": "ev_c_invb", "raw_text_span": "$615", "unit": "USD"},
        })
        ev_texts = {
            "ev_c_inva": "Invoice A freight adjustment totaled (240) USD due to port credit.",
            "ev_c_invb": "Invoice B freight adjustment totaled $615 USD including fuel surcharge.",
        }
        st, pl, _, err = parse_scalar_calc_json_plan(
            legacy_reversed,
            frozenset(ev_texts.keys()),
            query="What is the change in freight adjustment from invoice A to invoice B?",
            evidence_texts=ev_texts,
        )
        self.assertEqual(st, "clarification_required")
        self.assertIsNone(pl)
        self.assertIn("operand_role_reversed_against_query", err)

        # Reversed chronological order in valid role-typed JSON MUST succeed as +855.
        role_ok = json.dumps({
            "status": "plan", "operation": "delta",
            "final_value": {"evidence_id": "ev_c_invb", "raw_text_span": "$615", "unit": "USD"},
            "initial_value": {"evidence_id": "ev_c_inva", "raw_text_span": "(240)", "unit": "USD"},
            "scale": 0,
        })
        st_ok, pl_ok, bs_ok, err_ok = parse_scalar_calc_json_plan(
            role_ok,
            frozenset(ev_texts.keys()),
            query="What is the change in freight adjustment from invoice A to invoice B?",
            evidence_texts=ev_texts,
        )
        self.assertEqual(st_ok, "plan", err_ok)
        assert pl_ok is not None
        ops = tuple(_bind(b["alias"], b["raw_text_span"], b["evidence_id"], ev_texts[b["evidence_id"]], unit=b["explicit_unit"], role=b["role"]) for b in bs_ok)
        res = execute_scalar_calculation(pl_ok, ops)
        self.assertEqual(res.exact_value, "855")

        # Ambiguous initial/final when both labels appear in both snippets MUST request clarification.
        ambig_texts = {
            "e_a": "Compare period 1 and period 2: 100",
            "e_b": "Compare period 1 and period 2: 200",
        }
        ambig_json = json.dumps({
            "status": "plan", "operation": "delta",
            "final_value": {"evidence_id": "e_b", "raw_text_span": "200"},
            "initial_value": {"evidence_id": "e_a", "raw_text_span": "100"},
        })
        st_a, _, _, err_a = parse_scalar_calc_json_plan(
            ambig_json, frozenset(ambig_texts.keys()),
            query="What is the change from period 1 to period 2?",
            evidence_texts=ambig_texts,
        )
        self.assertEqual(st_a, "clarification_required")
        self.assertIn("operand_role_ambiguous", err_a)

        # Reversed subtract A from B MUST reject.
        sub_rev = json.dumps({
            "status": "plan", "operation": "subtract",
            "minuend": {"evidence_id": "e1", "raw_text_span": "120"},
            "subtrahend": {"evidence_id": "e2", "raw_text_span": "500"},
        })
        st_s, _, _, err_s = parse_scalar_calc_json_plan(
            sub_rev, frozenset({"e1", "e2"}),
            query="Subtract 120 from 500.",
            evidence_texts={"e1": "120", "e2": "500"},
        )
        self.assertEqual(st_s, "clarification_required")
        self.assertIn("operand_role_reversed_against_query", err_s)

    def test_direct_executor_rejects_kwh_plus_kg_independently_of_planner(self) -> None:
        # Proves deterministic executor itself rejects incompatible physical units (separate from C-05 planner refusal).
        res = execute_scalar_calculation(
            ScalarCalculationPlan("add", "addend_a", "addend_b"),
            (_bind("addend_a", "420", "ek", "420 kWh", unit="kWh", role="addend_a"), _bind("addend_b", "15", "eg", "15 kg", unit="kg", role="addend_b")),
        )
        self.assertEqual(res.status, "REJECTED_PLAN")
        self.assertEqual(res.error, "incompatible_units:kWh!=kg")

    def test_scorer_v3_signed_decimal_and_units(self) -> None:
        # -855 MUST NOT match +855!
        bad_sign = score_signed_scalar_answer("delta=-855.000000 USD [cite:ev1]", "855", expected_unit="USD", tolerance=Decimal("0"))
        self.assertFalse(bad_sign["exact_match"])
        self.assertFalse(bad_sign["within_tolerance"])

        ok_sign = score_signed_scalar_answer("delta=855.000000 USD [cite:ev1]", "855", expected_unit="USD", tolerance=Decimal("0"))
        self.assertTrue(ok_sign["exact_match"])

        # Currency mismatch MUST NOT match.
        bad_curr = score_signed_scalar_answer("delta=855 INR", "855", expected_unit="USD", tolerance=Decimal("0"))
        self.assertFalse(bad_curr["within_tolerance"])

        # Percentage scale mismatch (0.2809 vs 28.09%) MUST NOT match.
        bad_pct = score_signed_scalar_answer("ratio=0.2809", "28.09", expected_unit="percent", tolerance=Decimal("0.01"))
        self.assertFalse(bad_pct["within_tolerance"])

        ok_pct = score_signed_scalar_answer("percent=28.09%", "28.09", expected_unit="percent", tolerance=Decimal("0"))
        self.assertTrue(ok_pct["exact_match"])

    def test_scalar_scale_null_defaults_and_unit_string_rejected(self) -> None:
        ok_null = json.dumps({
            "status": "plan", "operation": "delta", "scale": None, "rounding": None,
            "initial_value": {"evidence_id": "e1", "raw_text_span": "100"},
            "final_value": {"evidence_id": "e2", "raw_text_span": "80"},
        })
        st, pl, _, err = parse_scalar_calc_json_plan(ok_null, frozenset({"e1", "e2"}))
        self.assertEqual(st, "plan", err)
        assert pl is not None
        self.assertEqual(pl.scale, 6)
        self.assertEqual(pl.rounding, "ROUND_HALF_UP")

        bad_scale = json.dumps({
            "status": "plan", "operation": "delta", "scale": "accounts",
            "initial_value": {"evidence_id": "e1", "raw_text_span": "100"},
            "final_value": {"evidence_id": "e2", "raw_text_span": "80"},
        })
        st_b, _, _, err_b = parse_scalar_calc_json_plan(bad_scale, frozenset({"e1", "e2"}))
        self.assertEqual(st_b, "error")
        self.assertIn("invalid_scale", err_b)

        bad_round = json.dumps({
            "status": "plan", "operation": "delta", "rounding": "none",
            "initial_value": {"evidence_id": "e1", "raw_text_span": "100"},
            "final_value": {"evidence_id": "e2", "raw_text_span": "80"},
        })
        st_r, _, _, err_r = parse_scalar_calc_json_plan(bad_round, frozenset({"e1", "e2"}))
        self.assertEqual(st_r, "error")
        self.assertIn("unsupported_rounding_policy", err_r)


if __name__ == "__main__":
    unittest.main()
