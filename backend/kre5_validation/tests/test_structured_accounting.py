"""Unit tests for generic accounting-negative cell parsing in phase2.structured."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2.structured import (  # noqa: E402
    ColumnType,
    StructuredRecord,
    build_column_descriptors,
    classify_cell_text,
)


class TestAccountingNegativeParsing(unittest.TestCase):
    def test_parenthesized_int_decimal_currency_and_zero(self) -> None:
        c1 = classify_cell_text("(171)")
        self.assertEqual(c1["type"], ColumnType.INT.value)
        self.assertEqual(c1["value"], "-171")
        self.assertTrue(c1["accounting_negative"])
        self.assertEqual(c1["raw"], "(171)")

        c2 = classify_cell_text("(1,234.50)")
        self.assertEqual(c2["type"], ColumnType.DECIMAL.value)
        self.assertEqual(c2["value"], "-1234.50")
        self.assertEqual(c2["precision"], 2)
        self.assertTrue(c2["accounting_negative"])

        c3 = classify_cell_text("($ 42.5)")
        self.assertEqual(c3["type"], ColumnType.DECIMAL.value)
        self.assertEqual(c3["value"], "-42.5")
        self.assertEqual(c3["currency"], "USD")

        c4 = classify_cell_text("$(100)")
        self.assertEqual(c4["type"], ColumnType.INT.value)
        self.assertEqual(c4["value"], "-100")
        self.assertEqual(c4["currency"], "USD")

        c5 = classify_cell_text("(0)")
        self.assertEqual(c5["value"], "0")
        self.assertFalse(c5["accounting_negative"])

    def test_non_numeric_parentheticals_stay_strings(self) -> None:
        for raw in ("(Unaudited)", "(a)", "(1) note", "(2024 - 2025)"):
            self.assertEqual(classify_cell_text(raw)["type"], ColumnType.STRING.value)

    def test_column_descriptor_stays_decimal_with_accounting_negatives_and_single_currency(self) -> None:
        recs = [
            StructuredRecord("r1", 1, {}, {"c001": classify_cell_text("$ 78,678")}, ("$ 78,678",)),
            StructuredRecord("r2", 2, {}, {"c001": classify_cell_text("30,739")}, ("30,739",)),
            StructuredRecord("r3", 3, {}, {"c001": classify_cell_text("(171)")}, ("(171)",)),
            StructuredRecord("r4", 4, {}, {"c001": classify_cell_text("2.03")}, ("2.03",)),
        ]
        cols = build_column_descriptors(["amount"], recs)
        self.assertEqual(cols[0].data_type, ColumnType.DECIMAL)
        self.assertEqual(cols[0].currency, "USD")
        self.assertEqual(cols[0].min_value, "-171")
        self.assertEqual(cols[0].max_value, "78678")


if __name__ == "__main__":
    unittest.main()
