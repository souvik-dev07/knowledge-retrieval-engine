"""Independent tests for generalized borderless table detection and layout classification."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase1.pdf.deterministic_repair import (  # noqa: E402
    VisualLine,
    WordBox,
    _detect_borderless_tables_on_page,
    _detect_page_layout,
    _is_tabular_line,
)


def _line(page: int, y_top: float, spans: list[tuple[float, float, str]]) -> VisualLine:
    words = tuple(WordBox(text=t, x0=x0, y0=y_top, x1=x1, y1=y_top + 9.0) for x0, x1, t in spans)
    return VisualLine(page_number=page, page_height=792.0, words=words)


class TestGeneralizedBorderlessTables(unittest.TestCase):
    def test_financial_row_with_long_label_and_currency_alignment_stays_one_table(self) -> None:
        # Synthetic independent statement (no SEC names or numbers).
        lines = [
            _line(1, 100.0, [(300.0, 360.0, "2024"), (400.0, 460.0, "2023")]),
            _line(1, 118.0, [(30.0, 110.0, "Hardware"), (310.0, 320.0, "$"), (324.0, 360.0, "1,250"), (410.0, 420.0, "$"), (424.0, 460.0, "1,100")]),
            _line(1, 134.0, [(30.0, 150.0, "Operating expense before depreciation and tax"), (328.0, 360.0, "450"), (428.0, 460.0, "410")]),
            _line(1, 150.0, [(30.0, 100.0, "Net surplus"), (310.0, 320.0, "$"), (328.0, 360.0, "800"), (410.0, 420.0, "$"), (428.0, 460.0, "690")]),
        ]
        self.assertTrue(_is_tabular_line(lines[2]))
        tables = _detect_borderless_tables_on_page(lines, [])
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0].column_count, 3)
        self.assertEqual(len(tables[0].rows), 4)
        self.assertIn("800", tables[0].to_markdown())

    def test_two_column_running_prose_is_not_classified_as_table(self) -> None:
        prose = _line(1, 100.0, [
            (40.0, 260.0, "the system processes each incoming document carefully"),
            (320.0, 540.0, "while preserving original source coordinates without mutation"),
        ])
        self.assertFalse(_is_tabular_line(prose))

    def test_author_grid_stays_multi_block_grid_while_numeric_statement_is_single_column(self) -> None:
        author_kids = [
            {"type": "paragraph", "content": "Alice Smith Lab A", "bounding box": [40, 600, 140, 620]},
            {"type": "paragraph", "content": "Bob Jones Lab B", "bounding box": [200, 600, 300, 620]},
            {"type": "paragraph", "content": "Cara Lee Lab C", "bounding box": [360, 600, 460, 620]},
        ]
        self.assertEqual(_detect_page_layout(author_kids), "multi_block_grid")

        table_kids = [
            {"type": "paragraph", "content": "Q1 2024", "bounding box": [280, 620, 340, 635]},
            {"type": "paragraph", "content": "Q1 2023", "bounding box": [370, 620, 430, 635]},
            {"type": "paragraph", "content": "Q2 2024", "bounding box": [460, 620, 520, 635]},
            {"type": "paragraph", "content": "Revenue 100 200 300 400", "bounding box": [30, 590, 520, 605]},
            {"type": "paragraph", "content": "Cost 50 100 150 200", "bounding box": [30, 570, 520, 585]},
            {"type": "paragraph", "content": "Profit 50 100 150 200", "bounding box": [30, 550, 520, 565]},
        ]
        self.assertEqual(_detect_page_layout(table_kids), "single_column")


if __name__ == "__main__":
    unittest.main()
