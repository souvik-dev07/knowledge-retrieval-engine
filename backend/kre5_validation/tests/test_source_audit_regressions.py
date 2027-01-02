"""Independent source-PDF audit regression tests (correct vs corrupted pairs)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.kre_core.phase1.pdf.deterministic_repair import _is_algorithm_block_kid, _is_formula_kid
from src.kre_core.phase1.pdf.figure_grouping import is_sparse_figure_table
from src.kre_core.phase1.pdf.math_verify import SourceMathGeometry, verify_latex_against_geometry
from src.kre_core.phase1.pdf.repair_pipeline import (
    PDFRepairPipeline,
    _audit_image_and_region_duplicates,
    _is_model_chatter_or_refusal,
    _merge_formula_clusters,
    _render_list_item_parts,
    _sanitize_latex_output,
)
from src.kre_core.phase1.pdf.textract import _parse_tables


def _make_odl_table(rows_text: list[list[str]]) -> dict[str, Any]:
    return {
        "type": "table",
        "rows": [
            {
                "cells": [
                    {"kids": [{"content": cell}] if cell else []}
                    for cell in row
                ]
            }
            for row in rows_text
        ],
    }


class TestNonTableDiagramFiltering(unittest.TestCase):
    """Exact 2212.14776v3 non-table regions vs real tables."""

    def test_rejects_heatmaps_mosaics_and_architecture_diagrams(self) -> None:
        cases = [
            [["", "bg", "", ""], ["", "", "", ""], ["", "", "", ""], ["", "", "", ""]],
            [["", "Focus Net"], ["", ""]],
            [["", "Classif cation Net", ""], ["", "", ""]],
            [["", "c a r"], ["", ""]],
            [["", "fg_3 bg", ""], ["", "", ""], ["", "", ""], ["", "", ""]],
            [["", "1"], ["", ""]],
            [["", "3"], ["", ""]],
        ]
        for grid in cases:
            self.assertTrue(is_sparse_figure_table(_make_odl_table(grid)), msg=f"failed to reject {grid}")

    def test_accepts_real_2212_data_table(self) -> None:
        real_tbl = _make_odl_table([
            ["Attention Weight", "full", "random 20", "top 20"],
            ["Average Attention", "0.539", "0.211", "0.498"],
        ])
        self.assertFalse(is_sparse_figure_table(real_tbl))

    def test_nested_diagram_table_inside_list_item_not_emitted_as_md_table(self) -> None:
        list_item = {
            "content": "Illustration",
            "kids": [_make_odl_table([["", "Focus Net"], ["", ""]])],
        }
        parts, _ = _render_list_item_parts(list_item, page_no=18)
        joined = "\n".join(parts)
        self.assertNotIn("| --- |", joined)
        self.assertIn("Focus Net", joined)


class TestTextractMergedCellRelationships(unittest.TestCase):
    """Exact 2412.20875v1 p6 Table 0 merged headers and row-group propagation."""

    def test_merged_cell_headers_and_entity_row_groups_preserved(self) -> None:
        blocks: list[dict[str, Any]] = [
            {
                "Id": "tbl",
                "BlockType": "TABLE",
                "Confidence": 90.0,
                "Relationships": [
                    {
                        "Type": "CHILD",
                        "Ids": ["c11", "c12", "c13", "c14", "c21", "c22", "c23", "c24", "c31", "c32", "c33", "c34", "c41", "c42", "c43", "c44", "c51", "c52", "c53", "c54"],
                    },
                    {"Type": "MERGED_CELL", "Ids": ["m_c12", "m_rg"]},
                ],
            },
            {"Id": "m_c12", "BlockType": "MERGED_CELL", "RowIndex": 1, "ColumnIndex": 3, "RowSpan": 1, "ColumnSpan": 2, "Relationships": [{"Type": "CHILD", "Ids": ["c13", "c14"]}]},
            {"Id": "m_rg", "BlockType": "MERGED_CELL", "RowIndex": 3, "ColumnIndex": 1, "RowSpan": 3, "ColumnSpan": 1, "Relationships": [{"Type": "CHILD", "Ids": ["c31", "c41", "c51"]}]},
            # Row 1 headers (split across c13='C=' and c14='12.5%')
            {"Id": "c11", "BlockType": "CELL", "RowIndex": 1, "ColumnIndex": 1, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_model"]}]},
            {"Id": "c12", "BlockType": "CELL", "RowIndex": 1, "ColumnIndex": 2, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_cfg"]}]},
            {"Id": "c13", "BlockType": "CELL", "RowIndex": 1, "ColumnIndex": 3, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_ceq"]}]},
            {"Id": "c14", "BlockType": "CELL", "RowIndex": 1, "ColumnIndex": 4, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_125"]}]},
            # Row 2 sub-headers
            {"Id": "c21", "BlockType": "CELL", "RowIndex": 2, "ColumnIndex": 1, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": []},
            {"Id": "c22", "BlockType": "CELL", "RowIndex": 2, "ColumnIndex": 2, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": []},
            {"Id": "c23", "BlockType": "CELL", "RowIndex": 2, "ColumnIndex": 3, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_flops"]}]},
            {"Id": "c24", "BlockType": "CELL", "RowIndex": 2, "ColumnIndex": 4, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_acc"]}]},
            # Rows 3..5: DeiT-Tiny only placed in middle cell c41 by Textract
            {"Id": "c31", "BlockType": "CELL", "RowIndex": 3, "ColumnIndex": 1, "Confidence": 92.0, "Relationships": []},
            {"Id": "c32", "BlockType": "CELL", "RowIndex": 3, "ColumnIndex": 2, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_iso"]}]},
            {"Id": "c33", "BlockType": "CELL", "RowIndex": 3, "ColumnIndex": 3, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_075"]}]},
            {"Id": "c34", "BlockType": "CELL", "RowIndex": 3, "ColumnIndex": 4, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_674"]}]},
            {"Id": "c41", "BlockType": "CELL", "RowIndex": 4, "ColumnIndex": 1, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_deit"]}]},
            {"Id": "c42", "BlockType": "CELL", "RowIndex": 4, "ColumnIndex": 2, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_mod"]}]},
            {"Id": "c43", "BlockType": "CELL", "RowIndex": 4, "ColumnIndex": 3, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_071"]}]},
            {"Id": "c44", "BlockType": "CELL", "RowIndex": 4, "ColumnIndex": 4, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_6752"]}]},
            {"Id": "c51", "BlockType": "CELL", "RowIndex": 5, "ColumnIndex": 1, "Confidence": 92.0, "Relationships": []},
            {"Id": "c52", "BlockType": "CELL", "RowIndex": 5, "ColumnIndex": 2, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_amod"]}]},
            {"Id": "c53", "BlockType": "CELL", "RowIndex": 5, "ColumnIndex": 3, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_071b"]}]},
            {"Id": "c54", "BlockType": "CELL", "RowIndex": 5, "ColumnIndex": 4, "Confidence": 92.0, "Relationships": [{"Type": "CHILD", "Ids": ["w_6976"]}]},
            # Words
            {"Id": "w_model", "BlockType": "WORD", "Text": "Model"},
            {"Id": "w_cfg", "BlockType": "WORD", "Text": "Configuration"},
            {"Id": "w_ceq", "BlockType": "WORD", "Text": "C="},
            {"Id": "w_125", "BlockType": "WORD", "Text": "12.5%"},
            {"Id": "w_flops", "BlockType": "WORD", "Text": "FLOPs (G)"},
            {"Id": "w_acc", "BlockType": "WORD", "Text": "Accuracy (%)"},
            {"Id": "w_iso", "BlockType": "WORD", "Text": "isoFLOP"},
            {"Id": "w_mod", "BlockType": "WORD", "Text": "MoD"},
            {"Id": "w_amod", "BlockType": "WORD", "Text": "A-MoD"},
            {"Id": "w_deit", "BlockType": "WORD", "Text": "DeiT-Tiny"},
            {"Id": "w_075", "BlockType": "WORD", "Text": "0.75"},
            {"Id": "w_674", "BlockType": "WORD", "Text": "67.4"},
            {"Id": "w_071", "BlockType": "WORD", "Text": "0.71"},
            {"Id": "w_6752", "BlockType": "WORD", "Text": "67.52"},
            {"Id": "w_071b", "BlockType": "WORD", "Text": "0.71"},
            {"Id": "w_6976", "BlockType": "WORD", "Text": "69.76"},
        ]
        tbl = _parse_tables(blocks)[0]
        md = tbl.to_markdown()
        self.assertIn("| Model | Configuration | C= 12.5% / FLOPs (G) | C= 12.5% / Accuracy (%) |", md)
        self.assertNotIn("C= / FLOPs (G)", md)
        self.assertIn("| DeiT-Tiny | isoFLOP | 0.75 | 67.4 |", md)
        self.assertIn("| DeiT-Tiny | A-MoD | 0.71 | 69.76 |", md)
        records = tbl.to_records()
        self.assertEqual(len(records), 3)
        self.assertTrue(all(r["row_group"] == "DeiT-Tiny" for r in records))
        self.assertEqual(records[2]["values"]["C= 12.5% / Accuracy (%)"], "69.76")


class TestEquationSegmentationAndExtendedMathVerify(unittest.TestCase):
    """Exact source regions from 1706.03762v7, 2412.20875v1, and 2212.14776v3."""

    def test_segmentation_rejects_algorithm_table_header_and_metric_labels(self) -> None:
        algo_kid = {
            "id": 1226,
            "type": "paragraph",
            "content": "xi = Independent-Draw(D0) xi∗ = Independent-Draw(Dy) Return ([x1,x2,...,xm],y)",
        }
        hdr_kid = {
            "id": 1377,
            "type": "paragraph",
            "content": "Algorithm averaging attention accuracy FT NNZ(α) Dist(α) Ent(α) layer mechanism",
        }
        metric_kid = {"id": 220, "type": "paragraph", "content": "C= 12.5%"}
        self.assertTrue(_is_algorithm_block_kid(algo_kid))
        self.assertFalse(_is_formula_kid(algo_kid))
        self.assertFalse(_is_formula_kid(hdr_kid))
        self.assertFalse(_is_formula_kid(metric_kid))

    def test_formula_cluster_caps_size_and_skips_prose_siblings(self) -> None:
        # 20 stacked formula fragments must NOT merge into 1 giant cluster.
        stacked = [
            {"id": i, "type": "paragraph", "bounding box": [100.0, float(500 - i * 14), 300.0, float(510 - i * 14)], "content": f"x = {i}"}
            for i in range(20)
        ]
        clusters = _merge_formula_clusters(stacked)
        self.assertGreater(len(clusters), 1)
        self.assertTrue(all(len(ids) <= 12 for ids, _ in clusters))

        # Prose sibling 'would be' (2212.14776v3 p18 id=1499) must NOT be absorbed.
        f_kid = {"id": 1500, "type": "paragraph", "bounding box": [140.0, 461.0, 260.0, 472.0], "content": "a = b + c"}
        prose_sib = {"id": 1499, "type": "paragraph", "bounding box": [90.0, 461.2, 133.5, 472.1], "content": "would be"}
        merged = _merge_formula_clusters([f_kid], page_kids=[f_kid, prose_sib])
        self.assertEqual(merged[0][0], [1500])

    def test_1706_positional_encoding_exponent_attachment_pair(self) -> None:
        src = "PE(pos,2i) = sin(pos/100002i/d model )"
        good = r"$$PE(pos, 2i) = \sin(pos / 10000^{2i/d_{\text{model}}})$$"
        bad = r"$$P^{E}(pos, 2i) = \sin\left(\frac{pos}{10000}^{2i/d_{\text{model}}}\right)$$"
        self.assertTrue(verify_latex_against_geometry(good, None, source_text=src).passed)
        res_bad = verify_latex_against_geometry(bad, None, source_text=src)
        self.assertFalse(res_bad.passed)
        self.assertIn("incorrect_exponent_attachment_PE", res_bad.warnings)
        self.assertIn("incorrect_exponent_attachment_frac", res_bad.warnings)

    def test_2212_accent_and_zero_vs_o_pairs(self) -> None:
        # Accent: source has NO dot accent.
        src_p4 = "L([x1,x2,...,xm]) = g∗(xi∗)"
        self.assertTrue(verify_latex_against_geometry(r"$$L([x_1, x_2, \ldots, x_m]) = g^*(x_i^*)$$", None, source_text=src_p4).passed)
        bad_acc = verify_latex_against_geometry(r"$$L([X_1, X_2, \ldots, X_m]) = g^*(\dot{X}_i^*)$$", None, source_text=src_p4)
        self.assertFalse(bad_acc.passed)
        self.assertIn("unexpected_math_accent_dot", bad_acc.warnings)

        # Zero vs letter o: D0 vs D_o.
        src_p5 = "xi = Independent-Draw(D0)"
        self.assertTrue(verify_latex_against_geometry(r"$$x_i = \text{Independent-Draw}(D_0)$$", None, source_text=src_p5).passed)
        bad_o = verify_latex_against_geometry(r"$$x_i = \text{Independent-Draw}(D_o)$$", None, source_text=src_p5)
        self.assertFalse(bad_o.passed)
        self.assertIn("variable_substitution_zero_vs_o_D0", bad_o.warnings)

    def test_operators_and_matrix_structure_pairs(self) -> None:
        # Reversed inequalities.
        self.assertTrue(verify_latex_against_geometry(r"$$a \leq b < c \neq d$$", None, source_text="a ≤ b < c ≠ d").passed)
        rev = verify_latex_against_geometry(r"$$a \geq b > c = d$$", None, source_text="a ≤ b < c ≠ d")
        self.assertFalse(rev.passed)
        self.assertIn("reversed_operator_leq_vs_geq", rev.warnings)
        self.assertIn("reversed_operator_lt_vs_gt", rev.warnings)
        self.assertIn("changed_operator_neq_vs_eq", rev.warnings)

        # Matrix rows & columns.
        good_mat = r"$$\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$$"
        bad_ragged = r"$$\begin{bmatrix} 1 & 2 \\ 3 \end{bmatrix}$$"
        self.assertTrue(verify_latex_against_geometry(good_mat, None, expected_matrix_rows=2, expected_matrix_cols=2).passed)
        r_rag = verify_latex_against_geometry(bad_ragged, None, expected_matrix_rows=2, expected_matrix_cols=2)
        self.assertFalse(r_rag.passed)
        self.assertTrue(any(w.startswith("ragged_matrix_columns") for w in r_rag.warnings))
        r_miss = verify_latex_against_geometry(r"$$\begin{bmatrix} 1 & 2 \end{bmatrix}$$", None, expected_matrix_rows=2, expected_matrix_cols=2)
        self.assertFalse(r_miss.passed)
        self.assertIn("matrix_row_count_1_expected_2", r_miss.warnings)


class TestChatterGuardAndDuplicateDetection(unittest.TestCase):
    def test_blocks_model_explanations_and_refusals_preserves_source_prose(self) -> None:
        self.assertTrue(_is_model_chatter_or_refusal("Here is the transcribed LaTeX:"))
        self.assertTrue(_is_model_chatter_or_refusal("Sure, let me explain the equation."))
        self.assertTrue(_is_model_chatter_or_refusal("The generated text has been blocked by our content filters."))
        self.assertEqual(_sanitize_latex_output("Here is the formula:\n$$x = 1$$"), "")
        self.assertFalse(_is_model_chatter_or_refusal("Here is a toy example illustrating the interpretability measure in Table 1."))

    def test_distinguishes_legitimate_repeated_source_images_from_duplicates(self) -> None:
        # 2412.20875v1 p2 legitimately repeats the same panel URL 3 times in source JSON.
        url = "https://example.com/repeated.png"
        kids = [
            {"id": 118, "type": "image", "source": url},
            {"id": 131, "type": "image", "source": url},
            {"id": 145, "type": "image", "source": url},
        ]
        ok_md = f"![p1]({url})\n![p2]({url})\n![p3]({url})"
        ok = _audit_image_and_region_duplicates(kids, [118, 131, 145], ok_md)
        self.assertIn(url, ok["repeated_source_images"])
        self.assertEqual(ok["unexpected_duplicate_images"], {})
        self.assertEqual(ok["duplicate_region_ids"], [])

        # Accidental pipeline double-emission MUST be caught.
        bad = _audit_image_and_region_duplicates(kids[:1], [118, 118], f"![a]({url})\n![b]({url})")
        self.assertIn(url, bad["unexpected_duplicate_images"])
        self.assertEqual(bad["duplicate_region_ids"], [118])

    def test_unverified_formula_blocks_phase2_authority(self) -> None:
        payload = {
            "document_id": "unverified-doc",
            "elements": {
                "number of pages": 1,
                "kids": [
                    {
                        "id": 1,
                        "type": "paragraph",
                        "page number": 1,
                        "bounding box": [100.0, 400.0, 200.0, 415.0],
                        "content": "a = b",
                    }
                ],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "unverified-doc"
            d.mkdir()
            (d / "unverified-doc.json").write_text(json.dumps(payload), encoding="utf-8")
            (d / "unverified-doc.md").write_text("a = b\n", encoding="utf-8")
            PDFRepairPipeline(use_llm=False, use_textract=False).repair_document(d)
            q = json.loads((d / "repair_quality.json").read_text(encoding="utf-8"))
            self.assertIn("authoritative_for_phase2", q)
            self.assertIn("unverified_formula_regions", q["gates"]["fidelity_gate"])


if __name__ == "__main__":
    unittest.main()
