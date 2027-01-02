import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.kre_core.aws.bedrock import Bedrock, BedrockError
from src.kre_core.phase1.pdf.deterministic_repair import (
    VisualLine,
    WordBox,
    _count_numeric_tokens,
    _detect_page_layout,
    _has_prose_cell,
    _is_formula_kid,
    _is_tabular_line,
)
from src.kre_core.phase1.pdf.figure_grouping import _extract_element_text, group_page_figures
from src.kre_core.phase1.pdf.math_verify import (
    SourceMathGeometry,
    XmlTextSpan,
    extract_region_math_geometry,
    verify_latex_against_geometry,
    PageXmlSpans,
)
from src.kre_core.phase1.pdf.repair_pipeline import (
    PDFRepairPipeline,
    _apply_multilevel_header_md,
    _count_all_image_nodes,
    _detect_multilevel_header_above,
    _is_prose_wrapped_latex,
    _is_vertical_word_soup_page,
    _merge_formula_clusters,
    _order_page_kids_by_layout,
    _render_list_element_md,
    _sanitize_latex_output,
)
from src.kre_core.phase1.pdf.textract import _parse_tables


class TestTextractCanonicalStructure(unittest.TestCase):
    def test_preserves_multilevel_headers_and_row_groups(self) -> None:
        blocks: list[dict[str, Any]] = [
            {
                "Id": "tbl",
                "BlockType": "TABLE",
                "Confidence": 95.0,
                "Relationships": [
                    {"Type": "CHILD", "Ids": ["c11", "c12", "c21", "c22", "c23", "c31", "c32", "c33", "c42", "c43"]},
                ],
            },
            # Row 1: spanning COLUMN_HEADER "Model" (rowspan 1), "BLEU" (colspan 2)
            {"Id": "c11", "BlockType": "CELL", "RowIndex": 1, "ColumnIndex": 1, "RowSpan": 1, "ColumnSpan": 1, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 97.0, "Relationships": [{"Type": "CHILD", "Ids": ["w11"]}]},
            {"Id": "c12", "BlockType": "CELL", "RowIndex": 1, "ColumnIndex": 2, "RowSpan": 1, "ColumnSpan": 2, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 96.0, "Relationships": [{"Type": "CHILD", "Ids": ["w12"]}]},
            # Row 2: sub-headers
            {"Id": "c21", "BlockType": "CELL", "RowIndex": 2, "ColumnIndex": 1, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": []},
            {"Id": "c22", "BlockType": "CELL", "RowIndex": 2, "ColumnIndex": 2, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": [{"Type": "CHILD", "Ids": ["w22"]}]},
            {"Id": "c23", "BlockType": "CELL", "RowIndex": 2, "ColumnIndex": 3, "EntityTypes": ["COLUMN_HEADER"], "Confidence": 95.0, "Relationships": [{"Type": "CHILD", "Ids": ["w23"]}]},
            # Row 3-4: row group "(A)" spanning rows 3..4 in col 1
            {"Id": "c31", "BlockType": "CELL", "RowIndex": 3, "ColumnIndex": 1, "RowSpan": 2, "ColumnSpan": 1, "Confidence": 94.0, "Relationships": [{"Type": "CHILD", "Ids": ["w31"]}]},
            {"Id": "c32", "BlockType": "CELL", "RowIndex": 3, "ColumnIndex": 2, "Confidence": 94.0, "Relationships": [{"Type": "CHILD", "Ids": ["w32"]}]},
            {"Id": "c33", "BlockType": "CELL", "RowIndex": 3, "ColumnIndex": 3, "Confidence": 94.0, "Relationships": [{"Type": "CHILD", "Ids": ["w33"]}]},
            {"Id": "c42", "BlockType": "CELL", "RowIndex": 4, "ColumnIndex": 2, "Confidence": 94.0, "Relationships": [{"Type": "CHILD", "Ids": ["w42"]}]},
            {"Id": "c43", "BlockType": "CELL", "RowIndex": 4, "ColumnIndex": 3, "Confidence": 94.0, "Relationships": [{"Type": "CHILD", "Ids": ["w43"]}]},
            {"Id": "w11", "BlockType": "WORD", "Text": "Model"},
            {"Id": "w12", "BlockType": "WORD", "Text": "BLEU"},
            {"Id": "w22", "BlockType": "WORD", "Text": "EN-DE"},
            {"Id": "w23", "BlockType": "WORD", "Text": "EN-FR"},
            {"Id": "w31", "BlockType": "WORD", "Text": "(A)"},
            {"Id": "w32", "BlockType": "WORD", "Text": "27.3"},
            {"Id": "w33", "BlockType": "WORD", "Text": "38.1"},
            {"Id": "w42", "BlockType": "WORD", "Text": "28.4"},
            {"Id": "w43", "BlockType": "WORD", "Text": "41.8"},
        ]
        tables = _parse_tables(blocks)
        self.assertEqual(len(tables), 1)
        tbl = tables[0]
        self.assertEqual(tbl.header_rows, (1, 2))
        self.assertEqual(len(tbl.merged_cells), 2)
        self.assertEqual(tbl.row_groups, ({"label": "(A)", "start_row": 3, "end_row": 4, "row_span": 2},))
        md = tbl.to_markdown()
        self.assertIn("| Model | BLEU / EN-DE | BLEU / EN-FR |", md)
        self.assertIn("| (A) | 27.3 | 38.1 |", md)
        self.assertIn("| (A) | 28.4 | 41.8 |", md)


class TestFormulaAndTableDetectionRegressions(unittest.TestCase):
    def test_big_o_complexity_row_is_detected_as_tabular(self) -> None:
        words = (
            WordBox("Self-Attention", 100, 100, 160, 110),
            WordBox("(restricted)", 162, 100, 210, 110),
            WordBox("O(r·n·d)", 240, 100, 290, 110),
            WordBox("O(1)", 340, 100, 365, 110),
            WordBox("O(n/r)", 430, 100, 465, 110),
        )
        line = VisualLine(page_number=6, page_height=792.0, words=words)
        self.assertGreaterEqual(_count_numeric_tokens(line.text), 2)
        self.assertTrue(_is_tabular_line(line))

    def test_positional_encoding_and_display_equations_detected(self) -> None:
        self.assertTrue(_is_formula_kid({"type": "paragraph", "content": "PE(pos,2i) = sin(pos/10000^{2i/d})"}))
        self.assertTrue(_is_formula_kid({"type": "paragraph", "content": "PE(pos,2i+1) = cos(pos/10000^{2i/d})"}))
        self.assertTrue(_is_formula_kid({"type": "paragraph", "content": "FFN(x) = max(0,xW1 + b1)W2 + b2 (2)"}))
        # Synthetic unseen prose paragraph containing a math symbol must NOT be flagged as formula.
        prose = "We carefully evaluate the proposed attention mechanism across many real datasets and show that when alpha is chosen properly the overall accuracy improves significantly."
        self.assertFalse(_is_formula_kid({"type": "paragraph", "content": prose}))

    def test_prose_in_latex_is_rejected_while_real_math_passes(self) -> None:
        self.assertTrue(_is_prose_wrapped_latex("upsampled\\ version\\ of\\ \\alpha,\\ which\\ would\\ be"))
        self.assertTrue(_is_prose_wrapped_latex("We denote the input to layer l by X^{(l)}"))
        self.assertFalse(_is_prose_wrapped_latex(r"lrate = d_{\text{model}}^{-0.5} \cdot \min(\text{step\_num}^{-0.5}, \text{step\_num} \cdot \text{warmup\_steps}^{-1.5}) \tag{3}"))
        self.assertEqual(_sanitize_latex_output("$$upsampled version of alpha which would be$$"), "")
        self.assertIn(r"\tag{1}", _sanitize_latex_output(r"$$\text{Attention}(Q,K,V) = \text{softmax}(QK^T/\sqrt{d_k})V \tag{1}$$"))

    def test_balanced_latex_repairs_odd_delimiter(self) -> None:
        fixed = _sanitize_latex_output(r"$$FFN(x) = \max(0, xW_1 + b_1)W_2 + b_2")
        self.assertEqual(fixed.count("$$"), 2)

    def test_two_column_prose_not_treated_as_borderless_table(self) -> None:
        cells = [(48.0, 290.0, "the proposed method improves overall classification accuracy"), (312.0, 560.0, "across multiple unseen datasets in practice")]
        self.assertTrue(_has_prose_cell(cells))

    def test_vertical_word_soup_skips_mixed_prose_pages(self) -> None:
        mixed_page = [
            {"type": "paragraph", "content": "word1"},
            {"type": "paragraph", "content": "word2"},
            {"type": "paragraph", "content": "word3"},
            {"type": "paragraph", "content": "word4"},
            {"type": "paragraph", "content": "word5"},
            {"type": "paragraph", "content": " ".join(["prose"] * 30)},
        ]
        self.assertFalse(_is_vertical_word_soup_page(mixed_page))

        pure_visual_page = [{"type": "paragraph", "content": f"tok{i}"} for i in range(10)]
        self.assertTrue(_is_vertical_word_soup_page(pure_visual_page))

    def test_multi_block_grid_detected_for_author_cards(self) -> None:
        kids = [
            {"type": "heading", "content": "Alice", "bounding box": [100, 540, 180, 555]},
            {"type": "heading", "content": "Bob", "bounding box": [220, 540, 300, 555]},
            {"type": "heading", "content": "Carol", "bounding box": [340, 540, 420, 555]},
            {"type": "heading", "content": "Dave", "bounding box": [460, 540, 540, 555]},
        ]
        self.assertEqual(_detect_page_layout(kids), "multi_block_grid")


class TestBedrockRefusalGuard(unittest.TestCase):
    def test_content_filter_refusal_raises_bedrock_error(self) -> None:
        class FakeClient:
            def converse(self, **kwargs: Any) -> dict[str, Any]:
                return {
                    "output": {
                        "message": {
                            "content": [{"text": "The generated text has been blocked by our content filters."}]
                        }
                    },
                    "usage": {"inputTokens": 100, "outputTokens": 12},
                }

        b = Bedrock(region_name="ap-south-1", repair_model="m1", client=FakeClient())
        with self.assertRaises(BedrockError):
            b._converse_text(model_id="m1", messages=[{"role": "user", "content": [{"text": "hi"}]}])


class TestPhase1BlockerRegressions(unittest.TestCase):
    def test_nested_list_text_and_images_are_preserved(self) -> None:
        list_kid: dict[str, Any] = {
            "type": "list",
            "id": 72,
            "page number": 2,
            "list items": [
                {
                    "type": "list item",
                    "content": "1.1 Input format",
                    "kids": [
                        {"type": "paragraph", "id": 52, "content": "DeepSets handles unordered collections."},
                        {
                            "type": "image",
                            "id": 61,
                            "source": "https://example.com/nested-fig.png",
                        },
                        {
                            "type": "list",
                            "list items": [
                                {"type": "list item", "content": "Sub-item about embeddings", "kids": []},
                            ],
                        },
                    ],
                }
            ],
        }
        extracted = _extract_element_text(list_kid)
        self.assertIn("1.1 Input format", extracted)
        self.assertIn("DeepSets handles unordered collections.", extracted)
        self.assertIn("Sub-item about embeddings", extracted)
        md, nested_imgs = _render_list_element_md(list_kid, page_no=2)
        self.assertEqual(nested_imgs, 1)
        self.assertIn("https://example.com/nested-fig.png", md)
        self.assertEqual(_count_all_image_nodes([list_kid]), 1)

    def test_figure_grouping_never_swallows_list_with_embedded_media(self) -> None:
        page_kids: list[dict[str, Any]] = [
            {"type": "image", "id": 422, "bounding box": [100.0, 500.0, 200.0, 600.0], "source": "https://example.com/a.png"},
            {
                "type": "list",
                "id": 426,
                "bounding box": [100.0, 200.0, 500.0, 485.0],
                "list items": [
                    {
                        "type": "list item",
                        "content": "Figure 14: Routing example on ViT Base.",
                        "kids": [
                            {"type": "image", "id": 47, "source": "https://example.com/nested.png"},
                        ],
                    },
                    {"type": "list item", "content": "Second unrelated item.", "kids": []},
                ],
            },
        ]
        groups = group_page_figures(18, page_kids)
        self.assertEqual(len(groups), 1)
        self.assertIsNone(groups[0].caption_element_id)

    def test_heading_typed_math_font_equations_detected_and_clustered(self) -> None:
        p6_kids: list[dict[str, Any]] = [
            {"id": 170, "type": "heading", "font": "NimbusRomNo9L-Medi", "content": "3.2 Attention", "bounding box": [108.0, 600.0, 200.0, 612.0]},
            {"id": 177, "type": "heading", "font": "CMMI10", "content": "PE(pos,2i) = sin(pos/100002i/d", "bounding box": [225.7, 443.0, 360.0, 455.6]},
            {"id": 178, "type": "paragraph", "font": "NimbusRomNo9L-Regu", "content": "model", "bounding box": [361.0, 443.0, 386.3, 452.0]},
            {"id": 179, "type": "heading", "font": "CMMI10", "content": ") PE(pos,2i+1) = cos(pos/100002i/d", "bounding box": [225.7, 426.0, 360.0, 439.0]},
            {"id": 180, "type": "paragraph", "font": "NimbusRomNo9L-Regu", "content": "model", "bounding box": [361.0, 425.9, 386.3, 435.0]},
        ]
        self.assertFalse(_is_formula_kid(p6_kids[0]))
        self.assertTrue(_is_formula_kid(p6_kids[1]))
        self.assertTrue(_is_formula_kid(p6_kids[3]))
        fkids = [k for k in p6_kids if _is_formula_kid(k)]
        clusters = _merge_formula_clusters(fkids, page_kids=p6_kids)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0][0], [177, 178, 179, 180])

    def test_prose_wrapped_text_command_detection_preserves_math_labels(self) -> None:
        self.assertTrue(_is_prose_wrapped_latex(r"A \text{ bad attention model might have } \alpha ="))
        self.assertTrue(_is_prose_wrapped_latex(r"\text{upsampled version of } \alpha"))
        self.assertFalse(_is_prose_wrapped_latex(r"lrate = d_{\text{model}}^{-0.5} \cdot \min(\text{step\_num}^{-0.5}, \text{step\_num} \cdot \text{warmup\_steps}^{-1.5}) \tag{3}"))
        self.assertFalse(_is_prose_wrapped_latex(r"\text{where } \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)"))
        self.assertFalse(_is_prose_wrapped_latex(r"X = \text{Independent-Draw}(p)"))

    def test_multilevel_header_detection_independent_of_table_score(self) -> None:
        page_lines = [
            VisualLine(8, 792.0, (WordBox("BLEU", 311, 98, 337, 107), WordBox("Training", 383, 98, 420, 107), WordBox("Cost", 423, 98, 444, 107), WordBox("(FLOPs)", 447, 98, 475, 107))),
            VisualLine(8, 792.0, (WordBox("Model", 136, 107, 162, 116),)),
            VisualLine(8, 792.0, (WordBox("EN-DE", 288, 115, 318, 124), WordBox("EN-FR", 330, 115, 359, 124), WordBox("EN-DE", 387, 115, 417, 124), WordBox("EN-FR", 440, 115, 468, 124))),
        ]
        # Borderless table bbox top_y absorbs the child header row (677.37).
        ml = _detect_multilevel_header_above([136.67, 551.71, 473.1, 677.37], page_lines)
        self.assertIsNotNone(ml)
        assert ml is not None
        self.assertEqual(ml["parent_headers"], ["BLEU", "Training Cost (FLOPs)"])
        self.assertEqual(ml["child_headers"], ["EN-DE", "EN-FR", "EN-DE", "EN-FR"])
        self.assertEqual(ml["stub_headers"], ["Model"])
        raw_md = "\n".join([
            "|  | EN-DE | EN-FR | EN-DE | EN-FR |",
            "| --- | --- | --- | --- | --- |",
            "| ByteNet [18] | 23.75 |  |  |  |",
        ])
        rendered = _apply_multilevel_header_md(raw_md, ml)
        self.assertIn(
            "| Model | BLEU / EN-DE | BLEU / EN-FR | Training Cost (FLOPs) / EN-DE | Training Cost (FLOPs) / EN-FR |",
            rendered,
        )

    def test_math_verify_filters_pua_glyphs_and_normalizes_grouped_scripts(self) -> None:
        page_xml = PageXmlSpans(
            page_number=6,
            width=918.0,
            height=1188.0,
            spans=(
                XmlTextSpan("f", 500, 200, 10, 13, "f1"),
                XmlTextSpan("\uf8f6\uf8f6", 495, 212, 8, 9, "f2"),
                XmlTextSpan("1", 495, 224, 5, 9, "f2"),
                XmlTextSpan("×d", 495, 232, 12, 9, "f2"),
                XmlTextSpan("h=1j=1", 509, 250, 28, 9, "f3"),
            ),
        )
        geom = extract_region_math_geometry(page_xml, [120.0, 440.0, 300.0, 470.0], 612.0, 792.0)
        res = verify_latex_against_geometry(r"$$f = \sum_{h=1}^{H} \sum_{j=1}^{J} x_{h,j}$$", geom)
        self.assertTrue(res.passed, msg=f"unexpected warnings: {res.warnings}")

        # Negative control: missing 'dk' must still fail closed when formula collapses to d_k^c.
        dk_geom = SourceMathGeometry(superscripts=(), subscripts=("dk",), functions=(), eq_tags=(), baseline_height=13.0, span_count=2)
        dk_res = verify_latex_against_geometry(r"$$d_k^c$$", dk_geom)
        self.assertFalse(dk_res.passed)
        self.assertIn("missing_subscript_dk", dk_res.warnings)

    def test_multicolumn_keeps_margin_stamps_and_text_block_nested_images(self) -> None:
        stamp = {"id": 112, "type": "heading", "bounding box": [14.04, 232.0, 36.36, 583.06], "content": "arXiv:2203.14263v1"}
        left = {"id": 1, "type": "paragraph", "bounding box": [48.0, 400.0, 290.0, 500.0], "content": "Left column"}
        right = {"id": 2, "type": "paragraph", "bounding box": [315.0, 400.0, 560.0, 500.0], "content": "Right column"}
        ordered = _order_page_kids_by_layout([stamp, left, right], "multi_column")
        self.assertIn(stamp, ordered)
        self.assertEqual([k["id"] for k in ordered], [112, 1, 2])

        # Nested image inside a text block container must be emitted, never dropped.
        payload = {
            "document_id": "tb-img-doc",
            "elements": {
                "number of pages": 1,
                "kids": [
                    {
                        "id": 9,
                        "type": "text block",
                        "page number": 1,
                        "bounding box": [50.0, 100.0, 400.0, 300.0],
                        "kids": [
                            {"id": 10, "type": "paragraph", "content": "Block text"},
                            {"id": 11, "type": "image", "source": "https://example.com/tb.png"},
                        ],
                    }
                ],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            doc_dir = Path(td) / "tb-img-doc"
            doc_dir.mkdir()
            (doc_dir / "tb-img-doc.json").write_text(json.dumps(payload), encoding="utf-8")
            (doc_dir / "tb-img-doc.md").write_text("Block text\n", encoding="utf-8")
            _, rep_path = PDFRepairPipeline(use_llm=False, use_textract=False).repair_document(doc_dir)
            rep_md = rep_path.read_text(encoding="utf-8")
            self.assertIn("Block text", rep_md)
            self.assertIn("https://example.com/tb.png", rep_md)
            q = json.loads((doc_dir / "repair_quality.json").read_text(encoding="utf-8"))
            self.assertTrue(q["gates"]["structure_gate"]["pass"])
            self.assertEqual(q["images_emitted_urls"], 1)
            self.assertEqual(q["images_json_nodes"], 1)

    def test_multilevel_header_rejects_prose_sentences_above_table(self) -> None:
        prose_lines = [
            VisualLine(11, 792.0, (WordBox("We", 100, 98, 115, 107), WordBox("turn", 118, 98, 138, 107), WordBox("our", 141, 98, 158, 107), WordBox("attention", 161, 98, 200, 107), WordBox("to", 203, 98, 212, 107), WordBox("the", 215, 98, 230, 107), WordBox("effect", 233, 98, 260, 107), WordBox("here.", 263, 98, 285, 107), WordBox("Extra", 350, 98, 380, 107))),
            VisualLine(11, 792.0, (WordBox("Type", 100, 115, 125, 124), WordBox("r=1", 180, 115, 200, 124), WordBox("r=2", 240, 115, 260, 124), WordBox("r=4", 300, 115, 320, 124))),
        ]
        self.assertIsNone(_detect_multilevel_header_above([100.0, 500.0, 400.0, 677.0], prose_lines))

    def test_math_verify_times_and_infinity_and_sanitize_empty_blocks(self) -> None:
        geom = SourceMathGeometry(
            superscripts=("+\u221e",),
            subscripts=("dk\u00d7nf", "x,y)\u2208Zt=1"),
            functions=(),
            eq_tags=(),
            baseline_height=13.0,
            span_count=5,
        )
        res = verify_latex_against_geometry(
            r"$$\sum_{(x,y)\in Z} \sum_{t=1}^{+\infty} W \in \mathbb{R}^{d_k \times n_f}$$",
            geom,
        )
        self.assertTrue(res.passed, msg=f"unexpected warnings: {res.warnings}")
        self.assertEqual(_sanitize_latex_output("$$\n\n$$"), "")
        cleaned = _sanitize_latex_output("$$\\begin{aligned}\na = b\n\\end$$")
        self.assertNotIn("\\end$$", cleaned)

        # Negative control: missing \tag{3} must still fail closed.
        tag_geom = SourceMathGeometry(superscripts=(), subscripts=(), functions=(), eq_tags=("3",), baseline_height=13.0, span_count=2)
        tag_res = verify_latex_against_geometry(r"$$x = y + 1$$", tag_geom)
        self.assertFalse(tag_res.passed)
        self.assertIn("missing_eq_tag_3", tag_res.warnings)

    def test_math_geometry_verification_catches_missing_duplicate_exponent(self) -> None:
        page_xml = PageXmlSpans(
            page_number=7,
            width=918.0,
            height=1188.0,
            spans=(
                XmlTextSpan("lrate", 930, 244, 32, 13, "f1"),
                XmlTextSpan("=", 930, 281, 12, 13, "f2"),
                XmlTextSpan("d", 930, 296, 8, 13, "f1"),
                XmlTextSpan("-0.5", 926, 304, 25, 9, "f5"),
                XmlTextSpan("model", 938, 304, 26, 9, "f9"),
                XmlTextSpan("min(", 930, 342, 31, 13, "f2"),
                XmlTextSpan("step_num", 930, 373, 65, 13, "f1"),
                XmlTextSpan("-0.5", 927, 438, 25, 9, "f5"),
                XmlTextSpan("warmup_steps", 930, 546, 96, 13, "f1"),
                XmlTextSpan("-1.5", 927, 642, 25, 9, "f5"),
                XmlTextSpan("(3)", 930, 740, 17, 13, "f0"),
            ),
        )
        geom = extract_region_math_geometry(page_xml, [150.0, 150.0, 520.0, 180.0], 612.0, 792.0)
        self.assertEqual(geom.superscripts, ("-0.5", "-0.5", "-1.5"))
        self.assertEqual(geom.eq_tags, ("3",))

        good = verify_latex_against_geometry(
            r"$$\text{lrate} = d_{\text{model}}^{-0.5} \cdot \min(\text{step\_num}^{-0.5}, \text{warmup\_steps}^{-1.5}) \tag{3}$$",
            geom,
        )
        self.assertTrue(good.passed)

        # Unseen negative control: dropped first -0.5 exponent while keeping second -0.5.
        bad_dup = verify_latex_against_geometry(
            r"$$\text{lrate} = d_{\text{model}} \cdot \min(\text{step\_num}^{-0.5}, \text{warmup\_steps}^{-1.5}) \tag{3}$$",
            geom,
        )
        self.assertFalse(bad_dup.passed)
        self.assertIn("missing_superscript_-0.5_count_1_of_2", bad_dup.warnings)

        # Negative controls: unbalanced braces, empty frac, missing tag, missing function.
        bad_struct = verify_latex_against_geometry(r"$$\frac{}{x} + d_{\text{model}$$", geom)
        self.assertFalse(bad_struct.passed)
        self.assertIn("unbalanced_braces", bad_struct.warnings)
        self.assertIn("empty_frac_operand", bad_struct.warnings)
        self.assertIn("missing_eq_tag_3", bad_struct.warnings)
        self.assertIn("missing_function_min", bad_struct.warnings)

    def test_pipeline_preserves_unrepaired_formula_siblings_and_separates_gates(self) -> None:
        payload = {
            "document_id": "synthetic-doc",
            "elements": {
                "number of pages": 1,
                "kids": [
                    {
                        "id": 10,
                        "type": "heading",
                        "font": "CMMI10",
                        "page number": 1,
                        "bounding box": [200.0, 400.0, 350.0, 415.0],
                        "content": "PE(pos,2i) = sin(pos/10000",
                    },
                    {
                        "id": 11,
                        "type": "paragraph",
                        "font": "NimbusRomNo9L-Regu",
                        "page number": 1,
                        "bounding box": [352.0, 400.0, 380.0, 410.0],
                        "content": "model",
                    },
                ],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            doc_dir = Path(td) / "synthetic-doc"
            doc_dir.mkdir()
            (doc_dir / "synthetic-doc.json").write_text(json.dumps(payload), encoding="utf-8")
            (doc_dir / "synthetic-doc.md").write_text("PE(pos,2i) = sin(pos/10000 model\n", encoding="utf-8")
            _, rep_path = PDFRepairPipeline(use_llm=False, use_textract=False).repair_document(doc_dir)
            rep_md = rep_path.read_text(encoding="utf-8")
            self.assertIn("PE(pos,2i) = sin(pos/10000", rep_md)
            self.assertIn("model", rep_md)
            quality = json.loads((doc_dir / "repair_quality.json").read_text(encoding="utf-8"))
            self.assertEqual(
                set(quality["gates"].keys()),
                {"coverage_gate", "fidelity_gate", "structure_gate", "publication_gate"},
            )
            self.assertTrue(quality["gates"]["coverage_gate"]["pass"])
            self.assertEqual(quality["gates"]["coverage_gate"]["silently_dropped_ids"], [])
            self.assertTrue(quality["gates"]["publication_gate"]["pass"])


if __name__ == "__main__":
    unittest.main()
