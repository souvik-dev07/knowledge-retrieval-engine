"""Unit tests for deterministic-first repair rules (R01-R14) and Phase 1 verification gates."""

import json
import pytest
from unittest.mock import MagicMock

from pypdf import PdfWriter

from phase1.publication.coverage import classify_block
from phase1.repair.deterministic.service import resolve_proposals, run_deterministic_repair
from phase1.repair.deterministic.rules import RuleProposal
from phase1.extraction.odl import ODLExtractionResult
from phase1.repair.service import PDFRepair
from phase1.publication import align_lines, reconcile_markdown
from phase1.repair.contracts import RepairPatch
from phase1.repair.verification import verify_source_patch


def test_r01_broken_numbered_list_headings_converted_and_real_headings_preserved():
    lines = [
        "# 1. First item\n",
        "# 2. Second item\n",
        "# 3. Third item\n",
        "## 1 Introduction\n",
    ]
    report = run_deterministic_repair(lines, [])
    edits = {s: rep for s, _, rep in report.range_edits}
    assert edits[0] == "- 1. First item\n"
    assert edits[1] == "- 2. Second item\n"
    assert edits[2] == "- 3. Third item\n"
    assert 3 not in edits


def test_r02_and_r05_caption_demotion_and_false_bullet_removal():
    lines = [
        "### Figure 3: Synthetic Dataset\n",
        "- Table 1: Summary of metrics.\n",
        "- Real list item\n",
    ]
    report = run_deterministic_repair(lines, [])
    edits = {s: rep for s, _, rep in report.range_edits}
    assert edits[0] == "Figure 3: Synthetic Dataset\n"
    assert edits[1] == "Table 1: Summary of metrics.\n"
    assert 2 not in edits


def test_r04_cross_page_merge_preserves_source_locators_and_r06_footnote():
    from phase1.repair.structure.layout import PageLayout, SourceText

    blocks = [
        {"id": "p1", "type": "paragraph", "page": 1, "bbox": [72, 82, 300, 98], "content": "The model attends to"},
        {"id": "p2", "type": "paragraph", "page": 2, "bbox": [72, 682, 300, 698], "content": "all tokens in parallel"},
        {"id": "fn", "type": "paragraph", "page": 2, "bbox": [72, 663, 300, 679], "content": "†equal contribution"},
    ]
    lines = ["The model attends to\n", "\n", "all tokens in parallel\n", "\n", "†equal contribution\n"]
    layouts = {1: PageLayout(792, ((SourceText(blocks[0]["content"], 72, 694, 228, 16),),)),
               2: PageLayout(792, ((SourceText(blocks[1]["content"], 72, 94, 228, 16),),
                                   (SourceText(blocks[2]["content"], 72, 113, 228, 16),)))}
    report = run_deterministic_repair(lines, blocks, anchors=dict(zip((0, 2, 4), blocks)), page_layout=layouts.get)
    assert report.range_edits == [(0, 3, "The model attends to all tokens in parallel\n")]
    assert report.retired_block_ids == {"p2"}
    assert [span["id"] for span in report.block_updates["p1"]["source_spans"]] == ["p1", "p2"]
    assert report.block_updates["p1"]["source_pages"] == [1, 2]

    from phase2.chunking.narrative import build_narrative_chunks

    merged = {**blocks[0], **report.block_updates["p1"]}
    chunks = list(build_narrative_chunks(
        [merged], identity=["doc", "source", "published"], heading_ids=[], heading_path=[],
        max_tokens=128, overlap_tokens=0,
    ))
    assert [chunk["page_refs"] for chunk in chunks] == [[1, 2]]


def test_unbound_empty_grid_and_repeated_body_text_are_preserved():
    blocks = [{"id": "grid", "type": "table", "page": 3, "rows": [["", ""], ["", ""]]}]
    blocks.extend({"id": f"p{i}", "type": "paragraph", "page": i, "content": "Journal of ML 2026"}
                  for i in range(1, 4))
    report = run_deterministic_repair(["Journal of ML 2026\n"] * 3, blocks, anchors=dict(enumerate(blocks[1:])),
                                      page_layout=lambda _: None)
    assert report.range_edits == []
    assert report.block_updates == {}
    assert classify_block(blocks[0], {}, "v1") == ("unresolved", "table_cells_empty")


def test_r11_r12_r14_normalization_and_dedup():
    lines = [
        "efﬁcient &amp; clean\n",
        "```\n",
        "code &amp; efﬁcient\n",
        "```\n",
        "Algorithm 1: Attention\n",
        "> **Image description (AI-generated):** A chart.\n",
        "> **Image description (AI-generated):** A chart.\n",
    ]
    report = run_deterministic_repair(lines, [])
    edits = {s: rep for s, _, rep in report.range_edits}
    assert edits[0] == "efficient & clean\n"
    assert 2 not in edits  # inside code fence must stay untouched
    assert edits[6] == ""  # duplicate AI description removed
    assert 4 not in edits  # A title alone provides no pseudocode evidence.


def test_conflict_resolution_rejects_lower_priority_overlap():
    p_high = RuleProposal("R10", "t1", "table", 2, 5, "high\n", priority=90)
    p_low = RuleProposal("R01", "l1", "list_item", 3, 4, "low\n", priority=50)
    edits, resolved, conflicts = resolve_proposals([p_low, p_high])
    assert len(edits) == 1
    assert resolved == {"t1"}
    assert len(conflicts) == 1
    assert conflicts[0].status == "rejected"
    assert conflicts[0].reason == "conflict_overlap"


def test_publication_aligns_semantic_odl_heading_levels_and_nested_lists():
    lines = ["# Paper Title", "## Abstract", "1. First", "Continuation", "2. Second", "3. Third"]
    blocks = [
        {"id": "h1", "type": "heading", "level": "Doctitle", "content": "Paper Title"},
        {"id": "h2", "type": "heading", "level": "Subtitle", "content": "Abstract"},
        {"id": "lst", "type": "list", "child_ids": ["i1", "p1", "i2", "i3"]},
        {"id": "i1", "type": "heading", "content": "1. First"},
        {"id": "p1", "type": "paragraph", "content": "Continuation"},
        {"id": "i2", "type": "heading", "content": "2. Second"},
        {"id": "i3", "type": "heading", "content": "3. Third"},
    ]
    anchors = align_lines(blocks, lines, dict(enumerate(lines)))
    assert anchors[0] == 0
    assert anchors[1] == 1
    md, reconciled = reconcile_markdown("\n".join(lines), blocks)
    by_id = {b["id"]: b for b in reconciled}
    assert by_id["h1"]["level"] == 1
    assert by_id["h2"]["level"] == 2
    assert by_id["i1"]["type"] == "list item"
    assert "- 1. First" in md


def test_coverage_rejects_empty_cell_table_grid():
    empty_table = {"id": "t1", "type": "table", "page": 3, "rows": [["", ""]], "headers": None}
    real_table = {"id": "t2", "type": "table", "page": 3, "rows": [[{"text": "95.0"}]], "headers": ["Acc"]}
    assert classify_block(empty_table, {}, "v1") == ("unresolved", "table_cells_empty")
    assert classify_block(real_table, {}, "v1") == ("evidence", None)


def test_verifier_supports_html_tables_and_rejects_operator_or_paragraph_loss():
    html_patch = RepairPatch("t1", "ws", "v1", "table", "<table><thead><tr><th>A</th></tr></thead><tbody><tr><td colspan=\"1\">42</td></tr></tbody></table>")
    ok, reason = verify_source_patch(
        html_patch, "A 42", source_table_markdown="| A |\n| --- |\n| 42 |", expected_target_id="t1", expected_workspace_id="ws", expected_source_version="v1",
    )
    assert ok and reason is None

    bad_para = RepairPatch("p1", "ws", "v1", "paragraph", "shortened text")
    ok2, reason2 = verify_source_patch(
        bad_para, "shortened original text", expected_target_id="p1", expected_workspace_id="ws", expected_source_version="v1",
    )
    assert not ok2 and reason2 == "paragraph_content_loss"


def test_deterministic_only_mode_makes_zero_bedrock_calls():
    factory = MagicMock()
    extraction = ODLExtractionResult(
        document_id="doc-1",
        markdown="# Title\n\n### Figure 1: Chart\n",
        elements=[
            {"id": "h1", "type": "heading", "level": "Doctitle", "page number": 1, "content": "Title"},
            {"id": "f1", "type": "heading", "level": "Subtitle", "page number": 1, "content": "Figure 1: Chart"},
        ],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"reported_page_count": 1},
        source_version="v1",
    )
    result = PDFRepair(factory).repair(extraction, deterministic_only=True)
    factory.assert_not_called()
    assert result.telemetry is not None
    assert result.telemetry.calls_attempted == 0
    assert "Figure 1: Chart" in result.markdown
    assert "### Figure 1: Chart" not in result.markdown


def test_deterministic_publication_merges_source_paragraphs_and_updates_glyphs(tmp_path, monkeypatch):
    from phase1.repair.structure.layout import PageLayout, SourceText

    blocks = [
        {"id": "first", "type": "paragraph", "page number": 1, "bounding box": [72, 650, 300, 666],
         "content": "The efﬁcient model attends to"},
        {"id": "second", "type": "paragraph", "page number": 1, "bounding box": [72, 633, 300, 649],
         "content": "all tokens in parallel."},
    ]
    source = tmp_path / "source.pdf"
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer.write(source)
    monkeypatch.setattr("phase1.repair.source.read_page_layout", lambda *_: PageLayout(792, (
        (SourceText("The efficient model attends to", 72, 126, 228, 16),),
        (SourceText("all tokens in parallel.", 72, 143, 120, 16),),
    )))
    extraction = ODLExtractionResult(
        document_id="doc", markdown="The efﬁcient model attends to\n\nall tokens in parallel.\n",
        elements=blocks, image_s3_keys=[], raw_json={}, page_metadata={"pages": [1]}, source_version="v1",
    )
    factory = MagicMock()
    result = PDFRepair(factory).repair(extraction, source_pdf=source)
    factory.assert_not_called()
    assert result.markdown == "The efficient model attends to all tokens in parallel.\n"
    assert [(b["id"], b["content"], b["source_block_ids"], b["markdown_line"]) for b in result.blocks] == [
        ("first", result.markdown.strip(), ["first", "second"], 1),
    ]
    assert result.blocks[0]["source_version"] == "v1"
    assert result.blocks[0]["published_version"] == result.published_version
    assert result.telemetry.pages_rendered == 0


def test_formula_verifier_rejects_inserted_operators_and_changed_operands():
    for replacement in ("x + y = z + q", "x + q = z", "x − y = z", "x + y = z \\cup w"):
        patch = RepairPatch("f", "ws", "v1", "formula", replacement)
        assert not verify_source_patch(
            patch, "x + y = z", expected_target_id="f", expected_workspace_id="ws",
            expected_source_version="v1",
        )[0]


def test_table_verifier_requires_cell_positions_and_preserves_blanks():
    source = "| Name | Value |\n| --- | --- |\n| A | 42 |\n| B | |"
    for replacement in (
        "| Name | Value |\n| --- | --- |\n| B | |\n| A | 42 |",
        "| Name | Value |\n| --- | --- |\n| A | |\n| B | 42 |",
        "| Name | Value |\n| --- | --- |\n| A | 42 |\n| B | 42 |",
    ):
        patch = RepairPatch("t", "ws", "v1", "table", replacement)
        assert not verify_source_patch(
            patch, source, expected_target_id="t", expected_workspace_id="ws",
            expected_source_version="v1",
        )[0]


def test_source_tables_above_caption_restore_actual_page_11_and_23_cells():
    from pathlib import Path
    from phase1.repair.structure.caption_tables import table_above_caption
    from phase1.repair.structure.layout import read_page_layout

    pdf = Path(__file__).resolve().parents[3] / "data/academic_research/set_aside/2212.14776v3.pdf"
    for page, caption, row_count, first, last in (
        (11, "Table 2:", 10, ("SM-0", "zeroth", "Softmax (SM)", "95.04", "79.77", "4.2315", "0.2594", "1.0272"), "0.1150"),
        (23, "Table 3:", 33, ("25", "giraffe", "giraffe, giraffes, animal, animals"), "cake, cakes, pastries, pastry, dessert, pie"),
    ):
        layout = read_page_layout(pdf, page)
        row = next(row for row in layout.rows if row[0].text.startswith(caption))
        bbox = [row[0].x, layout.height - row[0].y - row[0].height, row[-1].right, layout.height - row[0].y]
        table = table_above_caption(layout, bbox)
        assert table is not None
        assert len(table.rows) == row_count
        assert tuple(cell.text for cell in table.rows[0]) == first
        assert table.rows[-1][-1].text == last



def test_pseudocode_restores_source_line_breaks_and_indent():
    from phase1.repair.structure.layout import PageLayout, SourceText

    title = "Algorithm 1: Attention"
    lines = [title + "\n", "\n", "Input: x For each x: Draw(x) Return x\n", "\n", "Following prose.\n"]
    blocks = [
        {"id": "title", "type": "paragraph", "page": 1, "bbox": [70, 678, 270, 692], "content": title},
        {"id": "body", "type": "paragraph", "page": 1, "content": lines[2].strip()},
    ]
    layout = PageLayout(792, tuple(
        (SourceText(value, x, 100 + i * 14, 100, 14),)
        for i, (value, x) in enumerate(((title, 70), ("Input: x", 75), ("For each x:", 75),
                                       ("Draw(x)", 87), ("Return x", 75)))
    ))
    report = run_deterministic_repair(lines, blocks, anchors={0: blocks[0], 2: blocks[1]}, page_layout=lambda _: layout)
    code = "Input: x\nFor each x:\n  Draw(x)\nReturn x"
    assert report.range_edits == [(0, 3, title + "\n\n```text\n" + code + "\n```\n")]
    assert report.block_updates["title"]["pseudocode"] == code
    assert report.block_updates["title"]["source_block_ids"] == ["title", "body"]
    assert report.retired_block_ids == {"body"}


@pytest.mark.parametrize("print_caption", [True, False], ids=["printed-caption", "missing-caption"])
def test_figure_grid_and_axis_labels_publish_once_without_rendering(tmp_path, monkeypatch, print_caption):
    from phase1.repair.structure.layout import PageLayout, SourceText

    source = tmp_path / "source.pdf"
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer.write(source)
    caption = "Figure 3: Frequency by time."
    prose = "An observation about the experiment"
    from tests.phase_one.synthetic_pdf_source import add_printed_text, source_box
    placements = [(prose, 70, 690, 12)]
    if print_caption:
        placements.append((caption, 70, 604, 12))
    add_printed_text(source, {1: placements})
    prose_box = source_box(source, 1, prose)
    caption_box = [70, 602, 410, 614]
    url = "https://example.com/plot.png"
    layout = PageLayout(792, (
        (SourceText("Time", 120, 124, 30, 10),),
        (SourceText("0", 120, 145, 8, 10), SourceText("+1", 150, 145, 12, 10)),
        (SourceText("An observation about the experiment", 70, 94, 238, 12),),
        (SourceText(caption, 70, 178, 340, 12),),
    ))
    monkeypatch.setattr("phase1.repair.source.read_page_layout", lambda *_: layout)
    monkeypatch.setattr("phase1.repair.reconcile.read_positioned_words", lambda *_: layout.rows[1])
    render = MagicMock(side_effect=AssertionError("Source-confirmed figure must bypass rendering"))
    monkeypatch.setattr("phase1.repair.service.render_page_crops", render)
    elements = [
        {"id": "prose", "type": "paragraph", "page number": 1, "bounding box": prose_box,
         "content": prose},
        {"id": "panel", "type": "image", "page number": 1, "source": url, "bounding box": [100, 650, 300, 684]},
        {"id": "grid", "type": "table", "page number": 1, "bounding box": [110, 648, 340, 670], "rows": [[""]]},
        {"id": "axis", "type": "paragraph", "page number": 1, "bounding box": [120, 635, 200, 648], "content": "0 +1"},
        {"id": "cap", "type": "caption", "page number": 1, "bounding box": caption_box, "content": caption},
    ]
    extraction = ODLExtractionResult(
        "paper", f"{prose}\n\n![]({url})\n\n| Time |\n| --- |\n| |\n\n0 +1\n\n- {caption}\n",
        elements, [], {}, {"pages": [1]}, source_version="v1",
    )
    factory = MagicMock()
    result = PDFRepair(factory).repair(extraction, source_pdf=source)
    factory.assert_not_called()
    render.assert_not_called()
    # The same mock/extraction geometry must not authorize a caption that
    # does not exist on the original source page.
    if not print_caption:
        assert result.document_status == "PARTIAL"
        cap = next(block for block in result.blocks if block["id"] == "cap")
        assert cap["status"] == "unresolved"
        assert "physical_page_text_offsets" not in cap
        return
    assert result.markdown == prose + "\n\n" + caption + "\n\n> Figure labels: Time\n"
    assert result.document_status == "COMPLETE"
    by_id = {b["id"]: b for b in result.blocks}
    assert by_id["panel"]["type"] == "figure"
    assert by_id["prose"]["content"] == prose
    assert [word["text"] for word in by_id["panel"]["verified_tick_glyphs"]] == ["0", "+1"]
    assert by_id["panel"]["source_block_ids"] == ["panel", "grid", "axis"]
    assert by_id["panel"]["source_fragments"][0]["source"] == url
    assert by_id["panel"]["caption_id"] == "cap"
    from pypdf import PdfReader
    a, b = by_id["cap"]["physical_page_text_offsets"]
    assert by_id["cap"]["status"] == "evidence"
    assert PdfReader(source).pages[0].extract_text()[a:b] == by_id["cap"]["content"] == caption
    assert by_id["grid"]["status"] == by_id["axis"]["status"] == "excluded"
    run = result.write_run(tmp_path / "runs", extraction.markdown)
    assert (run / "published.md").read_text() == result.markdown
    published = json.loads((run / "blocks.json").read_text())
    assert published["published_version"] == result.published_version
    assert published["blocks"] == list(result.blocks)

    unsigned = ODLExtractionResult(
        "paper", extraction.markdown.replace("0 +1", "0 1"),
        [{**block, "content": "0 1"} if block["id"] == "axis" else block for block in elements],
        [], {}, {"pages": [1]}, source_version="v1",
    )
    glyphs = (layout.rows[1][0], SourceText("1", 150, 145, 12, 10))
    unsigned_layout = PageLayout(layout.height, (layout.rows[0], glyphs, *layout.rows[2:]))
    monkeypatch.setattr("phase1.repair.source.read_page_layout", lambda *_: unsigned_layout)
    monkeypatch.setattr("phase1.repair.reconcile.read_positioned_words", lambda *_: glyphs)
    result = PDFRepair(factory).repair(unsigned, source_pdf=source)
    factory.assert_not_called()
    render.assert_not_called()
    axis = [outcome for outcome in result.target_outcomes if outcome["target_id"] == "axis-panel"]
    assert len(axis) == 1
    assert axis[0]["path"] == "independent_visual_check"
    assert axis[0]["bbox"] == [100, 635, 340, 684]
    assert axis[0]["unresolved"] and not axis[0]["sent"]
    assert result.document_status == "PARTIAL"
    plot = next(block for block in result.blocks if block["id"] == "panel")
    assert plot["status"] == "unresolved" and plot["reason"] == "axis_tick_glyphs_need_visual_verification"


def test_conflicted_structural_proposal_leaves_source_blocks_and_retirements_untouched():
    report = run_deterministic_repair(
        ["before\n", "after\n"], [], reserved=[(None, {1})],
        structural_proposals=[
            RuleProposal("R03", "p1", "paragraph", 0, 2, "before after\n",
                         block_updates={"p1": {"content": "before after"}}, retired_ids=("p2",)),
        ],
    )
    assert report.range_edits == []
    assert report.block_updates == {}
    assert not report.retired_block_ids and not report.resolved_target_ids
    assert [(outcome.status, outcome.reason) for outcome in report.outcomes] == [("rejected", "conflict_overlap")]


def test_source_figures_reconstructs_plot_without_wide_image_anchor():
    from phase1.repair.structure.figures import figure_proposals
    from phase1.repair.structure.layout import PageLayout, SourceText

    lines = [
        "| Method | Result |",
        "| --- | --- |",
        "| Test | 10 |",
        "",
        "| -4 |",
        "| --- |",
        "| 50 |",
        "Figure 2: Error mode plot.",
    ]
    active = dict(enumerate(lines))
    blocks = [
        {"id": "genuine", "type": "table", "page": 7, "bbox": [100, 401, 200, 440],
         "number of columns": 2, "rows": [["Method", "Result"], ["Test", "10"]]},
        {"id": "g1", "type": "table", "page": 7, "bbox": [100, 300, 200, 400], "rows": [[""]]},
        {"id": "cap2", "type": "caption", "page": 7, "bbox": [90, 260, 300, 280], "content": "Figure 2: Error mode plot."},
    ]
    anchors = {0: blocks[0], 4: blocks[1], 7: blocks[2]}
    layout = PageLayout(
        height=792.0,
        rows=(
            (SourceText("X1", 110, 400, 15, 10),),
            (SourceText("-4", 110, 410, 8, 10), SourceText("50", 130, 410, 12, 10)),
            (SourceText("Figure", 90, 512, 30, 10), SourceText("2:", 125, 512, 10, 10),
             SourceText("Error", 140, 512, 25, 10), SourceText("mode", 170, 512, 25, 10),
             SourceText("plot.", 200, 512, 20, 10)),
        ),
    )
    other_words = (
        SourceText("-40", 110, 410, 11, 10), SourceText("50", 130, 410, 12, 10),
        SourceText("-4", 110, 690, 8, 10),
    )
    proposals = list(figure_proposals(
        lines, active, blocks, anchors, lambda _: layout, {7: "-40 50 X1 -4"},
        tick_words=lambda _: other_words,
    ))
    assert len(proposals) == 1
    assert proposals[0].rule_id == "R08"
    assert proposals[0].start_line == 4
    assert "genuine" not in proposals[0].block_updates
    assert [tick["text"] for tick in proposals[0].block_updates["g1"]["unverified_tick_glyphs"]] == ["-4", "50"]


def test_coverage_rejects_figure_with_unverified_tick_glyphs():
    fig = {
        "id": "f1", "type": "figure", "page": 8, "bbox": [1, 2, 3, 4],
        "caption": "Figure 3", "source_fragments": [{"id": "f1"}],
        "source_labels": ["X1"], "figure_provenance": "source_layout",
        "unverified_tick_glyphs": [{"text": "8", "bbox": [0, 0, 1, 1]}],
    }
    assert classify_block(fig, {}, "v1") == ("unresolved", "axis_tick_glyphs_need_visual_verification")


def test_source_repairs_merges_across_intervening_figure_and_separates_numbered_footnote():
    from phase1.repair.structure.layout import PageLayout, SourceText

    lines = [
        "This sentence continues",
        "![fig](https://example.com/a.png)",
        "across the figure cleanly.",
        "[1] Footnote text here",
        "next body paragraph.",
    ]
    blocks = [
        {"id": "p1", "type": "paragraph", "page": 1, "bbox": [72, 205, 500, 225], "content": "This sentence continues"},
        {"id": "fig1", "type": "image", "page": 1, "bbox": [72, 250, 400, 350], "source": "https://example.com/a.png"},
        {"id": "p2", "type": "paragraph", "page": 1, "bbox": [72, 185, 500, 205], "content": "across the figure cleanly."},
        {"id": "fn1", "type": "paragraph", "page": 1, "bbox": [72, 60, 500, 75], "content": "[1] Footnote text here"},
        {"id": "p3", "type": "paragraph", "page": 1, "bbox": [72, 130, 500, 150], "content": "next body paragraph."},
    ]
    anchors = {0: blocks[0], 1: blocks[1], 2: blocks[2], 3: blocks[3], 4: blocks[4]}
    layout = PageLayout(
        height=792.0,
        rows=(
            (SourceText("This", 72, 572, 25, 10), SourceText("sentence", 100, 572, 45, 10), SourceText("continues", 455, 572, 45, 10)),
            (SourceText("across", 72, 586, 30, 10), SourceText("the", 105, 586, 15, 10), SourceText("figure", 125, 586, 25, 10), SourceText("cleanly.", 155, 586, 35, 10)),
            (SourceText("[1]", 72, 717, 12, 10), SourceText("Footnote", 88, 717, 40, 10), SourceText("text", 132, 717, 20, 10), SourceText("here", 155, 717, 20, 10)),
            (SourceText("next", 72, 642, 20, 10), SourceText("body", 96, 642, 22, 10), SourceText("paragraph.", 122, 642, 45, 10)),
        ),
    )

    report = run_deterministic_repair(lines, blocks, anchors=anchors, page_layout=lambda _: layout)
    assert sorted(report.range_edits) == [(0, 1, "This sentence continues across the figure cleanly.\n"), (2, 3, "")]
    assert report.block_updates["p1"]["source_block_ids"] == ["p1", "p2"]
    assert report.retired_block_ids == {"p2"}
    for line in (0, 2):
        conflicted = run_deterministic_repair(
            lines, blocks, anchors=anchors, page_layout=lambda _: layout, reserved=[(None, {line})],
        )
        assert not conflicted.range_edits
        assert not conflicted.block_updates
        assert not conflicted.retired_block_ids


def test_numbered_list_note_does_not_dispatch_as_a_heading(tmp_path, monkeypatch):
    from phase1.repair.structure.layout import PageLayout, SourceText

    source = tmp_path / "source.pdf"
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer.write(source)
    layout = PageLayout(792, ((
        SourceText("2", 72, 607, 5, 6),
        SourceText("Note that the terminology is specific to this example.", 80, 610, 220, 9),
    ),))
    monkeypatch.setattr("phase1.repair.source.read_page_layout", lambda *_: layout)
    note = "2 Note that the terminology is specific to this example."
    extraction = ODLExtractionResult(
        "paper", f"# Title\n\n### 2.1 Example\n\n- {note}\n",
        [
            {"id": "title", "type": "heading", "page number": 1, "content": "Title"},
            {"id": "section", "type": "heading", "page number": 1, "content": "2.1 Example"},
            {"id": "note", "type": "list item", "page number": 1, "content": note,
             "bounding box": [72, 172, 300, 187]},
        ],
        [], {}, {"pages": [1]}, source_version="v1",
    )
    result = PDFRepair().repair(extraction, source_pdf=source, deterministic_only=True)
    assert f"- {note}" in result.markdown
    assert not any(target["target_id"] == "h-5" for target in result.target_outcomes)
    assert next(block for block in result.blocks if block["id"] == "note")["content"] == note


def test_source_typography_splits_unnumbered_merged_heading_without_bedrock(tmp_path, monkeypatch):
    import pytest
    from phase1.repair.structure.layout import PageLayout, SourceText

    source = tmp_path / "source.pdf"
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer.write(source)
    from tests.phase_one.synthetic_pdf_source import add_printed_text, source_box
    add_printed_text(source,{1:[("Paper",72,760,18),("Methods",72,700,16),
                                ("We ran the experiment twice.",72,680,10)]})
    title_box=source_box(source,1,"Paper")
    heading_box=source_box(source,1,"Methods")
    body_box=source_box(source,1,"We ran the experiment twice.")
    def positioned_label(text,box):
        return SourceText(text,box[0],792-box[3],box[2]-box[0],box[3]-box[1])
    layout = PageLayout(792, (
        (positioned_label("Methods",heading_box),),
        (positioned_label("We ran the experiment twice.",body_box),),
    ))
    joined_box=[min(heading_box[0],body_box[0]),min(heading_box[1],body_box[1]),
                max(heading_box[2],body_box[2]),max(heading_box[3],body_box[3])]
    monkeypatch.setattr("phase1.repair.source.read_page_layout", lambda *_: layout)
    text = "Methods We ran the experiment twice."
    extraction = ODLExtractionResult("paper", f"# Paper\n\n## {text}\n", [
        {"id": "title", "type": "heading", "content": "Paper", "page number": 1, "bounding box": title_box},
        {"id": "methods", "type": "heading", "content": text, "page number": 1,
         "bounding box": joined_box},
    ], [], {}, {})
    result = PDFRepair(lambda: pytest.fail("Verified split called Bedrock")).repair(extraction, source_pdf=source)
    assert result.markdown == "# Paper\n\n## Methods\n\nWe ran the experiment twice.\n"
    assert result.blocks[-1]["content"] == "We ran the experiment twice."
    assert result.blocks[-1]["page"] == 1
    assert result.telemetry.calls_attempted == 0
    assert result.document_status == "COMPLETE"


def test_image_eligibility_filters_decorative_background_repeated_and_blank_without_dropping_evidence():
    import io
    from PIL import Image
    from phase1.repair.vision.eligibility import (
        exclusion_reason,
        is_blank_or_uniform_image,
    )

    small_diagram = {"id": "i1", "type": "image", "page": 1, "bbox": [10, 10, 20, 20]}
    assert exclusion_reason(small_diagram) is None

    decorative = {"id": "i2", "type": "image", "page": 1, "bbox": [10, 10, 20, 20], "role": "decorative"}
    assert exclusion_reason(decorative) == "source_decorative"

    buf_white = io.BytesIO()
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(buf_white, format="PNG")
    assert is_blank_or_uniform_image(buf_white.getvalue()) is True

    buf_chart = io.BytesIO()
    img = Image.new("RGB", (32, 32), color=(255, 255, 255))
    for x in range(32):
        img.putpixel((x, x), (0, 0, 0))
    img.save(buf_chart, format="PNG")
    assert is_blank_or_uniform_image(buf_chart.getvalue()) is False


def test_bedrock_retries_on_throttling_and_single_flight_dedup(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import io
    from threading import Event, Lock
    from botocore.exceptions import ClientError
    from PIL import Image
    from aws.bedrock import BedrockClient, BedrockModelName
    from phase1.repair.vision.description import FigureDescription

    monkeypatch.setattr("aws.bedrock.time.sleep", lambda *_: None)
    calls = {"n": 0}

    class FakeRuntime:
        def converse(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "Slow down"}}, "Converse")
            return {
                "output": {"message": {"content": [{"text": "A bar chart comparing accuracy."}]}},
                "usage": {"inputTokens": 100, "outputTokens": 10},
                "stopReason": "end_turn",
            }

    client = BedrockClient(FakeRuntime())
    reply = client.invoke(BedrockModelName.NOVA_LITE, "Describe")
    assert reply.text == "A bar chart comparing accuracy."
    assert calls["n"] == 2

    # Single-flight SHA-256 dedup: 4 concurrent threads with identical image bytes invoke Bedrock once.
    buf = io.BytesIO()
    img = Image.new("RGB", (32, 32), color=(255, 255, 255))
    for x in range(32):
        img.putpixel((x, x), (0, 0, 0))
    img.save(buf, format="PNG")
    raw = buf.getvalue()

    invocations = {"count": 0}

    class FakeAdapter:
        def invoke(self, **kwargs):
            invocations["count"] += 1
            return type("Reply", (), {"text": "Diagonal line chart."})()

        def record_reason(self, *args):
            pass

        def mark_last_rejected(self, *args):
            pass

    cache: dict[str, str | None] = {}
    inflight: dict[str, Event] = {}
    lock = Lock()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda _: FigureDescription._describe_image_bytes(
                FakeAdapter(), raw, ("f1",),
                image_cache=cache, image_inflight=inflight, image_cache_lock=lock,
            ),
            range(4),
        ))
    assert all(r.text == "Diagonal line chart." for r in results)
    assert invocations["count"] == 1


def test_table_below_caption_numeric_missing_header_and_interrupted_body():
    from phase1.repair.structure.caption_tables import table_below_caption
    from phase1.repair.structure.layout import PageLayout, SourceText

    layout = PageLayout(
        height=792.0,
        rows=(
            (SourceText("Table 1", 70, 90, 40, 10),),
            (SourceText("2023", 200, 110, 24, 10), SourceText("2024", 300, 110, 24, 10)),
            (SourceText("Ablation", 70, 125, 45, 10),),
            (SourceText("Ours", 70, 140, 25, 10), SourceText("91.2", 200, 140, 24, 10), SourceText("94.5", 300, 140, 24, 10)),
            (SourceText("Base", 70, 155, 25, 10), SourceText("88.0", 200, 155, 24, 10), SourceText("89.1", 300, 155, 24, 10)),
        ),
    )
    table = table_below_caption(layout, [65, 690, 350, 705])
    assert table is not None
    assert table.headers == ("", "2023", "2024")
    assert len(table.rows) == 3
    assert table.rows[0][0].text == "Ablation" and table.rows[0][0].colspan == 3


def test_geometric_figure_fragment_grouping_and_narrative_isolation():
    from phase1.repair.structure.fragments import group_geometric_image_fragments

    blocks = [
        {"id": "img1", "type": "image", "page": 4, "bbox": [100, 400, 250, 500]},
        {"id": "img2", "type": "image", "page": 4, "bbox": [260, 400, 400, 500]},
        {"id": "cap", "type": "caption", "page": 4, "bbox": [100, 360, 400, 380], "content": "Figure 2: Two panels."},
    ]
    groups = group_geometric_image_fragments(blocks)
    assert "cap" in groups
    assert groups["cap"]["member_ids"] == ["img1", "img2"]
    assert groups["cap"]["union_bbox"] == [100, 400, 400, 500]

    tick_blk = {"id": "t1", "type": "paragraph", "page": 4, "content": "0 25 50", "figure_axis_ticks": True}
    hf_blk = {"id": "h1", "type": "paragraph", "page": 4, "content": "Header", "running_header_footer": True}
    assert classify_block(tick_blk, {}, "v1") == ("excluded", "figure_axis_ticks")
    assert classify_block(hf_blk, {}, "v1") == ("excluded", "running_header_footer")


def test_geometric_panels_publish_as_one_figure_through_chunking(tmp_path, monkeypatch):
    from phase1.repair.structure.layout import PageLayout, SourceText
    from phase2.chunking.service import ContextAwareChunker

    source = tmp_path / "panels.pdf"
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer.write(source)
    caption = "Figure 2: Two panels."
    prose = "The next section explains the results."
    from tests.phase_one.synthetic_pdf_source import add_printed_text, source_box
    add_printed_text(source,{1:[(prose,100,319,12)]})
    prose_box=source_box(source,1,prose)
    layout = PageLayout(792, (
        (SourceText("Input", 128, 305, 20, 10), SourceText("Output", 329, 305, 30, 10)),
        (SourceText(caption, 100, 411, 100, 10),),
    ))
    monkeypatch.setattr("phase1.repair.source.read_page_layout", lambda *_: layout)
    elements = [
        {"id": ident, "type": kind, "page number": 1, "bounding box": bbox, **fields}
        for ident, kind, bbox, fields in [
            ("left", "image", [100, 400, 250, 480], {"source": "left.png"}),
            ("right", "image", [260, 400, 400, 480], {"source": "right.png"}),
            ("input", "paragraph", [128, 477, 148, 488], {"content": "Input"}),
            ("output", "paragraph", [329, 477, 359, 488], {"content": "Output"}),
            ("cap", "paragraph", [100, 370, 400, 382], {"content": caption}),
            ("prose", "paragraph", prose_box, {"content": prose}),
        ]
    ]
    extraction = ODLExtractionResult("panels", f"![](left.png)\n\n![](right.png)\n\nInput\n\nOutput\n\n{caption}\n\n{prose}\n",
                                     elements, [], {}, {"pages": [1]})
    factory = MagicMock()
    result = PDFRepair(factory).repair(extraction, source_pdf=source)
    factory.assert_not_called()
    run = result.write_run(tmp_path, extraction.markdown)
    data = json.loads((run / "blocks.json").read_text())
    chunked = ContextAwareChunker().chunk(result.markdown, data)
    figures = [block for block in data["blocks"] if block["type"] == "figure" and block["status"] == "evidence"]
    assert len(figures) == 1
    figure = figures[0]
    assert figure["caption_id"] == "cap"
    assert set(figure["source_block_ids"]) == {"left", "right", "input", "output"}
    assert {fragment["source"] for fragment in figure["source_fragments"] if fragment["source"]} == {"left.png", "right.png"}
    assert set(figure["source_labels"]) == {"Input", "Output"}
    narrative = [c for c in chunked["chunks"] if c["type"] == "narrative"]
    assert [c["source_block_ids"] for c in narrative] == [["prose"]]


def test_positioned_numeric_body_is_preserved_when_caption_box_overlaps_header():
    from phase1.repair.structure.positioned_tables import table_from_caption
    from phase1.repair.structure.caption_tables import table_below_caption
    from phase1.repair.structure.layout import PageLayout, SourceText

    def row(y, *values):
        return tuple(SourceText(value, [80, 205, 305][i], y, 20, 9) for i, value in enumerate(values))

    layout = PageLayout(792, (
        (SourceText("Table 1: Scores.", 80, 90, 90, 9),),
        row(108, "Model", "2023", "2024"),
        row(124, "First", "91.2", "94.5"),
        row(135, "Second", "88.0", "89.1"),
        row(146, "Third", "87.0", "89.2"),
    ), ((74, 102, 336), (74, 120, 336), (74, 156, 336)))
    assert table_below_caption(layout, [74, 672, 336, 706]) is None
    table = table_from_caption(layout, [74, 672, 336, 706])
    assert table.headers == ("Model", "2023", "2024")
    assert [[cell.text for cell in row] for row in table.rows] == [
        ["First", "91.2", "94.5"], ["Second", "88.0", "89.1"], ["Third", "87.0", "89.2"],
    ]
