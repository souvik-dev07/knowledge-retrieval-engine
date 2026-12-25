"""Consolidated offline Phase One test suite."""

import json
from dataclasses import replace
from pathlib import Path

from aws.bedrock import BedrockClient
from phase1.extraction.odl import ODLExtractionResult
from phase1.repair.service import PDFRepair

# Re-export existing offline test suites so `pytest tests/test_phase1.py` runs all checks.
from tests.phase_one.test_pdf_repair import *  # noqa: F401, F403
from tests.phase_one.test_phase1_comprehensive import *  # noqa: F401, F403
from tests.phase_one.test_phase1_comprehensive import _bedrock_ok, _make_pdf_from_quadrant_image
from tests.phase_one.test_phase1_repair_output_and_tables import *  # noqa: F401, F403


def test_missing_first_page_and_damaged_middle_page_produce_page_report(tmp_path):
    from tests.phase_one.test_phase1_comprehensive import _attest_page

    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "three_pages.pdf", pages=3, ocr_texts={1: "Recovered first page."})
    from tests.phase_one.synthetic_pdf_source import add_printed_text, source_box
    original_formula="PE(pos,2i) = sin(pos/100002i/d)"
    # A truly printed exponent has a smaller raised span; the flattened
    # ODL form deliberately loses its mathematical grouping.
    add_printed_text(pdf_path,{2:[("Page 2",8,92,8),("PE(pos,2i) = sin(pos/10000",8,52,5),
                                 ("2i/d",69,55,3),(")",75,52,5)],
                              3:[("Page 3",8,92,8),("Clean.",8,78,8)]})
    page2_box=source_box(pdf_path,2,"Page 2")
    formula_box=[4,40,95,65]
    from phase1.repair.structure.layout import read_page_layout
    from phase1.repair.structure.formulas import source_equations,extracted_equations
    assert source_equations(read_page_layout(pdf_path,2),formula_box)==extracted_equations(original_formula)
    page3_box=source_box(pdf_path,3,"Page 3")
    extraction = ODLExtractionResult(
        document_id="doc-3p",
        markdown="# Page 2\n\n###### PE(pos,2i) = sin(pos/100002i/d)\n\n# Page 3\n\nClean.\n",
        elements=[
            {"type": "heading", "content": "Page 2", "page number": 2, "bounding box": page2_box},
            {"type": "heading", "content": original_formula, "page number": 2, "bounding box": formula_box},
            {"type": "heading", "content": "Page 3", "page number": 3, "bounding box": page3_box},
        ],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"pages": [2, 3]},
        source_version="v1",
    )

    class Runtime:
        def converse(self, **kwargs):
            meta = json.loads(kwargs["messages"][0]["content"][0]["text"])
            if meta["kind"] == "ocr":
                return _bedrock_ok(json.dumps({
                    "status": "repaired",
                    "target_id": meta["target_id"],
                    "workspace_id": "ws1",
                    "source_version": "v1",
                    "kind": "ocr",
                    "replacement": "Recovered first page.",
                }))
            return _bedrock_ok(json.dumps({
                "status": "repaired",
                "target_id": meta["target_id"],
                "workspace_id": "ws1",
                "source_version": "v1",
                "kind": "formula",
                "replacement": "$$PE_{(pos,2i)} = \\sin(pos/10000^{2i/d})$$",
            }))

    res = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction,
        source_pdf=pdf_path,
        workspace_id="ws1",
        source_version="v1",
        stubbed=True,
        attestations={"ocr-1": _attest_page(pdf_path, 1, "Recovered first page.")},
    )
    assert res.source_sha256 is not None
    assert len(res.page_report) == 3
    assert res.page_report[0].scope == "full_page"  # Page 1 missing
    # The real superscript layout proves the equation without a paid formula
    # crop. The damaged extraction is repaired before the page audit.
    assert res.page_report[1].scope == "healthy"
    assert res.telemetry.calls_attempted == 1  # Missing-page image OCR only
    assert res.page_report[2].scope == "healthy"  # Page 3 clean
    assert res.document_status == "COMPLETE"
    assert "Recovered first page." in res.markdown
    assert any(b.get("evidence_origin") == "independent_source_crop" for b in res.blocks)
    assert r"$$PE_{(pos,2i)}=\sin(pos/10000^{2i/d})$$" in "".join(res.markdown.split())


def test_short_line_trigger_boundary_10_vs_11_and_page_reset():
    from phase1.audit.pages import detect_short_line_runs

    # 10 nonblank short lines + blank lines -> should NOT trigger
    ten_lines = [(i, tok) for i, tok in enumerate(["a", "", "b", "<EOS>", "<pad>", "c", "d", "e", "f", "g", "h"])]
    assert detect_short_line_runs(ten_lines, {i: 1 for i, _ in ten_lines}) == []

    # 11 nonblank short lines -> SHOULD trigger
    eleven_lines = ten_lines + [(12, "j")]
    runs = detect_short_line_runs(eleven_lines, {i: 1 for i, _ in eleven_lines})
    assert len(runs) == 1 and runs[0].run_length == 11 and runs[0].page == 1

    # Page boundary resets run (6 on page 1, 6 on page 2 -> neither >= 11)
    split_pages = [(i, "tok") for i in range(12)]
    page_map = {i: (1 if i < 6 else 2) for i in range(12)}
    assert detect_short_line_runs(split_pages, page_map) == []

    # Legitimate bulleted list -> should NOT trigger
    bullets = [(i, f"- item{i}") for i in range(15)]
    assert detect_short_line_runs(bullets, {i: 1 for i, _ in bullets}) == []


def test_fragmented_diagram_run_triggers_full_page_render_and_records_outcome(tmp_path):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "diag.pdf", pages=1)
    frag_lines = "\n".join(["<EOS>", "<pad>", "Law", "The", "just", "this", "are", "but", "will", "my", "we", "be"])
    md = f"# Title\n\n{frag_lines}\n\nFigure 3: Attention heads.\n"
    extraction = ODLExtractionResult(
        document_id="doc-frag",
        markdown=md,
        elements=[{"type": "heading", "content": "Title", "page number": 1}],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"pages": [1]},
        source_version="v1",
    )

    class Runtime:
        def converse(self, **kwargs):
            meta = json.loads(kwargs["messages"][0]["content"][0]["text"])
            assert "fragments" in meta and len(meta["fragments"]) == 1
            frag = meta["fragments"][0]
            assert frag["target_id"].startswith("fragment-")
            return _bedrock_ok(json.dumps({
                "patches": [{
                    "status": "repaired",
                    "target_id": frag["target_id"],
                    "replacement": "> **Figure diagram labels:** Attention heads <EOS> <pad> Law.",
                }]
            }))

    res = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction,
        source_pdf=pdf_path,
        workspace_id="ws1",
        source_version="v1",
        stubbed=True,
    )
    assert "> **Figure diagram labels:**" in res.markdown
    assert any(o["outcome"] == "accepted" and o["target_id"].startswith("fragment-") for o in res.target_outcomes)
    assert res.telemetry is not None and res.telemetry.pages_rendered == 1


def test_cli_without_budget_dispatches_without_ledger(tmp_path, monkeypatch):
    from phase1.repair import cli as pdf_repair

    called = []

    class FakeRuntime:
        def converse(self, **kwargs):
            called.append(kwargs["modelId"])
            return _bedrock_ok(json.dumps({"patches": [{"target_id": "h-3", "level": 2, "title": "Ambiguous"}]}))

    monkeypatch.setattr(pdf_repair, "AWSClient", lambda: object())
    monkeypatch.setattr(
        pdf_repair.PDFExtractor,
        "extract_pdf",
        lambda self, *a, **kw: ODLExtractionResult(
            "doc-cli-nobudget",
            "# Title\n\n###### Ambiguous\n",
            [{"type": "heading", "content": "Ambiguous", "page number": 1}],
            [],
            {},
            {"pages": [1]},
        ),
    )
    out_md = tmp_path / "out.md"
    pdf_repair.main(
        ["--s3-key", "uploads/ws/doc/a.pdf", "--output", str(out_md)],
        bedrock_factory=lambda: BedrockClient(FakeRuntime()),
    )
    assert len(called) == 1
    assert "## Ambiguous" in out_md.read_text(encoding="utf-8")


def test_multiple_fragments_on_one_page_batch_into_single_image_call(tmp_path):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "multi_frag.pdf", pages=1)
    frag1 = "\n".join([f"w{i}" for i in range(11)])
    frag2 = "\n".join([f"z{i}" for i in range(11)])
    md = f"# Title\n\n{frag1}\n\nNormal prose separating two diagrams on the same page.\n\n{frag2}\n"
    extraction = ODLExtractionResult(
        document_id="doc-mf",
        markdown=md,
        elements=[{"type": "heading", "content": "Title", "page number": 1}],
        image_s3_keys=[],
        raw_json={},
        page_metadata={"pages": [1]},
        source_version="v1",
    )
    calls = []

    class Runtime:
        def converse(self, **kwargs):
            calls.append(kwargs)
            meta = json.loads(kwargs["messages"][0]["content"][0]["text"])
            assert len(meta["fragments"]) == 2
            patches = [
                {
                    "status": "repaired",
                    "target_id": f["target_id"],
                    "replacement": f"> **Figure labels ({f['target_id']}):** {f['suspect_text'].splitlines()[0]}",
                }
                for f in meta["fragments"]
            ]
            return _bedrock_ok(json.dumps({"patches": patches}))

    res = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction,
        source_pdf=pdf_path,
        workspace_id="ws1",
        source_version="v1",
        stubbed=True,
    )
    assert len(calls) == 1
    assert "> **Figure labels (" in res.markdown
    assert res.telemetry is not None and res.telemetry.calls_attempted == 1
    assert res.telemetry.pages_rendered == 1


def test_formula_accepts_equivalent_notation_and_rejects_different_equation():
    from phase1.repair.contracts import RepairPatch
    from phase1.repair.verification import verify_source_patch

    orig = "###### PE(pos,2i) = sin(pos/100002i/d\nmodel\n###### ) PE(pos,2i+1) = cos(pos/100002i/d\nmodel\n###### )"
    equiv = RepairPatch(
        target_id="formula-183",
        workspace_id="ws",
        source_version="v1",
        kind="formula",
        replacement="$$PE_{(pos,2i)} = \\sin\\left(\\frac{pos}{10000^{2i/d_{\\text{model}}}}\\right),\\quad PE_{(pos,2i+1)} = \\cos\\left(\\frac{pos}{10000^{2i/d_{\\text{model}}}}\\right)$$",
    )
    ok, reason = verify_source_patch(equiv, orig, expected_target_id="formula-183", expected_workspace_id="ws", expected_source_version="v1")
    assert ok and reason is None

    wrong_base = RepairPatch(
        target_id="formula-183",
        workspace_id="ws",
        source_version="v1",
        kind="formula",
        replacement="$$PE_{(pos,2i)} = \\sin(pos/9999^{2i/d}),\\quad PE_{(pos,2i+1)} = \\cos(pos/9999^{2i/d})$$",
    )
    ok2, reason2 = verify_source_patch(wrong_base, orig, expected_target_id="formula-183", expected_workspace_id="ws", expected_source_version="v1")
    assert not ok2 and reason2 == "ungrounded_numeric_value"


def test_repeated_diagram_headings_route_fragments_to_their_own_pdf_pages(tmp_path):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "diagrams.pdf", pages=2)
    elements = []
    markdown = []
    expected = {}
    captions = {}
    for page, label in ((1, "Upper"), (2, "Lower")):
        panels = []
        for panel in ("left", "right"):
            tokens = [f"{label} {panel}", *["attention"] * 5, "-", ",", *["heads"] * 5]
            panels.append("\n\n".join(tokens))
            elements.append({"type": "heading", "content": "Input-Input Layer5", "page": page})
            elements.extend({"type": "paragraph", "content": token, "page": page} for token in tokens)
            markdown.append(f"### Input-Input Layer5\n\n{panels[-1]}\n\n")
        caption = f"Figure {page}: Attention heads in the {label.lower()} diagram."
        captions[page] = caption
        elements.append({"type": "list item", "content": caption, "page": page})
        markdown.append(f"- {caption}\n")
        expected[page] = panels

    # Intentionally retain the image-only/no-printed-heading fixture. This
    # exercises page-local fragment routing independently of source proof.
    seen = {}

    class Runtime:
        def converse(self, **kwargs):
            content = kwargs["messages"][0]["content"]
            meta = json.loads(content[0]["text"])
            assert content[1]["image"]["format"] == "png"
            assert meta["captions"] == [captions[meta["page"]]]
            seen[meta["page"]] = [fragment["suspect_text"] for fragment in meta["fragments"]]
            return _bedrock_ok(json.dumps({"patches": [
                {"status": "repaired", "target_id": fragment["target_id"],
                 "replacement": "Colored lines connect the attention heads across the diagram."}
                for fragment in meta["fragments"]
            ]}))

    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        ODLExtractionResult("diagrams", "".join(markdown), elements, [], {}, {"pages": [1, 2]}),
        source_pdf=pdf_path,
        stubbed=True,
    )

    assert seen == expected
    assert result.markdown.count("Colored lines connect the attention heads across the diagram.") == 4
    assert "\nattention\n" not in result.markdown
    assert "\nheads\n" not in result.markdown
    assert "\n-\n" not in result.markdown
    assert "\nFigure 1: Attention heads in the upper diagram." in result.markdown
    assert "\nFigure 2: Attention heads in the lower diagram." in result.markdown
    # Mocked extraction/repair routing alone does not prove unprinted native
    # headings/captions in this image-only PDF. The physical-source contract
    # requires PARTIAL, while the original routing assertions above remain.
    assert result.document_status == "PARTIAL"
    unproved=[block for block in result.blocks if block.get("proof_scope")=="discovery_only"]
    assert unproved and all(block["status"]=="unresolved" for block in unproved)
    assert result.telemetry is not None and result.telemetry.calls_attempted == 2


def test_fragment_patch_that_echoes_the_short_lines_is_unresolved(tmp_path):
    pdf_path = _make_pdf_from_quadrant_image(tmp_path / "echo.pdf", pages=1)
    fragments = "\n".join(["attention heads"] * 11)
    markdown = f"# Diagram\n\n{fragments}\n"
    extraction = ODLExtractionResult(
        "echo", markdown, [{"type": "heading", "content": "Diagram", "page": 1}], [], {}, {"pages": [1]},
    )

    class Runtime:
        def converse(self, **kwargs):
            meta = json.loads(kwargs["messages"][0]["content"][0]["text"])
            return _bedrock_ok(json.dumps({"patches": [{
                "status": "repaired",
                "target_id": meta["fragments"][0]["target_id"],
                "replacement": fragments,
            }]}))

    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(extraction, source_pdf=pdf_path, stubbed=True)

    assert result.markdown == markdown
    assert result.document_status == "PARTIAL"
    assert result.unresolved[0].reason == "fragmented_replacement"


def test_run_bundle_includes_output_and_actual_provider_use(tmp_path):
    extraction = ODLExtractionResult(
        "report-doc", "###### Abstract\n", [{"type": "heading", "content": "Abstract", "page": 1}],
        [], {}, {"pages": [1]},
    )
    class Runtime:
        def converse(self, **kwargs):
            return _bedrock_ok('{"patches":[{"target_id":"h-1","level":2,"title":"Abstract"}]}')

    result = PDFRepair(lambda: BedrockClient(Runtime())).repair(
        extraction, job_id="paper-run", odl_ms=12.5, stubbed=True,
    )
    output = result.write_run(tmp_path, extraction.markdown, run_sha="abc123")
    assert output.name == "paper-run"
    assert (output / "published.md").read_text() == "## Abstract\n"
    assert (output / "raw.md").read_text() == extraction.markdown
    audit = json.loads((output / "outcomes.json").read_text())
    assert audit["run_id"] == "paper-run"
    assert audit["run_sha"] == "abc123"
    assert audit["counts"]["heading"] == {
        "detected": 1, "queued": 1, "sent": 1, "accepted": 1, "unresolved": 0,
    }
    telemetry = json.loads((output / "telemetry.json").read_text())
    assert telemetry["timings"]["odl_ms"] == 12.5
    assert telemetry["timings"]["end_to_end_ms"] >= 12.5
    assert telemetry["call_records"][0]["target_ids"] == ["h-1"]
    assert telemetry["call_records"][0]["latency_ms"] >= 0
    assert json.loads((output / "blocks.json").read_text())["headings"][0]["text"] == "Abstract"
    assert "OFFLINE/STUBBED" in (output / "report.txt").read_text()


def test_short_line_trigger_requires_words_and_records_punctuation_break():
    from phase1.audit.pages import detect_short_line_runs

    lines = list(enumerate(["<EOS>"] * 10 + ["---"] + ["<pad>"] * 11))
    runs = detect_short_line_runs(lines, dict.fromkeys(range(len(lines)), 2))
    assert [(r.page, r.start_line, r.end_line, r.run_length) for r in runs] == [(2, 11, 22, 11)]


def test_paper_table_source_grid_retains_training_cost_columns_and_spans():
    from phase1.repair.structure.caption_tables import table_below_caption
    from phase1.repair.structure.layout import read_page_layout

    pdf = Path(__file__).resolve().parents[3] / "data/academic_research/1706.03762v7.pdf"
    first = table_below_caption(read_page_layout(pdf, 6), (107.691, 688.628, 504.004, 722.450))
    second = table_below_caption(read_page_layout(pdf, 8), (107.691, 699.537, 504.003, 722.450))
    assert first is not None and second is not None
    assert len(first.rows) == 4
    assert first.headers == ("Layer Type", "Complexity per Layer", "Sequential Operations", "Maximum Path Length")
    assert len(second.rows) == 10
    assert second.headers == ("Model", "BLEU EN-DE", "BLEU EN-FR", "Training Cost (FLOPs) EN-DE", "Training Cost (FLOPs) EN-FR")
    assert second.rows[0][2].text == ""
    assert second.rows[-1][-1].colspan == 2
    assert "10^{19}" in second.rows[-1][-1].text

