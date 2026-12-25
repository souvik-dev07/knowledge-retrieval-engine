"""Offline regressions for the repair publication and chunking boundary."""

import json
from collections import Counter
from pathlib import Path
import subprocess

import pytest

from phase1.extraction.odl import ODLExtractionResult
from phase1.repair.service import PDFRepair
from phase1.repair.vision.description import FigureDescription

BASELINE = "3bb85ca0c78ea58202b5485370da0f04bd541afa"


@pytest.fixture(scope="module")
def committed_output(tmp_path_factory):
    root = tmp_path_factory.mktemp("committed-output")
    repository = Path(__file__).resolve().parents[3]
    for name in ("1706.03762v7", "2212.14776v3", "2304.10557v6"):
        folder = root / name
        folder.mkdir()
        for filename in ("repaired.md", "blocks.json", "chunked.json"):
            (folder / filename).write_bytes(subprocess.check_output(
                ["git", "show", f"{BASELINE}:backend/output/{name}/{filename}"], cwd=repository,
            ))
    return root


def no_cloud():
    pytest.fail("Offline repair or replay attempted a cloud call")


@pytest.fixture(scope="module")
def semantic_baseline(tmp_path_factory):
    root = tmp_path_factory.mktemp("semantic-baseline")
    repository = Path(__file__).resolve().parents[3]
    for name in ("2212.14776v3", "2304.10557v6"):
        folder = root / name
        folder.mkdir()
        for filename in ("repaired.md", "blocks.json", "chunked.json"):
            (folder / filename).write_bytes(subprocess.check_output(
                ["git", "show", f"7518614:backend/output/{name}/{filename}"], cwd=repository,
            ))
    return root


def test_source_replay_retires_heatmap_tables_and_axis_ticks(tmp_path, semantic_baseline):
    from main import replay_document

    pdf = Path(__file__).resolve().parents[3] / "data/academic_research/set_aside/2212.14776v3.pdf"
    destination = tmp_path / "heatmap"
    replay_document(semantic_baseline / pdf.stem, destination, source_pdf=pdf)
    artifact = json.loads((destination / "chunked.json").read_bytes())
    axes = {str(i) for lo, hi in [(1168, 1176), (1179, 1187), (1190, 1198)] for i in range(lo, hi + 1)}
    assert all(artifact["blocks"][key]["status"] == "excluded" for key in axes)
    assert not {"1166", "1177", "1188"} & set(map(str, artifact["typed_evidence_ids"]))
    assert all(axes.isdisjoint(map(str, row["source_block_ids"])) for row in artifact["chunks"])
    figure = next(row for row in artifact["blocks"].values()
                  if row["type"] == "figure" and row.get("caption_id") == "blk-66")
    assert {1165, 1166, 1177, 1188} <= set(figure["source_block_ids"])


def test_source_replay_binds_caption_and_recovers_numbered_displays(tmp_path, semantic_baseline):
    from main import replay_document

    pdf = Path(__file__).resolve().parents[3] / "data/academic_research/2304.10557v6.pdf"
    destination = tmp_path / "transformers"
    replay_document(semantic_baseline / pdf.stem, destination, source_pdf=pdf)
    artifact = json.loads((destination / "chunked.json").read_bytes())
    assert artifact["blocks"]["90"]["caption_id"] == 91
    assert {art: artifact["blocks"][art]["caption_id"] for art in ("141", "161")} == {"141": 142, "161": 162}
    assert artifact["blocks"]["90"].get("description") is None
    formulas = [row for row in artifact["blocks"].values() if row["type"] == "formula" and row["page"] == 3]
    assert {row["label"] for row in formulas} >= {"1", "2"}
    assert all(row["status"] == "unresolved" and row["reason"] == "formula_structure_unverified"
               for row in formulas)
    assert not {row["id"] for row in formulas} & set(artifact["typed_evidence_ids"])
    assert all(row["bbox"] and row["source_fragments"] for row in formulas)
    again = tmp_path / "replayed"
    replay_document(destination, again, source_pdf=pdf)
    assert (again / "blocks.json").read_bytes() == (destination / "blocks.json").read_bytes()


def test_mismatched_authored_caption_must_not_receive_source_provenance():
    from phase1.publication.source_visuals import bind_source_figures
    from phase1.repair.structure.layout import PageLayout, SourceText

    layout = PageLayout(200, ((SourceText("Figure 1: Observed changes", 20, 110, 91, 10),),))
    blocks = [
        {"id": "image", "type": "image", "page": 1, "bbox": [20, 103, 120, 169]},
        {"id": "caption", "type": "caption", "page": 1, "bbox": [18, 78, 114, 92],
         "content": "Figure 1: Fabricated conclusions"},
    ]
    resolved = bind_source_figures(blocks, lambda page: layout)
    assert "caption" not in resolved[0]
    assert resolved[1]["content"] == "Figure 1: Fabricated conclusions"
    assert resolved[1]["proof_scope"] == "discovery_only"
    assert resolved[1]["structural_unresolved_reason"] == "native_text_source_caption_incomplete"


def repair(markdown, elements, **kwargs):
    return PDFRepair(kwargs.pop("factory", no_cloud), **kwargs).repair(
        ODLExtractionResult("fixture", markdown, elements, [], {}, {})
    )


def test_markdown_only_chunking_explains_partial_status():
    from phase2.chunking.service import ContextAwareChunker

    result = ContextAwareChunker().chunk("# Title\n\nBody text.\n")
    assert result["status"] == "PARTIAL"
    assert result["unresolved"] == [{"kind": "extraction", "reason": "canonical_blocks_missing"}]


@pytest.mark.parametrize("page_count, status", [(1, "COMPLETE"), (2, "PARTIAL")])
def test_repair_cli_publishes_canonical_blocks_for_chunking(tmp_path, monkeypatch, page_count, status):
    from phase1.repair import cli as pdf_repair
    from phase2.chunking.service import chunk_document_dir

    extraction = ODLExtractionResult(
        "fixture", "# Title\n\nBody text.\n", [
            {"id": "title", "type": "heading", "content": "Title", "page number": 1},
            {"id": "body", "type": "paragraph", "content": "Body text.", "page number": 1},
        ], [], {}, {"reported_page_count": page_count},
        incomplete=page_count > 1,
        incomplete_reasons=("incomplete_page_coverage",) if page_count > 1 else (),
    )
    monkeypatch.setattr(pdf_repair, "AWSClient", lambda: object())
    monkeypatch.setattr(pdf_repair.PDFExtractor, "extract_pdf", lambda *_, **_options: extraction)
    args = ["--s3-key", "uploads/workspace/report.pdf", "--output", str(tmp_path / "repaired.md")]
    if status == "PARTIAL":
        with pytest.raises(SystemExit) as error:
            pdf_repair.main(args, bedrock_factory=no_cloud)
        assert error.value.code == 1
    else:
        pdf_repair.main(args, bedrock_factory=no_cloud)

    blocks = json.loads((tmp_path / "blocks.json").read_text())
    assert blocks["filename"] == "report.pdf"
    assert blocks["source_pages"] == list(range(1, page_count + 1))
    result = json.loads(chunk_document_dir(tmp_path).read_text())
    assert result["status"] == status
    assert result["chunks"][0]["page_refs"] == [1]
    assert result["missing_pages"] == list(range(2, page_count + 1))
    (tmp_path / "repaired.md").write_text("Different repair run.\n")
    with pytest.raises(ValueError, match="blocks.json does not match repaired.md"):
        chunk_document_dir(tmp_path)


def test_publication_keeps_table_cells_lists_and_markdown_order():
    table = {
        "id": 3, "type": "table", "page number": 2, "headers": ["Left", "Right"],
        "rows": [[{"text": "Both", "colspan": 2, "rowspan": 1}]],
        "bounding box": [1, 2, 3, 4],
    }
    blocks = [
        {"id": 1, "type": "list", "page number": 2, "list items": [
            {"id": 2, "type": "list item", "content": "Outer", "kids": [
                {"id": 4, "type": "list", "list items": [{"id": 5, "type": "list item", "content": "Inner"}]},
            ]},
        ]},
        table,
    ]
    result = repair("- Outer\n  - Inner\n\n|Left|Right|\n|---|---|\n|Both| |\n", blocks)
    by_id = {row["id"]: row for row in result.blocks}
    assert by_id[1]["child_ids"] == [2]
    assert by_id[5]["parent_id"] == 4
    assert by_id[5]["page"] == 2
    assert by_id[3]["rows"] == table["rows"]
    assert '<td colspan="2">Both</td>' in result.markdown


def test_repaired_heading_level_and_unanchored_page_are_honest():
    result = repair("#### 2 Results\n\nEvidence.\n", [
        {"id": 1, "type": "heading", "content": "2 Results"},
        {"id": 2, "type": "paragraph", "content": "Evidence."},
    ])
    assert result.blocks[0]["level"] == 2
    assert result.blocks[0]["page"] is None


@pytest.mark.parametrize("reply", ["Unreadable.", "**unreadable**", " UNREADABLE!!! "])
def test_vision_sentinel_is_not_a_description(reply):
    from types import SimpleNamespace
    from PIL import Image
    import io

    class Adapter:
        def invoke(self, **kwargs):
            return SimpleNamespace(text=reply)

        def record_reason(self, target_ids, reason):
            assert target_ids == ("1",)
            assert reason == "model_reported_unreadable"

        def mark_last_rejected(self, model, kind, target_id):
            assert (kind, target_id) == ("image", "1")

    data = io.BytesIO()
    Image.new("RGB", (20, 20), "red").save(data, format="PNG")
    assert FigureDescription._describe_image_bytes(Adapter(), data.getvalue(), ("1",)) is None


def test_repeated_headings_nested_lists_and_oversized_text():
    from phase2.chunking.service import ContextAwareChunker

    content = "π" * 180 + " " + "repeat " * 80
    data = {"document_id": "fixture", "source_version": "v3", "blocks": [
        {"id": "h1", "type": "heading", "content": "Results", "page": 2},
        {"id": "a", "type": "paragraph", "content": "First.", "page": 2},
        {"id": "h2", "type": "heading", "content": "Results", "page": 4},
        {"id": "l", "type": "list", "child_ids": ["i"], "page": 4},
        {"id": "i", "type": "list item", "parent_id": "l", "content": content},
    ]}
    markdown = "# Results\n\nFirst.\n\n### Results\n\n- " + content
    chunker = ContextAwareChunker(max_tokens=100, overlap_tokens=12)
    out = chunker.chunk(markdown, data)
    assert out == chunker.chunk(markdown, data)
    assert [(s["id"], s["level"]) for s in out["sections"]] == [("h1", 1), ("h2", 3)]
    assert out["sections"][1]["parent_id"] == "h1"
    assert out["blocks"]["l"]["child_ids"] == ["i"]
    assert out["blocks"]["i"]["page"] is None
    assert {page["page"] for page in out["pages"]} == {2, 4}
    assert len(out["chunks"]) > 3
    assert all(chunk["token_upper_bound"] <= 100 for chunk in out["chunks"])
    assert all(chunk["overlap_token_upper_bound"] <= 12 for chunk in out["chunks"])
    assert all(chunk["source_version"] == "v3" for chunk in out["chunks"])


@pytest.mark.parametrize(("doc", "lost"), [
    ("1706.03762v7", {"list": 16, "table": 2, "image": 3}),
    ("2212.14776v3", {"list": 30, "table": 18, "image": 9, "text block": 1}),
    ("2304.10557v6", {"list": 11, "image": 7}),
])
def test_replay_accounts_for_records_omitted_in_committed_chunking(doc, lost, tmp_path, committed_output):
    from main import replay_document

    source = committed_output / doc
    before = json.loads((source / "chunked.json").read_text())
    blocks = json.loads((source / "blocks.json").read_text())
    omitted = [row for row in blocks["blocks"] if not row["content"]]
    assert Counter(row["type"] for row in omitted) == lost
    assert before["total_blocks"] + len(omitted) == len(blocks["blocks"])
    summary = replay_document(source, tmp_path / doc)
    out = json.loads(Path(summary["chunked_path"]).read_text())
    assert out["total_blocks"] == len(blocks["blocks"])
    assert all(str(row["id"]) in out["blocks"] for row in omitted)
    assert all("content" not in index for index in out["pages"] + out["sections"])
    assert all(out["blocks"][str(row["id"])]["page"] == row["page"] for row in omitted)
    if doc == "2212.14776v3":
        assert out["blocks"]["72"]["status"] == "unresolved"
        assert out["blocks"]["72"]["page"] == 20
        assert out["blocks"]["62"]["status"] == "unresolved"
        assert out["status"] == "PARTIAL"


def test_decorative_asset_is_skipped_and_small_diagram_stays_eligible():
    from tests.phase_one.test_pdf_repair import _ASSET_URI, _ASSET_URL, _response
    from aws.bedrock import BedrockClient
    from PIL import Image, ImageDraw
    import io

    diagram_url = _ASSET_URL.replace("plot.png", "diagram.png")
    diagram_uri = _ASSET_URI.replace("plot.png", "diagram.png")
    extraction = ODLExtractionResult(
        "fixture", f"![]({_ASSET_URL})\n\n![]({diagram_url})\n",
        [
            {"id": 1, "type": "image", "source": _ASSET_URL, "page number": 2,
             "role": "decorative", "bounding box": [1, 1, 8, 8]},
            {"id": 2, "type": "image", "source": diagram_url, "page number": 2,
             "bounding box": [10, 10, 17, 17], "width": 8, "height": 8},
        ],
        [{"url": _ASSET_URL, "s3_uri": _ASSET_URI}, {"url": diagram_url, "s3_uri": diagram_uri}],
        {}, {},
    )
    data = io.BytesIO()
    img = Image.new("RGB", (8, 8), "white")
    ImageDraw.Draw(img).line([(0, 0), (6, 6), (6, 3)], fill="black")
    img.save(data, format="PNG")
    calls = []

    class Runtime:
        def converse(self, **kwargs):
            calls.append(kwargs)
            return _response("An arrow connects the diagram nodes.")

    result = PDFRepair(lambda: BedrockClient(Runtime()), load_image=lambda _: data.getvalue()).repair(extraction)
    assert len(calls) == 1
    assert result.figure_descriptions.keys() == {"2"}
    assert result.blocks[0]["exclusion_reason"] == "source_decorative"
    assert result.blocks[0]["source"] == _ASSET_URI
    assert result.image_counts == {"eligible": 1, "skipped": 1, "attempted": 1, "successful": 1, "unresolved": 0}


@pytest.mark.parametrize("bounded", [False, True])
def test_orchestrator_fresh_output_reaches_chunking_with_missing_page(tmp_path, monkeypatch, bounded):
    import main as orchestration
    from aws.payroll import Usage
    from aws.payroll_persistence import PersistentUsageLedger

    monkeypatch.setattr(orchestration.settings, "PHASE1_REPAIR_BUDGET_STATE", None)
    budget = Usage(calls=2, input_tokens=1000, output_tokens=100, image_requests=1) if bounded else None

    class Extractor:
        def __init__(self, **kwargs):
            pass

        def extract_pdf(self, **_options):
            return ODLExtractionResult("fixture", "First page.\n", [
                {"id": 1, "type": "paragraph", "content": "First page.", "page number": 1, "bounding box": fixture_bbox},
            ], [], {}, {"reported_page_count": 2}, incomplete=True,
                incomplete_reasons=("incomplete_page_coverage",))

    monkeypatch.setattr(orchestration, "DocumentExtractor", Extractor)
    monkeypatch.setattr(orchestration, "upload_document", lambda *args: {
        "document_id": "fixture", "s3_key": "paper", "s3_bucket": "bucket", "version_id": "v1",
    })
    from pypdf import PdfWriter

    source = tmp_path / "paper.pdf"
    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    writer.write(source)
    from tests.phase_one.synthetic_pdf_source import add_printed_text, source_box
    add_printed_text(source,{1:[("First page.",72,720,12)]})
    fixture_bbox=source_box(source,1,"First page.")
    result = orchestration.process_document(
        source, output_dir=tmp_path / "output", workspace_id="fixture",
        aws_client=None, upload_service=None, bedrock_factory=no_cloud, budget=budget,
    )
    assert result["status"] == "PARTIAL"
    journal = tmp_path / "output" / "repair-usage.json"
    assert journal.exists() is bounded
    if bounded:
        assert PersistentUsageLedger(journal).global_snapshot().limit == budget
    out = json.loads(Path(result["chunked_path"]).read_text())
    assert out["missing_pages"] == [2]
    assert out["chunks"][0]["source_block_ids"] == [1]


def test_absent_structured_content_cannot_be_ready_from_markdown():
    from phase2.chunking.service import ContextAwareChunker

    result = ContextAwareChunker().chunk("Some valid Markdown.", {"blocks": [], "document_status": "COMPLETE"})
    assert result["status"] == "FAILED"
    assert result["coverage"]["evidence"] == 0


def test_legacy_replay_binds_numbered_headings_and_unreadable_image_references(tmp_path, committed_output):
    from main import replay_document

    summary = replay_document(committed_output / "2212.14776v3", tmp_path)
    out = json.loads(Path(summary["chunked_path"]).read_text())
    assert out["blocks"]["1152"]["level"] == 2
    for ident in ("1487", "1491", "1489", "1488"):
        assert out["blocks"][ident]["status"] == "unresolved"
        assert out["blocks"][ident]["source"].endswith(".png")
    assert len({out["blocks"][ident]["source"] for ident in ("1487", "1491", "1489", "1488")}) == 4


def test_legacy_split_heading_keeps_its_source_list_relationship(tmp_path, committed_output):
    from main import replay_document

    summary = replay_document(committed_output / "1706.03762v7", tmp_path)
    out = json.loads(Path(summary["chunked_path"]).read_text())
    assert out["blocks"]["193"]["child_ids"] == ["blk-110"]
    assert out["blocks"]["blk-110"]["parent_id"] == 193
    assert out["blocks"]["h-213-body"]["source_block_ids"] == ["blk-110"]


def test_replay_repairs_compressed_table_rows_from_source_positions(tmp_path, committed_output):
    from main import replay_document

    source = Path(__file__).resolve().parents[3] / "data/academic_research/1706.03762v7.pdf"
    summary = replay_document(committed_output / source.stem, tmp_path, source_pdf=source)
    result = json.loads(Path(summary["chunked_path"]).read_text())
    table = result["blocks"]["237"]
    assert table["status"] == "evidence"
    assert table["headers"] == ["Parser", "Training", "WSJ 23 F1"]
    assert len(table["rows"]) == 12
    assert [cell["text"] for cell in table["rows"][1]] == [
        "Petrov et al. (2006) [29]", "WSJ only, discriminative", "90.4",
    ]
    assert "<td>90.4</td>" in (tmp_path / "repaired.md").read_text()


def test_replay_recovers_sparse_table_groups_and_merged_cells(tmp_path, committed_output):
    from main import replay_document

    source = Path(__file__).resolve().parents[3] / "data/academic_research/1706.03762v7.pdf"
    summary = replay_document(committed_output / source.stem, tmp_path, source_pdf=source)
    result = json.loads(Path(summary["chunked_path"]).read_text())
    table = result["blocks"]["228"]
    assert table["status"] == "evidence"
    assert len(table["headers"]) == 13
    assert len(table["rows"]) == 20
    assert table["rows"][1][0] == {"text": "(A)", "rowspan": 4}
    assert table["rows"][-2][1] == {"text": "positional embedding instead of sinusoids", "colspan": 9}


def test_same_asset_retains_distinct_source_figures_without_extra_vision():
    from aws.bedrock import BedrockClient
    from tests.phase_one.test_pdf_repair import _ASSET_URI, _ASSET_URL, _PNG, _response

    class Runtime:
        calls = 0

        def converse(self, **kwargs):
            self.calls += 1
            return _response("An arrow connects the two nodes.")

    runtime = Runtime()
    extraction = ODLExtractionResult(
        "fixture", f"First page.\n\n![]({_ASSET_URL})\n\nSecond page.\n\n![]({_ASSET_URL})\n", [
            {"type": "paragraph", "content": "First page.", "page number": 1},
            {"id": 1, "type": "image", "source": _ASSET_URL, "page number": 1},
            {"type": "paragraph", "content": "Second page.", "page number": 2},
            {"id": 2, "type": "image", "source": _ASSET_URL, "page number": 2},
        ], [{"url": _ASSET_URL, "s3_uri": _ASSET_URI}], {}, {},
    )
    result = PDFRepair(lambda: BedrockClient(runtime), load_image=lambda _: _PNG).repair(extraction)
    assert runtime.calls == 1
    assert [(ident, figure["page"]) for ident, figure in result.figure_descriptions.items()] == [("1", 1), ("2", 2)]
    assert not result.unresolved


def test_replay_restores_consecutive_contributions_as_list_items(tmp_path, committed_output):
    from main import replay_document

    summary = replay_document(committed_output / "2212.14776v3", tmp_path)
    result = json.loads(Path(summary["chunked_path"]).read_text())
    by_id = result["blocks"]
    assert by_id["1139"]["child_ids"] == ["blk-20", "blk-21", "blk-22", "blk-23", "blk-24"]
    assert by_id["blk-22"]["type"] == by_id["blk-23"]["type"] == "list item"
    assert by_id["h-40-body"]["source_block_ids"] == ["blk-23"]
    markdown = (tmp_path / "repaired.md").read_text()
    assert "\n- 3. We deﬁne a simpliﬁed attention mechanism" in markdown
    assert "\n- 4. We describe and illustrate" in markdown
    assert markdown.count("and example conditions under which") == 1


@pytest.mark.parametrize("local_pdf", [True, False])
def test_single_diagram_tile_with_no_grounded_full_extent_stays_unresolved(local_pdf):
    from pypdf import PdfReader
    from tests.phase_one.test_pdf_repair import _ASSET_URI, _ASSET_URL

    source = Path(__file__).resolve().parents[3] / "data/academic_research/set_aside/2212.14776v3.pdf"
    caption = "Figure 4: Architecture for Synthetic Dataset with averaging at zeroth Layer"
    pages = len(PdfReader(source).pages)
    elements = [
        {"id": f"page-{page}", "type": "paragraph", "content": "Other source content.", "page number": page}
        for page in range(1, pages + 1)
    ]
    elements.extend([
        {"id": 72, "type": "image", "page number": 20, "source": _ASSET_URL,
         "bounding box": [351.718, 497.554, 364.234, 507.302]},
        {"id": 73, "type": "caption", "page number": 20, "content": caption},
    ])
    extraction = ODLExtractionResult(
        "fixture", f"![]({_ASSET_URL})\n\n{caption}\n", elements,
        [{"url": _ASSET_URL, "s3_uri": _ASSET_URI}], {}, {},
    )

    def unexpected_vision(*args):
        pytest.fail("Unbound tile should not be described as the full diagram")

    result = PDFRepair(unexpected_vision, load_image=unexpected_vision).repair(
        extraction, source_pdf=source if local_pdf else None,
    )
    assert result.document_status == "PARTIAL"
    assert any(issue.target_id == "72" and issue.reason == "figure_extent_unverified"
               for issue in result.unresolved)
    assert result.figure_descriptions == {}
    tile = next(block for block in result.blocks if block["id"] == 72)
    assert tile["status"] == "unresolved"


def test_replay_versions_changed_publication_and_rejects_mixed_bundle(tmp_path, committed_output):
    from main import replay_document

    old = committed_output / "2212.14776v3"
    baseline = json.loads((old / "blocks.json").read_text())["published_version"]
    first = tmp_path / "first"
    summary = replay_document(old, first)
    payload = json.loads(Path(summary["blocks_path"]).read_text())
    assert payload["published_version"] != baseline
    assert {block["published_version"] for block in payload["blocks"]} == {payload["published_version"]}
    copied = replay_document(first, tmp_path / "second")
    assert Path(copied["chunked_path"]).read_bytes() == Path(summary["chunked_path"]).read_bytes()

    with (first / "repaired.md").open("a") as artifact:
        artifact.write("\nDifferent publication.")
    with pytest.raises(ValueError, match="artifact digest"):
        replay_document(first, tmp_path / "mixed")
    assert not (tmp_path / "mixed" / "chunked.json").exists()


def test_table_replacement_keeps_its_consumed_native_list_locator():
    from phase1.publication.coverage import classify_block
    from phase1.publication import repair_projection

    blocks = [
        {"id": "header", "type": "paragraph", "parent_id": None},
        {"id": "list", "type": "list", "child_ids": ["row"], "locator": [1]},
        {"id": "row", "type": "list item", "parent_id": "list"},
    ]
    table = {"id": "table", "type": "table", "parent_id": None, "source_block_ids": ["header", "row"]}
    result = {block["id"]: block for block in repair_projection(blocks, {0: [table]}, {0, 2}, [])}
    assert result["list"]["locator"] == [1]
    assert classify_block(result["list"], {}, None)[0] == "excluded"
    assert result["table"]["parent_id"] is None
    assert result["table"]["source_block_ids"] == ["header", "row"]


def test_positioned_appendix_heading_does_not_inherit_previous_appendix():
    from phase1.publication.source_sections import restore_source_sections
    from phase1.repair.structure.layout import PageLayout, SourceText

    title = "Appendix D. Experimental Details"
    layout = PageLayout(200, (
        (SourceText("Appendix D. Experimental", 20, 40, 145, 10),),
        (SourceText("Details", 20, 52, 45, 10),),
    ))
    block = {"id": "d", "type": "heading", "level": 3, "page": 4,
             "bbox": [19, 137, 181, 161], "content": title}
    restored, = restore_source_sections([block], lambda _: layout)
    assert restored["level"] == 2
    assert restored["heading_provenance"] == "source_positioned_text"


@pytest.mark.parametrize(("stem", "page", "caption_id", "row_count", "first_cell"), [
    ("1706.03762v7", 10, "blk-149", 12, "Vinyals & Kaiser el al. (2014) [37]"),
    ("2212.14776v3", 19, "1531", 10, "SM-0"),
])
def test_grounded_replay_recovers_physical_table_rows(stem, page, caption_id, row_count, first_cell):
    from phase1.publication.grounding import ground_source_blocks
    from phase1.repair.structure.layout import read_page_layout

    root = Path(__file__).resolve().parents[3]
    pdf = next((root / "data").rglob(f"{stem}.pdf"))
    layout = read_page_layout(pdf, page)
    frozen = subprocess.check_output(
        ["git", "show", f"975d4b7:backend/output/{stem}/blocks.json"], cwd=root,
    )
    blocks = json.loads(frozen)["blocks"]
    grounded = ground_source_blocks([block for block in blocks if block["page"] == page], lambda _: layout)
    table, = (block for block in grounded
              if block["type"] == "table" and str(block.get("caption_id")) == caption_id)
    assert table["grid_verified"]
    assert len(table["rows"]) == row_count
    assert table["rows"][0][0]["text"] == first_cell
    if stem.startswith("2212"):
        assert [cell["text"] for cell in table["rows"][0][-5:]] == ["98.89", "77.80", "2.407", "0.242", "0.677"]
        assert {str(block["id"]) for block in grounded if block.get("exclusion_reason") == "source_table_component"} >= {
            "1525", "1527", "1529",
        }


def test_source_replay_recovers_fraction_and_radical_from_original_vector_rules(tmp_path):
    from main import replay_document

    root = Path(__file__).resolve().parents[3]
    name = "1706.03762v7"
    pdf = next((root / "data").rglob(f"{name}.pdf"))
    fixture = tmp_path / "frozen"
    fixture.mkdir()
    for file in ("repaired.md", "blocks.json", "chunked.json"):
        (fixture / file).write_bytes(subprocess.check_output(
            ["git", "show", f"975d4b7:backend/output/{name}/{file}"], cwd=root,
        ))
    replay_document(fixture, tmp_path / "replayed", source_pdf=pdf)
    doc = json.loads((tmp_path / "replayed" / "chunked.json").read_bytes())
    display = doc["blocks"]["display-4-1-47402"]
    assert display["status"] == "evidence"
    assert r"\frac{QK^{T}}{\sqrt{d_{k}}}" in display["content"]
    assert len(display["source_fragments"]) >= 10
