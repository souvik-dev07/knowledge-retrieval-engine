"""Exercise source grouping and grid recovery through publication and chunking."""

import importlib.util
from pathlib import Path


def test_frozen_holdout_repair_and_chunking(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2] / "scripts/replay_structural_holdout.py"
    spec = importlib.util.spec_from_file_location("replay_structural_holdout", script)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    monkeypatch.setattr("aws.bedrock._MODEL_LIMITERS", {})
    metrics, publication, chunks, result = replay.replay(tmp_path)

    assert metrics["source_checks_passed"] == metrics["source_checks_total"] == 15, metrics["source_checks"]
    assert len(metrics["tables"]) == 9
    assert metrics["contamination"] == []
    assert metrics["coverage"]["missing_pages"] == []
    assert metrics["coverage"]["phase2_pages"] == metrics["coverage"]["physical_pages"]
    figure = next(block for block in publication["blocks"] if block["id"] == "figure-162")
    assert figure["caption_id"] == 162 and figure["page"] == 2 and figure["status"] == "evidence"
    images = [part for part in figure["source_fragments"] if part["source"]]
    assert len(images) == 19
    assert all(part["locator"] and part["bbox"] for part in images)
    grouped_ids = set(map(str, figure["source_block_ids"]))
    assert all(grouped_ids.isdisjoint(call.target_ids) for call in result.telemetry.call_records)
    assert "figure-162" in chunks["typed_evidence_ids"]
    assert all(chunks["blocks"][str(part["id"])]["status"] == "excluded" for part in images)

    # Figures requiring visual evidence retain one unresolved grouped record.
    group = next(block for block in publication["blocks"]
                 if block.get("figure_description_required") and block["status"] == "unresolved")
    assert sum(group["id"] in call.target_ids for call in result.telemetry.call_records) == 1
    assert all(set(map(str, group["source_block_ids"])).isdisjoint(call.target_ids)
               for call in result.telemetry.call_records)
    assert group["id"] not in chunks["typed_evidence_ids"]
    appendix = chunks["blocks"]["353"]
    # The section label retains its verified logical heading. The cited text
    # must instead keep the physical PDF's actual typographic whitespace.
    assert (appendix["type"], appendix["level"], appendix["logical_heading"]) == ("heading", 2, "A APPENDIX")
    proof = appendix["native_text_source_proof"]
    from hashlib import sha256
    assert proof["text_sha256"] == sha256(appendix["content"].encode()).hexdigest()
    assert proof["end"]-proof["start"] == len(appendix["content"])
    assert "".join(appendix["content"].split()) == "".join(appendix["logical_heading"].split())
    heading = chunks["blocks"]["blk-263"]
    assert (heading["type"], heading["level"], heading["logical_heading"]) == ("heading", 3, "A.1 MODEL SPECS")
    heading_proof=heading["native_text_source_proof"]
    assert heading_proof["text_sha256"]==sha256(heading["content"].encode()).hexdigest()
    assert heading_proof["end"]-heading_proof["start"]==len(heading["content"])
    assert "".join(heading["content"].split())=="".join(heading["logical_heading"].split())
    prose = next(row for row in chunks["blocks"].values()
                 if row.get("content") == "We choose four different transformer-based architectures:")
    assert prose["source_block_ids"] == ["blk-263"]
    assert any(prose["id"] in row["source_block_ids"]
               and row["heading_ids"][-2:] == [353, "blk-263"] for row in chunks["chunks"])
    assert {row["content"].partition(" ")[0] for row in chunks["blocks"].values()
            if row["type"] == "heading" and row["content"].startswith("A.")} == {f"A.{n}" for n in range(1, 14)}


def test_unverified_table_fragments_stay_out_of_narrative(tmp_path):
    import json

    from phase1.extraction.odl import ODLExtractionResult, iter_blocks
    from phase1.repair.service import PDFRepair
    from phase2.chunking.service import ContextAwareChunker

    backend = Path(__file__).resolve().parents[2]
    fixture = json.loads((backend / "tests/fixtures/structural_repair/2412.20875v1.json").read_text())
    pdf = backend.parent / "data/academic_research/set_aside/2412.20875v1.pdf"
    # A source mismatch must keep the fragments inspectable while
    # withholding a verified grid and excluding the fragments from narrative.
    for block, _ in iter_blocks(fixture["elements"]):
        if block.get("id") == 475:
            block["content"] = block["content"].replace("76.63", "76.62")
    fixture["markdown"] = fixture["markdown"].replace("A-MoD 76.63", "A-MoD 76.62")
    extraction = ODLExtractionResult(**fixture)
    result = PDFRepair().repair(extraction, source_pdf=pdf, deterministic_only=True, job_id="mismatch")
    run = result.write_run(tmp_path, extraction.markdown)
    publication = json.loads((run / "blocks.json").read_text())
    chunks = ContextAwareChunker().chunk(result.markdown, publication)
    fragments = {472, 475, 478, 477}

    assert any(issue.kind == "table" and issue.reason == "table_source_span_unverified" for issue in result.unresolved)
    assert all(chunks["blocks"][str(ident)]["status"] == "unresolved" for ident in fragments)
    assert "76.62" in result.markdown
    assert all(fragments.isdisjoint(chunk["source_block_ids"]) for chunk in chunks["chunks"])
