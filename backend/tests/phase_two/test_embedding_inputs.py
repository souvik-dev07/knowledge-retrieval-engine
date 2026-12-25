from copy import deepcopy

import pytest

from phase2.chunking.service import ContextAwareChunker
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest


def canonical(*blocks, filename="sample.pdf"):
    return ContextAwareChunker(max_tokens=180, overlap_tokens=28).chunk("", {
        "publication_schema": 2, "document_id": "doc", "source_version": "v1",
        "published_version": "published", "filename": filename,
        "blocks": [{"page": 1, **block} for block in blocks],
    })


def test_narrative_coverage_overlap_and_stability():
    prose = "The change was −5 µg. " * 40
    doc = canonical({"id": "title", "type": "heading", "level": 1, "content": "Experiment"},
                    {"id": "body", "type": "paragraph", "content": prose})
    manifest = build_embedding_inputs(doc, max_input_tokens=140)
    inputs = manifest["inputs"]
    spans = [span for item in inputs for span in item["source"]["spans"]]
    assert {i for span in spans for i in range(span["start"], span["end"])} == set(range(len(prose)))
    assert all(item["status"] == "eligible" and len(item["text"].encode()) <= 140 for item in inputs)
    assert all(item["source"]["heading_path"] == ["Experiment"] for item in inputs)
    assert manifest["coverage"]["duplicated_bytes"] > 0
    assert encode_manifest(manifest) == encode_manifest(build_embedding_inputs(doc, max_input_tokens=140))


def test_typed_output_preserves_structure_and_exclusions():
    doc = canonical(
        {"id": "p", "type": "paragraph", "content": "See Table 2 and Eq. (3)."},
        {"id": "cap", "type": "caption", "content": "Table 2: Changes (µg)"},
        {"id": "table", "type": "table", "caption_id": "cap", "grid_verified": True,
         "headers": ["Change (µg)"], "rows": [[{"text": "−5", "colspan": 2}]]},
        {"id": "formula", "type": "formula", "content": r"$$x^{-2}$$", "label": "(3)"},
        {"id": "code", "type": "code", "content": "if x:\n    yield -x\n"},
        {"id": "photo", "type": "image", "source": "s3://example/photo.png"},
    )
    manifest = build_embedding_inputs(doc)
    records = {row["source"]["anchor_id"]: row for row in manifest["inputs"]}
    assert "−5" in records["table"]["text"] and '"colspan":2' in records["table"]["text"]
    assert r"$$x^{-2}$$" in records["formula"]["text"]
    assert "    yield -x\n" in records["code"]["text"]
    assert records["photo"]["status"] == "excluded" and records["photo"]["text"] is None
    assert {r["target_id"] for r in records[doc["chunks"][0]["id"]]["relationships"]
            if r["kind"] == "explicit_reference"} == {"table", "formula"}
    assert manifest["coverage"]["missing_narrative_bytes"] == 0

    corrupted = deepcopy(doc)
    corrupted["chunks"][0]["spans"][0]["end"] += 50
    with pytest.raises(ValueError, match="span"):
        build_embedding_inputs(corrupted)


def test_dataset_publishes_schema_without_row_values():
    doc = ContextAwareChunker().chunk("", {
        "publication_schema": 2, "document_id": "doc", "source_version": "v1", "published_version": "p1",
        "filename": "dataset.csv", "blocks": [{"id": "csv", "type": "table", "headers": ["Amount (USD)"],
                                             "row_count": 1}],
        "native_structure": {"rows": [{"row_number": 2, "cells": ["private row value"]}], "row_count": 1},
    })
    row, = build_embedding_inputs(doc)["inputs"]
    assert row["type"] == "dataset_schema" and row["status"] == "eligible"
    assert "Amount (USD)" in row["text"] and "private row value" not in row["text"]


def test_quarantines_invalid_relationship_and_checks_cross_version():
    doc = canonical({"id": "bad", "type": "code", "content": "print(1)", "parent_id": "absent"})
    item, = build_embedding_inputs(doc)["inputs"]
    assert item["reason"] == "invalid_structural_reference"
    assert item["relationships"] == []
    doc["blocks"]["bad"]["source_version"] = "foreign"
    with pytest.raises(ValueError, match="source_version mismatch"):
        build_embedding_inputs(doc)


def test_validates_upstream_digests(tmp_path):
    import json
    from hashlib import sha256
    from phase2.embedding.preparation.builder import load_embedding_inputs

    doc = canonical({"id": "body", "type": "paragraph", "content": "Evidence."})
    doc["inputs"] = {}
    for name, key in (("repaired.md", "markdown_sha256"), ("blocks.json", "blocks_sha256")):
        raw = b"{}" if name == "blocks.json" else b"fixture"
        (tmp_path / name).write_bytes(raw)
        doc["inputs"][key] = sha256(raw).hexdigest()
    path = tmp_path / "chunked.json"
    path.write_text(json.dumps(doc))
    assert load_embedding_inputs(path)["canonical_artifact"]["integrity"] == "upstream_digests_verified"
    (tmp_path / "blocks.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_embedding_inputs(path)


def test_retains_verified_figure_labels_and_asset():
    doc = canonical(
        {"id": "cap", "type": "caption", "content": "Figure 7: Resistance"},
        {"id": "fig", "type": "figure", "caption_id": "cap", "caption": "Figure 7: Resistance",
         "source": "s3://private/fig-7", "bbox": [10, 10, 90, 90], "source_fragments": [{"id": "retired"}],
         "source_labels": ["−5 Ω"], "figure_provenance": "source_layout"},
    )
    figure = next(item for item in build_embedding_inputs(doc)["inputs"] if item["type"] == "figure")
    assert "−5 Ω" in figure["text"] and "Figure 7: Resistance" in figure["text"]
    assert figure["source"]["asset_refs"] == ["s3://private/fig-7"]

def test_valid_caption_remains_indexable_when_its_figure_is_unresolved():
    doc=canonical(
        {"id":"cap","type":"caption","content":"Figure 9: Flow through the cooling loop",
         "caption_provenance":"source_caption_geometry","bbox":[10,10,90,25]},
        {"id":"image","type":"image","caption_id":"cap","source":"s3://example/fig.png"},
    )
    rows={r["source"]["anchor_id"]:r for r in build_embedding_inputs(doc)["inputs"]}
    assert rows["cap"]["status"]=="eligible"
    assert "Flow through the cooling loop" in rows["cap"]["text"]
    assert rows["image"]["status"]=="excluded"
