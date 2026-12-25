"""Independent synthetic source fixtures; no benchmark or fixture-specific production rules."""

from copy import deepcopy
from pathlib import Path

import pytest

from phase1.publication.native_source_binding import recover_native_cell_prose
from phase1.repair.structure.layout import SourceText
from phase2.embedding.preparation.serializers.evidence import typed_content
from phase3.contracts import Slice2QueryRequest, EvidencePassage
from phase3.hydration import reconstruct_verified_table_rows, verify_canonical_passage
from phase3.planner import decompose_query
from phase3.semantic_candidates import _best_primary, semantic_candidate_packet, grouped_source_packet
from phase3.structured_grid import _extract_block_grid
from phase3.support import verify_claim, table_row_fact
from phase3.support_text import _subspan_passage
from test_slice2_retrieval import _auth, _publish_pdf, _setup_env


def native_child(text):
    words = [SourceText(word, 11 + i * 3, 11, 2, 4)
             for i, word in enumerate(text.split())]
    child = {"type": "list item", "content": text, "bounding box": [10, 80, 350, 90], "page number": 1}
    cell = {"row number": 1, "column number": 1, "page number": 1,
            "bounding box": [10, 75, 355, 95], "kids": [{"type": "list", "list items": [child]}]}
    table = {"id": "grid", "type": "table", "page": 1, "bbox": [5, 70, 360, 98],
             "rows": [{"cells": [cell]}]}
    page = (400, 100, words)
    return table, page, recover_native_cell_prose(table, page, text)


def test_literal_leaf_is_retrievable_quotable_but_not_inferential(tmp_path: Path):
    text = "All facility records must be encoded using UTF-8 except when"
    table, page, blocks = native_child(text)
    assert len(blocks) == 1 and blocks[0]["content"] == text
    b = blocks[0]
    assert b["proof_scope"] == "literal_only"
    assert b["physical_page_text_offsets"] == [0, len(text)]
    assert recover_native_cell_prose(table, page, text + "\n" + text) == []
    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    _publish_pdf(pipeline, tmp_path / "docs", workspace_id="ws_1", doc_id="facility",
                 filename="facility.pdf", md=text,
                 blocks=[{**b, "status": "evidence"}])
    req_text = "What character encoding is required?"
    res = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query=req_text, hydrate_context=True))
    assert res.evidence, "A physically bound fragment is visible to retrieval"
    ev = res.evidence[0]
    assert ev.passages[0].proof_scope == "literal_only"
    assert not res.claim_evidence and res.status == "insufficient_evidence"
    req = decompose_query(req_text).requirements[0]
    assert verify_claim(req, ev) is None
    assert _best_primary(req, ev) is None
    assert semantic_candidate_packet(req, (ev,)) == ()
    assert grouped_source_packet(req, (ev,)) == ()
    # Restrictions survive extraction of a smaller exact source span.
    sub = _subspan_passage(ev.passages[0], 0, 10, "primary", "ws_1")
    assert sub.proof_scope == "literal_only"
    canonical = {"facility": {b["id"]: {**b, "status": "evidence"}}}
    assert verify_canonical_passage(ev.passages[0], canonical)
    assert not verify_canonical_passage(ev.passages[0].model_copy(update={"proof_scope": "claim"}), canonical)
    quoted = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="Quote the passage facility records must be encoded"))
    assert quoted.status == "answered"
    assert quoted.claim_evidence[0].text == text
    assert quoted.claim_evidence[0].passages[0].proof_scope == "literal_only"


def test_complete_prefix_and_incomplete_tail_are_distinct_sources(tmp_path: Path):
    sentence = "Every registered member receives a separate written confirmation after approval."
    tail = "Additional authorization scope is restricted except when"
    text = sentence + "\n" + tail
    _, _, blocks = native_child(text)
    normal, fragment = blocks
    assert normal["content"] == sentence and normal["proof_scope"] == "claim"
    assert fragment["proof_scope"] == "literal_only"
    assert fragment["content"].strip() == tail
    for b in blocks:
        a, z = b["physical_page_text_offsets"]
        assert text[a:z] == b["content"]
    assert normal["physical_page_text_offsets"][1] == fragment["physical_page_text_offsets"][0]
    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    _publish_pdf(pipeline, tmp_path / "docs", workspace_id="ws_1", doc_id="members",
                 filename="members.pdf", md=text,
                 blocks=[{**b, "status": "evidence"} for b in blocks])
    req_text = "Quote the passage written confirmation after approval"
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query=req_text))
    assert result.status == "answered"
    normal_ev = result.claim_evidence[0]
    assert normal_ev.text == sentence
    assert _best_primary(decompose_query(req_text).requirements[0], normal_ev) is not None
    other = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query="What authorization scope is restricted?"))
    assert other.evidence and not other.claim_evidence
    literal = next(ev for ev in other.evidence if ev.passages[0].proof_scope == "literal_only")
    # Even a fabricated mixed candidate cannot make a neighboring fragment
    # confer answer authority on another independent cell using context joins.
    mixed = normal_ev.model_copy(update={
        "passages": normal_ev.passages + literal.passages,
        "citations": normal_ev.citations + literal.citations,
        "text": normal_ev.text + "\n" + literal.text,
    })
    req = decompose_query("What authorization scope is restricted?").requirements[0].model_copy(
        update={"id": mixed.requirement_id})
    assert verify_claim(req, mixed) is None
    assert _best_primary(req, mixed) is None
    assert semantic_candidate_packet(req, (mixed,)) == ()
    assert grouped_source_packet(req, (mixed,)) == ()


@pytest.mark.parametrize("scope", [None, False, True])
def test_only_explicitly_verified_grid_can_produce_row_claim(tmp_path: Path, scope):
    block = {"id": "tbl", "type": "table", "status": "evidence", "page": 1,
             "headers": ["Furniture", "Width"], "rows": [["Bench", "42 cm"]]}
    if scope is not None:
        block["grid_verified"] = scope
    # No-marker legacy rows retain discovery text; false-proof rows do not.
    kind, _, rows, reason = typed_content(block, "furniture.pdf", None)
    assert kind == "table"
    assert bool(rows) == (scope is not False)
    assert bool(reconstruct_verified_table_rows(block, "furniture.pdf", None)) == (scope is True)
    grid = _extract_block_grid(block, "furniture.pdf", max_rows=10, deadline=None)
    assert isinstance(grid, str) == (scope is not True)
    pipeline, _, _, _, _, retriever = _setup_env(tmp_path)
    _publish_pdf(pipeline, tmp_path / "docs", workspace_id="ws_1", doc_id="furniture",
                 filename="furniture.pdf", md="Furniture Width Bench 42 cm", blocks=[block])
    q = "What is the Width for Bench?"
    result = retriever.execute(_auth("ws_1"), Slice2QueryRequest(query=q))
    if scope is True:
        assert result.status == "answered"
        passage = result.claim_evidence[0].passages[0]
        assert passage.grid_verified
        assert table_row_fact(decompose_query(q).requirements[0], passage) == ("width", "bench", "42 cm")
        assert verify_canonical_passage(passage, {"furniture": {"tbl": block}})
        for marker in (None, False):
            altered = deepcopy(block)
            if marker is None:
                altered.pop("grid_verified")
            else:
                altered["grid_verified"] = marker
            assert not verify_canonical_passage(passage, {"furniture": {"tbl": altered}})
    else:
        assert not result.claim_evidence
        if scope is None:
            assert result.candidate_hits
