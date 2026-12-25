"""Physically verified synthetic native tables preserve child values through execution."""
from copy import deepcopy
from time import monotonic

import pytest

from phase1.publication.native_source_binding import verify_native_grid
from phase1.repair.structure.layout import SourceText
from phase2.embedding.preparation.serializers.evidence import typed_content
from phase3.structured_citations import selected_pdf_citations
from phase3.structured_contracts import ColumnPredicate, StructuredPlan
from phase3.structured_executor import execute_pdf_grid_plan
from phase3.structured_grid import _extract_block_grid
from test_slice2_retrieval import _publish_pdf, _setup_env


def native_fixture():
    rows, words = [], []
    values = (("Furniture", "Width"), ("Bench", "42"), ("Stool", "24"))
    for ri, row in enumerate(values, 1):
        cells = []
        for ci, text in enumerate(row, 1):
            x, y = 10 + 50 * (ci - 1), 10 + 20 * (ri - 1)
            words.append(SourceText(text, x + 1, y + 1, 12, 5))
            cells.append({"row number": ri, "column number": ci, "row span": 1,
                          "column span": 1, "page number": 1,
                          "bounding box": [x, 100-y-15, x+45, 100-y],
                          "kids": [{"content": text}]})
        rows.append({"row number": ri, "cells": cells})
    block = {"id": "grid", "type": "table", "status": "evidence", "page": 1,
             "bbox": [10, 35, 105, 90], "number of rows": 3, "number of columns": 2,
             "headers": ["Furniture", "Width"], "rows": rows}
    source = "\n".join(" ".join(row) for row in values)
    proof = verify_native_grid(block, (120, 100, words), source)
    assert proof and proof["grid_verified"] is True
    return {**block, **proof}, source


def test_native_verified_child_text_reaches_numeric_selection_and_citation(tmp_path):
    block, source = native_fixture()
    assert 'Bench' in typed_content(block, "furniture.pdf", None)[2][1]
    grid = _extract_block_grid(block, "furniture.pdf", max_rows=10, deadline=None)
    assert not isinstance(grid, str)
    bench = grid[1][1]
    assert [c.raw for c in bench.cells] == ["Bench", "42"]
    assert bench.cells[1].numeric == 42 and bench.cell_coordinates[1] == (2, 2, 1)

    pipeline, commits, _, _, _, _ = _setup_env(tmp_path)
    _publish_pdf(pipeline, tmp_path / "docs", workspace_id="ws_1", doc_id="furniture",
                 filename="furniture.pdf", md=source, blocks=[block])
    pointer = commits.get_pointer("ws_1", "furniture")
    plan = StructuredPlan(plan_id="p", source_kind="pdf_table", document_id="furniture",
                          block_id="grid", operation="select", select_columns=("Width",),
                          predicates=(ColumnPredicate(column="Furniture", op="eq", value="Bench"),),
                          unique_selection=True)
    result = execute_pdf_grid_plan(commits, pointer, plan, requirement_id="r")
    assert result.status == "supported" and result.rows == ({"Width": "42"},)
    assert result.row_citations[0].cell_coordinates == ((2, 2, 1),)
    refs = selected_pdf_citations(commits, (pointer,), (result,), monotonic() + 5)
    assert refs["r"][0].row_index == 2 and refs["r"][0].page == 1
    assert refs["r"][0].cell_coordinates == ((2, 1, 1), (2, 2, 1))


@pytest.mark.parametrize("mutation", ["top_level_conflict", "nested", "missing_child", "merged", "missing_proof", "missing_header"])
def test_native_cell_fail_closed_without_inventing_null_or_relationship(mutation):
    block, _ = native_fixture()
    cell = block["rows"][1]["cells"][1]
    if mutation == "top_level_conflict":
        cell["text"] = "99"
    elif mutation == "nested":
        cell["kids"][0]["kids"] = [{"content": "99"}]
    elif mutation == "missing_child":
        cell["kids"][0].pop("content")
    elif mutation == "merged":
        cell["colspan"] = 2
    elif mutation == "missing_proof":
        block.pop("native_grid_proof")
    elif mutation == "missing_header":
        block.pop("headers")
    assert isinstance(_extract_block_grid(block, "furniture.pdf", max_rows=10, deadline=None), str)


def test_native_explicit_text_may_agree_with_child_but_not_disagree():
    block, _ = native_fixture()
    both = deepcopy(block)
    both["rows"][1]["cells"][1]["text"] = "42"
    result = _extract_block_grid(both, "furniture.pdf", max_rows=10, deadline=None)
    assert not isinstance(result, str)
    assert result[1][1].cells[1].raw == "42"
