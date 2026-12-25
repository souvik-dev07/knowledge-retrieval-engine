"""Source-only native repair tests, independent of retrieval questions."""
from copy import deepcopy
from pathlib import Path

from pypdf import PdfWriter
from phase1.publication.native_source_binding import bind_native_source,verify_native_grid
from phase1.publication.native_cell_splitting import propose_adjacent_native_cell_splits
from phase1.publication.native_nested_tables import nested_native_candidates,flatten_direct_native_cell_lists
from phase1.repair.structure.source_words import visible_words
from tests.phase_one.synthetic_pdf_source import add_printed_text


def _print(path,text="Beta"):
    writer=PdfWriter();writer.add_blank_page(400,400);writer.write(path)
    add_printed_text(path,{1:[("East",45,330,10),("West",180,330,10),
                              ("Alpha",45,300,10),(text,180,300,10)]})


def _kid(text,box,kind="paragraph"):
    return dict(type=kind,content=text,**{"page number":1,"bounding box":box})


def _cell(row,col,span,box,kids):
    return {"row number":row,"column number":col,"row span":1,"column span":span,
            "page number":1,"bounding box":box,"kids":kids}


def _grid(merged=False):
    a=_kid("Alpha",[45,295,95,312]);b=_kid("Beta",[180,295,225,312])
    bottom=[_cell(2,1,2,[40,282,300,317],[b,a])] if merged else [
        _cell(2,1,1,[40,282,170,317],[a]),_cell(2,2,1,[170,282,300,317],[b])]
    return {"id":"pair","type":"table","page":1,"bbox":[40,282,300,344],
            "number of rows":2,"number of columns":2,"rows":[
            {"row number":1,"cells":[_cell(1,1,1,[40,317,170,344],[_kid("East",[45,325,95,342])]),
                _cell(1,2,1,[170,317,300,344],[_kid("West",[180,325,225,342])])]},
            {"row number":2,"cells":bottom}]}


def _outer(grid):
    child={**grid,"page number":1,"bounding box":grid["bbox"]}
    child.pop("bbox");child.pop("page")
    return {"id":"layout","type":"table","page":1,"bbox":[30,35,350,375],
            "number of columns":1,"number of rows":1,
            "rows":[{"row number":1,"cells":[_cell(1,1,1,[30,35,350,375],[child])]}]}


def test_reversed_adjacent_native_children_split_and_revalidate(tmp_path):
    pdf=tmp_path/"source.pdf";_print(pdf)
    original=_grid(merged=True)
    assert verify_native_grid(original,visible_words(pdf,1)) is None
    split=bind_native_source([original],pdf)[0]
    assert split["grid_verified"] is True and split["native_header_role_unverified"] is True
    assert split["rows"][1]["cells"][0]["kids"][0]["content"]=="Alpha"
    assert split["rows"][1]["cells"][1]["kids"][0]["content"]=="Beta"
    assert split["rows"][1]["cells"][0]["source_merged_cell"]["span"]==2
    same=bind_native_source([split],pdf)[0]
    assert same["grid_verified"] is True
    changed=tmp_path/"changed.pdf";_print(changed,"Gamma")
    failed=bind_native_source([split],changed)[0]
    assert failed["grid_verified"] is False and "native_grid_proof" not in failed


def test_ambiguous_or_genuine_merged_cells_are_not_split(tmp_path):
    pdf=tmp_path/"source.pdf";_print(pdf)
    original=_grid(merged=True)
    wrong=deepcopy(original)
    wrong["rows"][1]["cells"][0]["kids"][0]["bounding box"]=[155,295,190,312]
    assert propose_adjacent_native_cell_splits(wrong) is None
    wrong=deepcopy(original)
    wrong["rows"][1]["cells"][0]["kids"][1]["bounding box"]=[180,295,225,312]
    assert propose_adjacent_native_cell_splits(wrong) is None
    wrong=deepcopy(original)
    wrong["rows"][1]["cells"][0]["kids"][0]["content"]="Gamma"
    failed=bind_native_source([wrong],pdf)[0]
    assert failed["grid_verified"] is False and "native_grid_repair" not in failed
    genuine=deepcopy(original)
    genuine["rows"][1]["cells"][0]["kids"]=[_kid("Alpha Beta",[45,295,225,312])]
    assert propose_adjacent_native_cell_splits(genuine) is None


def test_nested_child_keeps_parent_locator_and_never_invents_headers(tmp_path):
    pdf=tmp_path/"source.pdf";_print(pdf)
    raw=_grid();raw.update(headers=["East","West"])
    outer=_outer(raw)
    out=bind_native_source([outer],pdf)
    assert len(out)==2 and out[0]["grid_verified"] is False
    table=out[1]
    assert table["grid_verified"] is True and table["native_header_role_unverified"]
    assert "headers" not in table and table["unverified_native_headers"]["headers"]==["East","West"]
    assert table["native_nested_table_parent"]=="layout"
    assert table["locator"]["outer_table_cell_path"]==["layout",1,1,0]
    assert len(bind_native_source(out,pdf))==2
    no_parent=bind_native_source([table],pdf)[0]
    assert no_parent["grid_verified"] is False
    changed=tmp_path/"changed.pdf";_print(changed,"Gamma")
    rerun=bind_native_source(out,changed)
    assert len(rerun)==2 and rerun[1]["grid_verified"] is False


def test_nested_overlap_and_inconsistent_container_are_not_projected(tmp_path):
    pdf=tmp_path/"source.pdf";_print(pdf)
    wrapper=_outer(_grid())
    another=deepcopy(wrapper);another["id"]="other"
    assert not [b for b in bind_native_source([wrapper,another],pdf) if b.get("native_nested_table_provenance")]
    overlap=deepcopy(wrapper)
    overlap["rows"][0]["cells"][0]["kids"].append(_kid("Other",[100,290,200,340]))
    assert not nested_native_candidates(overlap)
    outside=deepcopy(wrapper)
    outside["rows"][0]["cells"][0]["bounding box"]=[100,35,350,375]
    assert not nested_native_candidates(outside)
    malformed=deepcopy(wrapper);malformed["rows"][0]["cells"][0]["page number"]=2
    assert not nested_native_candidates(malformed)


def test_direct_list_item_cell_is_physical_not_generated_or_nested(tmp_path):
    pdf=tmp_path/"source.pdf";_print(pdf)
    grid=_grid()
    cell=grid["rows"][1]["cells"][1]
    item=_kid("Beta",[180,295,225,312],kind="list item")
    cell["kids"]=[{"type":"list","bounding box":[172,284,295,316],
                   "number of list items":1,"numbering style":"unordered","list items":[item]}]
    candidate=flatten_direct_native_cell_lists(grid)
    assert candidate and verify_native_grid(candidate,visible_words(pdf,1))
    assert candidate["rows"][1]["cells"][1]["kids"][0]["content"]=="Beta"
    nested=bind_native_source([_outer(grid)],pdf)[1]
    assert nested["grid_verified"] is True and nested["native_grid_list_repair"]["lists"][0]["items"]==1
    malformed=deepcopy(grid)
    malformed["rows"][1]["cells"][1]["kids"][0]["list items"][0]["kids"]=[_kid("other",[180,295,225,312])]
    assert flatten_direct_native_cell_lists(malformed) is None
