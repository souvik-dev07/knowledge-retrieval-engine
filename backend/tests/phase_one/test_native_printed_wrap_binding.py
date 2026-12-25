"""Conservative source proof for ODL omitting printed wrap hyphens."""
from hashlib import sha256
import pytest
from pypdf import PdfReader,PdfWriter
from phase1.publication.native_source_binding import bind_native_source, _wrap_equivalent_native
from phase1.publication.coverage import annotate_blocks
from tests.phase_one.synthetic_pdf_source import add_printed_text

def _make(tmp_path,rows,name="wraps.pdf"):
    p=tmp_path/name
    writer=PdfWriter();writer.add_blank_page(600,600);writer.write(p)
    add_printed_text(p,{1:rows})
    return p

def _native(text,box=(35,457,560,525),kind="paragraph"):
    return {"id":"body","type":kind,"page":1,"locator":["native",1],
            "content":text,"bbox":list(box)}

@pytest.mark.parametrize("raw,logical,expected",[
    ("The report describes cali-\nbrated instruments.", "The report describes calibrated instruments.",True),
    ("The report describes high-\nprecision cali-\nbration.", "The report describes high-precision calibration.",True),
    ("The report describes high-precision instruments.", "The report describes highprecision instruments.",False),
    ("The range was 20-\n30 units.", "The range was 2030 units.",False),
    ("The source names alpha-\n\nbeta.", "The source names alphabeta.",False),
    ("The report describes cali-\nbrated instruments.", "The report describes calibration instruments.",False),
])
def test_only_actual_printed_line_break_omission_is_equivalent(raw,logical,expected):
    assert _wrap_equivalent_native(raw,logical) is expected

def test_full_printed_source_region_binds_raw_bytes_and_replays(tmp_path):
    line="Every technician must verify the cali-"
    tail="bration of all installed equipment before starting the inspection."
    pdf=_make(tmp_path,[(line,40,510,11),(tail,40,493,11)])
    text="Every technician must verify the calibration of all installed equipment before starting the inspection."
    [b]=bind_native_source([_native(text)],pdf)
    proof=b["native_text_source_proof"]
    page=PdfReader(pdf).pages[0].extract_text()
    assert b["content"]==page[proof["start"]:proof["end"]]
    assert "cali-\n" in b["content"]
    assert b["native_text_alignment"]=="whole_source_span_with_printed_wrap"
    assert proof["kind"]=="recovered_positioned_page_text"
    assert proof["text_sha256"]==sha256(b["content"].encode()).hexdigest()
    annotate_blocks([b],{},"v",source_sha256=sha256(pdf.read_bytes()).hexdigest())
    assert b["status"]=="evidence"
    [again]=bind_native_source([b],pdf)
    assert again["native_text_source_proof"]==proof

def test_fragment_is_searchable_but_no_claim(tmp_path):
    pdf=_make(tmp_path,[("The technical department stores the cali-",40,510,11),
                        ("bration records and inspection certificates;",40,493,11)])
    native=_native("The technical department stores the calibration records and inspection certificates;",
                   kind="list item")
    [b]=bind_native_source([native],pdf)
    assert b["native_text_source_proof_status"]=="verified"
    assert b["proof_scope"]=="literal_only"
    assert b["native_recovery_origin"]=="original_positioned_words"

def test_repeated_region_and_wrong_box_do_not_become_source_proof(tmp_path):
    l="Each technician must verify the cali-"
    t="bration of installed equipment before beginning work."
    pdf=_make(tmp_path,[(l,40,510,11),(t,40,493,11),(l,40,410,11),(t,40,393,11)])
    q="Each technician must verify the calibration of installed equipment before beginning work."
    [dup]=bind_native_source([_native(q)],pdf)
    assert dup["proof_scope"]=="discovery_only"
    pdf2=_make(tmp_path,[(l,40,510,11),(t,40,493,11)],"single.pdf")
    [wrong]=bind_native_source([_native(q,box=(35,300,560,350))],pdf2)
    assert wrong["proof_scope"]=="discovery_only"

def test_geometry_cannot_import_an_adjacent_word_or_second_column(tmp_path):
    l="Every technician must verify the cali-"
    t="bration of equipment before work begins."
    pdf=_make(tmp_path,[(l,40,510,11),(t,40,493,11),("A different column",400,510,11)])
    q="Every technician must verify the calibration of equipment before work begins."
    [b]=bind_native_source([_native(q)],pdf)
    assert b["proof_scope"]=="discovery_only"

def test_independent_child_prose_recovers_source_not_inferred_table_row(tmp_path):
    from phase1.publication.native_source_binding import recover_native_cell_prose
    from phase1.repair.structure.source_words import visible_words
    l="Every technician must verify the cali-"
    t="bration of all installed equipment before starting the inspection."
    pdf=_make(tmp_path,[(l,40,510,11),(t,40,493,11)])
    text="Every technician must verify the calibration of all installed equipment before starting the inspection."
    box=[35,457,560,525]
    child={"type":"paragraph","content":text,"page number":1,"bounding box":box}
    cell={"row number":1,"column number":1,"page number":1,"bounding box":[20,440,580,540],"kids":[child]}
    table={"id":"wrapper","type":"table","page":1,"bbox":[20,440,580,540],
           "rows":[{"row number":1,"cells":[cell]}]}
    original=PdfReader(pdf).pages[0].extract_text()
    [b]=recover_native_cell_prose(table,visible_words(pdf,1),original)
    a,z=b["physical_page_text_offsets"]
    assert original[a:z]==b["content"] and "cali-\n" in b["content"]
    assert b["proof_scope"]=="claim"
    assert b["native_cell_prose_provenance"]=="independent_child_text_only"
    assert b["native_text_alignment"]=="whole_source_span_with_printed_wrap"
    child["bounding box"]=[35,400,560,450]
    assert recover_native_cell_prose(table,visible_words(pdf,1),original)==[]

def test_recovered_literal_fragment_can_be_indexed_but_never_answer_by_relationship(tmp_path):
    from phase3.contracts import Slice2QueryRequest
    from phase3.planner import decompose_query
    from phase3.semantic_candidates import grouped_source_packet
    from tests.phase_three.test_slice2_retrieval import _auth, _publish_pdf, _setup_env
    pdf=_make(tmp_path,[("A laboratory worker maintains the cali-",40,510,11),
                        ("bration records and inspection certificates;",40,493,11)])
    text="A laboratory worker maintains the calibration records and inspection certificates;"
    [block]=bind_native_source([_native(text,kind="list item")],pdf)
    source_sha=sha256(pdf.read_bytes()).hexdigest()
    annotate_blocks([block],{},"v",source_sha256=source_sha)
    assert block["status"]=="evidence" and block["proof_scope"]=="literal_only"
    pipe,_,_,_,_,retriever=_setup_env(tmp_path)
    _publish_pdf(pipe,tmp_path/"docs",workspace_id="ws_1",doc_id="lab",filename="lab.pdf",md=block["content"],blocks=[block])
    q="What records does the laboratory worker maintain?"
    result=retriever.execute(_auth("ws_1"),Slice2QueryRequest(query=q))
    assert result.evidence and not result.claim_evidence
    assert any("inspection certificates" in e.text for e in result.evidence)
    req=decompose_query(q).requirements[0]
    assert grouped_source_packet(req, result.evidence)==()
