"""Independent original-PDF recovery, never reconstruction of unproved ODL wording."""
from hashlib import sha256
from pathlib import Path

from pypdf import PdfReader, PdfWriter

from phase1.publication.coverage import annotate_blocks, classify_block
from phase1.publication.native_source_binding import bind_native_source
from phase1.repair.structure.source_words import visible_words
from tests.phase_one.synthetic_pdf_source import add_printed_text, source_box


def _pdf(tmp_path: Path, placements):
    pdf=tmp_path/"physical-only.pdf"
    writer=PdfWriter()
    writer.add_blank_page(600,600)
    writer.write(pdf)
    add_printed_text(pdf,{1:placements})
    return pdf


def _native(id,text,box):
    return {"id":id,"page":1,"locator":[id],"type":"paragraph","bbox":box,"content":text}


def test_quarantined_misordered_native_recovers_only_actual_unique_positioned_prose(tmp_path):
    actual="The separate laboratory stores calibrated measuring instruments for weekly inspection."
    pdf=_pdf(tmp_path,[(actual,40,500,11)])
    box=source_box(pdf,1,actual)
    originals=[_native("bad","An invented laboratory statement absent from the original source.",box)]
    old,new=bind_native_source(originals,pdf)
    assert old["proof_scope"]=="discovery_only" and old["content"]==originals[0]["content"]
    assert new["native_recovery_origin"]=="original_positioned_words" and new["content"]==actual
    assert new["id"]!="bad" and new["quarantined_native_id"]=="bad"
    assert new["proof_scope"]=="claim"
    proof=new["native_text_source_proof"]
    assert proof["kind"]=="recovered_positioned_page_text"
    page=PdfReader(pdf).pages[0].extract_text()
    assert page[proof["start"]:proof["end"]]==actual
    sha=sha256(pdf.read_bytes()).hexdigest()
    annotate_blocks([old,new],{},"v",source_sha256=sha)
    assert old["status"]=="unresolved" and new["status"]=="evidence"
    # Rebinding the same saved publication cannot duplicate the recovery.
    rebound=bind_native_source([old,new],pdf)
    assert [b["id"] for b in rebound]==[old["id"],new["id"]]
    assert rebound[1]["native_text_source_proof"]["kind"]=="recovered_positioned_page_text"
    # An independently admitted occurrence takes precedence: no duplicate
    # proof from another native element pointing at that same source region.
    verified=_native("true",actual,box)
    blocks=bind_native_source([verified,originals[0]],pdf)
    assert len(blocks)==2 and blocks[0]["content"]==actual
    assert blocks[1]["proof_scope"]=="discovery_only"


def test_two_columns_and_differently_spaced_duplicate_glyphs_are_not_guessed(tmp_path):
    left="The eastern records describe a separate study."
    right="The western records contain another passage."
    pdf=_pdf(tmp_path,[(left,25,500,10),(right,325,500,10),
                       ("Repeated mixed label",40,450,10),("Repeated  mixed label",40,400,10)])
    _,height,words=visible_words(pdf,1)
    selected=[w for w in words if 450<height-w.y<530]
    box=[min(w.x for w in selected),height-max(w.y+w.height for w in selected),
         max(w.right for w in selected),height-min(w.y for w in selected)]
    crossing=_native("columns","Unbound mixed column text.",box)
    # Explicit first occurrence geometry does not choose an arbitrary raw
    # page offset when otherwise identical glyph text differs in whitespace.
    duplicate=_native("ambiguous","Repeated mixed label",source_box_at_height(pdf,1,"Repeated mixed label",450))
    out=bind_native_source([crossing,duplicate],pdf)
    assert len(out)==2
    assert all(b["proof_scope"]=="discovery_only" for b in out)


def source_box_at_height(pdf,page,text,baseline):
    _,height,words=visible_words(pdf,page)
    selected=[w for w in words if abs((height-w.y-w.height/2)-baseline)<12]
    assert "".join(w.text for w in sorted(selected,key=lambda w:w.x))=="".join(text.split())
    return [min(w.x for w in selected),height-max(w.y+w.height for w in selected),
            max(w.right for w in selected),height-min(w.y for w in selected)]


def test_short_physically_recovered_fragment_is_literal_only_not_a_claim(tmp_path):
    fragment="Additional authorization is restricted except when"
    pdf=_pdf(tmp_path,[(fragment,40,500,11)])
    blocks=bind_native_source([_native("bad","Invented assertion not in source.",source_box(pdf,1,fragment))],pdf)
    assert len(blocks)==2 and blocks[0]["proof_scope"]=="discovery_only"
    assert blocks[1]["content"]==fragment and blocks[1]["proof_scope"]=="literal_only"
    assert classify_block(blocks[1],{},"v",source_sha256=sha256(pdf.read_bytes()).hexdigest())[0]=="evidence"
    from phase3.contracts import Slice2QueryRequest
    from tests.phase_three.test_slice2_retrieval import _setup_env,_publish_pdf,_auth
    annotate_blocks(blocks,{},"v",source_sha256=sha256(pdf.read_bytes()).hexdigest())
    pipeline,_,_,_,_,retriever=_setup_env(tmp_path)
    _publish_pdf(pipeline,tmp_path/"docs",workspace_id="ws_1",doc_id="fragment",
                 filename="fragment.pdf",md=fragment,blocks=blocks)
    result=retriever.execute(_auth("ws_1"),Slice2QueryRequest(query="What authorization is restricted?"))
    assert result.evidence and not result.claim_evidence
    quoted=retriever.execute(_auth("ws_1"),Slice2QueryRequest(query="Quote the passage authorization is restricted"))
    assert quoted.claim_evidence and quoted.claim_evidence[0].text==fragment
    assert quoted.claim_evidence[0].passages[0].proof_scope=="literal_only"


def test_unverified_typed_region_cannot_be_flattened_by_prose_recovery(tmp_path):
    text="The independent laboratory stores calibrated instruments for weekly inspection."
    pdf=_pdf(tmp_path,[(text,40,500,11)])
    box=source_box(pdf,1,text)
    uncertain_table={"id":"grid","type":"table","page":1,"bbox":box,"grid_verified":False,
                     "structural_unresolved_reason":"native_grid_source_unverified"}
    bad=_native("bad","Unbound alternative native statement.",box)
    blocks=bind_native_source([uncertain_table,bad],pdf)
    assert len(blocks)==2 and blocks[-1]["proof_scope"]=="discovery_only"

