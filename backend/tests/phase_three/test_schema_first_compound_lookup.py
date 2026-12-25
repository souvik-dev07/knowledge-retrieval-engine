"""Schema-first tests on independently printed/physically verified novel tables."""
from time import monotonic
import pytest
from pypdf import PdfReader, PdfWriter

from phase1.publication.native_source_binding import verify_native_grid
from phase1.repair.structure.source_words import visible_words
from phase3.planner import decompose_query
from phase3.slice4_retrieval import Slice4QueryRequest
from phase3.slice5_retrieval import Slice5Retriever
from phase3.synthesis_contracts import Slice5QueryRequest
from phase3.structured_binding import bind_structured_requirement
from tests.phase_one.synthetic_pdf_source import add_printed_text
from test_slice4_structured import _auth, _publish_pdf, _setup

HEADERS=("Workshop","Year","Mass (kg)","Stock (g)")
ROWS=(
    ("Linden","2020","15","210"),
    ("Linden","2021","19","230"),
    ("Alder","2020","22","250"),
    ("Alder","2021","24","270"),
)

def _pub(pipeline,tmp_path,doc_id,values,*,mutation=None):
    pdf=tmp_path/f"{doc_id}.pdf"
    writer=PdfWriter();writer.add_blank_page(700,400);writer.write(pdf)
    rows=[];placements=[]
    for ri,row in enumerate(values,1):
        cells=[]
        for ci,value in enumerate(row,1):
            x=40+(ci-1)*150;y=340-(ri-1)*30
            placements.append((value,x+3,y,10))
            cells.append({"row number":ri,"column number":ci,"row span":1,"column span":1,
                          "page number":1,"bounding box":[x,y-8,x+135,y+15],"kids":[{"content":value}]})
        rows.append({"row number":ri,"cells":cells})
    add_printed_text(pdf,{1:placements})
    raw=PdfReader(pdf).pages[0].extract_text()
    block={"id":"grid","type":"table","page":1,"status":"evidence",
           "bbox":[40,340-(len(rows)-1)*30-8,40+(len(values[0])-1)*150+135,355],
           "number of rows":len(rows),"number of columns":len(values[0]),
           "headers":list(values[0]),"rows":rows}
    proof=verify_native_grid(block,visible_words(pdf,1),raw)
    assert proof and proof["grid_verified"] is True
    block.update(proof)
    if mutation:mutation(block)
    return _publish_pdf(pipeline,tmp_path/"docs",workspace_id="ws_1",doc_id=doc_id,
                        md=raw,blocks=[block])

@pytest.mark.parametrize("entity,year,mass,stock",ROWS)
@pytest.mark.parametrize("template,metric,field,unit",[
    ("What is {metric} for {entity} in {year}?","Mass","Mass (kg)","kg"),
    ("For {entity} in {year}, what is the {metric}?","Mass","Mass (kg)","kg"),
    ("What is {metric} for {entity} during {year}?","Stock","Stock (g)","g"),
    ("What is {metric} for {entity} in Year {year}?","Stock","Stock (g)","g"),
    ("What is {metric} for Workshop {entity} in {year}?","Mass","Mass (kg)","kg"),
])
def test_20_new_compound_lookups_return_exact_cell_and_unit(tmp_path,entity,year,mass,stock,template,metric,field,unit):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,"inventory",(HEADERS,*ROWS))
        question=template.format(metric=metric,entity=entity,year=year)
        out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query=question))
        assert out.status=="answered", (question,out.coverage,out.plan)
        result=out.structured_results[0]
        assert result.rows==({field:mass if unit=="kg" else stock},)
        assert result.unit==unit
        assert result.execution_plan.unique_selection
        assert tuple((p.column,p.value) for p in result.execution_plan.predicates)==((1,entity),(2,year))
        assert result.row_citations[0].cell_coordinates==((ROWS.index((entity,year,mass,stock))+2,3 if unit=="kg" else 4,1),)
    finally:
        commits.close();kmap.close()

@pytest.mark.parametrize("question",[
    "What is Mass for Linden?",
    "What is Mass for Linden in 2022?",
    "What is Mass for Linden in 2020 outside?",
    "What is Mass for Linden in 2020 and 2021?",
    "What is Mass for Linden in 2020 g?",
    "What is Mass for Linden in 2020 not 2021?",
    "What is Mass for Linden in 2020 for Alder?",
    "What is Mass for Linden with 20 in 2020?",
])
def test_unbound_modifier_wrong_year_wrong_unit_and_ambiguity_abstain(tmp_path,question):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,"inventory",(HEADERS,*ROWS))
        out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query=question))
        assert out.status!="answered" and not out.structured_results and not out.citations, (question,out.coverage,out.structured_results)
    finally:
        commits.close();kmap.close()


def test_physical_cells_do_not_create_headers_or_authorize_guess(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        pointer=_pub(pipeline,tmp_path,"unknown_schema",(HEADERS,*ROWS),mutation=lambda block:block.pop("headers"))
        src=((pointer,kmap.get_snapshot_document("ws_1",pointer.document_id,pointer.source_version,
             pointer.published_version,digest=pointer.knowledge_map_digest)),)
        req=decompose_query("What is the Mass table entry for Linden in 2020?",preserve_structured_operands=True).requirements[0]
        assert bind_structured_requirement(req,src,commits,hard_scoped=True)==(None,"native_table_header_role_unverified")
        prose=decompose_query("What is the color of the gate?",preserve_structured_operands=True).requirements[0]
        assert bind_structured_requirement(prose,src,commits,hard_scoped=True)==(None,None)
    finally:
        commits.close();kmap.close()


def test_headerless_authorized_grid_cannot_be_ignored_to_create_unique_answer(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,"inventory",(HEADERS,*ROWS))
        _pub(pipeline,tmp_path,"uncategorized",(HEADERS,*ROWS),mutation=lambda b:b.pop("headers"))
        q="What is Mass for Linden in 2020?"
        out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query=q))
        assert out.status!="answered" and out.coverage[0].reason=="native_table_header_role_unverified"
        scoped=engine.execute(_auth("ws_1"),Slice4QueryRequest(query=q,document_ids=("inventory",)))
        assert scoped.status=="answered" and scoped.structured_results[0].rows==({"Mass (kg)":"15"},)
    finally:
        commits.close();kmap.close()

def test_unit_conflict_cannot_be_converted_or_invented(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,"inventory",(HEADERS,("Linden","2020","15 mg","210")))
        out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query="What is Mass for Linden in 2020?"))
        assert out.status!="answered" and not out.citations
        assert out.structured_results[0].reason=="incompatible_units"
    finally:
        commits.close();kmap.close()

def test_actual_numeric_source_and_explicit_unknown_source_keep_fence(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,"inventory",(HEADERS,*ROWS))
        _pub(pipeline,tmp_path,"2020",(HEADERS,("Linden","2021","17","430")))
        query="What is Mass for Linden in 2020?"
        out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query=query))
        # Existing actual uniquely named document takes precedence over loose
        # unquoted year interpretation; the other publication isn't consulted.
        assert out.plan.requirements[0].document_hints==("2020",)
        assert out.status=="answered" and out.structured_results[0].rows==({"Mass (kg)":"17"},)
        for query in ('What is Mass for Linden in "2030"?','What is Mass for Linden in 2030.pdf?',
                      'According to 2030, what is Mass for Linden?'):
            out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query=query))
            assert out.status!="answered" and not out.citations and not out.structured_results
            assert out.coverage[0].reason=="ambiguous_requirement"
    finally:
        commits.close();kmap.close()


def test_missing_header_can_be_ranked_but_not_used_for_proof(tmp_path):
    commits, kmap, _, _, _, _, pipeline, engine = _setup(tmp_path)
    try:
        _pub(pipeline, tmp_path, "incomplete_schema", (HEADERS, *ROWS), mutation=lambda b:b.pop("headers"))
        question = "In the table, what is the Mass for Linden in 2020?"
        r = engine.execute(_auth("ws_1"), Slice4QueryRequest(query=question))
        assert r.coverage[0].reason == "native_table_header_role_unverified"
        assert r.candidate_hits and {h.document_id for h in r.candidate_hits} == {"incomplete_schema"}
        assert not r.claim_evidence and not r.evidence and not r.citations
        assert not r.structured_results
        assert r.telemetry.retrieval_telemetry.hydrated_anchors == 0
        assert r.telemetry.retrieval_telemetry.effective_routes == {"req-1":"bm25"}
    finally:
        commits.close(); kmap.close()
