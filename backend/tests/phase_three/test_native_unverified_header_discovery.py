"""Physically recovered grid evidence is searchable, not authoritative schema."""
from phase3.slice4_retrieval import Slice4QueryRequest
from phase3.structured_contracts import StructuredPlan,ColumnPredicate
from phase3.structured_executor import execute_pdf_grid_plan
from test_global_verified_table_binding import _pub
from test_slice4_structured import _auth,_setup


def test_headerless_recovered_table_ranks_but_never_hydrates_claim(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        def unverified(block):
            block.pop("headers",None)
            block["native_header_role_unverified"]=True
        _pub(pipeline,tmp_path,"recovered",(("Item","Width"),("Bench","42")),mutation=unverified)
        result=engine.execute(_auth("ws_1"),Slice4QueryRequest(query="Bench 42",document_ids=("recovered",)))
        assert any(h.document_id=="recovered" for h in result.candidate_hits)
        assert not result.claim_evidence and not result.citations and not result.structured_results
        assert not any(ev.document_id=="recovered" for ev in result.evidence)
    finally:
        commits.close();kmap.close()


def test_unverified_header_marker_blocks_malicious_header_injection_and_keeps_verified_source(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        bad=_pub(pipeline,tmp_path,"recovered",(("Item","Width"),("Bench","42")),
                 mutation=lambda block:block.update(native_header_role_unverified=True))
        _pub(pipeline,tmp_path,"verified",(("Item","Width"),("Bench","53")))
        query="What is Width for Bench?"
        invalid=engine.execute(_auth("ws_1"),Slice4QueryRequest(query=query,document_ids=("recovered",)))
        assert invalid.status!="answered" and not invalid.citations
        assert invalid.coverage[0].reason=="native_table_header_role_unverified"
        # Direct structured execution cannot bypass the marker either.
        plan=StructuredPlan(plan_id="direct",source_kind="pdf_table",document_id="recovered",
              block_id="grid",operation="select",select_columns=(2,),unique_selection=True,
              predicates=(ColumnPredicate(column=1,op="eq",value="Bench"),))
        direct=execute_pdf_grid_plan(commits,bad,plan,requirement_id="r")
        assert direct.status=="unsupported" and direct.reason=="native_table_header_role_unverified"
        valid=engine.execute(_auth("ws_1"),Slice4QueryRequest(query=query,document_ids=("verified",)))
        assert valid.status=="answered" and valid.structured_results[0].rows==({"Width":"53"},)
    finally:
        commits.close();kmap.close()
