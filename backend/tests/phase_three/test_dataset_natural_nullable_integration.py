"""Real committed CSV metadata, no fabricated schemas or provider calls."""
from phase3.slice4_retrieval import Slice4QueryRequest
from test_slice4_structured import _auth,_publish_csv,_setup


def test_empty_numeric_csv_cells_do_not_choose_another_dataset(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        ptr=_publish_csv(pipeline,tmp_path,workspace_id="ws_1",doc_id="storage_alpha",
            csv_text="Batch,Load,Label,Year\nAA,10,Blue,2024\nBB,,Blue,2024\nCC,30,Green,2023\nDD,5,West from East,2024\n")
        _publish_csv(pipeline,tmp_path,workspace_id="ws_1",doc_id="storage_beta",
            csv_text="Batch,Load,Label,Year\nAA,100,Blue,2024\nBB,30,Green,2023\n")
        doc=kmap.get_snapshot_document(ptr.workspace_id,ptr.document_id,ptr.source_version,
                                      ptr.published_version,digest=ptr.knowledge_map_digest)
        profile=next(col for col in doc.sheets[0].columns if col.name=="Load")
        assert "integer" in profile.types and "string" in profile.types
        out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query="What is total load where label is Blue?"))
        assert out.status!="answered" and not out.structured_results and not out.citations
        assert "ambiguous" in out.coverage[0].reason
        out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query="What is total load where label is Blue from storage alpha?"))
        assert out.status=="answered",out.coverage
        assert out.structured_results[0].scalar_value=="10"
        assert out.structured_results[0].null_count==1
        out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query='What is total load where label is "West from East" from storage alpha?'))
        assert out.status=="answered",out.coverage
        assert out.structured_results[0].scalar_value=="5"
    finally:
        commits.close();kmap.close()


def test_broad_aggregate_cannot_ignore_complete_role_but_nonnumeric_target(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _publish_csv(pipeline,tmp_path,workspace_id="ws_1",doc_id="storage_alpha",
            csv_text="Load,Label\n9,Blue\n12,Blue\n")
        _publish_csv(pipeline,tmp_path,workspace_id="ws_1",doc_id="storage_beta",
            csv_text="Load,Label\nNone,Blue\nUnknown,Blue\n")
        out=engine.execute(_auth("ws_1"),Slice4QueryRequest(query="Total load for label Blue"))
        assert out.status!="answered" and not out.citations
        assert "ambiguous" in out.coverage[0].reason
    finally:
        commits.close();kmap.close()
