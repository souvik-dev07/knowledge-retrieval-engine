"""Explicit named source constraints bind against authorized committed metadata."""
from phase3.contracts import Slice3QueryRequest
from phase3.slice3_retrieval import Slice3Retriever
from tests.phase_three.test_slice3_retrieval import _build_env, _publish_pdf_with_dense, _unit_vec, _auth


def test_source_phrase_binds_exact_document_without_broad_fallback(tmp_path):
    commits, knowledge, lexical, dense, cache, pipeline, boundary = _build_env(tmp_path)
    try:
        for doc, filename, claim in (
            ("chosen", "ops-guide-12.pdf", "Cooling pumps run at 450 RPM."),
            ("decoy", "ops-guide-123.pdf", "Cooling pumps run at 900 RPM."),
        ):
            _publish_pdf_with_dense(pipeline, tmp_path/"docs", cache, workspace_id="ws_1",
                doc_id=doc, filename=filename, md=f"# Guide\n\n{claim}",
                blocks=[{"id":"h","type":"heading","level":1,"page":1,"content":"Guide","status":"evidence"},
                        {"id":"p","type":"paragraph","page":1,"content":claim,"status":"evidence"}],
                vectors_by_substring={},default_vec=_unit_vec(2))
        engine=Slice3Retriever(commits,knowledge,lexical,boundary)
        r=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="According to ops guide 12, quote Cooling pumps run at 450 RPM"))
        assert r.status=="answered"
        assert r.plan.requirements[0].document_hints == ("ops guide 12",)
        assert r.plan.original_query[r.plan.requirements[0].offset_start:r.plan.requirements[0].offset_end] == r.plan.requirements[0].text
        assert {c.document_id for c in r.citations} == {"chosen"}
        assert r.route_decisions[0].first_pass_document_ids == ("chosen",)
        assert not r.route_decisions[0].wider_pass_document_ids
        wrong=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="According to ops guide 12, quote Cooling pumps run at 900 RPM"))
        assert wrong.status=="insufficient_evidence"
        assert not wrong.citations and not wrong.telemetry.fallback_used
        assert all(h.document_id=="chosen" for h in wrong.candidate_hits)
        hard=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="According to ops guide 12, quote Cooling pumps run at 450 RPM",document_ids=("decoy",)))
        assert hard.status!="answered" and not hard.citations
        suffix=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="quote Cooling pumps run at 450 RPM according to ops guide 12"))
        assert suffix.status=="answered" and {c.document_id for c in suffix.citations}=={"chosen"}
        _publish_pdf_with_dense(pipeline,tmp_path/"docs",cache,workspace_id="ws_1",
            doc_id="ambiguous",filename="ops_guide_12.pdf",md="# Guide\n\nCooling pumps run at 450 RPM.",
            blocks=[{"id":"h","type":"heading","level":1,"page":1,"content":"Guide","status":"evidence"},
                    {"id":"p","type":"paragraph","page":1,"content":"Cooling pumps run at 450 RPM.","status":"evidence"}],
            vectors_by_substring={},default_vec=_unit_vec(2))
        ambiguous=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="According to ops guide 12, quote Cooling pumps run at 450 RPM"))
        assert ambiguous.status!="answered" and not ambiguous.citations and not ambiguous.candidate_hits
        assert ambiguous.coverage[0].status=="ambiguous"
    finally:
        dense.close(); commits.close(); knowledge.close()


def test_explicit_numbered_section_filters_before_top_k_and_never_widens(tmp_path):
    from hashlib import sha256
    from phase2.pipeline.plain_text import prepare_plain_text_document_dir
    commits, knowledge, lexical, dense, cache, pipeline, boundary = _build_env(tmp_path)
    raw=b"Manual\n\n1.  Setup\n\nController setup.\n\n1.1.  Current timeout\n\nTimeout is 30 seconds.\n\n1.2.  Legacy timeout\n\nTimeout is 90 seconds.\n"
    try:
        doc=prepare_plain_text_document_dir(tmp_path/"docs"/"service_guide",document_id="service_guide",
            filename="service_guide.txt",raw_bytes=raw,source_version=sha256(raw).hexdigest(),published_version="pv-test")
        ptr=pipeline.publish_document(doc,workspace_id="ws_1",allow_degraded_lexical=True).commit_pointer
        assert ptr
        dm=knowledge.get_snapshot_document(ptr.workspace_id,ptr.document_id,ptr.source_version,ptr.published_version,
                                          digest=ptr.knowledge_map_digest)
        assert any(section.title=="1.1.  Current timeout" for section in dm.sections)
        engine=Slice3Retriever(commits,knowledge,lexical,boundary)
        r=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="According to service guide section 1.1, quote Timeout is 30 seconds"))
        assert r.status=="answered" and r.citations and r.citations[0].line_start==9
        suffix=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="quote Timeout is 30 seconds in service guide section 1.1"))
        assert suffix.status=="answered" and suffix.citations[0].line_start==9
        wrong=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="According to service guide section 1.1, quote Timeout is 90 seconds"))
        assert wrong.status!="answered" and not wrong.citations and not wrong.telemetry.fallback_used
        assert all("1.2." not in " ".join(e.section_path) for e in wrong.evidence)
        missing=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="According to service guide section 9.9, quote Timeout is 30 seconds"))
        assert missing.status!="answered" and not missing.candidate_hits
    finally:
        dense.close();commits.close();knowledge.close()


def test_dense_section_scope_uses_real_index_filter_with_synthetic_test_vectors(tmp_path):
    from phase3.embedding_seam import SavedVectorQueryEmbedder
    commits, knowledge, lexical, dense, cache, pipeline, boundary = _build_env(tmp_path)
    query="According to service guide section 1.1, quote Timeout is 30 seconds"
    try:
        _publish_pdf_with_dense(pipeline,tmp_path/"docs",cache,workspace_id="ws_1",doc_id="service_guide",
            filename="service_guide.pdf",md="# Manual\n\n## 1.1. Current timeout\n\nTimeout is 30 seconds.\n\n## 1.2. Legacy timeout\n\nTimeout is 90 seconds.",
            blocks=[
              {"id":"h","type":"heading","level":1,"page":1,"content":"Manual","status":"evidence"},
              {"id":"h1","type":"heading","level":2,"page":1,"content":"1.1. Current timeout","status":"evidence"},
              {"id":"b1","type":"paragraph","page":1,"content":"Timeout is 30 seconds.","status":"evidence"},
              {"id":"h2","type":"heading","level":2,"page":2,"content":"1.2. Legacy timeout","status":"evidence"},
              {"id":"b2","type":"paragraph","page":2,"content":"Timeout is 90 seconds.","status":"evidence"}],
            vectors_by_substring={"90 seconds":_unit_vec(3),"30 seconds":_unit_vec(7)},default_vec=_unit_vec(7))
        engine=Slice3Retriever(commits,knowledge,lexical,boundary,dense=dense,
                               embedder=SavedVectorQueryEmbedder({query:_unit_vec(3)}))
        result=engine.execute(_auth("ws_1"),Slice3QueryRequest(query=query,route="dense"))
        assert result.status=="answered"
        assert result.route_decisions[0].dense_searched
        assert result.citations[0].page==1
        assert all("1.2." not in " ".join(e.section_path) for e in result.evidence)
    finally:
        dense.close();commits.close();knowledge.close()

def test_metadata_filename_fragment_matches_whole_token_sequence_and_keeps_ambiguity():
    from types import SimpleNamespace
    from phase3.named_source import source_name_matches
    p=lambda name: SimpleNamespace(document_id=name)
    d=lambda name: SimpleNamespace(filename=name,sections=())
    a=(p("qa"),d("2026_cooling_report_final.pdf"))
    b=(p("qb"),d("2025_cooling_report_draft.pdf"))
    c=(p("qc"),d("overcooling_report_final.pdf"))
    assert source_name_matches("cooling report",(a,b,c))==(a,b)
    assert source_name_matches("cooling report final",(a,c))==(a,)
    assert source_name_matches("cooling",(a,b,c))==()

def test_cover_publication_identifier_alias_is_exact_and_position_bound():
    from types import SimpleNamespace
    from phase3.named_source import source_name_matches
    def doc(title,page):
        return SimpleNamespace(filename="document.pdf",sections=(SimpleNamespace(
            title=title,page_refs=(page,),level=3,parent_id="parent"),))
    p=SimpleNamespace(document_id="a")
    q=SimpleNamespace(document_id="b")
    a=(p,doc("ACME Technical Bulletin 17-4 Field operations",2))
    b=(q,doc("ACME Technical Bulletin 17-4 Field operations",5))
    assert source_name_matches("ACME TB 17-4",(a,b))==(a,)
    assert source_name_matches("ACME Technical Bulletin 17-4",(a,b))==(a,)
    assert source_name_matches("ACME TB 17-5",(a,b))==()
    assert source_name_matches("ACME TB 17-4",(a,(q,a[1])))==(a,(q,a[1]))

def test_figure_description_uses_only_verified_caption_and_named_source(tmp_path):
    commits,knowledge,lexical,dense,cache,pipeline,boundary=_build_env(tmp_path)
    try:
        for did,filename,caption in [
              ("a","thermal_analysis_final.pdf","Figure 2: Coolant circulation through the primary loop."),
              ("b","electrical_analysis_final.pdf","Figure 2: Wiring topology for the backup circuit.")]:
            _publish_pdf_with_dense(pipeline,tmp_path/"docs",cache,workspace_id="ws_1",
                doc_id=did,filename=filename,md="# Report\n\n"+caption+"\n",
                blocks=[{"id":"h","type":"heading","level":1,"page":1,"status":"evidence","content":"Report"},
                        {"id":"cap","type":"caption","page":1,"status":"evidence","content":caption}],
                vectors_by_substring={},default_vec=_unit_vec(2))
        engine=Slice3Retriever(commits,knowledge,lexical,boundary)
        good=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="What does Figure 2 in the thermal analysis paper illustrate?"))
        assert good.status=="answered" and good.citations and {c.document_id for c in good.citations}=={"a"}
        wrong=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="What does Figure 9 in the thermal analysis paper illustrate?"))
        assert wrong.status!="answered" and not wrong.citations
        missing=engine.execute(_auth("ws_1"),Slice3QueryRequest(query="What does Figure 2 in the corrosion analysis paper illustrate?"))
        assert missing.status!="answered" and not missing.citations
    finally:
        dense.close();commits.close();knowledge.close()
