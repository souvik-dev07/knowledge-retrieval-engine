"""V25A: complete authorized exact grid selection, without inferred relations."""
from time import monotonic

import pytest
from pypdf import PdfReader, PdfWriter

from phase1.publication.native_source_binding import verify_native_grid
from phase1.repair.structure.source_words import visible_words
from phase3.planner import decompose_query
from phase3.slice4_retrieval import Slice4QueryRequest
from phase3.slice5_retrieval import Slice5Retriever
from phase3.synthesis_contracts import Slice5QueryRequest
from phase3.structured_citations import selected_pdf_citations
from phase3.structured_binding import bind_structured_requirement
from phase3.structured_executor import StructuredBudget
from tests.phase_one.synthetic_pdf_source import add_printed_text
from test_slice4_structured import _auth,_publish_pdf,_setup


def _native_grid(tmp_path,doc_id,values):
    """Print each cell independently in a real PDF and prove its physical grid."""
    pdf=tmp_path/f'{doc_id}.pdf'
    writer=PdfWriter();writer.add_blank_page(400,400);writer.write(pdf)
    rows=[];placements=[]
    for ri,row in enumerate(values,1):
        cells=[]
        for ci,text in enumerate(row,1):
            x=40+(ci-1)*130;y=340-(ri-1)*30
            placements.append((text,x+3,y,10))
            cells.append({'row number':ri,'column number':ci,'row span':1,'column span':1,
                          'page number':1,'bounding box':[x,y-8,x+120,y+15],'kids':[{'content':text}]})
        rows.append({'row number':ri,'cells':cells})
    add_printed_text(pdf,{1:placements})
    raw=PdfReader(pdf).pages[0].extract_text()
    block={'id':'grid','type':'table','page':1,'status':'evidence','bbox':[40,340-(len(rows)-1)*30-8,290,355],
           'number of rows':len(rows),'number of columns':2,'headers':list(values[0]),'rows':rows}
    verified=verify_native_grid(block,visible_words(pdf,1),raw)
    assert verified and verified['grid_verified'] is True
    return {**block,**verified},raw


def _pub(pipeline,tmp_path,doc_id,values,*,workspace='ws_1',mutation=None):
    block,raw=_native_grid(tmp_path,doc_id,values)
    if mutation:
        mutation(block)
    return _publish_pdf(pipeline,tmp_path/'docs',workspace_id=workspace,doc_id=doc_id,
                       md=raw,blocks=[block])


def test_exact_global_unique_row_ignores_foreign_and_fences_all_authorized_candidates(tmp_path):
    commits,kmap,lex,_,provider,boundary,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,'workshop',(('Item','Width'),('Bench','42'),('Chair','18')))
        _pub(pipeline,tmp_path,'storeroom',(('Item','Width'),('Desk','99'),('Stool','19')))
        _pub(pipeline,tmp_path,'foreign',(('Item','Width'),('Bench','777')),workspace='ws_foreign')
        result=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Width for Bench?'))
        assert result.status=='answered' and result.structured_results[0].rows==({'Width':'42'},)
        assert result.structured_results[0].document_id=='workshop'
        refs=selected_pdf_citations(commits,result._delivery_pointers,result.structured_results,monotonic()+5)
        citation=refs[result.plan.requirements[0].id][0]
        assert citation.cell_coordinates==((2,1,1),(2,2,1)) and citation.document_id=='workshop'
        assert {p.document_id for p in result._delivery_pointers}=={'workshop','storeroom'}
        full=Slice5Retriever(commits,kmap,lex,boundary,dataset_provider=provider).execute(
            _auth('ws_1'),Slice5QueryRequest(query='What is Width for Bench?'))
        assert full.status=='answered' and '42' in full.rendered_answer
        assert full.citations and all(c.document_id=='workshop' for c in full.citations)
        assert full.citations[0].cell_coordinates==((2,1,1),(2,2,1))
        # Header labels aren't data records; the foreign or other row cannot be substituted.
        for question in ('What is Width for Item?','What is Width for Wardrobe?','What is 2 for Bench?'):
            missing=engine.execute(_auth('ws_1'),Slice4QueryRequest(query=question))
            assert missing.status!='answered' and not missing.citations, (question,missing.claim_evidence)
    finally:
        commits.close();kmap.close()


@pytest.mark.parametrize('equal',[False,True])
def test_global_conflicting_or_identical_multiple_records_abstain_but_hard_scope_works(tmp_path,equal):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,'workshop',(('Item','Width'),('Bench','42')))
        _pub(pipeline,tmp_path,'storeroom',(('Item','Width'),('Bench','42' if equal else '88')))
        result=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Width for Bench?'))
        assert result.status!='answered' and not result.citations and not result.structured_results
        assert result.coverage[0].reason=='ambiguous_structured_table_or_row'
        scoped=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Width for Bench?',document_ids=('workshop',)))
        assert scoped.status=='answered' and scoped.structured_results[0].rows==({'Width':'42'},)
        assert {p.document_id for p in scoped._delivery_pointers}=={'workshop'}
    finally:
        commits.close();kmap.close()


@pytest.mark.parametrize('mutation,reason',[
    ('unverified','table_grid_unverified'),('merged','unverified_table_cell_text'),
    ('incomplete','incomplete_table_grid'),('header_mismatch','native_table_header_source_unverified'),
    ('null','selected_table_value_null')])
def test_matching_unverified_incomplete_native_grid_or_null_abstains(tmp_path,mutation,reason):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        def alter(block):
            if mutation=='unverified':block['grid_verified']=False
            if mutation=='merged':block['rows'][1]['cells'][1]['colspan']=2
            if mutation=='incomplete':block['grid_complete']=False
            if mutation=='header_mismatch':block['headers']=['Item','Width']
        headers=('Item','Height') if mutation=='header_mismatch' else ('Item','Width')
        value='-' if mutation=='null' else '42'
        _pub(pipeline,tmp_path,'workshop',(headers,('Bench',value)),mutation=alter)
        result=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Width for Bench?'))
        assert result.status!='answered' and not result.citations and not result.structured_results
        assert result.coverage[0].reason==reason
    finally:
        commits.close();kmap.close()


def test_bounded_scan_never_returns_first_match_if_other_authorized_table_unscanned(tmp_path):
    commits,kmap,_,_,_,_,pipeline,_engine=_setup(tmp_path)
    try:
        a=_pub(pipeline,tmp_path,'workshop',(('Item','Width'),('Bench','42')))
        b=_pub(pipeline,tmp_path,'storeroom',(('Item','Width'),('Stool','24')))
        sources=tuple((p,kmap.get_snapshot_document('ws_1',p.document_id,p.source_version,p.published_version,
                      digest=p.knowledge_map_digest)) for p in (a,b))
        req=decompose_query('What is Width for Bench?',preserve_structured_operands=True).requirements[0]
        deps=set()
        plan,reason=bind_structured_requirement(req,sources,commits,hard_scoped=False,
                budget=StructuredBudget(deadline=monotonic()+5,rows_left=2),dependencies=deps)
        assert plan is None and reason=='structured_lookup_scan_budget_exceeded'
        assert deps=={'workshop','storeroom'}
    finally:
        commits.close();kmap.close()


def test_matching_unverified_second_table_cannot_be_skipped_for_first_valid_match(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,'workshop',(('Item','Width'),('Bench','42')))
        _pub(pipeline,tmp_path,'storeroom',(('Item','Width'),('Bench','88')),
             mutation=lambda b:b.update(grid_verified=False))
        out=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Width for Bench?'))
        assert out.status!='answered' and out.coverage[0].reason=='table_grid_unverified' and not out.citations
    finally:
        commits.close();kmap.close()


def test_duplicate_record_in_one_table_and_numeric_nonliteral_selector_do_not_bind(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,'workshop',(('Item','Width'),('Bench','42'),('Bench','43'),('1','24')))
        duplicate=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Width for Bench?'))
        assert duplicate.status!='answered' and duplicate.coverage[0].reason=='ambiguous_structured_table_or_row'
        nonliteral=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Width for 001?',document_ids=('workshop',)))
        assert nonliteral.status!='answered' and not nonliteral.structured_results
    finally:
        commits.close();kmap.close()
