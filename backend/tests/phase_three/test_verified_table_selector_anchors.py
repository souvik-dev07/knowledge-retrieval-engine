"""V25C generic exact query anchors, no answer-guided choice or invented schema."""
from time import monotonic
import pytest

from phase3.planner import decompose_query
from phase3.slice4_retrieval import Slice4QueryRequest
from phase3.structured_binding import bind_structured_requirement
from phase3.structured_executor import StructuredBudget
from phase3.structured_selector_anchors import SelectorRequest
from test_global_verified_table_binding import _pub
from test_slice4_structured import _auth,_publish_pdf,_setup


@pytest.mark.parametrize('question',[
    'What is the Width of Bench?', 'For Bench, what is Width?',
    'What Width does Bench have?', 'What is Width with Bench?',
    'What is the Width for the Bench?', 'What is Width of Item Bench?',
])
def test_exact_alternate_order_field_record_anchors_select_one_physical_cell(tmp_path,question):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,'workshop',(('Item','Width'),('Bench','42')))
        _pub(pipeline,tmp_path,'warehouse',(('Item','Width'),('Stool','88')))
        _pub(pipeline,tmp_path,'foreign',(('Item','Width'),('Bench','999')),workspace='ws_foreign')
        out=engine.execute(_auth('ws_1'),Slice4QueryRequest(query=question))
        assert out.status=='answered' and out.structured_results[0].rows==({'Width':'42'},), (question,out.coverage)
        assert out.structured_results[0].row_citations[0].cell_coordinates==((2,2,1),)
        assert out.structured_results[0].document_id=='workshop'
        assert {p.document_id for p in out._delivery_pointers}=={'workshop','warehouse'}
    finally:
        commits.close();kmap.close()


@pytest.mark.parametrize('question',[
    'What is Width of Bench under outdoor conditions?', 'What is maximum Width of Bench?',
    'What Width does Bench not have?', 'Which Width is larger for Bench than Stool?',
    'What is Width of 1?', 'What is Width of A?', 'What is Width of Item?',
    'What is breadth of Bench?', 'What is 2 of Bench?',
])
def test_extra_unbound_modifier_aggregate_negation_and_unanchored_numeric_label_never_make_cell_answer(tmp_path,question):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,'workshop',(('Item','Width'),('Bench','42'),('Stool','88'),('1','17'),('A','24')))
        out=engine.execute(_auth('ws_1'),Slice4QueryRequest(query=question))
        assert out.status!='answered' and not out.structured_results and not out.citations, (question,out.coverage)
    finally:
        commits.close();kmap.close()


@pytest.mark.parametrize('label,value',[('1','17'),('A','24')])
def test_short_record_requires_explicit_same_row_key_header(tmp_path,label,value):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        _pub(pipeline,tmp_path,'workshop',(('Item','Width'),('1','17'),('A','24')))
        out=engine.execute(_auth('ws_1'),Slice4QueryRequest(query=f'What is Width of Item {label}?'))
        assert out.status=='answered' and out.structured_results[0].rows==({'Width':value},), (out.coverage,out.structured_results)
    finally:
        commits.close();kmap.close()


@pytest.mark.parametrize('mutation,expected',[
    (None,'ambiguous_structured_table_or_row'),('unverified','table_grid_unverified'),
    ('incomplete','incomplete_table_grid'),('merged','unverified_table_cell_text')])
def test_alternate_selector_must_be_unique_across_all_authorized_matching_grids(tmp_path,mutation,expected):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        def alter(b):
            if mutation=='unverified':b['grid_verified']=False
            if mutation=='incomplete':b['grid_complete']=False
            if mutation=='merged':b['rows'][1]['cells'][1]['colspan']=2
        _pub(pipeline,tmp_path,'workshop',(('Item','Width'),('Bench','42')))
        _pub(pipeline,tmp_path,'warehouse',(('Item','Width'),('Bench','88')),mutation=alter)
        out=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Width of Bench?'))
        assert out.status!='answered' and not out.citations and out.coverage[0].reason==expected
        scoped=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Width of Bench?',document_ids=('workshop',)))
        assert scoped.status=='answered' and scoped.structured_results[0].rows==({'Width':'42'},)
    finally:
        commits.close();kmap.close()


def test_general_selector_requires_complete_scan_and_does_not_hijack_header_only_prose(tmp_path):
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        a=_pub(pipeline,tmp_path,'workshop',(('Item','Width'),('Bench','42')))
        b=_pub(pipeline,tmp_path,'warehouse',(('Item','Width'),('Stool','88')))
        src=tuple((p,kmap.get_snapshot_document('ws_1',p.document_id,p.source_version,p.published_version,
                  digest=p.knowledge_map_digest)) for p in (a,b))
        req=decompose_query('What is Width of Bench?',preserve_structured_operands=True).requirements[0]
        plan,why=bind_structured_requirement(req,src,commits,hard_scoped=False,
                   budget=StructuredBudget(deadline=monotonic()+5,rows_left=2))
        assert plan is None and why=='structured_lookup_scan_budget_exceeded'
        unrelated=decompose_query('What is Width of the access passage?',preserve_structured_operands=True).requirements[0]
        assert bind_structured_requirement(unrelated,src,commits,hard_scoped=False)==(None,None)
    finally:
        commits.close();kmap.close()


def test_group_leaf_explicit_aliases_select_only_complete_field_anchor(tmp_path):
    # The existing independently verified positioned group/leaf header schema
    # is consumed, never reconstructed by this query selector.
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        blocks=[{'id':'grid','type':'table','page':1,'status':'evidence','grid_verified':True,
                 'table_provenance':'source_positions','headers':['Device','Size Length','Size Width'],
                 'header_rows':[[{'text':'Device','rowspan':2},{'text':'Size','colspan':2}],
                                [{'text':'Length'},{'text':'Width'}]],
                 'rows':[[{'text':'Bench'},{'text':'42'},{'text':'15'}]]}]
        _publish_pdf(pipeline,tmp_path/'docs',workspace_id='ws_1',doc_id='dimensions',md='Verified dimensions',blocks=blocks)
        exact=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Size Length of Bench?'))
        assert exact.status=='answered' and exact.structured_results[0].rows==({'Size Length':'42'},)
        separate=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Length of Bench in Size?'))
        assert separate.status=='answered' and separate.structured_results[0].rows==({'Size Length':'42'},)
        ambiguous=engine.execute(_auth('ws_1'),Slice4QueryRequest(query='What is Size of Bench?'))
        assert ambiguous.status!='answered' and not ambiguous.citations
    finally:
        commits.close();kmap.close()


def test_existing_interval_uncertainty_proof_contracts_not_flattened_into_cell_selector():
    for question in ('In the Annual Fee Table, for quantity ordered at least 100 but less than 200, what is the Retail fee?',
                     'What is the response score and uncertainty with no filter?'):
        req=decompose_query(question,preserve_structured_operands=True).requirements[0]
        assert SelectorRequest.from_requirement(req) is None


def test_lexical_typed_row_fallback_never_promotes_header_or_null_to_answer():
    from phase3.support_tables import table_row_fact
    from tests.phase_three.test_semantic_candidate_selection import passage
    from phase3.contracts import EvidencePassage
    text='Headers: [{"text":"Item"},{"text":"Width"}]\nRow 1: [{"text":"Item"},{"text":"Width"}]'
    p=passage(text,'grid')
    p=p.model_copy(update={'grid_verified':True,'citation':p.citation.model_copy(update={'row_index':1})})
    assert table_row_fact(decompose_query('What is Width with Item?').requirements[0],p) is None
    for value in ('-','N/A','none'):
        body=f'Headers: ["Item","Width"]\nRow 2: [{{"text":"Bench"}},{{"text":"{value}"}}]'
        p2=p.model_copy(update={'text':body,'citation':p.citation.model_copy(update={'row_index':2})})
        assert table_row_fact(decompose_query('What is Width for Bench?').requirements[0],p2) is None


def test_exact_raw_pdf_row_key_selection_is_not_numeric_coercion_or_generic_mixed_predicate(tmp_path):
    from phase3.structured_contracts import StructuredPlan,ColumnPredicate
    from phase3.structured_executor import execute_pdf_grid_plan
    commits,kmap,_,_,_,_,pipeline,engine=_setup(tmp_path)
    try:
        pointer=_pub(pipeline,tmp_path,'workshop',(('Item','Width'),('001','42'),('1','88'),('A','24')))
        for key,value in (('001','42'),('1','88'),('A','24')):
            out=engine.execute(_auth('ws_1'),Slice4QueryRequest(query=f'What is Width of Item {key}?'))
            assert out.status=='answered' and out.structured_results[0].rows==({'Width':value},)
        # The same source grid's generic mixed-column predicate remains
        # unsupported. Only unique first-column literal keys take the new path.
        def plan(key,unique):
            return StructuredPlan(plan_id='sel',source_kind='pdf_table',document_id='workshop',block_id='grid',
                  operation='select',select_columns=(2,),unique_selection=unique,
                  predicates=(ColumnPredicate(column=1,op='eq',value=key),))
        generic=execute_pdf_grid_plan(commits,pointer,plan('1',False),requirement_id='r')
        assert generic.status=='ambiguous' and generic.reason=='mixed_predicate_column_types'
        literal=execute_pdf_grid_plan(commits,pointer,plan('001',True),requirement_id='r')
        assert literal.status=='supported' and literal.rows==({'Width':'42'},)
        header=execute_pdf_grid_plan(commits,pointer,plan('Item',True),requirement_id='r')
        assert header.status=='unsupported' and header.reason=='row_label_not_found'
    finally:
        commits.close();kmap.close()


def test_exact_literal_executor_does_not_turn_duplicate_or_null_row_into_confirmed_selection(tmp_path):
    from phase3.structured_contracts import StructuredPlan,ColumnPredicate
    from phase3.structured_executor import execute_pdf_grid_plan
    commits,kmap,_,_,_,_,pipeline,_engine=_setup(tmp_path)
    try:
        pointer=_pub(pipeline,tmp_path,'workshop',(('Item','Width'),('001','42'),('001','88'),('A','-')))
        def execute(key):
            plan=StructuredPlan(plan_id='sel',source_kind='pdf_table',document_id='workshop',block_id='grid',
                  operation='select',select_columns=(2,),unique_selection=True,
                  predicates=(ColumnPredicate(column=1,op='eq',value=key),))
            return execute_pdf_grid_plan(commits,pointer,plan,requirement_id='r')
        duplicate=execute('001')
        assert duplicate.status=='ambiguous' and duplicate.reason=='ambiguous_row_label'
        null=execute('A')
        assert null.status=='unsupported' and null.reason=='selected_table_value_null'
    finally:
        commits.close();kmap.close()
