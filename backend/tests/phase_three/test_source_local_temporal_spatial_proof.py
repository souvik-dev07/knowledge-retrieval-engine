"""V25B controlled semantic proof: exact roles and values, never prompt truth."""
from hashlib import sha256
from decimal import Decimal

import pytest

from aws.payroll import Scope, Usage, UsageLedger
from phase3.planner import decompose_query
from phase3.semantic_transport import BedrockSemanticVerifierClient
from phase3.semantic_verifier import BoundedSemanticVerifier
from phase3.source_local_proof import VERSION, validate_source_local_proof
from phase3.support_text import _sentence_spans
from tests.phase_three.test_semantic_candidate_selection import candidate, passage


class _Bedrock:
    def __init__(self,raw):self.raw=raw;self.calls=[]
    def converse(self,**kwargs):
        self.calls.append(kwargs)
        return {"stopReason":"tool_use","usage":{"inputTokens":80,"outputTokens":60},
                "output":{"message":{"content":[{"toolUse":{"name":"record_evidence_verdict","input":self.raw}}]}}}


def _part(text,ident='physical',offset=37):
    p=passage(text,ident)
    return p.model_copy(update={'source_sentence_ranges':tuple((a,b) for a,b,_ in _sentence_spans(text)),
       'citation':p.citation.model_copy(update={'start':offset,'end':offset+len(text),
                                                'passage_sha256':sha256(text.encode()).hexdigest()})})


def _raw(subject,predicate,value,*,last='S1',qualifiers=()):
    return {'verdict':'supported','candidate_id':'C1','first_sentence_id':'S1','last_sentence_id':last,
        'supporting_span':'','claimed_entity':subject,'claimed_predicate':predicate,
        'polarity':'affirmative','causal_relation_present':False,'proof_version':VERSION,
        'subject_span':subject,'predicate_span':predicate,'answer_span':value,'qualifier_spans':list(qualifiers)}


def _check(question,source,raw,*,extra=()):
    req=decompose_query(question).requirements[0]
    p=_part(source);ev=candidate(req,'e',p)
    others=tuple(candidate(req,f'extra{i}',_part(text,f'extra{i}',0)) for i,text in enumerate(extra))
    backend=_Bedrock(raw);client=BedrockSemanticVerifierClient(backend)
    ledger=UsageLedger();scope=Scope('ws','bound')
    ledger.configure(scope,Usage(calls=1,input_tokens=30000,output_tokens=300,cost_usd=Decimal('.05')))
    diag={}
    result,verdict,confirmed,uncertain,_=BoundedSemanticVerifier(client,ledger=ledger).verify_with_telemetry(
        req,ev,'ws',candidate_pool=(ev,*others),parent_scope=scope,diagnostics=diag)
    assert len(backend.calls)==1 and confirmed.calls==1 and uncertain.calls==0
    schema=backend.calls[0]['toolConfig']['tools'][0]['toolSpec']['inputSchema']['json']
    assert set(('proof_version','subject_span','predicate_span','answer_span','qualifier_spans'))<=set(schema['required'])
    assert diag['proof_contract']==VERSION
    return result,verdict,diag,p


def test_exact_raw_line_wrap_and_date_value_with_minimal_full_proposition_citations():
    source='Earlier notices were archived. The research\nannex opened in May\n1987. A new display followed in 1999.'
    raw=_raw('research annex','opened','May 1987',last='S3');raw['first_sentence_id']='S2'
    result,verdict,diag,p=_check('When did the research annex open?',source,raw)
    assert result is not None and verdict=='supported' and diag['reason']=='supported'
    assert result.text=='The research\nannex opened in May\n1987.'
    proof=result.source_local_proof
    assert proof.family=='temporal' and proof.subject.text=='research\nannex'
    assert proof.predicate.text=='opened' and proof.value.text=='May\n1987'
    assert proof.proposition.text==result.text and validate_source_local_proof(result)
    for anchor in (proof.subject,proof.predicate,proof.value,proof.proposition):
        loc=anchor.citation
        assert source[loc.start-p.citation.start:loc.end-p.citation.start]==anchor.text
        assert loc.passage_sha256==sha256(anchor.text.encode()).hexdigest()
        assert loc.block_id==p.citation.block_id and loc.page==p.citation.page
    tampered=proof.value.model_copy(update={'text':'May 1987'})
    assert not validate_source_local_proof(result.model_copy(update={'source_local_proof':proof.model_copy(update={'value':tampered})}))


@pytest.mark.parametrize('question,source,raw,reason',[
    ('When did the foundry open?', 'The foundry opened in 1982. The nearby mill closed in 1999.',
     _raw('foundry','opened','1999',last='S2'),'source_local_anchor_mismatch'),
    ('When did the foundry open?', 'The foundry catalogued tools in 1982.',
     _raw('foundry','catalogued','1982'),'source_local_relation_unproven'),
    ('When did the foundry open?', 'The foundry opens in 1982.',
     _raw('foundry','opens','1982'),'source_local_relation_unproven'),
    ('When did the foundry open?', 'The foundry opened by 1982.',
     _raw('foundry','opened','1982'),'source_local_relation_unproven'),
    ('What year did the foundry open?', 'The foundry opened in May.',
     _raw('foundry','opened','May'),'source_local_relation_unproven'),
    ('What date did the foundry open?', 'The foundry opened in May 1994.',
     _raw('foundry','opened','May 1994'),'source_local_relation_unproven'),
    ('What time did the foundry open?', 'The foundry opened in 1982.',
     _raw('foundry','opened','1982'),'source_local_relation_unproven'),
    ('Where is the marker?', 'The marker is beside the stair. The cabinet is below the railing.',
     _raw('marker','is','below the railing',last='S2'),'source_local_anchor_mismatch'),
    ('Where is the marker?', 'The marker is beside the stair.',
     _raw('marker','is','stair'),'source_local_anchor_mismatch'),
    ('Where is the marker installed?', 'The marker is being installed beside the stair.',
     _raw('marker','installed','beside the stair'),'source_local_relation_unproven'),
    ('Where is the marker?', 'The marker is discussed in the archive.',
     _raw('marker','discussed','in the archive'),'source_local_relation_unproven'),
    ('When did the foundry open?', 'The foundry opened in 1982. The foundry opened in 1999.',
     _raw('foundry','opened','1982',last='S2'),'source_local_relation_ambiguous'),
    ('When did the workshop open its production line?', 'The workshop opened its staging line in 1994. The production line was tested.',
     _raw('workshop','opened','1994',last='S2',qualifiers=('production line',)),'source_local_relation_unproven'),
    ('When did the foundry open?', 'The foundry opened in 1982. The document quotes 1982.',
     _raw('foundry','opened','1982',last='S2'),'source_local_anchor_mismatch'),
])
def test_wrong_selected_answer_wrong_relationship_and_ambiguity_fail_closed(question,source,raw,reason):
    out,verdict,diag,_=_check(question,source,raw)
    assert out is None and verdict=='insufficient' and diag['reason']==reason


@pytest.mark.parametrize('mutation,reason',[
    ('missing_version','source_local_proof_version_missing'),('wrong_version','source_local_proof_version_missing'),
    ('missing_value','source_local_anchor_mismatch'),('wrong_predicate','source_local_anchor_mismatch'),
    ('missing_qualifier','source_local_qualifier_anchor_mismatch'),('wrong_qualifier','source_local_qualifier_anchor_mismatch')])
def test_production_schema_never_falls_back_to_unversioned_or_missing_anchors(mutation,reason):
    raw=_raw('workshop','opened','1994',qualifiers=('its production line',))
    if mutation=='missing_version':raw.pop('proof_version')
    if mutation=='wrong_version':raw['proof_version']='legacy'
    if mutation=='missing_value':raw.pop('answer_span')
    if mutation=='wrong_predicate':raw['predicate_span']='production'
    if mutation=='missing_qualifier':raw['qualifier_spans']=[]
    if mutation=='wrong_qualifier':raw['qualifier_spans']=['workshop']
    result,verdict,diag,_=_check('When did the workshop open its production line?',
                                'The workshop opened its production line in 1994.',raw)
    assert result is None and verdict=='insufficient' and diag['reason']==reason


def test_explicit_requested_object_source_qualifier_and_year_are_bound():
    raw=_raw('workshop','opened','1994',qualifiers=('its production line',))
    result,verdict,_,_=_check('What year did the workshop open its production line?',
                             'The workshop opened its production line in May 1994.',raw)
    assert result is not None and verdict=='supported' and validate_source_local_proof(result)
    assert result.source_local_proof.value.text=='1994'
    assert [q.text for q in result.source_local_proof.qualifiers]==['its production line']


def test_visible_source_conflict_cannot_be_hidden_by_selecting_only_one_sentence():
    raw=_raw('foundry','opened','1982')
    for source,extra in (
        ('The foundry opened in 1982. The foundry opened in 1999.',()),
        ('The foundry opened in 1982.',('The foundry opened in 1999.',)),
    ):
        out,verdict,diag,_=_check('When did the foundry open?',source,raw,extra=extra)
        assert out is None and verdict=='insufficient' and diag['reason']=='source_local_relation_conflicting'


def test_same_source_adjacent_explicit_referent_keeps_both_physical_citations():
    raw=_raw('repair unit','is installed','inside the west cabinet',last='S2')
    out,verdict,_,_=_check('Where is the repair unit installed?',
                          'The repair unit arrived after inspection. It is installed inside the west cabinet.',raw)
    assert out is not None and verdict=='supported' and validate_source_local_proof(out)
    proof=out.source_local_proof
    assert proof.antecedent.text=='The repair unit arrived after inspection.'
    assert proof.proposition.text=='It is installed inside the west cabinet.'
    assert proof.subject.citation.end<=proof.predicate.citation.start
    assert proof.value.text=='inside the west cabinet'


def test_explicit_reference_cannot_borrow_unrelated_sibling_subject_or_qualifier():
    raw=_raw('repair unit','is installed','inside the west cabinet',last='S3')
    out,verdict,diag,_=_check('Where is the repair unit installed?',
        'The repair unit arrived after inspection. A new sensor was delivered. It is installed inside the west cabinet.',raw)
    assert out is None and verdict=='insufficient' and diag['reason']=='source_local_relation_unproven'


def test_location_copula_is_source_proven_paraphrase_but_not_installation():
    out,verdict,_,_=_check('Where is the marker located?', 'The marker is beside the stair.',
                          _raw('marker','is','beside the stair'))
    assert out is not None and verdict=='supported' and validate_source_local_proof(out)
    out,verdict,diag,_=_check('Where is the marker installed?', 'The marker is beside the stair.',
                             _raw('marker','is','beside the stair'))
    assert out is None and verdict=='insufficient' and diag['reason']=='source_local_relation_unproven'


def test_real_phase_pipeline_semantic_candidate_delivers_exact_typed_source_proof(tmp_path):
    # Independently source-bind a real printed synthetic PDF before publication;
    # mock only the provider transport (zero paid calls).
    from pypdf import PdfWriter
    from tests.phase_one.synthetic_pdf_source import add_printed_text,source_box
    from phase1.publication.native_source_binding import bind_native_source
    from phase1.publication.coverage import annotate_blocks
    from test_slice4_structured import _auth,_publish_pdf,_setup
    from phase3.slice5_retrieval import Slice5Retriever
    from phase3.synthesis_contracts import Slice5QueryRequest
    text='The local archive opened in May 1994.'
    pdf=tmp_path/'printed.pdf';writer=PdfWriter();writer.add_blank_page(400,400);writer.write(pdf)
    add_printed_text(pdf,{1:[(text,40,340,11)]})
    blocks=bind_native_source([{'id':'prose','page':1,'type':'paragraph','locator':['prose'],
                                'bbox':source_box(pdf,1,text),'content':text}],pdf)
    source_sha=sha256(pdf.read_bytes()).hexdigest()
    annotate_blocks(blocks,{},'fixture',source_sha256=source_sha)
    assert blocks[0]['status']=='evidence' and blocks[0]['native_text_source_proof_status']=='verified'
    commits,kmap,lex,_,provider,boundary,pipeline,_engine=_setup(tmp_path)
    try:
        _publish_pdf(pipeline,tmp_path/'docs',workspace_id='ws_1',doc_id='archive',md=text,blocks=blocks)
        raw=_raw('local archive','opened','May 1994')
        bedrock=_Bedrock(raw);ledger=UsageLedger()
        engine=Slice5Retriever(commits,kmap,lex,boundary,dataset_provider=provider,ledger=ledger,
             query_budget=Usage(calls=1,input_tokens=30000,output_tokens=300,cost_usd=Decimal('.05')),
             semantic_verifier=BoundedSemanticVerifier(BedrockSemanticVerifierClient(bedrock),ledger=ledger))
        result=engine.execute(_auth('ws_1'),Slice5QueryRequest(query='When did the local archive open?'))
        assert len(bedrock.calls)==1 and result.status=='answered' and text in result.rendered_answer
        assert len(result.claim_evidence)==1 and result.citations[0].block_id=='prose'
        proof=result.claim_evidence[0].source_local_proof
        assert proof and proof.value.text=='May 1994' and validate_source_local_proof(result.claim_evidence[0])
        assert proof.proposition.citation.page==1 and proof.value.citation.document_id=='archive'
    finally:
        commits.close();kmap.close()
