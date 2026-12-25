from decimal import Decimal
import pytest
from aws.payroll import Scope,Usage,UsageLedger
from phase3.planner import decompose_query
from phase3.semantic_verifier import BoundedSemanticVerifier
from phase3.semantic_candidates import exact_source_span,enclosing_source_sentences,semantic_candidate_packet
from tests.phase_three.test_semantic_candidate_selection import candidate,passage


def test_packet_uses_one_call_selects_verified_candidate_not_first():
    req=decompose_query('Where is the emergency assembly point?').requirements[0]
    a=candidate(req,'a',passage('The emergency assembly point is discussed in a different document.','a'))
    text='The emergency assembly point is beside the north loading bay. Keep the area clear.'
    b=candidate(req,'b',passage(text,'b'))
    calls=[]
    class Client:
        def verify_candidates(self,*,question,candidates):
            calls.append(candidates)
            chosen=next(c for c in candidates if c['text']==text)
            return dict(verdict='supported',candidate_id=chosen['candidate_id'],supporting_span='beside the north loading bay',claimed_entity='emergency assembly point',claimed_predicate='located',polarity='affirmative',causal_relation_present=False,input_tokens=90,output_tokens=40)
        def verify(self,**kwargs):raise AssertionError('must use single pooled call')
    ledger=UsageLedger();scope=Scope('ws','pool');ledger.configure(scope,Usage(calls=1,input_tokens=12000,output_tokens=300,cost_usd=Decimal('.05')))
    ev,verdict,usage,_,_=BoundedSemanticVerifier(Client(),ledger=ledger).verify_with_telemetry(req,a,'ws',parent_scope=scope,candidate_pool=(a,b))
    assert len(calls)==1 and len(calls[0])==2 and verdict=='supported' and usage.calls==1
    assert ev is not None and ev.citations[0].block_id=='b'
    assert ev.text=='The emergency assembly point is beside the north loading bay.'


@pytest.mark.parametrize('cid,quote',[('C999','The assembly point is at the west gate.'),('C1','The assembly point is at the west gate.')])
def test_pool_rejects_unknown_or_cross_candidate_quote(cid,quote):
    req=decompose_query('Where is the assembly point?').requirements[0]
    a=candidate(req,'a',passage('The assembly point is at the south gate.','a'))
    b=candidate(req,'b',passage('The assembly point is at the west gate.','b'))
    class Client:
        def verify_candidates(self,**kwargs):return dict(verdict='supported',candidate_id=cid,supporting_span=quote,claimed_entity='assembly point',claimed_predicate='location',polarity='affirmative',causal_relation_present=False,input_tokens=20,output_tokens=10)
    ledger=UsageLedger();scope=Scope('ws','pool');ledger.configure(scope,Usage(calls=1,input_tokens=12000,output_tokens=300,cost_usd=Decimal('.05')))
    diag={}
    ev,verdict,cost,_,_=BoundedSemanticVerifier(Client(),ledger=ledger).verify_with_telemetry(req,a,'ws',parent_scope=scope,candidate_pool=(a,b),diagnostics=diag)
    assert ev is None and verdict=='insufficient' and cost.calls==1
    assert diag['reason']==('invalid_candidate_id' if cid=='C999' else 'nonliteral_or_ambiguous_quote')


def test_exact_source_span_does_not_fallback_to_whole_paragraph_or_ambiguous_occurrence():
    assert exact_source_span('One\nphysical sentence.','One physical sentence.')==(0,22)
    assert exact_source_span('The blue gate. The blue gate.','blue gate') is None
    assert exact_source_span('The blue gate.','Blue gate') is None
    assert exact_source_span('The substation gate.','station') is None
    assert enclosing_source_sentences('First sentence. Second sentence.',16,22)==(16,32)


def test_typographic_quote_maps_to_exact_raw_source_offsets():
    raw='The high-\npressure valve secures the “ﬁlter” housing.'
    q='high-pressure valve secures the "filter" housing'
    a,b=exact_source_span(raw,q)
    assert raw[a:b]=='high-\npressure valve secures the “ﬁlter” housing'
    assert exact_source_span(raw,'high pressure valve') is None


def test_numbered_span_resolves_exact_source_context_and_rejects_foreign_locators():
    from phase3.semantic_candidates import resolve_numbered_span
    raw='The alpine depot closed. Its replacement opened in the east district. Deliveries continued.'
    a,b=resolve_numbered_span(raw,['S1','S2'])
    assert raw[a:b]=='The alpine depot closed. Its replacement opened in the east district.'
    for ids in (['S1','S3'],['S2','S1'],['S99'],['S1','S1'],['S1','S2','S3'],'S1'):
        assert resolve_numbered_span(raw,ids) is None


def test_numbered_client_resolves_only_server_owned_sentence():
    req=decompose_query('Where is the emergency assembly point?').requirements[0]
    txt='The emergency assembly point is beside the north loading bay. Keep the area clear.'
    a=candidate(req,'a',passage(txt,'a'))
    class Client:
        numbered_source_spans=True
        def verify_candidates(self,*,question,candidates):
            assert candidates[0]['sentences'][0]['text']==txt.split('. ')[0]+'.'
            return dict(verdict='supported',candidate_id='C1',sentence_ids=['S1'],claimed_entity='emergency assembly point',claimed_predicate='located',polarity='affirmative',causal_relation_present=False,input_tokens=40,output_tokens=20)
    ledger=UsageLedger();scope=Scope('ws','numbered');ledger.configure(scope,Usage(calls=1,input_tokens=12000,output_tokens=300,cost_usd=Decimal('.05')))
    ev,verdict,_,_,_=BoundedSemanticVerifier(Client(),ledger=ledger).verify_with_telemetry(req,a,'ws',parent_scope=scope,candidate_pool=(a,))
    assert verdict=='supported' and ev.text==txt.split('. ')[0]+'.'


def test_packet_preserves_alternate_primary_locator_before_unrelated_document():
    req=decompose_query('Which warehouse received the chilled cargo?').requirements[0]
    a=passage('The chilled cargo was transferred by truck.','a')
    b=passage('The warehouse at Elm Dock received the shipment.','b')
    # Distinct primary anchors in a single hydrated item must both be visible.
    b=b.model_copy(update={'citation':b.citation.model_copy(update={'document_id':a.citation.document_id})})
    source=candidate(req,'a',a).model_copy(update={'passages':(a,b)})
    distractors=tuple(candidate(req,d,passage('The chilled cargo is described in the warehouse records.',d)) for d in ('c','d','e','f'))
    packet=semantic_candidate_packet(req,(source,*distractors))
    assert {p.text for _,p in packet} >= {a.text,b.text}
    assert len(packet)<=4


def test_grouped_source_coreference_binds_distinct_canonical_spans():
    from phase3.semantic_candidates import grouped_source_packet,grouped_sentence_locators
    req=decompose_query('Where is the replacement power unit installed?').requirements[0]
    a=passage('The replacement power unit arrived after inspection.','a')
    b=passage('It is installed inside the west utility cabinet.','b')
    ev=candidate(req,'group',a,b)
    class Client:
        grouped_source_spans=True
        numbered_source_spans=True
        def verify_candidates(self,*,question,candidates):
            assert candidates[0]['source_group']
            assert [p['text'] for p in candidates[0]['sentences']]==[a.text,b.text]
            return dict(verdict='supported',candidate_id='C1',sentence_ids=['S1','S2'],claimed_entity='replacement power unit',claimed_predicate='installed',polarity='affirmative',causal_relation_present=False,input_tokens=80,output_tokens=40)
    ledger=UsageLedger();scope=Scope('ws','grouped');ledger.configure(scope,Usage(calls=1,input_tokens=12000,output_tokens=300,cost_usd=Decimal('.05')))
    result,verdict,_,_,_=BoundedSemanticVerifier(Client(),ledger=ledger).verify_with_telemetry(req,ev,'ws',parent_scope=scope,candidate_pool=(ev,))
    assert verdict=='supported'
    assert tuple(p.text for p in result.passages)==(a.text,b.text)
    assert tuple(c.block_id for c in result.citations)==('a','b')


def test_grouped_packet_never_resolves_across_page_publication_or_gap():
    from phase3.semantic_candidates import grouped_source_packet,resolve_grouped_spans
    req=decompose_query('Where is the inspection area?').requirements[0]
    a=passage('The inspection area is on the first level.','a')
    b=passage('The loading bay has a secondary entrance.','b')
    c=passage('The storeroom is outside the facility.','c')
    b=b.model_copy(update={'citation':b.citation.model_copy(update={'page':2})})
    c=c.model_copy(update={'citation':c.citation.model_copy(update={'publication_id':'different'})})
    ev=candidate(req,'mismatched',a,b,c)
    groups=grouped_source_packet(req,(ev,))
    assert len(groups)==3
    assert all(len(parts)==1 for _,parts in groups)
    assert all(resolve_grouped_spans(parts,['S1','S2']) is None for _,parts in groups)
    assert resolve_grouped_spans((a,b,c),['S1','S3']) is None


def test_grouped_interval_requires_exact_order_and_limits():
    from phase3.semantic_candidates import resolve_grouped_interval
    p=passage('The unit was damaged. It was inspected. The sensor was replaced. The report was filed.','a')
    result=resolve_grouped_interval((p,),'S1','S3')
    assert result[0][0].text[result[0][1]:result[0][2]]=='The unit was damaged. It was inspected. The sensor was replaced.'
    for left,right in [('S2','S1'),('S1','S4'),('S1','S99'),(1,'S1'),('S1,S2','S2')]:
        assert resolve_grouped_interval((p,),left,right) is None


def test_terminology_questions_cannot_use_merely_topical_passages():
    from phase3.support_question_guards import terminology_relation_matches
    assert not terminology_relation_matches('What is another word for the repair of damaged textiles?', 'The technician repairs damaged textiles and restores furniture.')
    assert terminology_relation_matches('What is another word for the repair of damaged textiles?', 'The repair of damaged textiles is called textile conservation.')
    assert terminology_relation_matches('What is the term for the study of insects?', 'Entomology (the study of insects) is a branch of zoology.')
    assert not terminology_relation_matches('The mechanism is known as what?', 'The mechanism is used in the assembly process.')
    assert terminology_relation_matches('Where does the repair technician work?', 'The repair technician works in the workshop.')
