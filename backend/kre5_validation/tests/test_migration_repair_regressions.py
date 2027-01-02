"""Independent regressions for the migrated five-phase evidence contracts."""
import json
from dataclasses import replace

from src.kre_core.phase1.pdf.deterministic_repair import VisualLine, WordBox
from src.kre_core.phase1.pdf.native_table_proof import verify_simple_native_table
from src.kre_core.phase4.contracts import StructuredVerificationResult, SemanticVerificationRequest
from src.kre_core.phase4.verifier import _structured_semantic_snippets
from src.kre_core.phase4.bedrock_verifier import BedrockSemanticVerifierProvider


def _line(y, values):
    return VisualLine(1, 800, tuple(WordBox(v, x, y, x+20, y+9) for x,v in zip((40,140,240), values)))


def test_native_table_proof_rejects_swapped_value_and_wrong_header():
    lines = [_line(100, ['Item','Spring','Fall']), _line(120, ['Rent','120','300'])]
    md = '| Item | Spring | Fall |\n| --- | --- | --- |\n| Rent | 120 | 300 |'
    bbox = [30,660,280,710]
    proof = verify_simple_native_table(md, lines, bbox)
    assert proof is not None and proof['records'][0]['values'] == {'Item':'Rent','Spring':'120','Fall':'300'}
    assert verify_simple_native_table(md.replace('120 | 300','300 | 120'), lines, bbox) is None
    assert verify_simple_native_table(md.replace('Spring | Fall','Fall | Spring'), lines, bbox) is None
    assert verify_simple_native_table(md, lines, [30,675,280,710]) is None
    assert verify_simple_native_table(md, lines+[_line(130,['Fee','20','40'])], bbox) is None


def test_verified_structured_result_is_available_to_semantic_review():
    r = StructuredVerificationResult('R1',True,'ok',True,'deterministic','billing','v1','ds','sheet',{'count':12},(),{'count':'records'},{'count':12},{},'digest',(),'csv_row')
    snippets = _structured_semantic_snippets([r,replace(r,requirement_id='R2',verified=False)],{'R1':'Count invoices in 2025'})
    assert len(snippets)==1 and snippets[0]['requirement_id']=='R1'
    assert json.loads(snippets[0]['text'])['computed_values']=={'count':12}
    assert '2025' in snippets[0]['text']
    assert snippets[0]['source_id']=='billing'


def test_semantic_contradiction_references_are_wire_aliases():
    class Capture:
        def converse(self, **kwargs):
            self.payload=json.loads(kwargs['messages'][0]['content'][0]['text'])
            return {'stopReason':'end_turn','usage':{'inputTokens':50,'outputTokens':20},'output':{'message':{'content':[{'text':'{"decision":"insufficient","supported":false,"contradiction_confirmed":false,"reason":"unclear","checks":[]}'}]}}}
    c=Capture()
    p=BedrockSemanticVerifierProvider(client=c)
    p.verify(SemanticVerificationRequest('Compare settings','Compare settings',({'evidence_id':'ev_a','text':'A is on'},{'evidence_id':'ev_b','text':'A is off'}),contradiction_candidates=({'evidence_id_a':'ev_a','evidence_id_b':'ev_b','reason':'polarity'},)))
    assert c.payload['contradiction_candidates']==[{'evidence_id_a':'e1','evidence_id_b':'e2','reason':'polarity'}]


import unittest

class MigrationRepairTests(unittest.TestCase):
    def test_native_grid(self):
        test_native_table_proof_rejects_swapped_value_and_wrong_header()
    def test_mixed_result(self):
        test_verified_structured_result_is_available_to_semantic_review()
    def test_wire_alias(self):
        test_semantic_contradiction_references_are_wire_aliases()
    def test_numeric_count_shorthand(self):
        from src.kre_core.phase3.planner import _extract_structured_spec
        self.assertEqual(_extract_structured_spec('Give the number of invoice records with Batch 17').filter_hints, (('Batch','eq','17'),))
        self.assertFalse(_extract_structured_spec('Give the number of invoice records with Batch 17 or 18').filter_hints)
        self.assertFalse(_extract_structured_spec('Give the number of invoice records with Batch 17 and Status pending').filter_hints)


    def test_caption_table_lane_scope_and_adjacency(self):
        from src.kre_core.phase3.table_candidates import labelled_table_candidates
        from src.kre_core.phase3.contracts import ExactReference
        common={'source_id':'doc','source_version':'v1','locator':{'pdf_page_number':2},'trust_level':'verified','disposition':'indexed'}
        caption={**common,'kind':'caption','order_index':1,'evidence_id':'cap','repaired_text':'Table 7: Temperature readings'}
        table={**common,'kind':'table','order_index':2,'evidence_id':'tbl'}
        chunk={**common,'kind':'table','chunk_id':'chunk','source_evidence_ids':['tbl'],'text':'Temperature readings winter 18 summer 32'}
        ref=ExactReference('table_number','Table 7','7')
        def find(regions, scope={'doc'}, reference=ref):
            return labelled_table_candidates([reference],regions,[chunk],scope,'What were winter temperature readings in Table 7?')
        self.assertEqual(find([caption,table]),[(chunk,3.0)])
        self.assertFalse(find([caption,table],scope={'other'}))
        self.assertFalse(find([caption,{**table,'order_index':4}]))
        self.assertFalse(find([caption,{**table,'trust_level':'uncertain'}]))
        self.assertFalse(find([caption,{**table,'locator':{'pdf_page_number':3}}]))
        self.assertFalse(find([caption,table],reference=ExactReference('table_number','Table 7','7',source_hint='other')))

    def test_native_table_excerpt_proves_only_exact_rows(self):
        from src.kre_core.phase1.pdf.native_table_proof import verify_native_table_excerpt
        def line(y, pairs):
            return VisualLine(1,800,tuple(WordBox(v,x,y,x+20,y+9) for x,v in pairs))
        lines=[line(100,[(140,'June'),(240,'July')]),line(110,[(140,'2024'),(240,'2025')]),
               line(125,[(40,'Assets:')]),line(140,[(40,'Cash'),(140,'300'),(240,'500')]),
               line(155,[(40,'Debt'),(140,'900'),(240,'700')]),line(170,[(40,'Notes')])]
        md='| | June 2024 | July 2025 |\n| --- | --- | --- |\n| Assets: | | |\n| Cash | 300 | 500 |\n| Debt | 900 | 700 |'
        bounds=[30,610,280,710]
        proof=verify_native_table_excerpt(md,lines,bounds)
        self.assertTrue(proof['excerpt_only']); self.assertEqual(proof['records'],[])
        self.assertIsNone(verify_native_table_excerpt(md.replace('300 | 500','500 | 300'),lines,bounds))
        self.assertIsNone(verify_native_table_excerpt(md.replace('June 2024','June 2025'),lines,bounds))
        self.assertIsNone(verify_native_table_excerpt(md.replace('| Debt | 900 | 700 |',''),lines,bounds))
        self.assertIsNone(verify_native_table_excerpt(md.replace('Assets:','Liabilities:'),lines,bounds))

    def test_verified_structured_pdf_citations_retain_physical_page(self):
        from types import SimpleNamespace
        from src.kre_core.phase5.citation_validator import _structured_citation_locator
        row=lambda page:{'kind':'pdf_table_row','pdf_page_number':page,'row_index':1}
        result=SimpleNamespace(locator_kind='pdf_table_row',record_locators=(row(4),row(4)))
        self.assertEqual(_structured_citation_locator(result)['pdf_page_number'],4)
        result.record_locators=(row(4),row(7))
        loc=_structured_citation_locator(result)
        self.assertNotIn('pdf_page_number',loc)
        self.assertEqual(loc['pdf_page_numbers'],[4,7])
        result.record_locators=(row(4),row(None))
        self.assertNotIn('pdf_page_number',_structured_citation_locator(result))
        result.locator_kind='csv_row'
        self.assertNotIn('pdf_page_numbers',_structured_citation_locator(result))

    def test_bounded_table_date_lane_source_and_period(self):
        from src.kre_core.phase3.rank_lanes import verified_date_table_candidates
        def table(id,src,trust,header,label):
            return {'chunk_id':id,'source_id':src,'trust_level':trust,'kind':'table','text':f'| Item | {header} | May 18, 2023 |\n| --- | --- | --- |\n| {label} | 77 | 99 |'}
        chunks=[table('good','s','verified','May 18, 2024','Deliveries'),table('wrong-date','s','verified','May 18, 2025','Deliveries'),table('wrong-label','s','verified','May 18, 2024','Revenue'),table('bad','s','uncertain','May 18, 2024','Deliveries'),table('forbidden','other','verified','May 18, 2024','Deliveries')]
        q='What was delivery on May 18, 2024?'
        self.assertEqual([c['chunk_id'] for c,_ in verified_date_table_candidates(q,chunks,{'s'})],['good'])
        self.assertFalse(verified_date_table_candidates('What was the percentage change in delivery on May 18, 2024?',chunks,{'s'}))

    def test_overview_source_alias_not_page_or_filename(self):
        from src.kre_core.phase3.rank_lanes import overview_candidates
        def c(id,src,heading,text,trust='verified'):
            return {'chunk_id':id,'source_id':src,'kind':'narrative','trust_level':trust,'heading_path':heading,'text':text}
        abstract='This study examines the use of efficient distributed sensing techniques for monitoring changing weather conditions. We describe the methods, limitations, operational characteristics and potential problems resulting from long term measurements in diverse environments. The evaluation uses independent trials and discusses the observed tradeoffs in detail.'
        chunks=[c('a-abstract','alpha',['Distributed Sensor Networks','Abstract'],abstract),c('a-alias','alpha',['Methods'],'Q-Map improves sensor synchronization'),c('a-repeat','alpha',['Results'],'Q-Map reduces delay'),c('b-abstract','beta',['Local Adaptation','Abstract'],abstract),c('b-alias','beta',['Methods'],'R-Net adapts device routing'),c('b-repeat','beta',['Results'],'R-Net reduces memory'),c('forbidden','other',['Abstract'],'Q-Map Q-Map '+abstract)]
        q='How do Q-Map and R-Net perform their tasks differently?'
        a=overview_candidates(q,'Q-Map perform their tasks',['R-Net perform their tasks'],chunks,{'alpha','beta'},comparison=True)
        b=overview_candidates(q,'R-Net perform their tasks',['Q-Map perform their tasks'],chunks,{'alpha','beta'},comparison=True)
        self.assertEqual([x['chunk_id'] for x,_ in a],['a-abstract'])
        self.assertEqual([x['chunk_id'] for x,_ in b],['b-abstract'])
        self.assertFalse(overview_candidates(q,'Q-Map perform their tasks',['R-Net perform their tasks'],chunks,{'beta'},comparison=True))
        self.assertFalse(overview_candidates('What exact result is reported in Table 3?','Q-Map',['R-Net'],chunks,{'alpha','beta'},comparison=True))

    def test_consensus_requires_content_not_date_noise(self):
        from src.kre_core.phase3.rank_lanes import consensus_relevant
        base={'trust_level':'verified','kind':'narrative','heading_path':[]}
        q='What were quarterly freight revenues in March 2024?'
        self.assertFalse(consensus_relevant(q,{**base,'text':'March 2024 operating cash flows and total expenditures'}))
        self.assertTrue(consensus_relevant(q,{**base,'text':'Quarterly freight revenues increased in March 2024.'}))
        self.assertFalse(consensus_relevant(q,{**base,'kind':'figure','text':'Quarterly freight revenues'}))

    def test_provider_evidence_hard_cap_without_dispatch(self):
        from src.kre_core.phase4.bedrock_verifier import BedrockSemanticVerifierProvider
        from src.kre_core.phase4.contracts import SemanticVerificationRequest
        from src.kre_core.phase5.bedrock_generator import BedrockAnswerGenerator
        from src.kre_core.phase5.contracts import AnswerGenerationRequest
        class NoCall:
            def converse(self, **kwargs):raise AssertionError('provider must not be called')
        items=tuple({'evidence_id':f'ev_{i}','text':'proof'} for i in range(11))
        sem=BedrockSemanticVerifierProvider(client=NoCall(),region_name='ap-south-1')
        gen=BedrockAnswerGenerator(client=NoCall(),region_name='ap-south-1')
        self.assertIn('evidence_item_ceiling',sem.verify(SemanticVerificationRequest('q','q',items)).error)
        self.assertIn('evidence_item_ceiling',gen.generate(AnswerGenerationRequest('q',items[:9],items[9:])).error)

    def test_priority_abstract_is_not_truncated_before_method(self):
        from types import SimpleNamespace
        from src.kre_core.phase4.bounded_context import bounded_windows
        text='Author list\nABSTRACT\n'+('Motivation and related work. '*35)+'Actual method uses a sparse recurrence at inference.'
        item=SimpleNamespace(evidence_id='x',kind='narrative',heading_path=('Title',),priority_requirement_ids=('R1',),text=text)
        other=SimpleNamespace(evidence_id='y',kind='narrative',heading_path=(),priority_requirement_ids=(),text='filler '*400)
        got=bounded_windows([item,other],{'method'},2500,lambda t,_,n:t[:n],max_ordinary_chars=1200)
        self.assertNotIn('Author list',got['x'])
        self.assertIn('sparse recurrence at inference.',got['x'])
        self.assertLessEqual(sum(map(len,got.values())),2500)
