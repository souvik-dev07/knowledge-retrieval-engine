"""Generated unrelated entity names, values and source identities, no benchmark questions."""
import random,string
from phase3.planner import decompose_query
from phase3.support import verify_claim
from phase3.named_source import source_name_matches
from phase3.support_question_guards import numbered_references_match,explicit_role_matches
from tests.phase_three.test_semantic_candidate_selection import candidate,passage
from types import SimpleNamespace


def test_source_value_and_entity_mutations_are_reflected_not_cached_answers():
    rnd=random.Random(92017)
    for _ in range(12):
        name=''.join(rnd.choice(string.ascii_lowercase) for _ in range(8)).capitalize()
        other=''.join(rnd.choice(string.ascii_lowercase) for _ in range(8)).capitalize()
        a,b=rnd.sample(range(11,999),2)
        req=decompose_query(f'What is the {name} controller timeout?').requirements[0]
        for v in (a,b):
            text=f'{name} controller timeout is {v} seconds.'
            ev=verify_claim(req,candidate(req,'entry',passage(text,'source')),'ws')
            assert ev is not None and str(v) in ev.text
        assert verify_claim(req,candidate(req,'entry',passage(f'{other} controller timeout is {a} seconds.','source')),'ws') is None
        assert verify_claim(req,candidate(req,'entry',passage(f'{name} sensor timeout is {a} seconds.','source')),'ws') is None


def test_random_source_names_and_numbered_references_not_specific_to_a_pdf():
    rnd=random.Random(81327)
    for _ in range(8):
        label=''.join(rnd.choice(string.ascii_lowercase) for _ in range(7))+' guide'
        doc1=SimpleNamespace(document_id='a');doc2=SimpleNamespace(document_id='b')
        meta1=SimpleNamespace(filename=label+'.pdf',sections=());meta2=SimpleNamespace(filename=label+' alternative.pdf',sections=())
        assert source_name_matches(label,( (doc1,meta1),(doc2,meta2)))==((doc1,meta1),)
        a,b=rnd.sample(range(2,10),2)
        question=f'Who maintained Phase {a}?'
        assert numbered_references_match(question,f'Phase {a} was maintained by the operations team.')
        assert not numbered_references_match(question,f'Phase {b} was maintained by the operations team.')
        assert explicit_role_matches('Which parts are marked as defective by the operator?', 'The operator marked packing parts as defective.')
        assert not explicit_role_matches('Which parts are marked as defective by the operator?', 'The operator identified parts apart from defective items.')
