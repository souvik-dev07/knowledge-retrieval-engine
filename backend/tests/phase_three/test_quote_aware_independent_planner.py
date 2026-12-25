"""Independent development regressions for source-preserving query planning.

Questions are invented here, before implementation, not qualification items.
"""
import pytest
from phase3.planner import decompose_query


def execute(question, *, modern=True):
    plan=decompose_query(question,preserve_structured_operands=modern)
    assert plan.original_query==question.strip()
    assert all(plan.original_query[r.offset_start:r.offset_end]==r.text for r in plan.requirements)
    assert plan.topological_order==tuple(r.id for r in plan.requirements)
    return plan.requirements


@pytest.mark.parametrize('question,parts',[
    ('Quote "Brass; glass and what follows" from the ledger and who signed the card?',
     ('Quote "Brass; glass and what follows" from the ledger','who signed the card?')),
    ('What does "amber versus cobalt" label mean?',('What does "amber versus cobalt" label mean?',)),
    ("Find the phrase 'Review; then archive' and when was the register opened?",
     ("Find the phrase 'Review; then archive'",'when was the register opened?')),
    ('Quote “the blue gate; and where it leads” and which section contains the diagram?',
     ('Quote “the blue gate; and where it leads”','which section contains the diagram?')),
    ('Explain "who pays and who signs" in the brochure.',('Explain "who pays and who signs" in the brochure',)),
    ('What does the label "steel or what else" indicate?',('What does the label "steel or what else" indicate?',)),
    ('Show the caption (marked red; and who is listed) and when was it printed?',
     ('Show the caption (marked red; and who is listed)','when was it printed?')),
    ('What does the engraving "north and where it ends say?',('What does the engraving "north and where it ends say?',)),
])
def test_quoted_delimiters_leave_original_spans(question,parts):
    reqs=execute(question)
    assert tuple(r.text for r in reqs)==parts
    assert all(r.kind!='compare' and not r.value_slots for r in reqs)
    if 'steel or what' in question:assert reqs[0].planning_reason is None


@pytest.mark.parametrize('question',[
    'Explain how the ceramic tray is made and why it cools.',
    'What does the manual say about which wheel turns and when it stops?',
    'Who repaired the cabinet and when?',
    'What are the kiln settings and which tolerance?',
    'What did the operator record and why the alarm sounded?',
    'Which clamp was used for the outer beam and how tightly?',
    'What happens if the dryer stalls and how long the warning remains?',
    'How can the owner choose which card to keep and when to discard it?',
    'Describe who inspected the seal and who authorized the repair.',
])
def test_implicit_subject_or_embedded_wh_remains_whole(question):
    reqs=execute(question)
    assert len(reqs)==1 and reqs[0].text==question.rstrip('.') and not reqs[0].value_slots


@pytest.mark.parametrize('question,parts',[
    ('Who calibrated the scale and when was the certificate issued?',
     ('Who calibrated the scale','when was the certificate issued?')),
    ('What caused the leak and who sealed the joint?',
     ('What caused the leak','who sealed the joint?')),
    ('When did the kiln cool and where is the sensor?',
     ('When did the kiln cool','where is the sensor?')),
    ('Which team submitted the diagram and who reviewed it?',
     ('Which team submitted the diagram','who reviewed it?')),
    ('How was the dye mixed and which nozzle did the technician use?',
     ('How was the dye mixed','which nozzle did the technician use?')),
    ('What does the meter measure and where are the logs stored?',
     ('What does the meter measure','where are the logs stored?')),
    ('When was the display installed; and who inspected it?',
     ('When was the display installed','who inspected it?')),
    ('What is the serial code and list the spare components',
     ('What is the serial code','list the spare components')),
    ('What is the register code and who signed it and when was it filed?',
     ('What is the register code','who signed it','when was it filed?')),
])
def test_independent_questions_split_only_at_top_level(question,parts):
    reqs=execute(question)
    assert tuple(r.text for r in reqs)==parts
    assert all(r.kind!='compare' and not r.value_slots for r in reqs)


@pytest.mark.parametrize('question,slots',[
    ('What was the clearance in bronze sleeve versus copper sleeve?',('bronze sleeve','copper sleeve')),
    ('How did Birch versus Willow perform?',('Birch','Willow')),
    ('What range between small cartons and large cartons was reported?',('small cartons','large cartons')),
    ('For which colors was gloss highest: ivory versus ochre?',('ivory','ochre')),
    ('Compare "Dawn and dusk" with "Noon"',('"Dawn and dusk"','"Noon"')),
    ('Compare the dry chamber against the wet chamber',('the dry chamber','the wet chamber')),
    ('How do temperatures for ceramic pans versus metal pans vary?',('ceramic pans','metal pans')),
    ('What was the reaction time of apprentices vs. supervisors?',('apprentices','supervisors')),
    ('What were the minimum and maximum temperatures?',('minimum','maximum')),
    ('What range of speeds from winter to summer was observed?',('winter','summer')),
])
def test_comparison_slots_exclude_shared_question_and_predicate(question,slots):
    reqs=execute(question)
    assert len(reqs)==1 and reqs[0].text==question
    assert reqs[0].value_slots==slots and reqs[0].intent=='comparison'
    assert reqs[0].kind!='compare' and not reqs[0].dependencies


@pytest.mark.parametrize('question',[
    'What is the difference in clearance between the brass and copper sleeves?',
    'Calculate the ratio of totals for the west and east depots',
    'What lengths between panel A and panel B were observed?',
    'Which stations in the west and east were inspected?',
    'What is the difference of Oak versus Elm readings?',
])
def test_explicit_calculation_or_single_relation_is_not_split_into_fragments(question):
    reqs=execute(question)
    assert len(reqs)==1 and reqs[0].text==question and not reqs[0].value_slots
    assert reqs[0].kind!='compare'


def test_legacy_explicit_compare_retains_original_dag_and_quoted_semicolon_is_literal():
    reqs=execute('Compare red chamber with green chamber',modern=False)
    assert len(reqs)==3 and reqs[-1].kind=='compare'
    assert reqs[-1].dependencies==(reqs[0].id,reqs[1].id)
    reqs=execute('Quote "red; green"; quote blue',modern=False)
    assert tuple(r.text for r in reqs)==('Quote "red; green"','quote blue')
