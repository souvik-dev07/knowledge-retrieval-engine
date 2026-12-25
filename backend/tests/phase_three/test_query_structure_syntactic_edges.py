"""Additional independent syntax edge guards, not external qualification cases."""
import pytest
from phase3.planner import decompose_query

@pytest.mark.parametrize('q',[
    'What does the report say about who packed the crates and who signed the inspection?',
    'What does the guide specify about when the intake opens and where the return flows?',
])
def test_governing_embedded_wh_scope_is_not_split(q):
    plan=decompose_query(q,preserve_structured_operands=True)
    assert len(plan.requirements)==1 and plan.requirements[0].text==q

@pytest.mark.parametrize('q,slots',[
    ('How does the copper screen compare with the brass screen?',('the copper screen','the brass screen')),
    ('How do the narrow and wide channels differ?',('the narrow','wide channels')),
    ('What are the similarities between the cedar and the ash panels?',('the cedar','the ash panels')),
    ('What does 08:15 mean for the opening crew versus the closing crew?',('the opening crew','the closing crew')),
    ('Which is higher, the alpine reading or the coastal reading?',('the alpine reading','the coastal reading')),
])
def test_explicit_comparative_forms_preserve_both_label_spans(q,slots):
    plan=decompose_query(q,preserve_structured_operands=True)
    assert len(plan.requirements)==1 and plan.requirements[0].text==q
    assert plan.requirements[0].value_slots==slots
    assert plan.requirements[0].kind!='compare' and plan.requirements[0].dependencies==()


def test_two_explicit_question_marks_are_independent_top_level_boundaries():
    q='Where is the filter? Who installed it?'
    plan=decompose_query(q,preserve_structured_operands=True)
    assert [r.text for r in plan.requirements]==['Where is the filter?','Who installed it?']
    assert all(q[r.offset_start:r.offset_end]==r.text for r in plan.requirements)

@pytest.mark.parametrize('q',[
    'Does the handbook describe where the bolts fit and who installs them?',
    'What did the design group discover and what did they propose?',
])
def test_embedded_or_shared_subject_coordination_retains_complete_original(q):
    plan=decompose_query(q,preserve_structured_operands=True)
    assert len(plan.requirements)==1 and plan.requirements[0].text==q


def test_ambiguous_connector_never_creates_guessed_slots_or_ordinary_claim_route():
    q='Compare the airflow with the vent open and airflow without the vent open'
    plan=decompose_query(q,preserve_structured_operands=True)
    assert len(plan.requirements)==1
    r=plan.requirements[0]
    assert r.text==q and not r.value_slots and r.intent=='comparison'
    assert r.planning_reason=='ambiguous_comparison' and r.kind=='unbound'
