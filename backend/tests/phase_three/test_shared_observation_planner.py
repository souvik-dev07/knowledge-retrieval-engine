"""New cross-domain planning probes. These are development tests, not the final holdout."""
import pytest
from phase3.planner import decompose_query

@pytest.mark.parametrize("question",[
    "What was the current in the first winding versus the second winding?",
    "Compare daytime pressure with nighttime pressure",
    "How many samples passed for quartz vs slate?",
    "What range of costs was observed between coastal and inland routes?",
    "What is the share among initial participants versus returning participants?",
    "Compare blue and green valves",
    "Which band was used for indoor sensors versus outdoor sensors?",
    "What temperature range was measured between the upper and lower shelf?",
    "Compare March shipments against April shipments",
    "What lengths were recorded for cable A versus cable B?",
])
def test_two_observations_remain_shared(question):
    plan=decompose_query(question,preserve_structured_operands=True)
    assert len(plan.requirements)==1
    r=plan.requirements[0]
    assert r.text==question and len(r.value_slots)==2 and all(r.value_slots) and not r.dependencies

@pytest.mark.parametrize("question",[
    "What was the primary cause of the outage?", "Which tools did the crew borrow?",
    "How much current passes through the spare resistor?", "What does the intake inspection cover?",
    "Where is the filter on the east pump?", "When was the ledger printed?",
    "What is the difference in stock between Oak and Elm?", "Calculate the ratio of red to green tiles",
    "What do the navy and amber markings identify?", "Which pilot and operator signed the report?",
])
def test_single_facts_or_calculations_do_not_create_independent_fragment(question):
    p=decompose_query(question,preserve_structured_operands=True)
    assert len(p.requirements)==1 and not p.requirements[0].value_slots
    assert p.requirements[0].text==question

@pytest.mark.parametrize("question",[
    "What is the motor voltage and how is the fuse replaced?",
    "Where is the intake and what filter does it use?",
    "Who inspected the east aisle and what did the report recommend?",
    "What did the cart weigh; what load did the trailer carry?",
    "How long was the trial and which crew supervised it?",
    "What governs admission; how are visitors recorded?",
    "Which valve failed and why was the inspection delayed?",
    "Which path is closed and how can cyclists reach the gate?",
    "Who led the rehearsal; which instruments were borrowed?",
    "What caused the interruption and which depot restored service?",
])
def test_independent_complete_questions_still_split(question):
    p=decompose_query(question,preserve_structured_operands=True)
    assert len(p.requirements)==2 and all(not r.value_slots for r in p.requirements)
    assert all(question[r.offset_start:r.offset_end]==r.text for r in p.requirements)
