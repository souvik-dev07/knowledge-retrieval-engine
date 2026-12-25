from phase3.support_question_guards import explicit_question_constraints_match,numbered_references_match,explicit_role_matches


def test_numbered_reference_rejects_other_edition_and_preserves_roman_alias():
    question='Who managed the Lunar Survey 2 before launch?'
    assert numbered_references_match(question,'The director managed Lunar Survey II before launch.')
    assert not numbered_references_match(question,'The director managed Lunar Survey I before launch.')
    assert not numbered_references_match(question,'The director managed the earlier Lunar Survey before launch.')
    assert not numbered_references_match(question,'Lunar Survey I and Lunar Survey II had different directors.')
    assert numbered_references_match('What did phase 3 introduce?', 'Phase III introduced monitoring.')
    assert numbered_references_match('What is the capacity of a container?', 'The capacity is 12 units.')


def test_explicit_role_rejects_shared_words_but_different_relation():
    question='Which items are marked as restricted by the inspector?'
    assert explicit_role_matches(question,'Credential items were marked as restricted by the inspector.')
    assert not explicit_role_matches(question,'Ordinary items are distinguished from restricted goods by the inspector.')
    assert not explicit_role_matches(question,'The inspector marked ordinary goods as approved and restricted goods separately.')
    assert explicit_question_constraints_match('Where is the inspection station?', 'The inspection station is in the east wing.')


def test_numbered_natural_question_can_reach_semantic_fallback_but_exact_code_does_not():
    from phase3.planner import decompose_query
    from phase3.support_question_guards import semantic_fallback_eligible
    req=decompose_query("Who directed Lunar Survey 2 before launch?").requirements[0]
    assert req.kind=="lookup" and semantic_fallback_eligible(req)
    req=decompose_query("Find error ERR-4017").requirements[0]
    assert not semantic_fallback_eligible(req)


def test_short_named_subject_and_prepositional_question_not_unbound():
    from phase3.planner import decompose_query
    from phase3.support_question_guards import semantic_fallback_eligible
    req=decompose_query("Who was Ada?").requirements[0]
    assert req.planning_reason is None and req.entity_constraints==("Ada",)
    assert decompose_query("What is it?").requirements[0].planning_reason=="ambiguous_requirement"
    req=decompose_query("At what angle did the Phase 2 sensor rotate?").requirements[0]
    assert semantic_fallback_eligible(req)


def test_scope_of_negation_distinguishes_negative_condition_from_denied_relation():
    from phase3.support_question_guards import negative_evidence_conflicts,question_requests_negative_relation
    assert not negative_evidence_conflicts('What condition triggers the inspection alert?', 'triggers alert', 'The inspection alert triggers when the sensor does not report its heartbeat.')
    assert negative_evidence_conflicts('What alarms does the detector trigger?', 'triggers alarms', 'The detector does not trigger alarms during maintenance.')
    assert negative_evidence_conflicts('What is the current balance?', 'balance', 'There is no evidence for the current balance.')
    assert question_requests_negative_relation('Which feature does the interface lack?')
    assert not question_requests_negative_relation('What does a non-violent protest encourage?')
