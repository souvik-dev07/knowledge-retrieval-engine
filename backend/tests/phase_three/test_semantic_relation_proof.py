"""Adversarial exact-source/provider-verdict cases with synthetic subjects."""
from decimal import Decimal

import pytest

from aws.payroll import Scope, Usage, UsageLedger
from phase3.planner import decompose_query
from phase3.semantic_verifier import BoundedSemanticVerifier
from tests.phase_three.test_semantic_candidate_selection import candidate, passage


@pytest.mark.parametrize("question,source,entity,predicate,expected", [
    ("When did the art gallery open?", "The art gallery displayed ceramics during 1987.",
     "art gallery", "opened in 1987", False),
    ("When did the art gallery open?", "The art gallery opened in 1987.",
     "art gallery", "opened in 1987", True),
    ("When did the art gallery open?", "The art gallery opened after a collector arrived in 1987.",
     "art gallery", "opened in 1987", False),
    ("What did the forestry lab acquire?", "Another institute acquired the forestry lab.",
     "forestry lab", "acquired institute", False),
    ("What did the forestry lab acquire?", "The forestry lab acquired a portable sensor.",
     "forestry lab", "acquired sensor", True),
    ("What did the forestry lab acquire?", "The forestry lab did not acquire a portable sensor.",
     "forestry lab", "acquired sensor", False),
    ("Where is the gantry crane?", "The gantry crane is beside the freight door.",
     "gantry crane", "located", True), # verified location relation; no lexical synonym required
    ("Where is the gantry crane installed?", "The gantry crane is discussed inside the warehouse.",
     "gantry crane", "installed inside", False),
    ("Who designed the thermal valve?", "The thermal valve designed a new enclosure.",
     "thermal valve", "designed", False),
    ("Who designed the thermal valve?", "An engineer designed the thermal valve.",
     "thermal valve", "designed", True),
    ("What is the vessel pressure level?", "The vessel pressure level changes when the sensor operates at 10 volts.",
     "vessel", "pressure level 10", False),
    ("What is the vessel pressure level?", "The vessel pressure level is 10 Pa.",
     "vessel", "pressure level 10 Pa", True),
    ("What is the vessel pressure level?", "The vessel pressure level changes while the pipe pressure level is 10 Pa.",
     "vessel", "pressure level 10 Pa", False),
    ("Who designed the thermal valve?", "The thermal valve was designed by an engineer.",
     "thermal valve", "designed", True),
    ("When did the art gallery open?", "The art gallery opened in May 1987.",
     "art gallery", "opened", True),
])
def test_literal_quote_and_provider_supported_cannot_replace_bound_relation(question, source, entity, predicate, expected):
    req = decompose_query(question).requirements[0]
    ev = candidate(req, "e", passage(source, "source"))

    class Client:
        calls = 0

        def verify(self, **kwargs):
            self.calls += 1
            return dict(verdict="supported", supporting_span=source, claimed_entity=entity,
                        claimed_predicate=predicate, polarity="affirmative", causal_relation_present=False,
                        input_tokens=50, output_tokens=20)

    ledger = UsageLedger()
    parent = Scope("ws", "query")
    ledger.configure(parent, Usage(calls=1, input_tokens=15000, output_tokens=300, cost_usd=Decimal(".05")))
    client = Client()
    result, verdict, confirmed, _, _ = BoundedSemanticVerifier(client, ledger=ledger).verify_with_telemetry(
        req, ev, "ws", parent_scope=parent,
    )
    assert client.calls == 1 and confirmed.calls == 1
    assert (verdict == "supported") == expected
    assert (result is not None) == expected
