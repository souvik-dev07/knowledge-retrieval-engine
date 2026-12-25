"""Synthetic protocol regressions, independent of all qualification documents."""
from decimal import Decimal

import pytest

from aws.payroll import Scope, Usage, UsageLedger
from phase3.planner import decompose_query
from phase3.semantic_verifier import BoundedSemanticVerifier
from phase3.semantic_transport import BedrockSemanticVerifierClient
from tests.phase_three.test_semantic_candidate_selection import candidate, passage


def _verify(question, text, verdict, *, grouped=True):
    req = decompose_query(question).requirements[0]
    ev = candidate(req, "e", passage(text, "synthetic"))

    class Client:
        grouped_source_spans = grouped
        numbered_source_spans = grouped
        grouped_interval_ids = grouped
        grouped_quote_fallback = grouped

        def verify_candidates(self, **kwargs):
            return verdict

        def verify(self, **kwargs):
            return verdict

    ledger = UsageLedger()
    parent = Scope("ws", "contract")
    ledger.configure(parent, Usage(calls=1, input_tokens=15000, output_tokens=300, cost_usd=Decimal(".05")))
    diagnostics = {}
    result = BoundedSemanticVerifier(Client(), ledger=ledger).verify_with_telemetry(
        req, ev, "ws", parent_scope=parent,
        candidate_pool=(ev,) if grouped else (), diagnostics=diagnostics,
    )
    return result, diagnostics


@pytest.mark.parametrize("quote,expected", [
    ("The ceramic kiln is installed in the north workshop.", True),
    ("The ceramic kiln is installed in the west workshop.", False),
    ("north workshop", False),
    ("", False),
])
def test_invalid_interval_accepts_only_unique_complete_source_sentence(quote, expected):
    raw = dict(verdict="supported", candidate_id="C1", first_sentence_id="S99",
               last_sentence_id="S99", supporting_span=quote, claimed_entity="ceramic kiln",
               claimed_predicate="installed", causal_relation_present=False,
               polarity="affirmative", input_tokens=50, output_tokens=20)
    (ev, verdict, confirmed, uncertain, _), diagnostics = _verify(
        "Where is the ceramic kiln installed?",
        "The ceramic kiln is installed in the north workshop. The storage cabinet is painted red.", raw,
    )
    assert confirmed.calls == 1 and uncertain.calls == 0
    assert (ev is not None) == expected
    if expected:
        assert verdict == "supported" and ev.text == quote
        assert ev.citations[0].block_id == "synthetic"
        assert diagnostics["locator_recovery"] == "exact_source_sentence"


def test_invalid_locator_cannot_resolve_repeated_identical_sentences():
    raw = dict(verdict="supported", candidate_id="C1", first_sentence_id="S98",
               last_sentence_id="S99", supporting_span="The ceramic kiln is installed in the north workshop.",
               claimed_entity="ceramic kiln", claimed_predicate="installed",
               causal_relation_present=False, polarity="affirmative", input_tokens=50, output_tokens=20)
    (ev, verdict, *_), _ = _verify(
        "Where is the ceramic kiln installed?",
        "The ceramic kiln is installed in the north workshop. The ceramic kiln is installed in the north workshop.", raw,
    )
    assert ev is None and verdict == "insufficient"


@pytest.mark.parametrize("value", ["false", "true", 1, {}, []])
def test_nonboolean_provider_cannot_be_coerced_into_causal_proof(value):
    text = "The ceramic kiln stopped working because its temperature sensor failed."
    raw = dict(verdict="supported", supporting_span=text, claimed_entity="ceramic kiln",
               claimed_predicate="stopped working", causal_relation_present=value,
               polarity="affirmative", input_tokens=50, output_tokens=20)
    (ev, verdict, confirmed, _, _), diag = _verify("Why did the ceramic kiln stop working?", text, raw, grouped=False)
    assert ev is None and verdict == "insufficient" and confirmed.calls == 1
    assert diag["reason"] == "malformed_verdict"


def test_transport_exposes_valid_locator_enums_and_explicit_quote_fallback():
    class Bedrock:
        def converse(self, **kwargs):
            self.kwargs = kwargs
            return {"stopReason": "tool_use", "usage": {"inputTokens": 50, "outputTokens": 20},
                    "output": {"message": {"content": [{"toolUse": {
                        "name": "record_evidence_verdict", "input": {"verdict": "insufficient"}
                    }}]}}}
    backend = Bedrock()
    client = BedrockSemanticVerifierClient(backend)
    client.verify_candidates(question="Where is the kiln?", candidates=[
        {"candidate_id": "C1", "source_group": True, "sentences": [{"id": "S1", "text": "The kiln is here."}]},
        {"candidate_id": "C2", "source_group": True, "sentences": [{"id": "S1", "text": "The cabinet is here."}, {"id": "S2", "text": "It is red."}]},
    ])
    schema = backend.kwargs["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert set(schema["properties"]["candidate_id"]["enum"]) == {"", "C1", "C2"}
    assert set(schema["properties"]["first_sentence_id"]["enum"]) == {"", "S1", "S2"}
    assert "supporting_span" in schema["properties"]
    assert client.grouped_quote_fallback is True


@pytest.mark.parametrize("question,expected", [
    ("Who designed the pressure level sensor?", "lookup"),
    ("Where is the ventilation rate controller installed?", "lookup"),
    ("What is the purpose of the flow rate monitor?", "definition"),
    ("What is the operating principle of the concentration meter?", "definition"),
    ("What is the pressure level?", "numeric"),
    ("How much is the delay?", "numeric"),
    ("What is the timeout?", "numeric"),
    ("How does the level sensor work?", "cause"),
])
def test_metric_words_do_not_override_requested_relation(question, expected):
    assert decompose_query(question).requirements[0].intent == expected


def test_location_request_does_not_require_an_unrelated_number():
    text = "The ventilation rate controller is installed above the heating cabinet."
    raw = dict(verdict="supported", supporting_span=text,
               claimed_entity="ventilation rate controller", claimed_predicate="installed above",
               polarity="affirmative", causal_relation_present=False, input_tokens=50, output_tokens=20)
    (ev, verdict, confirmed, _, _), _ = _verify(
        "Where is the ventilation rate controller installed?", text, raw, grouped=False,
    )
    assert ev is not None and verdict == "supported" and confirmed.calls == 1
