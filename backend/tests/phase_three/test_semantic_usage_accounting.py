from decimal import Decimal

import pytest

from aws.payroll import Scope, Usage, UsageLedger
from phase3.contracts import EvidencePassage, HydratedEvidence
from phase3.exact_evidence import CitationRef
from phase3.planner import decompose_query
from phase3.semantic_verifier import BoundedSemanticVerifier


@pytest.mark.parametrize("reported_usage", [{}, {"input_tokens": 50, "output_tokens": 300}])
def test_missing_or_over_budget_semantic_usage_is_not_accepted(reported_usage):
    text = "The backup service stops working because its database becomes unreachable."
    req = decompose_query("Why does the backup service fail?").requirements[0]
    cit = CitationRef(
        citation_id="cit", document_id="doc", publication_id="pub",
        source_version="v1", published_version="p1", artifact_sha256="sha",
        page=1, block_id="block", start=0, end=len(text), passage_sha256="psha",
    )
    candidate = HydratedEvidence(
        requirement_id=req.id, document_id="doc", evidence_id="ev", input_id="in",
        evidence_type="narrative", pages=(1,), text=text,
        passages=(EvidencePassage(role="primary", text=text, citation=cit),),
        citations=(cit,),
    )

    class MissingUsage:
        def verify(self, **kwargs):
            return {"verdict": "supported", "supporting_span": text,
                    "claimed_entity": "backup service", "claimed_predicate": "fails",
                    "polarity": "affirmative", "causal_relation_present": True, **reported_usage}

    ledger = UsageLedger()
    scope = Scope("ws", "query")
    ledger.configure(scope, Usage(calls=2, input_tokens=5000, output_tokens=500, cost_usd=Decimal("0.05")))
    verifier = BoundedSemanticVerifier(MissingUsage(), ledger=ledger)
    evidence, verdict, confirmed, uncertain, _ = verifier.verify_with_telemetry(
        req, candidate, "ws", parent_scope=scope,
    )
    assert evidence is None and verdict == "insufficient"
    if not reported_usage:
        assert confirmed.calls == 0
        assert uncertain.calls == 1
        assert ledger.snapshot(scope).uncertain == uncertain
    else:
        assert confirmed.calls == 1 and confirmed.output_tokens == 300
        assert uncertain.calls == 0
        assert ledger.snapshot(scope).confirmed == confirmed
        assert ledger.snapshot(scope).blocked


@pytest.mark.parametrize("payload", ["not json", "[]", '{"verdict":"supported"} trailing junk', '```json\n{"verdict":"supported"}\n``` trailing junk'])
def test_malformed_semantic_response_preserves_real_provider_usage(payload):
    from phase3.semantic_verifier import BedrockSemanticVerifierClient

    class FakeBedrock:
        def converse(self, **kwargs):
            return {"output": {"message": {"content": [{"text": payload}]}},
                    "usage": {"inputTokens": 123, "outputTokens": 12}}

    result = BedrockSemanticVerifierClient(FakeBedrock()).verify(
        question="What is the status?", evidence_text="The service is active.",
    )
    assert result["verdict"] == "insufficient"
    assert result["input_tokens"] == 123 and result["output_tokens"] == 12


def test_model_generated_token_counts_cannot_override_provider_usage():
    from phase3.semantic_verifier import BedrockSemanticVerifierClient

    class FakeBedrock:
        def converse(self, **kwargs):
            return {"output": {"message": {"content": [{
                "text": '{"verdict":"insufficient","input_tokens":1,"output_tokens":1}'
            }]}}, "usage": {"inputTokens": 200, "outputTokens": 20}}

    result = BedrockSemanticVerifierClient(FakeBedrock()).verify(
        question="What is the status?", evidence_text="The service is active.",
    )
    assert result["input_tokens"] == 200 and result["output_tokens"] == 20


def test_nova_single_json_code_fence_is_parsed_without_bypassing_verification():
    from phase3.semantic_verifier import BedrockSemanticVerifierClient

    class FakeBedrock:
        def converse(self, **kwargs):
            return {"output": {"message": {"content": [{
                "text": '```json\n{"verdict":"supported","supporting_span":"Blue."}\n```'
            }]}}, "usage": {"inputTokens": 102, "outputTokens": 72}}

    res = BedrockSemanticVerifierClient(FakeBedrock()).verify(
        question="What color?", evidence_text="Blue.",
    )
    assert res["verdict"] == "supported"
    assert res["supporting_span"] == "Blue."
    assert res["input_tokens"] == 102 and res["output_tokens"] == 72


def test_nova_pool_uses_structured_output_tool_one_call_and_authoritative_usage():
    from phase3.semantic_verifier import BedrockSemanticVerifierClient
    class Fake:
        def __init__(self):self.calls=[]
        def converse(self,**kw):
            self.calls.append(kw)
            return {'stopReason':'tool_use','usage':{'inputTokens':80,'outputTokens':24},'output':{'message':{'content':[{'toolUse':{'name':'record_evidence_verdict','input':{'verdict':'supported','candidate_id':'C1','supporting_span':'The system uses a checksum.','claimed_entity':'system','claimed_predicate':'uses checksum','polarity':'affirmative','causal_relation_present':False,'input_tokens':9999}}}]}}}
    fake=Fake();r=BedrockSemanticVerifierClient(fake).verify_candidates(question='What does the system use?',candidates=[{'candidate_id':'C1','text':'The system uses a checksum.'}])
    assert len(fake.calls)==1 and fake.calls[0]['toolConfig']['toolChoice']=={'tool':{'name':'record_evidence_verdict'}}
    assert r['verdict']=='supported' and r['candidate_id']=='C1' and r['input_tokens']==80 and r['output_tokens']==24


def test_unexpected_tool_name_fails_closed_with_measured_usage():
    from phase3.semantic_verifier import BedrockSemanticVerifierClient
    class Fake:
        def converse(self,**kw):return {'stopReason':'tool_use','usage':{'inputTokens':40,'outputTokens':9},'output':{'message':{'content':[{'toolUse':{'name':'external_action','input':{'verdict':'supported'}}}]}}}
    r=BedrockSemanticVerifierClient(Fake()).verify_candidates(question='What?',candidates=[{'candidate_id':'C1','text':'Some source.'}])
    assert r['verdict']=='insufficient' and r['input_tokens']==40 and r['output_tokens']==9
