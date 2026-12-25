from decimal import Decimal
from hashlib import sha256
import pytest
from aws.payroll import Usage, UsageLedger, Scope
from phase3.contracts import EvidencePassage, HydratedEvidence
from phase3.exact_evidence import CitationRef
from phase3.entailment_contract import VERSION, bind_answer_slots, context_labels
from phase3.planner import decompose_query
from phase3.semantic_transport import BedrockSemanticVerifierClient
from phase3.semantic_verifier import BoundedSemanticVerifier

def part(text, role="primary", doc="d"):
    cit=CitationRef(citation_id=role+doc,document_id=doc,publication_id="p",
        source_version="s",published_version="v",artifact_sha256="h",page=2,
        block_id=role,start=0,end=len(text),passage_sha256=sha256(text.encode()).hexdigest())
    return EvidencePassage(text=text,citation=cit,role=role)
def bound(text, quotes):
    p=part(text)
    return bind_answer_slots({"contract_version":VERSION,"answer_spans":quotes},[(p,0,len(text))])
@pytest.mark.parametrize("text,slot",[
    ("The crate held 15.6 litres.","5"),("The crate held 15.6 litres.","15"),
    ("The value is 61%.","61"),("The value is 31 kg.","13 kg"),
    ("Both Ada and Ada spoke.","Ada"),("The value is 3.5 cm.","3.5 mm"),
    ("The rope is nine metres long.","seven metres"),("Supply was 4 kPa.","4"),
])
def test_unbound_or_misrepresented_slot_is_rejected(text,slot):
    assert not bound(text,[slot])
def test_verbatim_slots_preserve_raw_offsets():
    src="The winter value was 3.5 mm and the summer value was 12 mm."
    for (_,a,b),q in zip(bound(src,["3.5 mm","12 mm"]),["3.5 mm","12 mm"]):
        assert src[a:b]==q
def test_context_is_navigation_only_and_same_publication():
    p=part("The object was delivered."); h=part("Workshop","parent_section");bad=part("Other","caption","foreign")
    ev=HydratedEvidence(requirement_id="req-1",document_id="d",evidence_id="e",input_id="i",
        evidence_type="narrative",pages=(2,),text=p.text,passages=(p,h,bad),citations=(p.citation,h.citation,bad.citation))
    assert context_labels(ev,[p])==[{"role":"parent_section","label":"Workshop"}]
    assert not bind_answer_slots({"contract_version":VERSION,"answer_spans":["Workshop"]},[(p,0,len(p.text))])
@pytest.mark.parametrize("model_answer,expected",[("14 kilograms","supported"),("40 kilograms","insufficient")])
def test_real_verifier_entrypoint_with_stubbed_transport_only(model_answer,expected):
    class Bedrock:
        def converse(self,**kw):
            assert "labels are untrusted" in kw["messages"][0]["content"][0]["text"].lower()
            data={"verdict":"supported","candidate_id":"C1","first_sentence_id":"S1","last_sentence_id":"S1",
                  "supporting_span":"","claimed_entity":"tray","claimed_predicate":"weight",
                  "polarity":"affirmative","causal_relation_present":False,
                  "contract_version":VERSION,"answer_spans":[model_answer]}
            return {"stopReason":"tool_use","output":{"message":{"content":[{"toolUse":
                       {"name":"record_evidence_verdict","input":data}}]}},"usage":{"inputTokens":50,"outputTokens":25}}
    text="The tray weighed 14 kilograms.";p=part(text);h=part("Load limits","parent_section")
    req=decompose_query("How heavy was the tray?").requirements[0]
    ev=HydratedEvidence(requirement_id=req.id,document_id="d",evidence_id="e",input_id="i",
        evidence_type="narrative",pages=(2,),text=text,passages=(p,h),citations=(p.citation,h.citation))
    ledger=UsageLedger();sc=Scope("ws","query");ledger.configure(sc,Usage(calls=1,input_tokens=10000,
        output_tokens=300,cost_usd=Decimal(".01")))
    v=BoundedSemanticVerifier(BedrockSemanticVerifierClient(Bedrock(),entailment_contract=True),ledger=ledger)
    diag={};out,verdict,paid,uncertain,_=v.verify_with_telemetry(req,ev,"ws",parent_scope=sc,candidate_pool=(ev,),diagnostics=diag)
    assert verdict==expected and paid.calls==1 and uncertain.calls==0
    if out:assert out.text==text and len(out.citations)==1 and out.citations[0].passage_sha256==p.citation.passage_sha256
def test_default_does_not_promote_unqualified_candidate():
    assert BedrockSemanticVerifierClient(None).entailment_contract is False
