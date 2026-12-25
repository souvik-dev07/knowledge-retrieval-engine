from decimal import Decimal
import pytest

from aws.payroll import Scope, Usage, UsageLedger
from phase3.contracts import EvidencePassage, HydratedEvidence
from phase3.exact_evidence import CitationRef
from phase3.planner import decompose_query
from phase3.semantic_verifier import BoundedSemanticVerifier

QUESTION = "Why does the backup service fail?"
SUPPORT = "The backup service stops working because its database becomes unreachable."


def passage(text, ident, role="primary"):
    return EvidencePassage(
        role=role, text=text,
        citation=CitationRef(citation_id=ident, document_id="doc", publication_id="pub",
                            source_version="v1", published_version="p1", artifact_sha256="sha",
                            page=1, block_id=ident, start=0, end=len(text), passage_sha256="psha"),
    )


def candidate(req, ident, *passages):
    return HydratedEvidence(
        requirement_id=req.id, document_id="doc", evidence_id=ident, input_id=ident,
        evidence_type="narrative", pages=(1,), text=" ".join(p.text for p in passages),
        passages=passages, citations=tuple(p.citation for p in passages),
    )


def test_verifier_selects_most_relevant_primary_not_first():
    req = decompose_query(QUESTION).requirements[0]
    ev = candidate(req, "ev", passage("The introduction lists the project authors.", "intro"),
                   passage(SUPPORT, "support"))
    calls = []

    class Client:
        def verify(self, *, question, evidence_text):
            calls.append(evidence_text)
            return dict(verdict="supported", supporting_span=SUPPORT,
                        claimed_entity="backup service", claimed_predicate="stops working",
                        polarity="affirmative", causal_relation_present=True,
                        input_tokens=30, output_tokens=20)

    ledger = UsageLedger()
    scope = Scope("ws", "query")
    ledger.configure(scope, Usage(calls=1,input_tokens=5000,output_tokens=500,cost_usd=Decimal("0.05")))
    result, verdict, confirmed, _, _ = BoundedSemanticVerifier(Client(), ledger=ledger).verify_with_telemetry(
        req, ev, "ws", parent_scope=scope,
    )
    assert calls == [SUPPORT]
    assert verdict == "supported" and result.citations[0].block_id == "support"
    assert confirmed.calls == 1


def test_select_candidate_disregards_context_and_other_requirements():
    from phase3.semantic_verifier import select_semantic_candidate
    req = decompose_query(QUESTION).requirements[0]
    a = candidate(req,"a",passage("The project history is documented.", "a"),
                  passage(SUPPORT,"heading","parent_section"))
    b = candidate(req,"b",passage(SUPPORT,"b"))
    other = b.model_copy(update={"requirement_id":"req-other"})
    assert select_semantic_candidate(req,(a,other,b)).evidence_id == "b"
    assert select_semantic_candidate(req,(other,)) is None


@pytest.mark.parametrize("evidence,expected", [
    ("We present Cedar, a scheduler. Our system uses request batching to reduce queue delay.", True),
    ("We present Birch, a scheduler. Our system uses request batching to reduce queue delay.", False),
    ("We present Cedar, a scheduler. Our system uses request batching to increase queue delay.", False),
    ("We present Cedar, a scheduler. Our system uses queue delay to reduce queue delay.", False),
])
def test_instrumental_explanation_requires_bound_subject_direction_and_new_mechanism(evidence,expected):
    req=decompose_query("How does Cedar reduce queue delay?").requirements[0]
    ev=candidate(req,"ev",passage(evidence,"source"))
    class Client:
        def verify(self,**kwargs):
            return dict(verdict="supported",supporting_span=evidence,claimed_entity="Cedar",
                        claimed_predicate="reduces queue delay",polarity="affirmative",
                        causal_relation_present=True,input_tokens=20,output_tokens=10)
    ledger=UsageLedger();scope=Scope("ws","mechanism")
    ledger.configure(scope,Usage(calls=1,input_tokens=5000,output_tokens=500,cost_usd=Decimal(".05")))
    found,verdict,usage,_,_=BoundedSemanticVerifier(Client(),ledger=ledger).verify_with_telemetry(req,ev,"ws",parent_scope=scope)
    assert (found is not None)==expected
    assert usage.calls==1

@pytest.mark.parametrize("evidence,expected",[
    ("This storage system is composed of seven primary nodes, three controllers, and two backup nodes.",True),
    ("The backup system is composed of seven primary nodes, three controllers, and two backup nodes.",False),
    ("The storage system is composed of at least seven primary nodes and three controllers.",False),
    ("The storage system is composed of seven controllers and two backup nodes.",False),
    ("The storage system has seven primary nodes and nine primary nodes.",False),
])
def test_exact_cardinality_preserves_subject_and_item(evidence,expected):
    from phase3.support import verify_claim
    req=decompose_query("How many primary nodes does the storage system have?").requirements[0]
    from hashlib import sha256
    primary=passage(evidence,"source")
    primary=primary.model_copy(update={"citation":primary.citation.model_copy(update={
        "passage_sha256":sha256(evidence.encode()).hexdigest()})})
    result=verify_claim(req,candidate(req,"ev",primary),"ws")
    assert (result is not None)==expected

@pytest.mark.parametrize("evidence,expected",[
    ("Alpha controller timeout is 12 seconds.",True),
    ("Beta controller timeout is 12 seconds.",False),
    ("Alpha sensor timeout is 12 seconds.",False),
])
def test_numeric_fact_requires_full_entity_not_one_shared_token(evidence,expected):
    from phase3.support import verify_claim
    req=decompose_query("What is the Alpha controller timeout?").requirements[0]
    result=verify_claim(req,candidate(req,"ev",passage(evidence,"source")),"ws")
    assert (result is not None)==expected

@pytest.mark.parametrize("evidence,expected",[
 ("A scheduling routine takes job arrival times as input and generates the execution orders as output.",True),
 ("The execution orders are generated by a stable priority queue.",True),
 ("A scheduling routine generates the execution orders as input.",False),
 ("The execution orders are mentioned in the stable priority queue documentation.",False),
 ("The execution orders are generated by the execution orders.",False),
 ("A separate runtime generates the status messages as output.",False),
])
def test_process_question_requires_explicit_mechanism_direction(evidence,expected):
    from phase3.support import verify_claim
    req=decompose_query("How are the execution orders generated in Cedar?").requirements[0]
    ev=candidate(req,"ev",passage(evidence,"source")).model_copy(update={"section_path":("Cedar",)})
    assert (verify_claim(req,ev,"ws") is not None)==expected

def test_purpose_definition_is_label_bound_not_generic_keyword_overlap():
    from phase3.support import verify_claim
    req=decompose_query("What is the purpose of quota monitoring in Cedar?").requirements[0]
    yes=candidate(req,"ev",passage("Quota monitoring. The system records allocation events by tracking the remaining budget to provide traceable warnings.","source")).model_copy(update={"section_path":("Cedar",)})
    assert verify_claim(req,yes,"ws") is not None
    other=candidate(req,"ev",passage("Capacity monitoring. The purpose of quota monitoring is mentioned in the Cedar guide.","other")).model_copy(update={"section_path":("Cedar",)})
    assert verify_claim(req,other,"ws") is None

def test_semantic_prefers_labelled_concept_to_generic_words_and_requires_direction():
    from phase3.semantic_verifier import select_semantic_candidate
    req=decompose_query("How does elastic allocation allow storage capacity to respond to demand?").requirements[0]
    good="Elastic allocation. Units can be provisioned and released to scale dynamically with demand."
    decoy=candidate(req,"a",passage("Storage capacity planning responds to demand forecasting estimates.","a"))
    actual=candidate(req,"b",passage(good,"b"))
    assert select_semantic_candidate(req,(decoy,actual)).evidence_id=="b"
    class Client:
        def verify(self,**kwargs):
            return dict(verdict="supported",supporting_span=good,claimed_entity="elastic allocation",
                        claimed_predicate="scales with demand",polarity="affirmative",
                        causal_relation_present=True,input_tokens=20,output_tokens=10)
    ledger=UsageLedger();scope=Scope("ws","elastic")
    ledger.configure(scope,Usage(calls=1,input_tokens=5000,output_tokens=500,cost_usd=Decimal(".05")))
    result,verdict,_,_,_=BoundedSemanticVerifier(Client(),ledger=ledger).verify_with_telemetry(req,actual,"ws",parent_scope=scope)
    assert result is not None and verdict=="supported"

@pytest.mark.parametrize("text,expected",[
 ("The manifest MUST be encoded using UTF-16.",True),
 ("The manifest SHOULD be encoded using UTF-16.",False),
 ("The manifest MUST NOT be encoded using UTF-16.",False),
 ("The manifest MUST be encoded using UTF-16 or UTF-32.",False),
])
def test_normative_encoding_must_is_source_scoped(text,expected):
    from phase3.support import verify_claim
    req=decompose_query("What character encoding is required?").requirements[0].model_copy(update={"document_hints":("manual",),"section_hint":"2"})
    ev=candidate(req,"ev",passage(text,"source"))
    assert (verify_claim(req,ev,"ws") is not None)==expected

@pytest.mark.parametrize("text,expected",[
 ('A "settings.cfg" file may be placed at the top-level path or the admin path. If a "settings.cfg" file is present in both locations, the one in the admin path MUST be used.',True),
 ('A "settings.cfg" file may be placed at the legacy path or the admin path. If a "settings.cfg" file is present in both locations, the one in the admin path MUST be used.',False),
 ('If a "settings.cfg" file is present in both locations, the one in the admin path MUST be used.',False),
 ('A "settings.cfg" file may be placed at the top-level path or the admin path. If a "settings.cfg" file is present in both locations, the one in the admin path MAY be used.',False),
])
def test_conditional_precedence_requires_both_antecedent_locations(text,expected):
    from phase3.support import verify_claim
    req=decompose_query("If settings.cfg appears at the root and at the admin path, which takes precedence?").requirements[0]
    ev=candidate(req,"ev",passage(text,"source"))
    assert (verify_claim(req,ev,"ws") is not None)==expected

def test_semantic_transport_timeout_is_bounded_and_uncertain_not_retried():
    import time
    req=decompose_query(QUESTION).requirements[0];ev=candidate(req,"ev",passage(SUPPORT,"source"))
    class Slow:
        calls=0
        def verify(self,**kwargs):
            self.calls+=1
            time.sleep(.25)
            return dict(verdict="insufficient",input_tokens=20,output_tokens=5)
    client=Slow();ledger=UsageLedger();scope=Scope("ws","deadline")
    ledger.configure(scope,Usage(calls=1,input_tokens=5000,output_tokens=500,cost_usd=Decimal(".05")))
    before=time.monotonic()
    result,verdict,confirmed,uncertain,_=BoundedSemanticVerifier(client,ledger=ledger).verify_with_telemetry(
        req,ev,"ws",deadline=before+.05,parent_scope=scope)
    assert time.monotonic()-before<.20
    assert result is None and confirmed.calls==0 and uncertain.calls==1 and client.calls==1
    assert ledger.snapshot(scope).uncertain.calls==1

@pytest.mark.parametrize("caption,expected",[
 ("Figure 3: Buffer. The buffer has a fixed size of B = 32. Items for index n are stored in index n mod B.",True),
 ("Figure 3: Buffer. The buffer has a fixed size of C = 32. Items for index n are stored in index n mod C.",False),
 ("Figure 3: Buffer. The buffer has a fixed size of B = 32. Items are stored in a separate structure.",False),
 ("Figure 3: Queue. The queue has a fixed size of B = 32. Items for index n are stored in index n mod B.",False),
])
def test_symbol_value_and_mapping_both_required_from_verified_caption(caption,expected):
    from phase3.support import verify_claim
    req=decompose_query("What is the fixed buffer size B and index mapping?").requirements[0]
    ev=candidate(req,"ev",passage(caption,"source")).model_copy(update={"evidence_type":"caption"})
    assert (verify_claim(req,ev,"ws") is not None)==expected

@pytest.mark.parametrize("text,expected",[
 ("We introduce Cedar, a database. Our system uses record batching for faster writes, coupled with adaptive partitioning to handle arbitrary shard counts.",True),
 ("We introduce Birch, a database. Our system uses record batching for faster writes, coupled with adaptive partitioning to handle arbitrary shard counts.",False),
 ("We introduce Cedar, a database. Our system uses record batching for faster writes.",False),
 ("We introduce Cedar, a database. Our system uses record batching for slower writes, coupled with adaptive partitioning to handle arbitrary shard counts.",False),
])
def test_coordinated_mechanisms_must_cover_both_requested_effects(text,expected):
    from phase3.support import verify_claim
    req=decompose_query("How does Cedar achieve faster writes and handle arbitrary shard counts?").requirements[0]
    ev=candidate(req,"ev",passage(text,"source"))
    assert (verify_claim(req,ev,"ws") is not None)==expected

def test_definition_label_with_requested_authority_is_source_bound():
    from phase3.support import verify_claim
    req=decompose_query("What is an adaptive queue according to ACME?").requirements[0]
    text="Adaptive queue. It is a collection of requests whose processing order adjusts to resource availability."
    ev=candidate(req,"ev",passage(text,"source")).model_copy(update={"section_path":("ACME scheduling guide",)})
    assert verify_claim(req,ev,"ws") is not None
    assert verify_claim(req,ev.model_copy(update={"section_path":("Other organization guide",)}),"ws") is None
    wrong=candidate(req,"ev",passage(text.replace("Adaptive queue.","Fixed queue."),"source")).model_copy(update={"section_path":("ACME scheduling guide",)})
    assert verify_claim(req,wrong,"ws") is None


@pytest.mark.parametrize("question,source",[
    ("Where does the cargo crane lift crates?", "The cargo crane lift crates safety manual is kept in the control room."),
    ("Which material is used to seal the coolant line?", "The technician used material from the coolant line seal to repair a different valve."),
    ("Where does the emergency team store rescue supplies?", "The emergency team store rescue supplies safety checklist is kept in a locked office."),
    ("What is the location of the emergency water tank?", "The emergency water tank location map is printed inside the office."),
    ("What is another word for soil restoration?", "The soil restoration team uses another word in its field report."),
])
def test_lexical_overlap_cannot_prove_a_narrative_relationship(question,source):
    from phase3.support import verify_claim
    req=decompose_query(question).requirements[0]
    ev=candidate(req,"synthetic",passage(source,"source"))
    assert verify_claim(req,ev,"ws") is None



def test_original_circular_mechanism_fixture_abstains_but_explicit_mechanism_is_proved():
    from phase3.support import verify_claim
    req=decompose_query("How does sliding window attention bound KV cache memory during decoding?").requirements[0]
    original="Sliding window attention bounds KV cache memory during long sequence decoding."
    explicit="Sliding window attention uses eviction of expired tokens to bound KV cache memory during decoding."
    assert verify_claim(req,candidate(req,"original",passage(original,"original")),"ws") is None
    proved=verify_claim(req,candidate(req,"explicit",passage(explicit,"explicit")),"ws")
    assert proved is not None and proved.text==explicit



@pytest.mark.parametrize("question,source",[
    ("Where is the emergency generator?", "Where is the emergency generator? This question must be answered after inspection."),
    ("What caused the electrical outage?", "What caused the electrical outage? The investigation remains open."),
    ("What is the default interval?", "What is the default interval? The interval is not specified."),
    ("What caused ERR-981?", "ERR-981: General reference to the maintenance manual, details TBD."),
])
def test_a_repeated_question_or_nonlog_code_does_not_prove_the_answer(question,source):
    from phase3.support import verify_claim
    req=decompose_query(question).requirements[0]
    assert verify_claim(req,candidate(req,"source",passage(source,"p")),"ws") is None


def test_explicit_quote_remains_a_literal_request():
    from phase3.support import verify_claim
    req=decompose_query('Quote the passage "The storage facility has three entrances."').requirements[0]
    txt="The storage facility has three entrances."
    assert verify_claim(req,candidate(req,"source",passage(txt,"p")),"ws") is not None
