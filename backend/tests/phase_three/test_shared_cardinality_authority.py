"""One narrow independent count authority through deterministic and semantic paths."""
from decimal import Decimal
from hashlib import sha256

import pytest
from pypdf import PdfWriter
from aws.payroll import Scope,Usage,UsageLedger
from phase3.planner import decompose_query
from phase3.semantic_transport import BedrockSemanticVerifierClient
from phase3.semantic_verifier import BoundedSemanticVerifier
from phase3.support import verify_claim
from phase3.retrieval import _operand_coverage
from tests.phase_three.test_source_local_temporal_spatial_proof import _part,_Bedrock
from tests.phase_three.test_semantic_candidate_selection import candidate

QUESTION="How many utility vans does the transit yard have?"
CORRECT="The transit yard has eleven utility vans."
WRONG="The transit yard leases space to a contractor that has eleven utility vans."


def _verifier(req,ev,*,first="S1",last="S1",pool=None,workspace="ws",experimental=False,answer_spans=None):
    raw={"verdict":"supported","candidate_id":"C1","first_sentence_id":first,"last_sentence_id":last,
         "supporting_span":"","claimed_entity":"transit yard","claimed_predicate":"has utility vans",
         "polarity":"affirmative","causal_relation_present":False}
    if experimental:
        raw.update(contract_version="single-entailment-v1",answer_spans=answer_spans)
    fake=_Bedrock(raw);client=BedrockSemanticVerifierClient(fake,entailment_contract=experimental)
    ledger=UsageLedger();scope=Scope("ws","count")
    ledger.configure(scope,Usage(calls=1,input_tokens=30000,output_tokens=300,cost_usd=Decimal(".05")))
    diag={}
    out,verdict,usage,uncertain,_=BoundedSemanticVerifier(client,ledger=ledger).verify_with_telemetry(
        req,ev,workspace,candidate_pool=pool if pool is not None else (ev,),parent_scope=scope,diagnostics=diag)
    assert not uncertain.calls
    return out,verdict,diag,len(fake.calls)


@pytest.mark.parametrize("source,expected",[
    (CORRECT,True),
    ("The transit yard comprises eleven utility vans, two cranes, and four pumps.",True),
    ("The transit yard comprises two cranes, four pumps, and eleven utility vans.",True),
    ("The transit yard has 11 utility vans.",True),
    ("The transit yard has zero utility vans.",True),
    (WRONG,False),
    ("The transit yard does not have eleven utility vans.",False),
    ("If renovation succeeds, the transit yard has eleven utility vans.",False),
    ("The transit yard has eleven utility vans if approval arrives.",False),
    ("The transit yard has eleven utility vans and two cranes if approval arrives.",False),
    ("The manager asked whether the transit yard has eleven utility vans.",False),
    ("The manager denied that the transit yard has eleven utility vans.",False),
    ("The transit yard has at least eleven utility vans.",False),
    ("The transit yard has eleven utility vans and twelve utility vans.",False),
    ("The transit yard has eleven utility vans and eleven utility vans.",False),
])
def test_same_count_claim_authority_for_deterministic_and_fake_semantic(source,expected):
    req=decompose_query(QUESTION).requirements[0];ev=candidate(req,"ev",_part(source))
    direct=verify_claim(req,ev,"ws")
    semantic,verdict,diag,calls=_verifier(req,ev)
    assert calls==1
    assert bool(direct)==expected
    assert bool(semantic)==expected and (verdict=="supported")==expected
    if expected:
        assert semantic.text==direct.text and diag["proof_contract"]=="source_bound_cardinality"


def test_selected_exact_interval_not_neighbor_or_unselected_statement():
    req=decompose_query(QUESTION).requirements[0]
    text="The supplier owns four utility vans. "+CORRECT+" The yard gate was painted."
    part=_part(text);ev=candidate(req,"ev",part)
    wrong,_,_,_=_verifier(req,ev,first="S1",last="S1")
    assert wrong is None
    proof,_,_,_=_verifier(req,ev,first="S2",last="S3")
    assert proof.text==CORRECT
    c=proof.passages[0].citation
    assert part.text[c.start-part.citation.start:c.end-part.citation.start]==CORRECT
    assert c.passage_sha256==sha256(CORRECT.encode()).hexdigest()
    no_workspace,_,diag,_=_verifier(req,ev,first="S2",last="S2",workspace=None)
    assert no_workspace is None and diag["reason"]=="cardinality_workspace_missing"


def test_digest_and_publication_mismatch_never_confer_proof():
    req=decompose_query(QUESTION).requirements[0]
    good=_part(CORRECT)
    corrupted=good.model_copy(update={"citation":good.citation.model_copy(update={"passage_sha256":"0"*64})})
    bad=candidate(req,"ev",corrupted)
    assert verify_claim(req,bad,"ws") is None
    assert _verifier(req,bad)[0] is None
    conflicting_pub=_part("The transit yard has eleven utility vans.","other")
    conflicting_pub=conflicting_pub.model_copy(update={"citation":conflicting_pub.citation.model_copy(update={"published_version":"other"})})
    mixed=candidate(req,"ev",good,conflicting_pub)
    assert verify_claim(req,mixed,"ws") is None
    assert _verifier(req,mixed)[0] is None
    literal=good.model_copy(update={"proof_scope":"literal_only"})
    assert verify_claim(req,candidate(req,"ev",literal),"ws") is None
    assert _verifier(req,candidate(req,"ev",literal))[0] is None


def _different_doc(req,text,doc):
    p=_part(text,doc)
    p=p.model_copy(update={"citation":p.citation.model_copy(update={"document_id":doc,"publication_id":doc})})
    return candidate(req,doc,p).model_copy(update={"document_id":doc})


def test_multiple_values_conflict_even_when_provider_selects_one_document():
    req=decompose_query(QUESTION).requirements[0]
    a=candidate(req,"a",_part(CORRECT))
    b=_different_doc(req,"The transit yard has 12 utility vans.","second")
    same=_different_doc(req,"The transit yard has 11 utility vans.","same")
    claims=[verify_claim(req,a,"ws"),verify_claim(req,b,"ws")]
    coverage,_=_operand_coverage(req,claims,("missing","no_verified_passage"),candidate_evidence=(a,b))
    assert coverage.status=="conflicting" and coverage.reason=="cardinality_relation_conflicting"
    assert _verifier(req,a,pool=(a,b))[0] is None
    coverage,_=_operand_coverage(req,[claims[0],verify_claim(req,same,"ws")],
        ("missing","no_verified_passage"),candidate_evidence=(a,same))
    assert coverage.status=="supported"
    internally_conflicting=_different_doc(req,CORRECT+" The transit yard has twelve utility vans.","third")
    assert verify_claim(req,internally_conflicting,"ws") is None
    coverage,_=_operand_coverage(req,[claims[0]],("missing","no_verified_passage"),
        candidate_evidence=(a,internally_conflicting))
    assert coverage.status=="conflicting"


def test_experimental_contract_keeps_original_answer_slot_check():
    req=decompose_query(QUESTION).requirements[0];ev=candidate(req,"ev",_part(CORRECT))
    out,_,diag,_=_verifier(req,ev,experimental=True,answer_spans=["fabricated answer"])
    assert out is None and diag["reason"]=="answer_slot_unbound"


@pytest.mark.parametrize("source,expected",[
    (WRONG,False),
    ("The transit yard may have eleven utility vans.",False),
    ("The manager asked whether the transit yard has eleven utility vans.",False),
    ("The transit yard has eleven utility vans and twelve utility vans.",False),
    (CORRECT,True),
])
def test_real_printed_source_phase1_to_slice5(tmp_path,source,expected):
    from tests.phase_one.synthetic_pdf_source import add_printed_text,source_box
    from phase1.publication.native_source_binding import bind_native_source
    from phase1.publication.coverage import annotate_blocks
    from phase3.slice5_retrieval import Slice5Retriever
    from phase3.synthesis_contracts import Slice5QueryRequest
    from test_slice4_structured import _setup,_publish_pdf,_auth
    pdf=tmp_path/"printed.pdf";writer=PdfWriter();writer.add_blank_page(600,300);writer.write(pdf)
    add_printed_text(pdf,{1:[(source,20,260,9)]})
    blocks=bind_native_source([{"id":"prose","page":1,"type":"paragraph","locator":["prose"],
        "bbox":source_box(pdf,1,source),"content":source}],pdf)
    digest=sha256(pdf.read_bytes()).hexdigest()
    annotate_blocks(blocks,{},"fixture",source_sha256=digest)
    assert blocks[0]["status"]=="evidence" and blocks[0]["native_text_source_proof_status"]=="verified"
    commits,kmap,lex,_,provider,boundary,pipeline,_=_setup(tmp_path)
    try:
        _publish_pdf(pipeline,tmp_path/"docs",workspace_id="ws_1",doc_id="novel",md=source,blocks=blocks)
        fake=_Bedrock({"verdict":"supported","candidate_id":"C1","first_sentence_id":"S1","last_sentence_id":"S1",
            "supporting_span":"","claimed_entity":"transit yard","claimed_predicate":"has utility vans",
            "polarity":"affirmative","causal_relation_present":False})
        ledger=UsageLedger()
        engine=Slice5Retriever(commits,kmap,lex,boundary,dataset_provider=provider,ledger=ledger,
            query_budget=Usage(calls=1,input_tokens=30000,output_tokens=300,cost_usd=Decimal(".05")),
            semantic_verifier=BoundedSemanticVerifier(BedrockSemanticVerifierClient(fake),ledger=ledger))
        out=engine.execute(_auth("ws_1"),Slice5QueryRequest(query=QUESTION))
        assert (out.status=="answered")==expected
        assert len(fake.calls)==0
        assert bool(out.claim_evidence)==expected and bool(out.citations)==expected
        if not expected:
            assert not out.citations
    finally:
        commits.close();kmap.close()


def test_real_two_document_count_conflict_has_no_semantic_dispatch(tmp_path):
    from tests.phase_one.synthetic_pdf_source import add_printed_text,source_box
    from phase1.publication.native_source_binding import bind_native_source
    from phase1.publication.coverage import annotate_blocks
    from phase3.slice5_retrieval import Slice5Retriever
    from phase3.synthesis_contracts import Slice5QueryRequest
    from test_slice4_structured import _setup,_publish_pdf,_auth
    commits,kmap,lex,_,provider,boundary,pipeline,_=_setup(tmp_path)
    try:
        for doc,source in (("report_one",CORRECT),("report_two","The transit yard has 12 utility vans.")):
            pdf=tmp_path/(doc+".pdf");writer=PdfWriter();writer.add_blank_page(600,300);writer.write(pdf)
            add_printed_text(pdf,{1:[(source,20,260,9)]})
            blocks=bind_native_source([{"id":"prose","page":1,"type":"paragraph","locator":["prose"],
                "bbox":source_box(pdf,1,source),"content":source}],pdf)
            annotate_blocks(blocks,{},"fixture",source_sha256=sha256(pdf.read_bytes()).hexdigest())
            assert blocks[0]["status"]=="evidence" and blocks[0]["native_text_source_proof_status"]=="verified"
            _publish_pdf(pipeline,tmp_path/"docs",workspace_id="ws_1",doc_id=doc,md=source,blocks=blocks)
        fake=_Bedrock({"verdict":"supported","candidate_id":"C1","first_sentence_id":"S1","last_sentence_id":"S1",
            "supporting_span":"","claimed_entity":"transit yard","claimed_predicate":"has utility vans",
            "polarity":"affirmative","causal_relation_present":False})
        ledger=UsageLedger()
        engine=Slice5Retriever(commits,kmap,lex,boundary,dataset_provider=provider,ledger=ledger,
            query_budget=Usage(calls=1,input_tokens=30000,output_tokens=300,cost_usd=Decimal(".05")),
            semantic_verifier=BoundedSemanticVerifier(BedrockSemanticVerifierClient(fake),ledger=ledger))
        out=engine.execute(_auth("ws_1"),Slice5QueryRequest(query=QUESTION))
        assert out.status!="answered" and not out.claim_evidence and not out.citations
        assert out.coverage[0].status=="conflicting"
        assert out.coverage[0].reason=="cardinality_relation_conflicting"
        assert len(fake.calls)==0
        scoped=engine.execute(_auth("ws_1"),Slice5QueryRequest(query=QUESTION,document_ids=("report_one",)))
        assert scoped.status=="answered" and CORRECT in scoped.rendered_answer
        assert len(fake.calls)==0
    finally:
        commits.close();kmap.close()
