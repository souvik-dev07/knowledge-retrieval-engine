"""Independent synthetic cross-requirement authority and source-version fences."""
from decimal import Decimal
from aws.payroll import Usage, UsageLedger
from phase3.semantic_verifier import BoundedSemanticVerifier
from phase3.slice5_retrieval import Slice5Retriever
from phase3.synthesis_contracts import Slice5QueryRequest
from test_slice4_structured import _auth, _publish_csv, _publish_pdf, _setup


class SpyVerifier:
    def __init__(self):
        self.questions=[]
    def verify(self,*,question,evidence_text):
        self.questions.append(question)
        return {"verdict":"insufficient","input_tokens":200,"output_tokens":20}


def test_rejected_typed_requirement_cannot_borrow_pdf_sibling_semantic_proof(tmp_path):
    commits,kmap,lexical,registry,provider,boundary,pipe,_=_setup(tmp_path)
    _publish_csv(pipe,tmp_path,workspace_id="ws_1",doc_id="pallet_inventory",
                 csv_text="Bay,Pallet_Mass,Calendar_Year\nTop,12,2024\nBottom,22,2025\n")
    text="The loading bay policy requires all workers to inspect lifting equipment before operating machinery."
    _publish_pdf(pipe,tmp_path/"pdf",workspace_id="ws_1",doc_id="loading_policy",md=text,
                 blocks=[{"id":"p1","type":"paragraph","page":1,"content":text,"status":"evidence"}])
    ledger=UsageLedger();spy=SpyVerifier()
    eng=Slice5Retriever(commits,kmap,lexical,boundary,dataset_provider=provider,ledger=ledger,
                        query_budget=Usage(calls=2,input_tokens=16000,output_tokens=512,cost_usd=Decimal(".01")),
                        semantic_verifier=BoundedSemanticVerifier(spy,ledger=ledger))
    try:
        out=eng.execute(_auth("ws_1"),Slice5QueryRequest(
            query="What is the total Pallet Mass in pallet_inventory for Unknown Label Blue?; What is the loading bay policy?",
            route="bm25",allow_synthesis=False))
        assert len(out.plan.requirements)==2
        first=out.plan.requirements[0].id
        assert not any(s.requirement_id==first and s.status=="supported" for s in out.structured_results)
        assert not any(c.requirement_id==first for c in out.claims)
        assert first not in out.telemetry.semantic_decisions
        assert not any("Pallet Mass" in q for q in spy.questions)
        assert any("loading bay" in ev.text.casefold() for ev in out.evidence)
    finally:
        commits.close();kmap.close();registry.close()


def test_natural_typed_binding_respects_candidate_snapshot_version_and_hard_scope(tmp_path):
    commits,kmap,lexical,registry,provider,boundary,pipe,_=_setup(tmp_path)
    _publish_csv(pipe,tmp_path,workspace_id="ws_1",doc_id="regional_inventory",
                 csv_text="Sector,Carton_Weight,Year\nWest,9,2024\nEast,12,2024\n")
    _publish_csv(pipe,tmp_path,workspace_id="ws_1",doc_id="isolated_inventory",
                 csv_text="Sector,Carton_Weight,Year\nWest,1000,2024\nEast,1000,2024\n")
    eng=Slice5Retriever(commits,kmap,lexical,boundary,dataset_provider=provider)
    try:
        q="What is the total Carton Weight for Sector West?"
        broad=eng.execute(_auth("ws_1"),Slice5QueryRequest(query=q,route="bm25",allow_synthesis=False))
        assert broad.status!="answered" and not broad.claims
        scoped=eng.execute(_auth("ws_1"),Slice5QueryRequest(query=q,document_ids=("regional_inventory",),
                           route="bm25",allow_synthesis=False))
        assert scoped.status=="answered"
        r=scoped.structured_results[0]
        assert r.scalar_value=="9" and r.document_id=="regional_inventory"
        assert all(x.document_id=="regional_inventory" for x in r.lineage)
        assert not scoped.candidate_hits
    finally:
        commits.close();kmap.close();registry.close()


def test_numeric_schema_with_empty_string_profiles_uses_exact_match_rows_not_guess(tmp_path):
    commits,kmap,lexical,registry,provider,boundary,pipe,_=_setup(tmp_path)
    _publish_csv(pipe,tmp_path,workspace_id="ws_1",doc_id="sample_weighing",
                 csv_text="Section,Net_Mass\nA,4\nA,\nA,6\nB,unmeasured\n")
    eng=Slice5Retriever(commits,kmap,lexical,boundary,dataset_provider=provider)
    try:
        ok=eng.execute(_auth("ws_1"),Slice5QueryRequest(
            query="What is the average Net Mass for Section A in sample_weighing?",
            route="bm25",allow_synthesis=False))
        assert ok.status=="answered"
        v=ok.structured_results[0]
        assert v.scalar_value=="5" and v.matched_rows==3 and v.non_null_count==2
        bad=eng.execute(_auth("ws_1"),Slice5QueryRequest(
            query="What is the total Net Mass in sample_weighing?",route="bm25",allow_synthesis=False))
        assert bad.status!="answered" and not bad.claims
        assert bad.structured_results and bad.structured_results[0].reason=="non_numeric_target_cell"
        assert not bad.candidate_hits
    finally:
        commits.close();kmap.close();registry.close()


def test_natural_entity_quantity_not_mislabeled_as_nonnull_count(tmp_path):
    commits,kmap,lexical,registry,provider,boundary,pipe,_=_setup(tmp_path)
    _publish_csv(pipe,tmp_path,workspace_id="ws_1",doc_id="crate_stock",
                 csv_text="Depot,Crates\nWest,8\nWest,12\n")
    eng=Slice5Retriever(commits,kmap,lexical,boundary,dataset_provider=provider)
    try:
        for phrase in ("What is the number of Crates in crate_stock?",
                       "How many Crates in crate_stock?"):
            out=eng.execute(_auth("ws_1"),Slice5QueryRequest(query=phrase,
                            route="bm25",allow_synthesis=False))
            # Could mean 20 total crates, 2 records, or unique entities.
            # Do not answer 2 by silently treating it as COUNT(column).
            assert out.status!="answered" and not out.claims
            assert not out.structured_results and not out.candidate_hits
        rows=eng.execute(_auth("ws_1"),Slice5QueryRequest(
                            query="What is the number of rows in crate_stock?",
                            route="bm25",allow_synthesis=False))
        assert rows.structured_results[0].scalar_value=="2"
        total=eng.execute(_auth("ws_1"),Slice5QueryRequest(
                            query="What is the total Crates in crate_stock?",
                            route="bm25",allow_synthesis=False))
        assert total.structured_results[0].scalar_value=="20"
    finally:
        commits.close();kmap.close();registry.close()
