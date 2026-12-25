from phase3.semantic_candidates import grouped_source_packet, select_semantic_candidate, reusable_evidence
from phase3.contracts import HydratedEvidence
from phase3.planner import decompose_query
from test_single_entailment_contract import part
def test_shared_source_can_be_reconsidered_for_another_clause_never_inherits_verdict():
    a,b=decompose_query("Who measured the gauge and what was the reading?").requirements
    p=part("Mia measured the gauge and recorded 12 kPa.")
    ev=HydratedEvidence(requirement_id=a.id,document_id="d",evidence_id="e",input_id="i",pages=(2,),text=p.text,
        evidence_type="narrative",citations=(p.citation,),passages=(p,))
    assert select_semantic_candidate(b,(ev,)) is None  # no trusted plan membership supplied
    joined=reusable_evidence(b,(ev,),sibling_ids=frozenset((a.id,b.id)))
    selected=select_semantic_candidate(b,joined)
    assert selected is not None and selected.requirement_id==b.id and selected.citations==ev.citations
    assert len(grouped_source_packet(b,(ev,selected)))==1
    assert not grouped_source_packet(b.model_copy(update={"document_hints":("other",)}),(ev,))
    assert not grouped_source_packet(b.model_copy(update={"section_hint":"3"}),(ev,))
def test_literal_neighbor_neither_discards_safe_primary_nor_enters_proof():
    req=decompose_query("Who examined the tiles?").requirements[0]
    p=part("The glazier examined the tiles.")
    lit=part("incomplete…","continuation").model_copy(update={"proof_scope":"literal_only","role":"adjacent_block"})
    ev=HydratedEvidence(requirement_id=req.id,document_id="d",evidence_id="e",input_id="i",pages=(2,),text=p.text,
        evidence_type="narrative",citations=(p.citation,lit.citation),passages=(p,lit))
    gs=grouped_source_packet(req,(ev,))
    assert len(gs)==1 and gs[0][1]==(p,)
    assert not grouped_source_packet(req,(ev.model_copy(update={"passages":(lit,)}),))
