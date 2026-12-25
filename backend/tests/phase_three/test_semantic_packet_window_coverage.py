"""Synthetic canonical-window coverage, exact offset, and provider-envelope controls."""
from decimal import Decimal

from aws.payroll import Scope, Usage, UsageLedger
from phase3.hydration import complete_source_sentence_ranges
from phase3.planner import decompose_query
from phase3.semantic_candidates import (
    grouped_sentence_locators, grouped_source_packet, resolve_grouped_interval,
    resolve_grouped_spans,
)
from phase3.semantic_transport import BedrockSemanticVerifierClient
from phase3.semantic_verifier import BoundedSemanticVerifier
from phase3.support_text import _subspan_passage
from tests.phase_three.test_semantic_candidate_selection import candidate, passage


def test_large_top_candidate_does_not_exclude_lower_ranked_source_local_answer():
    req = decompose_query("When did the community observatory open?").requirements[0]
    huge = " ".join(
        f"The community observatory archives catalog record {i} with unrelated weather notes."
        for i in range(80)
    )
    source = "The community observatory opened in 1982."
    items = [candidate(req,"huge",passage(huge,"large"))]
    for i in range(4):
        items.append(candidate(req,f"decoy-{i}",passage(
            f"The observatory printed archive index {i} for visiting students.","d"+str(i))))
    items.append(candidate(req,"answer",passage(source,"answer")))
    literal = passage("The community observatory opened recently", "fragment").model_copy(
        update={"proof_scope": "literal_only"})
    items.append(candidate(req,"fragment",literal))
    groups=grouped_source_packet(req,tuple(items),max_candidates=6,max_bytes=600)
    ids=[ev.evidence_id for ev,_ in groups]
    assert "answer" in ids and "huge" in ids and "fragment" not in ids
    assert len(ids)==6
    sent_bytes=sum(len(text.encode("utf-8")) for _,parts in groups
                   for _,_,_,_,text in grouped_sentence_locators(parts))
    assert sent_bytes<=600
    _,answer_parts=next((ev,parts) for ev,parts in groups if ev.evidence_id=="answer")
    chosen=resolve_grouped_interval(answer_parts,"S1","S1")
    assert chosen is not None and chosen[0][0].text[chosen[0][1]:chosen[0][2]]==source


def test_chunk_edge_closure_uses_full_canonical_sentence_boundaries():
    req=decompose_query("When did the reservoir open?").requirements[0]
    full="The earlier source statement is unrelated. The reservoir opened in April 1990. A later source clause remains."
    left,right=full.index("earlier")+2,full.index("later")+3
    clipped=full[left:right]
    ranges=complete_source_sentence_ranges(full,left,right)
    assert tuple(clipped[a:b] for a,b in ranges)==("The reservoir opened in April 1990.",)
    p=passage(clipped,"canonical")
    p=p.model_copy(update={"source_sentence_ranges":ranges,
                          "citation":p.citation.model_copy(update={"start":left,"end":right})})
    groups=grouped_source_packet(req,(candidate(req,"e",p),))
    assert len(groups)==1
    _,parts=groups[0]
    visible=grouped_sentence_locators(parts)
    assert len(visible)==1 and visible[0][4]=="The reservoir opened in April 1990."
    selected=resolve_grouped_interval(parts,"S1","S1")
    p0,a,b=selected[0]
    clipped_proof=_subspan_passage(p0,a,b,"primary","ws")
    assert full[clipped_proof.citation.start:clipped_proof.citation.end]==clipped_proof.text
    assert clipped_proof.text=="The reservoir opened in April 1990."


def test_noncontiguous_or_cross_source_sentence_ids_cannot_be_spliced():
    req=decompose_query("Where is the sink?").requirements[0]
    p=passage("The sink is damaged. Unrelated gap content. The valve is nearby.","source")
    raw=p.text
    start=raw.index("The valve")
    r=((0,raw.index(" Unrelated")),(start,len(raw)))
    p=p.model_copy(update={"source_sentence_ranges":r})
    assert resolve_grouped_spans((p,),["S1","S2"]) is None
    # A literal fragment or foreign-page span cannot become a supporting claim.
    foreign=passage("The sink is in the washroom.","foreign").model_copy(
        update={"citation":p.citation.model_copy(update={"page":2})})
    assert resolve_grouped_spans((p,foreign),["S2","S3"]) is None
    clipped=p.model_copy(update={"source_sentence_ranges":()})
    assert grouped_source_packet(req,(candidate(req,"clipped",clipped),))==()


def test_actual_tool_envelope_is_reserved_and_trims_before_dispatch():
    req=decompose_query("Where is the repair shed?").requirements[0]
    a=candidate(req,"a",passage("The repair shed is beside the western gate.","a"))
    b=candidate(req,"b",passage("The northern shed contains repair equipment.","b"))
    groups=grouped_source_packet(req,(a,b))
    packet=[{"candidate_id":f"C{i+1}","sentences":[{"id":sid,"text":text}
               for sid,_,_,_,text in grouped_sentence_locators(parts)],"source_group":True}
            for i,(_,parts) in enumerate(groups)]
    assert len(packet)==2

    class Bedrock:
        calls=[]
        def converse(self,**kwargs):
            self.calls.append(kwargs)
            return {"stopReason":"tool_use","usage":{"inputTokens":50,"outputTokens":20},
                    "output":{"message":{"content":[{"toolUse":{"name":"record_evidence_verdict",
                                                               "input":{"verdict":"insufficient"}}}]}}}

    mock=Bedrock()
    client=BedrockSemanticVerifierClient(mock)
    full=client.candidate_input_upper_bound(question=req.text,candidates=packet)
    single=client.candidate_input_upper_bound(question=req.text,candidates=packet[:1])
    assert full>single
    ledger=UsageLedger()
    parent=Scope("ws","exact-bound")
    ledger.configure(parent,Usage(calls=1,input_tokens=single,output_tokens=256,cost_usd=Decimal(".05")))
    diag={}
    proof,verdict,confirmed,_,_=BoundedSemanticVerifier(client,ledger=ledger).verify_with_telemetry(
        req,a,"ws",parent_scope=parent,candidate_pool=(a,b),diagnostics=diag)
    assert proof is None and verdict=="insufficient" and confirmed.calls==1
    assert len(mock.calls)==1 and diag["packet_trimmed"]=="1"
    assert diag["packet_input_upper_bound"]==str(single)
    assert mock.calls[0]["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]["properties"]["candidate_id"]["enum"]==["","C1"]
    import json
    assert len(json.dumps(mock.calls[0],ensure_ascii=True).encode("utf-8"))+64==single

def test_baseline_intact_proof_window_is_preserved_before_any_augmentation():
    req=decompose_query("When did the coastal institute begin operations?").requirements[0]
    # The actual temporal proposition is the less-lexical final sentence.
    # A compact topical window around the first sentence would omit it.
    text=("The coastal institute begin operations topic is documented in the archive records. "
          "Various unrelated material was catalogued after the review. "
          "A second section describes additional visitor exhibits. "
          "It commenced work in 1992.")
    top=candidate(req,"top",passage(text,"canonical"))
    extra=tuple(candidate(req,f"extra-{i}",passage(f"Archive index {i} catalogues exhibits.","x"+str(i)))
                for i in range(7))
    items=(top,*extra)
    baseline=grouped_source_packet(req,items,max_bytes=620,baseline_only=True)
    augmented=grouped_source_packet(req,items,max_bytes=620)
    assert len(baseline)==4 and len(augmented)>len(baseline)
    assert augmented[:len(baseline)]==baseline
    _,parts=augmented[0]
    sentences=[raw for _,_,_,_,raw in grouped_sentence_locators(parts)]
    assert sentences[-1]=="It commenced work in 1992."
    # Every baseline source window is untouched; additional groups only use
    # the remaining byte budget.
    def visible_bytes(groups):
        return sum(len(raw.encode("utf-8")) for _,ps in groups
                   for _,_,_,_,raw in grouped_sentence_locators(ps))
    assert visible_bytes(baseline)<visible_bytes(augmented)<=620
