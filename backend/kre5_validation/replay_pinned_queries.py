"""Replay all frozen question-only inputs on an already committed local snapshot.
No re-indexing, ground-truth access or cloud dispatch during execution.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
from src.kre_core.phase2 import Phase2Pipeline,JsonVectorStore
from src.kre_core.phase3 import Phase3Slice3Engine,Slice3QueryRequest
from src.kre_core.phase3.router import load_registered_datasets_from_reader
from src.kre_core.phase4 import Phase4VerifierEngine,Phase4VerificationRequest
from src.kre_core.phase5 import Phase5AnswerEngine,AnswerRequest
ROOT=Path(__file__).resolve().parent;WS="ws_mixed_60"
def item(sid,loc):return {"sid":sid,"loc":dict(loc or {})}
def main():
    p=argparse.ArgumentParser();p.add_argument("--run-dir",required=True);a=p.parse_args();run=Path(a.run_dir).resolve()
    out=run/"pinned_questions_only_results.json";assert not out.exists()
    expected=json.loads((run/"snapshot_summary.json").read_text());m=json.loads((ROOT/"benchmarks/benchmark60_manifest.json").read_text());qpath=ROOT/"benchmarks/benchmark60_questions_only.json"
    assert sha256(qpath.read_bytes()).hexdigest()==m["questions_only_sha256"]
    questions=json.loads(qpath.read_text())["questions"];assert len(questions)==60
    idx=run/"store/index";pipe=Phase2Pipeline(idx,vector_store=JsonVectorStore(idx),qdrant_status="local_json");reader=pipe.reader(WS)
    assert reader.snapshot.generation==expected["snapshot"] and len(reader.list_sources())==17
    scope=tuple(sorted(reader.snapshot.source_ids));reader.assert_active_and_authorized(source_ids=scope)
    with patch("botocore.client.BaseClient._make_api_call",side_effect=RuntimeError("Live AWS calls blocked")):
        t=time.monotonic();datasets,values=load_registered_datasets_from_reader(reader,explicit_source_ids=scope);load_s=time.monotonic()-t;print("Dataset registry preloaded",len(datasets),"in",round(load_s,3),"seconds",flush=True)
        def factory(w):
            if w!=WS: raise PermissionError("Foreign workspace")
            return reader
        p3=Phase3Slice3Engine(factory,registered_datasets=datasets,value_index=values)
        p4=Phase4VerifierEngine(factory,registered_datasets=datasets,value_index=values)
        p5=Phase5AnswerEngine(factory,registered_datasets=datasets,value_index=values)
        raw=[];t=time.monotonic()
        for q in questions:
            qid=q["id"];text=q["question"]
            try:
                r3=p3.execute(Slice3QueryRequest(workspace_id=WS,query=text,top_k=10,enable_selective_dense=False))
                ranked=[[item(ev.citation.source_id,ev.citation.locator) for ev in req.primary_evidence[:10]] for req in r3.requirement_results]
                r4=p4.verify(Phase4VerificationRequest(workspace_id=WS,query=text,slice3_result=r3,enable_semantic_verifier=False))
                r5=p5.answer(AnswerRequest(workspace_id=WS,query=text,explicit_source_ids=scope,enable_answer_generation=False,enable_semantic_verifier=False,allow_llm_structured_planner=False,allow_llm_scalar_planner=False,enable_bounded_recovery=False,enable_laya=False))
                reader.assert_active_and_authorized(source_ids=scope)
                delivered=[item(e.source_id,e.locator) for e in r5.packet.verified_evidence]
                for sr in r5.packet.structured_results:
                    if sr.verified: delivered += [item(sr.source_id,loc) for loc in sr.record_locators] or [item(sr.source_id,{})]
                row={"id":qid,"phase3_status":r3.status.value,"phase3_complete":r3.complete_coverage,"phase3_ranked_per_requirement":ranked,"phase3_ms":r3.total_elapsed_ms,"phase4_decision":r4.decision.value,"phase4_ready":r4.ready_for_phase5,"phase4_ms":r4.telemetry.total_elapsed_ms,"phase4_verified_sources":[item(e.source_id,e.locator) for e in r4.verified_evidence],"status":r5.status.value,"delivery_state":r5.delivery_state.value,"answer":r5.answer_text,"reason":r5.abstention_reason,"error":r5.error,"citations":[item(c.source_id,c.locator) for c in r5.citations],"delivered":delivered,"latency_ms":r5.latency_ms,"provider_calls":r5.provider_calls,"invalid_citations":list(r5.invalid_citation_ids)}
            except Exception as exc:
                row={"id":qid,"status":"error","error":f"{type(exc).__name__}: {exc}","citations":[],"delivered":[],"phase3_ranked_per_requirement":[],"provider_calls":0}
            raw.append(row);out.write_text(json.dumps(raw,indent=2,default=str));print("QUERY",len(raw),"/60",qid,row["status"],flush=True)
        (run/"pinned_run_timing.json").write_text(json.dumps({"registry_load_s":load_s,"all_queries_wall_s":time.monotonic()-t},indent=2))
    assert len(raw)==60
    print("DONE_NO_GOLD_READ",flush=True)
if __name__=="__main__":main()
