"""Question-only live replay on the sealed rebuilt snapshot. Independent scoring follows later."""
import argparse,hashlib,json,time
from pathlib import Path
import boto3
from botocore.config import Config
from live_budget import Guard,GuardError,events,append_durable,TITAN,NOVA
from live_dense import checked,ROOT,WS
from src.kre_core.phase2 import Phase2Pipeline,JsonVectorStore
from src.kre_core.phase3 import Phase3Slice3Engine,Slice3QueryRequest
from src.kre_core.phase3.router import load_registered_datasets_from_reader
from src.kre_core.phase3.bedrock_planner import BedrockStructuredPlanProvider
from src.kre_core.phase3.hybrid_planner import HybridStructuredPlanner
from src.kre_core.phase3.scalar_planner import BedrockScalarCalcPlanProvider
from src.kre_core.phase4 import Phase4VerifierEngine,Phase4VerificationRequest
from src.kre_core.phase4.bedrock_verifier import BedrockSemanticVerifierProvider
from src.kre_core.phase5 import Phase5AnswerEngine,AnswerRequest
from src.kre_core.phase5.bedrock_generator import BedrockAnswerGenerator
from src.kre_core.phase2.local_store import atomic_write_json

def item(sid,loc):return {"sid":sid,"loc":dict(loc or {})}
def main():
    global WS
    ap=argparse.ArgumentParser();ap.add_argument("--run",required=True);ap.add_argument("--workspace",default=WS);ap.add_argument("--benchmark-dir",default=str(ROOT/"benchmarks"));ap.add_argument("--allow-new-query-embeddings",action="store_true");a=ap.parse_args();WS=a.workspace;bench=Path(a.benchmark_dir);run=Path(a.run).resolve();idx=run/"index";dsum=json.loads((run/"dense_summary.json").read_text());d,active,manifest=checked(idx,WS);assert dsum["generation"]==active["generation"] and dsum["validation"]["ready"] and dsum["vectors"]==1156
    m=json.loads((bench/"benchmark60_manifest.json").read_text());path=bench/"benchmark60_questions_only.json";assert hashlib.sha256(path.read_bytes()).hexdigest()==m["questions_only_sha256"]
    questions=json.loads(path.read_text())["questions"];assert len(questions)==60 and len({q["id"] for q in questions})==60
    out=run/"live_questions_only_results.jsonl";prior=events(out);assert not prior,"No automatic replay of previously billed queries"
    # Use the existing committed source registry; no new document writes.
    reader_pipe=Phase2Pipeline(idx,vector_store=JsonVectorStore(idx),qdrant_status="local_json",max_budget_calls=4000,max_budget_tokens=10_000_000)
    reader=reader_pipe.reader(WS);scope=tuple(sorted(reader.snapshot.source_ids));reader.assert_active_and_authorized(source_ids=scope);assert len(scope)==17
    t=time.monotonic();datasets,values=load_registered_datasets_from_reader(reader,explicit_source_ids=scope);print("DATASETS",len(datasets),round(time.monotonic()-t,3),flush=True)
    def factory(w):
        if w!=WS:raise PermissionError("Foreign workspace")
        return reader
    sdk=boto3.Session(profile_name="aws",region_name="ap-south-1").client("bedrock-runtime",config=Config(retries={"total_max_attempts":1,"mode":"standard"},connect_timeout=5,read_timeout=40))
    guard=Guard(run/"provider_ledger.jsonl",sdk); query_vectors_path=run/"query_vectors.jsonl";vectors={r["text_sha256"]:tuple(r["vector"]) for r in events(query_vectors_path)}
    ledger=reader_pipe.budget_ledger
    # The core ledger is for telemetry; the guarded client is the hard independent cash ceiling.
    planner=HybridStructuredPlanner(llm_provider=BedrockStructuredPlanProvider(model_id=NOVA,region_name="ap-south-1",client=guard),budget_ledger=ledger,value_index=values)
    sem=BedrockSemanticVerifierProvider(model_id=NOVA,region_name="ap-south-1",client=guard,budget_ledger=ledger,workspace_id=WS,max_calls=300)
    generator=BedrockAnswerGenerator(model_id=NOVA,region_name="ap-south-1",client=guard,budget_ledger=ledger,workspace_id=WS,max_calls=60)
    scalar=BedrockScalarCalcPlanProvider(model_id=NOVA,region_name="ap-south-1",client=guard,budget_ledger=ledger,workspace_id=WS,max_calls=60)
    p3=Phase3Slice3Engine(factory,registered_datasets=datasets,value_index=values)
    p5=Phase5AnswerEngine(factory,registered_datasets=datasets,value_index=values,structured_planner=planner,semantic_verifier=sem,answer_generator=generator,scalar_planner=scalar)
    start=time.monotonic()
    for q in questions:
        qid=q["id"];text=q["question"];before=guard.summary();qstart=time.monotonic()
        try:
            key=hashlib.sha256(text.encode()).hexdigest()
            if key not in vectors:
                if not a.allow_new_query_embeddings:raise RuntimeError("Sealed query vector absent; no new embedding authorized")
                ident,v,tokens=guard.embed(text,"query_embedding");assert ident==key;vectors[key]=tuple(v);append_durable(query_vectors_path,{"text_sha256":key,"vector":v,"input_tokens":tokens})
            saved={text:vectors[key]}
            # Independent Phase 3 retrieval measurement with the genuine query vector;
            # no duplicate semantic/planning/generation calls for diagnostic stages.
            r3=p3.execute(Slice3QueryRequest(workspace_id=WS,query=text,top_k=10,explicit_source_ids=scope,saved_query_vectors=saved,enable_selective_dense=True,allow_llm_structured_planner=False))
            ranked=[[item(ev.citation.source_id,ev.citation.locator) for ev in req.primary_evidence[:10]] for req in r3.requirement_results]
            r5=p5.answer(AnswerRequest(workspace_id=WS,query=text,explicit_source_ids=scope,saved_query_vectors=saved,enable_answer_generation=True,enable_semantic_verifier=True,allow_llm_structured_planner=True,allow_llm_scalar_planner=True,enable_bounded_recovery=False,enable_laya=False))
            reader.assert_active_and_authorized(source_ids=scope);pkt=r5.packet;delivered=[item(e.source_id,e.locator) for e in pkt.verified_evidence]
            for sr in pkt.structured_results:
                if sr.verified:delivered += [item(sr.source_id,loc) for loc in sr.record_locators] or [item(sr.source_id,{})]
            row={"id":qid,"phase3_status":r3.status.value,"phase3_complete":r3.complete_coverage,"phase3_ranked_per_requirement":ranked,"phase3_ms":r3.total_elapsed_ms,"phase4_decision":pkt.decision.value,"phase4_ready":pkt.ready_for_phase5,"phase4_ms":pkt.telemetry.total_elapsed_ms,"status":r5.status.value,"delivery_state":r5.delivery_state.value,"answer":r5.answer_text,"reason":r5.abstention_reason,"error":r5.error,"citations":[item(c.source_id,c.locator) for c in r5.citations],"delivered":delivered,"latency_ms":r5.latency_ms,"wall_ms":(time.monotonic()-qstart)*1000,"provider_calls":r5.provider_calls,"tokens":{"in":r5.input_tokens,"out":r5.output_tokens,"semantic_calls":r5.semantic_calls,"scalar_calls":r5.scalar_plan_calls,"generation_calls":r5.generation_calls},"invalid_citations":list(r5.invalid_citation_ids),"warnings":list(r5.warnings)}
        except Exception as e:
            row={"id":qid,"status":"error","error":f"{type(e).__name__}: {e}","citations":[],"delivered":[],"phase3_ranked_per_requirement":[],"provider_calls":0}
        after=guard.summary();row["guard_before"]=before;row["guard_after"]=after
        if after["uncertain"]>before["uncertain"] or after["denials"]>before["denials"]:row["operational_provider_error"]=True
        append_durable(out,row);print("QUERY",qid,row["status"],row.get("delivery_state"),after,flush=True)
        if guard.uncertain>=3 or guard.denials:raise GuardError("Provider or budget guard stop; preserve partial run")
        if any(s in (str(row.get("reason"))+str(row.get("error"))+str(row.get("warnings"))) for s in ("Approved USD 0.05 cap","Approved attempt ceiling","Three provider failures")):raise GuardError("Budget or provider guard stopped; preserve partial run")
    atomic_write_json(run/"live_timing.json",{"wall_s":time.monotonic()-start,"usage":guard.summary(),"generation":reader.snapshot.generation},indent=2);print("LIVE_DONE_NO_GOLD_READ",flush=True)
if __name__=="__main__":main()
