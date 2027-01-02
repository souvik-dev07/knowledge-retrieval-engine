"""Provider-free bounded retrieval replay. Gold locations used ONLY by separate evaluator."""
import json,hashlib, argparse
from pathlib import Path
from live_dense import ROOT,WS,checked
from src.kre_core.phase2 import Phase2Pipeline,JsonVectorStore
from src.kre_core.phase3 import Phase3Slice3Engine,Slice3QueryRequest
from src.kre_core.phase3.router import load_registered_datasets_from_reader
from src.kre_core.phase4 import Phase4VerifierEngine,Phase4VerificationRequest
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args()
 r=ROOT/'live_replay_20270102/repair_dense_v2';idx=r/'index';checked(idx,WS);p=Phase2Pipeline(idx,vector_store=JsonVectorStore(idx),qdrant_status='local_json');rd=p.reader(WS);scope=tuple(sorted(rd.snapshot.source_ids));ds,vi=load_registered_datasets_from_reader(rd,explicit_source_ids=scope)
 p3=Phase3Slice3Engine(lambda _:rd,registered_datasets=ds,value_index=vi);p4=Phase4VerifierEngine(lambda _:rd,registered_datasets=ds,value_index=vi)
 v={x['text_sha256']:tuple(x['vector']) for x in map(json.loads,open(r/'query_vectors.jsonl'))}
 qp=ROOT/'benchmarks/benchmark60_questions_only.json';m=json.loads((ROOT/'benchmarks/benchmark60_manifest.json').read_text());assert hashlib.sha256(qp.read_bytes()).hexdigest()==m['questions_only_sha256']
 results=[]
 for q in json.loads(qp.read_text())['questions']:
  t=q['question'];vec=v[hashlib.sha256(t.encode()).hexdigest()];rr=p3.execute(Slice3QueryRequest(WS,t,top_k=10,explicit_source_ids=scope,saved_query_vectors={t:vec}));pk=p4.verify(Phase4VerificationRequest(WS,t,explicit_source_ids=scope,slice3_result=rr,enable_semantic_verifier=False,enable_recovery=False))
  out={'id':q['id'],'p3_complete':rr.complete_coverage,'p4_ready':pk.ready_for_phase5,'ranked':[[{'sid':e.citation.source_id,'loc':dict(e.citation.locator),'rank':e.rank,'text':e.text,'lane':res.candidate_rank_traces[i].get('lane') if i<len(res.candidate_rank_traces) else None} for i,e in enumerate(res.primary_evidence)] for res in rr.requirement_results], 'delivered':[{'sid':e.source_id,'loc':dict(e.locator),'text':e.text,'relevance':e.relevance_score} for e in pk.verified_evidence], 'structured':[{'source_id':x.source_id,'verified':x.verified,'computed_values':x.computed_values,'record_locators':x.record_locators} for x in pk.structured_results], 'reason':pk.abstention_reason}
  results.append(out);Path(a.out).write_text(json.dumps(results,indent=2,default=str));print(q['id'],rr.complete_coverage,pk.ready_for_phase5,flush=True)
if __name__=='__main__':main()
