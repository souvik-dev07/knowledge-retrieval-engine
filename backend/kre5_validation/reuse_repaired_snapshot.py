"""Rebuild diagnostic snapshot from exact contextual vectors; no provider access."""
import copy,hashlib,json,math,shutil,time
from pathlib import Path
from unittest.mock import patch
from src.kre_core.phase2 import Phase2Pipeline,JsonVectorStore
from src.kre_core.phase2.pipeline import _chunk_from_dict
from src.kre_core.phase2.embeddings import default_titan_v2_spec
from src.kre_core.phase2.local_store import atomic_write_json
from src.kre_core.phase3 import Phase3Slice3Engine,Slice3QueryRequest
from src.kre_core.phase3.router import load_registered_datasets_from_reader
from src.kre_core.phase4 import Phase4VerifierEngine,Phase4VerificationRequest
from live_dense import checked,ROOT,WS,TITAN

def load(p):return json.loads(p.read_text())
def key(c):return (c.source_id,c.source_version,c.text_hash,c.chunker_version,hashlib.sha256(c.contextual_text.encode()).hexdigest())
def main():
 import argparse
 global WS
 ap=argparse.ArgumentParser();ap.add_argument("--offline",default="repair_offline_v1");ap.add_argument("--target",default="repair_dense_v1");ap.add_argument("--index-only",action="store_true");ap.add_argument("--workspace",default=WS);ap.add_argument("--old-workspace",default=WS);ap.add_argument("--old",default="index");a=ap.parse_args();WS=a.workspace
 run=ROOT/'live_replay_20270102';old=run/a.old;new=run/a.offline/'store/index';target=run/a.target;oldg,_,_=checked(old,a.old_workspace);newg,_,_=checked(new,WS)
 oldchunks={c.chunk_id:c for c in map(_chunk_from_dict,load(oldg/'chunks.json'))};chunks=list(map(_chunk_from_dict,load(newg/'chunks.json')));v=load(next(oldg.glob('vectors_narrative_dense_*.json')));assert v['model_id']==TITAN and v['dimension']==1024 and v['model_version']=='v2'
 known={}
 for cid,rec in v['items'].items():
  c=oldchunks[cid];vec=tuple(rec['vector']);assert rec['text_hash']==c.text_hash and rec['source_version']==c.source_version and rec['chunker_version']==c.chunker_version and len(vec)==1024 and all(math.isfinite(x) for x in vec) and .98<math.sqrt(sum(x*x for x in vec))<1.02
  k=key(c);assert k not in known or known[k]==vec;known[k]=vec
 eligible=[c for c in chunks if c.embed_slot=='narrative_dense' and str(c.trust_level)!='rejected'];mapped={c.chunk_id:known[key(c)] for c in eligible};assert len(mapped)==1156
 target.mkdir(exist_ok=False);idx=target/'index';shutil.copytree(new,idx)
 with patch('botocore.client.BaseClient._make_api_call',side_effect=RuntimeError('PAID_PROVIDER_DISABLED')):
  pipe=Phase2Pipeline(idx,vector_store=JsonVectorStore(idx),qdrant_status='local_json');reader=pipe.reader(WS);prev=reader.snapshot;gen='gen_'+hashlib.sha256((prev.generation+str(time.time_ns())).encode()).hexdigest()[:12];cs=pipe.commit_store
  ids=cs.stage_generation_data(workspace_id=WS,src_generation=prev.generation,dst_generation=gen,new_doc=None,new_chunks=());assert set(ids)==set(prev.source_ids)
  bm=pipe.bm25_store.copy_generation(workspace_id=WS,src_generation=prev.generation,dst_generation=gen);spec=default_titan_v2_spec(TITAN);assert pipe.vector_store.upsert_vectors(workspace_id=WS,generation=gen,spec=spec,chunks=chunks,vectors=mapped)==len(mapped)
  val=pipe.vector_store.validate_compatibility(workspace_id=WS,generation=gen,spec=spec,expected_chunks=chunks);assert val.ready
  caps=copy.deepcopy(prev.capabilities);caps['generation']=gen;caps['dense']['narrative_dense']={'status':'ready','model_id':TITAN,'dimension':1024,'total_generation_vectors':len(mapped),'vectors_upserted':len(mapped),'provider_calls':0,'cache_hits':len(mapped),'validation':val.to_dict(),'error':None};caps['retrieval_policy']['dense_retrieval_enabled']=True
  proj=reader.get_knowledge_map();atomic_write_json(cs._gen_dir(WS,gen)/'knowledge_map.json',proj,indent=2);rev=pipe.km_store.publish(pipe.km_store.stage(workspace_id=WS,stage_id=gen,generation=gen,projection=proj));cs.write_artifact_manifest(workspace_id=WS,generation=gen,source_ids=ids,km_revision=rev,counts={'documents':len(ids),'regions':len(reader.get_regions()),'chunks':len(chunks),'bm25_index':bm,'knowledge_map':len(proj.get('sections',[]))},capabilities=caps);cs.commit_pointer(workspace_id=WS,generation=gen,km_revision=rev,capabilities=caps,source_ids=ids)
  d,_,_=checked(idx,WS);assert all(load(d/f)==load(newg/f) for f in ('documents.json','regions.json','chunks.json'));atomic_write_json(target/'dense_summary.json',{'generation':gen,'vectors':len(mapped),'unique_reused':len({key(c) for c in eligible}),'validation':val.to_dict(),'new_provider_calls':0},indent=2);print('DENSE_READY',gen,len(mapped),flush=True)
  if a.index_only:return
  m=load(ROOT/'benchmarks/benchmark60_manifest.json');qp=ROOT/'benchmarks/benchmark60_questions_only.json';assert hashlib.sha256(qp.read_bytes()).hexdigest()==m['questions_only_sha256'];questions=load(qp)['questions'];qvec={x['text_sha256']:tuple(x['vector']) for x in map(json.loads,open(run/'query_vectors.jsonl'))}
  for tag,rt in [('old',old),('repaired',idx)]:
   pp=Phase2Pipeline(rt,vector_store=JsonVectorStore(rt),qdrant_status='local_json');rd=pp.reader(WS);scope=tuple(sorted(rd.snapshot.source_ids));ds,vi=load_registered_datasets_from_reader(rd,explicit_source_ids=scope);p3=Phase3Slice3Engine(lambda w:rd,registered_datasets=ds,value_index=vi);p4=Phase4VerifierEngine(lambda w:rd,registered_datasets=ds,value_index=vi)
   out=[]
   for q in questions:
    text=q['question'];vec=qvec[hashlib.sha256(text.encode()).hexdigest()];rr=p3.execute(Slice3QueryRequest(WS,text,explicit_source_ids=scope,saved_query_vectors={text:vec},enable_selective_dense=True));pkt=p4.verify(Phase4VerificationRequest(WS,text,explicit_source_ids=scope,slice3_result=rr,enable_semantic_verifier=False));out.append({'id':q['id'],'p3_complete':rr.complete_coverage,'p4_ready':pkt.ready_for_phase5,'decision':pkt.decision.value,'requirements':[(x.requirement_id,x.capability,x.status) for x in rr.requirement_results],'structured':[(x.requirement_id,x.verified,x.computed_values) for x in pkt.structured_results],'evidence':[(e.source_id,e.locator.get('pdf_page_number'),e.kind,e.text[:400]) for e in pkt.verified_evidence],'reason':pkt.abstention_reason});atomic_write_json(target/f'{tag}_phase34_diagnostic.json',out,indent=2)
   print(tag,len(out),sum(x['p3_complete'] for x in out),sum(x['p4_ready'] for x in out),flush=True)
if __name__=='__main__':main()
