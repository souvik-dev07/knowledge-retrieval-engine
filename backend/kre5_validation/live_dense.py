"""Reconstruct a fully dense generation from exact contextual inputs. No questions or gold read."""
import argparse,copy,hashlib,json,math,shutil,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import boto3
from botocore.config import Config
from live_budget import Guard,events,append_durable,TITAN
from src.kre_core.phase2 import Phase2Pipeline,JsonVectorStore
from src.kre_core.phase2.pipeline import _chunk_from_dict
from src.kre_core.phase2.embeddings import default_titan_v2_spec
from src.kre_core.phase2.local_store import atomic_write_json
ROOT=Path(__file__).resolve().parent;WS="ws_mixed_60"
OFF=ROOT/"replay_20270102_a/store/index";ORIGINAL=ROOT/"src/output/phase2_v3"

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def checked(root,ws):
    wr=root/"workspaces"/ws;active=load(wr/"active_commit.json");g=active["generation"];d=wr/"generations"/g;m=load(d/"artifact_manifest.json")
    assert m["generation"]==g and m["workspace_id"]==ws and set(m["source_ids"])==set(active["source_ids"])
    for a in m["artifacts"].values():
        p=(wr/a["path"]).resolve();assert p.is_relative_to(d.resolve()) and h(p)==a["sha256"] and p.stat().st_size==a["bytes"],str(p)
    return d,active,m

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run",required=True);ap.add_argument("--execute",action="store_true");a=ap.parse_args();run=Path(a.run).resolve()
    od,oa,om=checked(ORIGINAL,"workspace_001");nd,na,nm=checked(OFF,WS);assert len(na["source_ids"])==17
    # Recheck original input files themselves, including the two restored CRLF copies.
    corpus=load(ROOT/"benchmarks/benchmark60_manifest.json")["corpus_17_docs"]
    for s in corpus:
        ps=list((ROOT/"data").rglob(s["filename"]));assert len(ps)==1 and h(ps[0])==s["sha256"] and ps[0].stat().st_size==s["bytes"]
    raw=load(nd/"chunks.json");chunks=[_chunk_from_dict(x) for x in raw];eligible=[x for x in chunks if x.embed_slot=="narrative_dense" and str(x.trust_level)!="rejected"]
    texts={hashlib.sha256(x.contextual_text.encode()).hexdigest():x.contextual_text for x in eligible}
    older={x.chunk_id:x for x in map(_chunk_from_dict,load(od/"chunks.json"))};file=next(od.glob("vectors_narrative_dense_*.json"));vdoc=load(file);assert vdoc["model_id"]==TITAN and vdoc["dimension"]==1024 and vdoc["model_version"]=="v2";reuse={};conflict=set()
    for cid,rec in vdoc["items"].items():
        c=older.get(cid);v=rec["vector"]
        if c is None or rec["text_hash"]!=c.text_hash or rec["source_version"]!=c.source_version or rec.get("chunker_version")!=c.chunker_version or len(v)!=1024 or not all(math.isfinite(float(y)) for y in v) or not .98<math.sqrt(sum(float(y)**2 for y in v))<1.02:continue
        key=hashlib.sha256(c.contextual_text.encode()).hexdigest()
        if key in reuse and reuse[key]!=v:conflict.add(key)
        if key in texts and texts[key]==c.contextual_text:reuse[key]=v
    for key in conflict:reuse.pop(key,None)
    missing={k:t for k,t in texts.items() if k not in reuse};pre={"eligible":len(eligible),"unique_contexts":len(texts),"source_receipt_cached":len(reuse),"missing":len(missing),"conservative_all_input_bound_usd":sum(min(8192,len(t.encode())+128)*40 for t in missing.values())/1e9,"offline_generation":na["generation"],"old_cache_manifest_hash":h(od/"artifact_manifest.json")};print("PREFLIGHT",json.dumps(pre),flush=True)
    assert len(missing)<=1030
    if not a.execute:return
    run.mkdir(parents=True,exist_ok=True); p=run/"preflight.json"
    if p.exists():assert load(p)==pre
    else:atomic_write_json(p,pre,indent=2)
    ledger=run/"provider_ledger.jsonl"; vectors=run/"new_document_vectors.jsonl"; new={r["context_sha256"]:r["vector"] for r in events(vectors)};assert set(new)<=set(missing)
    client=boto3.Session(profile_name="aws",region_name="ap-south-1").client("bedrock-runtime",config=Config(retries={"total_max_attempts":1,"mode":"standard"},connect_timeout=5,read_timeout=25));g=Guard(ledger,client)
    todo=[(k,t) for k,t in missing.items() if k not in new]
    def embed(pair):
        k,t=pair; ident,vec,tokens=g.embed(t,"document_embedding");assert ident==k;return k,vec,tokens
    # First real attempt is a necessary document, not extra probe.
    if todo and not new:
        k,v,t=embed(todo.pop(0));append_durable(vectors,{"context_sha256":k,"vector":v,"input_tokens":t});new[k]=v;print("FIRST_TITAN_OK",g.summary(),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(todo),8):
            futures=[pool.submit(embed,item) for item in todo[start:start+8]];errs=[]
            for f in futures:
                try:k,v,t=f.result();append_durable(vectors,{"context_sha256":k,"vector":v,"input_tokens":t});new[k]=v
                except Exception as e:errs.append(str(e)[:150])
            if errs:print("PAUSE",errs,g.summary(),flush=True);raise RuntimeError("Embedding batch failed; no retry dispatched")
            if len(new)%32<8 or len(new)==len(missing): print("DOC",len(new),"/",len(missing),g.summary(),flush=True)
    assert set(new)==set(missing);allvec={**reuse,**new};assert set(allvec)==set(texts)
    idx=run/"index";assert not idx.exists();shutil.copytree(OFF,idx);pipe=Phase2Pipeline(idx,vector_store=JsonVectorStore(idx),qdrant_status="local_json");reader=pipe.reader(WS);prev=reader.snapshot;assert prev.generation==na["generation"]
    gen="gen_"+hashlib.sha256((prev.generation+str(time.time_ns())).encode()).hexdigest()[:12];cs=pipe.commit_store;source_ids=cs.stage_generation_data(workspace_id=WS,src_generation=prev.generation,dst_generation=gen,new_doc=None,new_chunks=());assert set(source_ids)==set(prev.source_ids)
    bm25_count=pipe.bm25_store.copy_generation(workspace_id=WS,src_generation=prev.generation,dst_generation=gen);assert bm25_count==1738
    spec=default_titan_v2_spec(TITAN);mapped={c.chunk_id:tuple(allvec[hashlib.sha256(c.contextual_text.encode()).hexdigest()]) for c in eligible};assert pipe.vector_store.upsert_vectors(workspace_id=WS,generation=gen,spec=spec,chunks=chunks,vectors=mapped)==len(eligible)
    val=pipe.vector_store.validate_compatibility(workspace_id=WS,generation=gen,spec=spec,expected_chunks=chunks);assert val.ready
    caps=copy.deepcopy(prev.capabilities);caps["generation"]=gen;caps["dense"]["narrative_dense"]={"status":"ready","model_id":TITAN,"dimension":1024,"total_generation_vectors":len(eligible),"vectors_upserted":len(eligible),"provider_calls":len(new),"cache_hits":len(reuse),"validation":val.to_dict(),"error":None};caps["retrieval_policy"]["dense_retrieval_enabled"]=True
    projection=reader.get_knowledge_map();gdir=cs._gen_dir(WS,gen);atomic_write_json(gdir/"knowledge_map.json",projection,indent=2);km_rev=pipe.km_store.publish(pipe.km_store.stage(workspace_id=WS,stage_id=gen,generation=gen,projection=projection));cs.write_artifact_manifest(workspace_id=WS,generation=gen,source_ids=source_ids,km_revision=km_rev,counts={"documents":len(source_ids),"regions":len(reader.get_regions()),"chunks":len(chunks),"bm25_index":bm25_count,"knowledge_map":len(projection.get("sections",[]))},capabilities=caps);cs.commit_pointer(workspace_id=WS,generation=gen,km_revision=km_rev,capabilities=caps,source_ids=source_ids)
    d,active,man=checked(idx,WS);assert load(d/"chunks.json")==load(nd/"chunks.json") and load(d/"regions.json")==load(nd/"regions.json") and load(d/"documents.json")==load(nd/"documents.json")
    summary={**pre,"generation":gen,"vectors":len(mapped),"validation":val.to_dict(),"usage":g.summary()};atomic_write_json(run/"dense_summary.json",summary,indent=2);print("DENSE_READY",json.dumps(summary),flush=True)
if __name__=="__main__":main()
