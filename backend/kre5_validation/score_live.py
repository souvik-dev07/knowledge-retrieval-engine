"""Score completed raw live rows independently using unchanged frozen scorers."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,hashlib,json,math,statistics
from benchmarks.scorer_v2 import score_answer_v2
from benchmarks.scorer_v3 import score_answer_v3
from live_budget import events,RATES,CAP
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--benchmark-dir",default=str(ROOT/"benchmarks"));p.add_argument("--source-audit",default=str(ROOT/"replay_20270102_a/phase1_2_audit.json"));a=p.parse_args();bench=Path(a.benchmark_dir);run=Path(a.run).resolve();raw=events(run/"live_questions_only_results.jsonl");assert len(raw)==60 and len({r["id"] for r in raw})==60,"Not a complete frozen run"
 m=json.loads((bench/"benchmark60_manifest.json").read_text());gtpath=bench/"benchmark60_ground_truth.json";assert hashlib.sha256(gtpath.read_bytes()).hexdigest()==m["ground_truth_sha256"];g={x["id"]:x for x in json.loads(gtpath.read_text())["questions"]};assert set(g)=={r["id"] for r in raw}
 audit=json.loads(Path(a.source_audit).read_text());byfile={x["filename"].lower():x["source_id"] for x in audit}; rows=[]
 for r in raw:
  x=g[r["id"]];status="error" if r.get("operational_provider_error") else r["status"];kw=dict(ans_text=r.get("answer",""),status=status,reason=r.get("reason",""),error=r.get("error",""),cited_items=r.get("citations",[]),delivered_items=r.get("delivered",[]),gt_row=x);s2=score_answer_v2(**kw);s3=score_answer_v3(**kw);rows.append({"id":r["id"],"category":x["category"],"expected_state":x["expected_state"],"v2":s2,"v3":s3,"delivery_state":r.get("delivery_state"),"original_status":r["status"]})
 def targets(q):
  out=[]
  for s in q.get("expected_sources",[]):
   if isinstance(s,dict):name=s["document"].lower();loc=s.get("locator") or {};page=loc.get("page");slide=loc.get("slide")
   else:name=str(s).lower();page=slide=None
   sid=byfile.get(Path(name).name)
   if sid:out.append((sid,page,slide))
  return tuple(dict.fromkeys(out))
 def match(t,it):
  sid,pg,sl=t;loc=it.get("loc") or {};return sid==it.get("sid") and (pg is None or loc.get("pdf_page_number")==pg) and (sl is None or (loc.get("slide_number") or loc.get("pdf_page_number"))==sl)
 def ranking(doc_only=False):
  vals=[]
  for r in raw:
   ts=targets(g[r["id"]]);ts=tuple(dict.fromkeys((t[0],None,None) for t in ts)) if doc_only else ts
   if not ts:continue
   vals.append([min((j for req in r.get("phase3_ranked_per_requirement",[]) for j,it in enumerate(req,1) if match(t,it)),default=999) for t in ts])
  ret={"eligible":len(vals)}
  for k in (1,5,10):
   ret[f"recall@{k}"]=round(statistics.mean(sum(x<=k for x in ranks)/len(ranks) for ranks in vals),4);ret[f"hit@{k}"]=round(statistics.mean(min(ranks)<=k for ranks in vals),4);ret[f"all@{k}"]=round(statistics.mean(max(ranks)<=k for ranks in vals),4)
  ret["mrr@10"]=round(statistics.mean(1/min(ranks) if min(ranks)<=10 else 0 for ranks in vals),4);return ret
 def agg(k,subset=rows):return sum(bool(r["v3"].get(k)) for r in subset)
 def percentile(x,p):return round(sorted(x)[max(0,math.ceil(p*len(x))-1)],3) if x else None
 ledger=events(run/"provider_ledger.jsonl"); reserves={e["id"]:e for e in ledger if e["event"]=="reserve"};settles={e["id"]:e for e in ledger if e["event"]=="settle"};usage={};base=upper=0
 for i,r in reserves.items():
  e=settles.get(i,{});kind=r["kind"];u=usage.setdefault(kind,{"model":r["model"],"attempts":0,"confirmed":0,"uncertain":0,"pending":0,"input_tokens":0,"output_tokens":0,"upper_nano":0,"base_confirmed_nano":0});u["attempts"]+=1;charge=e.get("cost_upper_nano",r["bound_nano"]);u["upper_nano"]+=charge;upper+=charge
  if e.get("status")=="ok":
   u["confirmed"]+=1;it=e["input_tokens"] or 0;ot=e["output_tokens"] or 0;u["input_tokens"]+=it;u["output_tokens"]+=ot;bc=(it*RATES[r["model"]][0]+ot*RATES[r["model"]][1])//2;u["base_confirmed_nano"]+=bc;base+=bc
  elif not e:u["pending"]+=1
  else:u["uncertain"]+=1
 for u in usage.values():u["upper_usd"]=u.pop("upper_nano")/1e9;u["base_confirmed_estimate_usd"]=u.pop("base_confirmed_nano")/1e9
 def times(key):return {"p50":percentile([r[key] for r in raw if key in r],.5),"p95":percentile([r[key] for r in raw if key in r],.95)}
 summary={"mode":"rebuilt exact 17-source corpus, genuine Titan and Nova Lite, no bounded recovery/LAYA","n":len(raw),"phase3_complete":sum(bool(r.get("phase3_complete")) for r in raw),"phase3_document_rank":ranking(True),"phase3_locator_rank":ranking(),"phase4_ready":sum(bool(r.get("phase4_ready")) for r in raw),"phase4_decisions":dict(Counter(r.get("phase4_decision") for r in raw)),"final_statuses":dict(Counter(r["status"] for r in raw)),"delivery_states":dict(Counter(r.get("delivery_state") for r in raw)),"v2_grounded":sum(bool(r["v2"]["grounded_ok"]) for r in rows),"v3_grounded":agg("grounded_ok"),"v3_strict":agg("strict_full_key_ok"),"v3_asked":agg("asked_intent_ok"),"v3_gold_delivered":agg("gold_evidence_delivered"),"operational_errors":agg("operational_error"),"invalid_citations":sum(len(r.get("invalid_citations",[])) for r in raw),"citation_count":sum(len(r.get("citations",[])) for r in raw),"per_category":{c:{"n":len(v),"grounded":agg("grounded_ok",v),"gold_delivered":agg("gold_evidence_delivered",v)} for c in sorted({r["category"] for r in rows}) if (v:=[r for r in rows if r["category"]==c])},"latencies_ms":{k:times(k) for k in ("phase3_ms","phase4_ms","latency_ms","wall_ms")},"provider_usage":usage,"base_confirmed_estimate_usd":base/1e9,"conservative_total_usd":upper/1e9,"cap_respected":upper<=CAP}
 (run/"live_scored_report.json").write_text(json.dumps({"summary":summary,"scores":rows},indent=2));print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
