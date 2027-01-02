"""Seal a reproducible uniform random sample of 60 of the 120 unused questions.
No score, answer content or category influences sample selection.
"""
import argparse,hashlib,json,random
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--out",required=True);p.add_argument("--seed",required=True,type=int);p.add_argument("--workspace",required=True);a=p.parse_args()
    src=Path(a.source);out=Path(a.out);oldp=ROOT/"benchmarks/benchmark60_questions_only.json";old=set(q["id"] for q in json.loads(oldp.read_text())["questions"])
    questions=json.loads(src.read_text())["questions"];assert len(questions)==180 and len({q["id"] for q in questions})==180
    eligible=sorted((q for q in questions if q["id"] not in old),key=lambda q:q["id"]);assert len(eligible)==120
    chosen=random.Random(a.seed).sample(eligible,60);assert not old.intersection(q["id"] for q in chosen)
    out.mkdir(parents=True,exist_ok=False)
    qpath=out/"benchmark60_questions_only.json";gpath=out/"benchmark60_ground_truth.json"
    dump(qpath,{"benchmark_id":"kre-random60-new-workspace","questions":[{"id":q["id"],"question":q["question"]} for q in chosen]})
    dump(gpath,{"benchmark_id":"kre-random60-new-workspace","questions":chosen})
    prior=json.loads((ROOT/"benchmarks/benchmark60_manifest.json").read_text())
    dump(out/"benchmark60_manifest.json",{"benchmark_id":"kre-random60-new-workspace","workspace_id":a.workspace,"selected_seed":a.seed,"selection":"uniform without replacement from 120 question IDs excluding prior frozen 60","source180_sha256":sha(src),"excluded_questions_sha256":sha(oldp),"questions_only_sha256":sha(qpath),"ground_truth_sha256":sha(gpath),"corpus_17_docs":prior["corpus_17_docs"],"selected_ids":[q["id"] for q in chosen]})
    print("SEALED",a.workspace,a.seed,sha(qpath),sha(gpath),flush=True)
if __name__=="__main__":main()
