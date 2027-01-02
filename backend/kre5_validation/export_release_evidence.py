"""Lock the exact raw evidence locally and publish only sanitized audit material."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
def scrub(x):
    if isinstance(x,list):return [scrub(v) for v in x]
    if isinstance(x,dict):
        return {k:scrub(v) for k,v in x.items() if k not in {"request_id","file","s3_url","local_artifact_path","document_path","absolute_path"}}
    if isinstance(x,str):
        return re.sub(r'(?:/home/[^\s\]\)\"]+|/tmp/[^\s\]\)\"]+|s3://[^\s\]\)\"]+|https?://[^\s\]\)\"]*amazonaws\.com[^\s\]\)\"]*)','[local/private locator removed]',x)
    return x
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);p.add_argument('--benchmark-dir',default=str(ROOT/'benchmarks'));p.add_argument('--source-audit',required=True);a=p.parse_args();run=Path(a.run).resolve();target=Path(a.out);target.mkdir(parents=True,exist_ok=True)
 bench=Path(a.benchmark_dir);audit=Path(a.source_audit)
 raw_hashes={}
 for f in sorted(run.rglob('*')):
    if f.is_file():raw_hashes[str(f.relative_to(run))]={"sha256":sha(f),"bytes":f.stat().st_size}
 # Keep original raw hashes, not live URLs or filesystem paths, on public GitHub.
 summary=load(run/'live_scored_report.json');assert summary['summary']['n']==60
 raw=[json.loads(x) for x in (run/'live_questions_only_results.jsonl').read_text().splitlines()];assert len(raw)==60
 dump(target/'raw_artifact_lock.json',{'run_name':run.name,'raw_artifacts':raw_hashes,'source_audit_sha256':sha(audit),'benchmark_files':{f.name:sha(f) for f in bench.glob('benchmark60_*.json')}})
 for fn in ('live_scored_report.json','routing_independent_report.json','live_timing.json','sealed_code_sha256.json'):
    if (run/fn).exists():dump(target/fn,scrub(load(run/fn)))
 dump(target/'source_audit.json',scrub(load(audit)))
 # Include answers, exact public citation locations, and case results, stripping internal file paths/URLs.
 with (target/'sanitized_case_results.jsonl').open('w') as f:
    for row in raw:f.write(json.dumps(scrub(row),ensure_ascii=False,separators=(',',':'))+'\n')
 for fn in ('benchmark60_manifest.json','benchmark60_questions_only.json','benchmark60_ground_truth.json'):
    dump(target/fn,load(bench/fn))
 dump(target/'public_evidence_sha256.json',{f.name:sha(f) for f in sorted(target.iterdir()) if f.is_file() and f.name!='public_evidence_sha256.json'})
 print('LOCK',run.name,len(raw_hashes),'raw hashes;',len(raw),'sanitized cases')
if __name__=='__main__':main()
