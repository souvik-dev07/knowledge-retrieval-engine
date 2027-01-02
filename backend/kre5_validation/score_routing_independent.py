"""Supplementary routing score; never modifies frozen answer scores."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
@lru_cache(None)
def csvrows(path):
    for enc in ('utf-8-sig','utf-8','latin-1'):
        try:
            with path.open(encoding=enc,newline='') as f:
                rd=csv.reader(f);header=[x.strip() for x in next(rd)];rows={}
                for num,record in enumerate(rd,2):
                    if len(record)==len(header):
                        rows[num]=(rd.line_num,dict(zip(header,record)))
                return rows
        except UnicodeDecodeError:
            continue
    return {}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--benchmark-dir',default=str(ROOT/'benchmarks'));ap.add_argument('--source-audit',default=str(ROOT/'replay_20270102_a/phase1_2_audit.json'));args=ap.parse_args();bench=Path(args.benchmark_dir);run=Path(args.run)
    m=load(bench/'benchmark60_manifest.json');gpath=bench/'benchmark60_ground_truth.json';assert hashlib.sha256(gpath.read_bytes()).hexdigest()==m['ground_truth_sha256']
    gold={q['id']:q for q in load(gpath)['questions']}
    audit=load(Path(args.source_audit))
    sources={x['filename'].lower():x['source_id'] for x in audit}
    corpus={}
    for s in m['corpus_17_docs']:
        p,=list((ROOT/'data').rglob(s['filename']));assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'];corpus[s['filename'].lower()]=p
    raw=[json.loads(l) for l in (run/'live_questions_only_results.jsonl').read_text().splitlines()]
    scores={r['id']:r['v3'] for r in load(run/'live_scored_report.json')['scores']}
    assert len(raw)==len(scores)==len(gold)==60
    out=[]
    for r in raw:
        q=gold[r['id']];targets=q.get('expected_sources',[]);ranked=[x for req in r.get('phase3_ranked_per_requirement',[]) for x in req];deliv=r.get('delivered',[])
        union=ranked+deliv
        docs=[];locations=[];csvfilters=[]
        for target in targets:
            name=target['document'].lower();sid=sources[name];loc=target.get('locator') or {}
            items=[e.get('loc',{}) for e in union if e['sid']==sid]
            delivered=[e.get('loc',{}) for e in deliv if e['sid']==sid]
            docs.append({'name':name,'retrieved':any(e['sid']==sid for e in ranked),'routed':bool(items),'delivered':bool(delivered)})
            if 'page' in loc or 'slide' in loc:
                pos=loc.get('page',loc.get('slide'))
                def matches(x):return (x.get('slide_number') or x.get('pdf_page_number'))==pos
                locations.append({'name':name,'position':pos,'routed':any(matches(x) for x in items),'delivered':any(matches(x) for x in delivered)})
            if name.endswith('.csv') and loc.get('filter'):
                rows=csvrows(corpus[name]);selected={e['row_number'] for e in delivered if e.get('kind')=='csv_row' and e.get('row_number') in rows and rows[e['row_number']][0]==e.get('line_end')};selection=[rows[i][1] for i in selected]
                filters=loc['filter']
                def eq(a,b): return str(a).strip().casefold()==str(b).strip().casefold()
                def match(row):return all(any(eq(row.get(k),z) for z in (v if isinstance(v,list) else [v])) for k,v in filters.items())
                valid=[x for x in selection if match(x)]
                all_values=all(all(any(eq(x.get(k),z) for x in valid) for z in v) for k,v in filters.items() if isinstance(v,list))
                expected={i for i,(_,row) in rows.items() if match(row)}
                csvfilters.append({'name':name,'delivered_rows':len(selection),'matching_rows':len(valid),'filter_supported':bool(valid) and len(valid)==len(selection) and all_values,'expected_rows':len(expected),'matched_expected_rows':len(expected & selected),'full_filter_coverage':bool(expected) and expected==selected})
        out.append({'id':r['id'],'category':q['category'],'grounded':bool(scores[r['id']]['grounded_ok']),'docs':docs,'locations':locations,'csvfilters':csvfilters,'csv_case':any(d['name'].endswith('.csv') for d in docs),'multi_doc':len(set(d['name'] for d in docs))>1,'unmeasured_docx_section':sum('document_section_page' in t.get('locator',{}) for t in targets)})
    def summarize(rows):
        doc=[r for r in rows if r['docs']];loc=[r for r in rows if r['locations']];filt=[r for r in rows if r['csvfilters']]
        return {'queries':len(rows),'grounded':sum(r['grounded'] for r in rows),'any_gold_document_routed':sum(any(d['routed'] for d in r['docs']) for r in doc),'all_gold_documents_routed':sum(all(d['routed'] for d in r['docs']) for r in doc),'all_gold_documents_delivered':sum(all(d['delivered'] for d in r['docs']) for r in doc),'document_eligible':len(doc),'all_measurable_pdf_or_slide_positions_routed':sum(all(d['routed'] for d in r['locations']) for r in loc),'all_measurable_pdf_or_slide_positions_delivered':sum(all(d['delivered'] for d in r['locations']) for r in loc),'position_eligible':len(loc),'csv_filtered_row_support':sum(all(d['filter_supported'] for d in r['csvfilters']) for r in filt),'csv_filtered_eligible':len(filt),'csv_full_filter_coverage':sum(all(d['full_filter_coverage'] for d in r['csvfilters']) for r in filt),'docx_section_gold_not_measurable':sum(r['unmeasured_docx_section'] for r in rows)}
    summary={'all':summarize(out),'csv':summarize([r for r in out if r['csv_case']]),'cross_document':summarize([r for r in out if r['multi_doc']]),'incorrect_answer_cases':summarize([r for r in out if not r['grounded']])}
    report={'summary':summary,'cases':out}
    (run/'routing_independent_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
