"""Frozen-corpus zero-provider diagnostic, not the previous live qualification.

Reuses captured PDF extraction artifacts, reconstructs native non-PDF sources,
indexes all 17 exact frozen documents, runs each query phase independently, and
writes outcomes BEFORE reading the answer key. No cloud dispatch or embedding fabrication.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json, re, time, shutil
from unittest.mock import patch
from src.api.kre5_service import Kre5Service
from src.db.workspace_boundary_repo import InMemoryWorkspaceBoundaryRepository, SQLiteWorkspaceBoundaryRepository
from src.schemas.contracts.envelope import TrustedAuthContext
from src.schemas.contracts.boundary import DocumentSnapshot
from src.kre_core.phase2 import normalize_phase1_dir
from src.kre_core.phase3 import Phase3Slice3Engine,Slice3QueryRequest
from src.kre_core.phase3.router import load_registered_datasets_from_reader
from src.kre_core.phase4 import Phase4VerifierEngine,Phase4VerificationRequest
from src.kre_core.phase2.embeddings import EmbeddingCache,default_titan_v2_spec

ROOT=Path(__file__).resolve().parent
WS="ws_mixed_60"

def item(sid,loc): return {"sid":sid,"loc":dict(loc or {})}

def main():
    global WS
    parser=argparse.ArgumentParser(); parser.add_argument("--run-dir",required=True); parser.add_argument("--index-only",action="store_true"); parser.add_argument("--workspace",default=WS); parser.add_argument("--durable",action="store_true"); args=parser.parse_args(); WS=args.workspace
    run=Path(args.run_dir).resolve(); run.mkdir(parents=True,exist_ok=False)
    m=json.loads((ROOT/"benchmarks/benchmark60_manifest.json").read_text()); questions=json.loads((ROOT/"benchmarks/benchmark60_questions_only.json").read_text())["questions"]
    assert sha256((ROOT/"benchmarks/benchmark60_questions_only.json").read_bytes()).hexdigest()==m["questions_only_sha256"]
    assert len(questions)==60
    repo=SQLiteWorkspaceBoundaryRepository(run/"workspace_registry.db") if args.durable else InMemoryWorkspaceBoundaryRepository(); repo.create_workspace("Frozen 17 source diagnostic","usr_alice",WS)
    auth=TrustedAuthContext(authorized_workspace_id=WS,principal_id="usr_alice",principal_roles=("owner",),access_policy_version="v1")
    service=Kre5Service(run/"store",repo); pipeline=service._pipeline()
    audit=[]; start=time.monotonic()
    with patch("botocore.client.BaseClient._make_api_call",side_effect=RuntimeError("Live AWS calls blocked")):
        for s in m["corpus_17_docs"]:
            paths=list((ROOT/"data").rglob(s["filename"])); assert len(paths)==1
            source=paths[0]; b=source.read_bytes(); assert len(b)==s["bytes"] and sha256(b).hexdigest()==s["sha256"]
            t=time.monotonic()
            if source.suffix.lower()==".pdf":
                receipt=ROOT/"src/output"/source.stem
                assert (receipt/(source.stem+".json")).is_file() and (receipt/"repaired.md").is_file() and (receipt/"repair_report.json").is_file()
                source_pdf=source
                if args.durable:
                    source_pdf=run/"store"/"sources"/WS/(source.stem+"-"+s["sha256"][:12])/s["sha256"]/source.name
                    source_pdf.parent.mkdir(parents=True,exist_ok=False);source_pdf.write_bytes(b)
                    # A prior workspace-bound evidence.json is NOT transferable.
                    # Import the parser/repair receipt only, then normalize original
                    # bytes and regenerate all canonical evidence IDs in this scope.
                    original_receipt=receipt
                    envelope=original_receipt/"evidence.json"
                    if envelope.exists():
                        prior=json.loads(envelope.read_text())
                        assert prior.get("source_format")=="pdf" and prior.get("content_hash")==s["sha256"], "Receipt/source hash mismatch"
                    receipt=run/"store"/"parser_receipts"/WS/source.stem
                    receipt.mkdir(parents=True,exist_ok=False)
                    receipt_lock={}
                    for artifact in (source.stem+".json",source.stem+".md","repaired.md","repair_report.json","repair_quality.json"):
                        original=original_receipt/artifact
                        if original.is_file():
                            shutil.copyfile(original,receipt/artifact)
                            receipt_lock[artifact]=sha256(original.read_bytes()).hexdigest()
                            assert sha256((receipt/artifact).read_bytes()).hexdigest()==receipt_lock[artifact]
                    (receipt/"receipt_import_lock.json").write_text(json.dumps({"source_sha256":s["sha256"],"new_workspace":WS,"parser_artifacts":receipt_lock,"prior_envelope_not_imported":True},indent=2))
                    assert not (receipt/"evidence.json").exists()
                doc=normalize_phase1_dir(receipt,workspace_id=WS,source_version=s["sha256"][:32],pdf_path=source_pdf,
                                          expected_pdf_sha256=s["sha256"],allowed_pdf_roots=(source_pdf.parent,),display_name=source.name,prefer_pdf_hash=True)
                assert doc.workspace_id==WS and doc.content_hash==s["sha256"] and doc.source_version==s["sha256"][:32], (source.name,doc.content_hash,doc.source_version)
                phase1_ms=(time.monotonic()-t)*1000
                result=pipeline.ingest_document(doc)
                repo.create_source(workspace_id=WS,title=source.name,source_id=doc.source_id)
                repo.save_document_snapshot(DocumentSnapshot(workspace_id=WS,document_id=doc.source_id,source=source.name,version=doc.source_version,format=doc.source_format,incomplete_coverage_flag=not doc.doc_authoritative_for_phase2,exclusions=doc.doc_defects,persisted_rows=result.chunk_count,total_rows=max(len(doc.regions),result.chunk_count),created_at=datetime.now(timezone.utc).isoformat()))
                record={"filename":source.name,"source_id":doc.source_id,"phase1_mode":"cached_pdf_receipt_normalized_against_original","regions":doc.region_counts(),"phase1_authoritative":doc.doc_authoritative_for_phase2,"phase1_ms":phase1_ms,"phase2_ms":result.elapsed_ms,"chunks":result.chunk_count}
            else:
                sid=re.sub(r"[^A-Za-z0-9_.-]+","_",source.stem)+"-"+s["sha256"][:12]
                p=service.publish_bytes(auth,sid,source.name,b)
                record={"filename":source.name,"source_id":p.source_id,"phase1_mode":"fresh_local_native","quality_status":p.quality_status,"chunks":p.chunk_count,"phase1_and_2_ms":(time.monotonic()-t)*1000}
            audit.append(record);print("INGEST",len(audit),"/17",source.name,"chunks",record["chunks"],flush=True)
            (run/"phase1_2_audit.json").write_text(json.dumps(audit,indent=2,default=str))
        reader=pipeline.reader(WS); assert reader.snapshot is not None and len(reader.list_sources())==17
        chunks=reader.get_chunks(); regions=reader.get_regions(); doc_metas=reader.list_sources(); manifest=reader.get_artifact_manifest()
        cache=EmbeddingCache(ROOT/"src/output/phase2_v3"); spec=default_titan_v2_spec("amazon.titan-embed-text-v2:0")
        eligible={(c["text_hash"],c["chunker_version"]) for c in chunks if c.get("embed_slot")=="narrative_dense" and c.get("trust_level")!="rejected"}
        cache_hits=sum(cache.get(spec,h,v) is not None for h,v in eligible)
        report={"snapshot":reader.snapshot.generation,"source_count":len(doc_metas),"region_count":len(regions),"regions_by_trust":dict(Counter(r["trust_level"] for r in regions)),"chunk_count":len(chunks),"bm25_count":manifest.get("artifacts",{}).get("bm25_index",{}).get("count"),"eligible_unique_titan_inputs":len(eligible),"cached_vectors":cache_hits,"new_vectors_needed_for_full_dense":len(eligible)-cache_hits,"phase1_2_wall_seconds":round(time.monotonic()-start,3),"source_corpus_exact":17,"mode":"offline_lexical_no_generation"}
        (run/"snapshot_summary.json").write_text(json.dumps(report,indent=2));print("SNAPSHOT",json.dumps(report),flush=True)
        if args.index_only: return
        datasets,value_index=load_registered_datasets_from_reader(reader)
        p3=Phase3Slice3Engine(lambda _:reader,registered_datasets=datasets,value_index=value_index)
        p4=Phase4VerifierEngine(lambda _:reader,registered_datasets=datasets,value_index=value_index)
        raw=[]
        for q in questions:
            qid=q["id"]; text=q["question"]
            try:
                r3=p3.execute(Slice3QueryRequest(workspace_id=WS,query=text,top_k=10,enable_selective_dense=False))
                ranked=[]
                for req in r3.requirement_results:
                    ranked.append([item(ev.citation.source_id,ev.citation.locator) for ev in req.primary_evidence[:10]])
                r4=p4.verify(Phase4VerificationRequest(workspace_id=WS,query=text,slice3_result=r3,enable_semantic_verifier=False))
                r5=service.answer(auth,text).response
                delivered=[item(e.source_id,e.locator) for e in r5.packet.verified_evidence]
                for sr in r5.packet.structured_results:
                    if sr.verified:
                        delivered += [item(sr.source_id,loc) for loc in sr.record_locators] or [item(sr.source_id,{})]
                cited=[item(c.source_id,c.locator) for c in r5.citations]
                row={"id":qid,"phase3_status":r3.status.value,"phase3_complete":r3.complete_coverage,"phase3_ranked_per_requirement":ranked,"phase3_ms":r3.total_elapsed_ms,"phase4_decision":r4.decision.value,"phase4_ready":r4.ready_for_phase5,"phase4_verified_sources":[item(e.source_id,e.locator) for e in r4.verified_evidence],"status":r5.status.value,"delivery_state":r5.delivery_state.value,"answer":r5.answer_text,"reason":r5.abstention_reason,"error":r5.error,"citations":cited,"delivered":delivered,"latency_ms":r5.latency_ms,"provider_calls":r5.provider_calls,"invalid_citations":list(r5.invalid_citation_ids)}
            except Exception as exc:
                row={"id":qid,"status":"error","error":f"{type(exc).__name__}: {exc}","citations":[],"delivered":[],"phase3_ranked_per_requirement":[],"provider_calls":0}
            raw.append(row);(run/"raw_questions_only_results.json").write_text(json.dumps(raw,indent=2,default=str));print("QUERY",len(raw),"/60",qid,row["status"],flush=True)
    assert len(raw)==60
    print("DONE_NO_GOLD_READ",flush=True)
if __name__=="__main__":main()
