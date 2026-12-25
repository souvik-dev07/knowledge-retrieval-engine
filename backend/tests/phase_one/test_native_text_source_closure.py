"""Synthetic physical-source tests; no qualification document or qrel inputs."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from phase1.publication.coverage import annotate_blocks, classify_block
from phase1.publication.native_source_binding import bind_native_source
from phase1.repair.structure.source_words import visible_words


def physical_pdf(tmp_path: Path):
    pdf=tmp_path/"native-source.pdf"
    lines=[
        "The orchard register records the original source",
        "exactly as printed in its official record.",
        "A separate inventory lists blue equipment only.",
        "Repeated source label",
        "Repeated source label",
        "- The operator checks the nightly records.",
    ]
    writer=PdfWriter()
    page=writer.add_blank_page(width=600,height=800)
    page[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({
        NameObject("/F1"):DictionaryObject({NameObject("/Type"):NameObject("/Font"),
                                           NameObject("/Subtype"):NameObject("/Type1"),
                                           NameObject("/BaseFont"):NameObject("/Helvetica")})})})
    stream=DecodedStreamObject()
    stream.set_data("\n".join(f"BT /F1 12 Tf 50 {750-i*35} Td ({line}) Tj ET" for i,line in enumerate(lines)).encode())
    page[NameObject("/Contents")]=writer._add_object(stream)
    writer.write(pdf)
    width,height,words=visible_words(pdf,1)
    rows=[]
    for word in sorted(words,key=lambda w:(w.y,w.x)):
        if not rows or abs(word.y-rows[-1][0].y)>2:
            rows.append([])
        rows[-1].append(word)
    assert len(rows)==len(lines)
    def box(*indexes):
        merged=[w for i in indexes for w in rows[i]]
        return [min(w.x for w in merged),height-max(w.y+w.height for w in merged),
                max(w.right for w in merged),height-min(w.y for w in merged)]
    def block(i,content,bbox,kind="paragraph"):
        return {"id":f"b{i}","type":kind,"page":1,"bbox":bbox,
                "locator":[i],"content":content,"status":"evidence"}
    blocks=[
        block(0," ".join(lines[:2]),box(0,1)),
        block(1,lines[2],box(0,1)),
        block(2," ".join(reversed(lines[:2])),box(0,1)),
        block(3,lines[3],box(3)),
        block(4,lines[5][2:],box(5),"list item"),
    ]
    return pdf,blocks


def test_native_text_physical_offsets_bbox_and_ambiguity(tmp_path):
    pdf,blocks=physical_pdf(tmp_path)
    verified,wrong,reversed_order,repeated,marker=bind_native_source(blocks,pdf)
    physical=PdfReader(pdf).pages[0].extract_text()
    source_sha=sha256(pdf.read_bytes()).hexdigest()
    for block in (verified,marker):
        proof=block["native_text_source_proof"]
        a,b=proof["start"],proof["end"]
        assert proof["pdf_sha256"]==source_sha
        assert proof["page_text_sha256"]==sha256(physical.encode()).hexdigest()
        assert block["content"]==physical[a:b]
        assert block["native_search_text"]==" ".join(physical[a:b].split())
        assert block["native_text_source_proof_status"]=="verified"
    assert "\n" in verified["content"] and marker["content"].startswith("- ")
    for block in (wrong,reversed_order):
        assert block["native_text_source_proof_status"]=="unverified"
        assert block["proof_scope"]=="discovery_only"
        assert "native_text_source_proof" not in block
    repeated_proof=repeated["native_text_source_proof"]
    assert repeated_proof["kind"]=="identical_native_page_occurrences"
    assert "physical_page_text_offsets" not in repeated
    offsets=repeated_proof["candidate_offsets"]
    assert len(offsets)==2 and all(physical[a:b]==repeated["content"] for a,b in offsets)
    assert repeated_proof["bbox"]==repeated["bbox"]
    assert wrong["structural_unresolved_reason"]=="native_text_source_bbox_mismatch"
    assert reversed_order["structural_unresolved_reason"]=="native_text_source_glyphs_unbound_or_ambiguous"
    assert repeated["native_text_source_proof_status"]=="verified"
    annotate_blocks([verified,wrong,reversed_order,repeated,marker],{}, "v",source_sha256=source_sha)
    assert [b["status"] for b in (verified,wrong,reversed_order,repeated,marker)]==[
        "evidence","unresolved","unresolved","evidence","evidence"]
    changed=deepcopy(verified)
    changed["content"]="Replaced content after publication."
    assert classify_block(changed,{},"v",source_sha256=source_sha)[0]=="unresolved"
    assert classify_block(verified,{},"v",source_sha256="f"*64)[0]=="unresolved"
    missing={**blocks[1],"id":"missing-native-box","bbox":None}
    [derived]=bind_native_source([missing],pdf)
    assert derived["native_bbox_origin"]=="derived_unique_positioned_row"
    assert derived["native_text_source_proof"]["kind"]=="unique_native_positioned_row"
    assert physical[derived["physical_page_text_offsets"][0]:derived["physical_page_text_offsets"][1]]==derived["content"]
    assert classify_block(derived,{},"v",source_sha256=source_sha)[0]=="evidence"



def test_missing_original_legacy_and_independent_crop_are_not_reinterpreted(tmp_path):
    pdf,blocks=physical_pdf(tmp_path)
    assert bind_native_source(blocks,None)==blocks
    crop={**blocks[1],"id":"accepted-crop","content":"Independently attested crop transcription.",
          "evidence_origin":"independent_source_crop","crop_sha256":"c"*64}
    [unchanged]=bind_native_source([crop],pdf)
    assert unchanged==crop


def test_phase2_and_phase3_cannot_index_or_quote_unverified_native_text(tmp_path):
    from phase2.chunking.service import ContextAwareChunker
    from phase2.embedding.preparation.builder import build_embedding_inputs
    from phase3.contracts import Slice2QueryRequest
    from tests.phase_three.test_slice2_retrieval import _auth, _publish_pdf, _setup_env
    import json

    pdf,source=physical_pdf(tmp_path)
    blocks=bind_native_source(source,pdf)
    source_sha=sha256(pdf.read_bytes()).hexdigest()
    annotate_blocks(blocks,{}, "v",source_sha256=source_sha)
    payload={"publication_schema":2,"document_id":"register","source_version":"v",
             "published_version":"p","filename":"register.pdf","status":"PARTIAL",
             "source_sha256":source_sha,"blocks":blocks}
    markdown="\n\n".join(block["content"] for block in blocks)
    chunked=ContextAwareChunker().chunk(markdown,payload)
    assert {span["block_id"] for chunk in chunked["chunks"] for span in chunk["spans"]}=={"b0","b3","b4"}
    unresolved={"b1","b2"}
    assert all(chunked["blocks"][id]["status"]=="unresolved" for id in unresolved)
    manifest=build_embedding_inputs(chunked,artifact_sha256=sha256(json.dumps(chunked).encode()).hexdigest(),
                                    integrity="chunked.json")
    for rec in manifest["inputs"]:
        if rec["status"]=="eligible":
            assert not unresolved.intersection(str(id) for id in rec["source"]["block_ids"])
    pipeline,_,_,_,_,retriever=_setup_env(tmp_path)
    _publish_pdf(pipeline,tmp_path/"docs",workspace_id="ws_1",doc_id="register",
                 filename="register.pdf",md=markdown,blocks=blocks)
    quote=retriever.execute(_auth("ws_1"),Slice2QueryRequest(query="Quote the passage blue equipment only"))
    assert not quote.claim_evidence
    assert all("blue equipment only" not in e.text for e in quote.evidence)
    good=retriever.execute(_auth("ws_1"),Slice2QueryRequest(query="Quote the passage original source exactly as printed"))
    assert good.claim_evidence and "original source" in good.claim_evidence[0].text
