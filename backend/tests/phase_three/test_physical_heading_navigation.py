"""Logical heading labels navigate an independently bound physical source."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest
from pypdf import PdfWriter

from phase1.publication.coverage import annotate_blocks
from phase1.publication.heading_text import heading_navigation_text
from phase1.publication.native_source_binding import bind_native_source
from phase2.embedding.preparation.validation import validate_document
from phase3.contracts import Slice2QueryRequest
from phase3.hydration import verify_canonical_passage
from tests.phase_one.synthetic_pdf_source import add_printed_text, source_box
from test_slice2_retrieval import _auth, _publish_pdf, _setup_env


def test_physical_heading_logical_navigation_manifest_and_citation(tmp_path):
    path=tmp_path/"appendix.pdf"
    writer=PdfWriter()
    writer.add_blank_page(400,400)
    writer.write(path)
    raw_heading="A A PPENDIX"
    logical="A APPENDIX"
    body="The operations appendix describes the instrumentation."
    add_printed_text(path,{1:[(raw_heading,50,350,12),(body,50,310,10)]})
    blocks=bind_native_source([
        {"id":"h","type":"heading","level":1,"page":1,"content":logical,
         "bbox":source_box(path,1,raw_heading),"locator":[0]},
        {"id":"p","type":"paragraph","page":1,"content":body,
         "bbox":source_box(path,1,body),"locator":[1]},
    ],path)
    source_sha=sha256(path.read_bytes()).hexdigest()
    annotate_blocks(blocks,{},"v",source_sha256=source_sha)
    assert blocks[0]["content"]==raw_heading
    assert heading_navigation_text(blocks[0])==logical
    pipeline,commits,kmap,_,_,retriever=_setup_env(tmp_path)
    doc_dir=_publish_pdf(pipeline,tmp_path/"docs",workspace_id="ws_1",doc_id="appendix",
                         filename="appendix.pdf",md=f"# {logical}\n\n{body}",blocks=blocks)
    ptr=commits.get_pointer("ws_1","appendix")
    canonical=json.loads((doc_dir/"chunked.json").read_text())
    assert canonical["chunks"][0]["heading_path"]==[logical]
    assert canonical["blocks"]["h"]["content"]==raw_heading
    manifest=json.loads((doc_dir/"embedding_inputs.json").read_text())
    assert logical in next(i["text"] for i in manifest["inputs"] if i["status"]=="eligible")
    doc_map=kmap.get_snapshot_document("ws_1","appendix",ptr.source_version,ptr.published_version,
                                       digest=ptr.knowledge_map_digest)
    assert doc_map.sections[0].title==logical
    result=retriever.execute(_auth("ws_1"),Slice2QueryRequest(query="Quote the passage appendix describes the instrumentation"))
    assert result.status=="answered"
    heading=next(p for e in result.evidence for p in e.passages if p.role=="parent_section")
    assert heading.text==raw_heading
    assert verify_canonical_passage(heading,{"appendix":canonical["blocks"]})
    altered=deepcopy(canonical)
    altered["blocks"]["h"]["logical_heading"]="Unverified different heading"
    assert heading_navigation_text(altered["blocks"]["h"])==raw_heading
    with pytest.raises(ValueError,match="heading path differs"):
        validate_document(altered)
