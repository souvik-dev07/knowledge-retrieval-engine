"""Preserve explicit numbered plain-text sections without promoting log rows or prose lists."""
from phase1.extraction.plain_text import extract_plain_text_or_log
from phase2.pipeline.plain_text import prepare_plain_text_document_dir
import json


def test_numbered_sections_preserve_native_lines_and_offsets(tmp_path):
    raw=b"Operations manual\n\n1.  Setup\n\nConnect the controller.\n\n1.1.  Timeout\n\nTimeout is 30 seconds.\n\n1.2.  Recovery\n\nRetry only verified jobs.\n"
    text,_,blocks=extract_plain_text_or_log(raw,extension=".txt")
    headings=[b for b in blocks if b["type"]=="heading"]
    assert [(b['content'],b['line_start'],b['level']) for b in headings]==[
        ('1.  Setup',3,2),('1.1.  Timeout',7,3),('1.2.  Recovery',11,3)]
    for b in headings:
        assert text[b['offset_start']:b['offset_end']]==b['content']
    doc=prepare_plain_text_document_dir(tmp_path/"manual",document_id="manual",filename="manual.txt",raw_bytes=raw)
    data=json.loads((doc/"blocks.json").read_text())
    assert [b["content"] for b in data["blocks"] if b["type"]=="heading"]==["manual.txt",*[b["content"] for b in headings]]
    assert "### 1.1.  Timeout" in (doc/"repaired.md").read_text()


def test_unsourced_list_like_lines_and_logs_do_not_become_headings():
    for ext,text in [(".txt",b"1.  An isolated list bullet\n\nThis is ordinary prose.\n"),(".log",b"1.  Setup\n\n2.  Recovery\n")]:
        _,_,blocks=extract_plain_text_or_log(text,extension=ext)
        assert not any(b["type"]=="heading" for b in blocks)


def test_plain_text_version_binds_canonical_structure_and_raw_digest(tmp_path):
    one=prepare_plain_text_document_dir(tmp_path/"one",document_id="manual",filename="manual.txt",raw_bytes=b"Stable evidence.\n")
    repeat=prepare_plain_text_document_dir(tmp_path/"repeat",document_id="manual",filename="manual.txt",raw_bytes=b"Stable evidence.\n")
    changed=prepare_plain_text_document_dir(tmp_path/"changed",document_id="manual",filename="manual.txt",raw_bytes=b"New evidence.\n")
    a,b,c=[json.loads((p/"blocks.json").read_text()) for p in (one,repeat,changed)]
    assert a["source_sha256"]==b["source_sha256"] and a["published_version"]==b["published_version"]
    assert a["source_sha256"]!=c["source_sha256"] and a["published_version"]!=c["published_version"]
