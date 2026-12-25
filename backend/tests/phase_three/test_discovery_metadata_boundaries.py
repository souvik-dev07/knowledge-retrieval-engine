from phase2.knowledge_map.contracts import DocumentMap, SectionRef
from phase3.discovery import _score_document_with_reasons
from phase3.planner import decompose_query


def _document(doc_id, filename, title):
    return DocumentMap(
        workspace_id="ws", document_id=doc_id, filename=filename,
        source_version="v1", published_version="p1", document_type="pdf", search_key=doc_id,
        sections=(SectionRef(id="s1", title=title, heading_path=(title,), level=1),),
    )


def test_negative_qualifier_is_not_a_substring_metadata_match():
    doc = _document("canary_notes", "canary_notes.txt", "Notes")
    req = decompose_query(
        "What is the MT Bench score and uncertainty with no system prompt?"
    ).requirements[0]
    score, reasons, _ = _score_document_with_reasons(doc, req)
    assert score == 0
    assert not reasons


def test_metadata_matches_whole_filename_tokens_and_exact_references():
    doc = _document("unseen_mistral_7b", "unseen_mistral_7b.pdf", "Attention")
    req = decompose_query("How does Mistral 7B handle inference?").requirements[0]
    score, reasons, _ = _score_document_with_reasons(doc, req)
    assert score >= 40
    assert "filename_term" in reasons
