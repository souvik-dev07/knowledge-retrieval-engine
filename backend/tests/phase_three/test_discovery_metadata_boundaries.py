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


def test_repeating_same_section_cannot_increase_document_score():
    doc = _document("memo", "memo.pdf", "Pump calibration interval")
    req = decompose_query("What is the pump calibration interval?").requirements[0]
    copies = tuple(doc.sections[0].model_copy(update={"id": f"h{i}"}) for i in range(20))
    repeated = doc.model_copy(update={"sections": copies})
    assert _score_document_with_reasons(doc, req) == _score_document_with_reasons(repeated, req)


def test_evidence_hints_and_units_require_whole_tokens():
    from phase2.knowledge_map.contracts import EvidenceRef, SheetRef, ColumnRef
    doc = _document("memo", "memo.pdf", "Unrelated")
    sheet = SheetRef(id="s", name="telemetry", source_sheet=1, row_count=2, coverage="complete",
                     columns=(ColumnRef(id="c", name="accumulation", source_column=1, units=("m",)),))
    doc = doc.model_copy(update={"evidence": (EvidenceRef(id="table1", type="table"),),
                                 "sheets": (sheet,)})
    wrong = decompose_query("How does growth in stable systems occur?").requirements[0]
    assert not ({"unit_match", "evidence_type:table"} & set(_score_document_with_reasons(doc, wrong)[1]))
    right = decompose_query("Which table gives the measurement in m?").requirements[0]
    assert {"unit_match", "evidence_type:table"} <= set(_score_document_with_reasons(doc, right)[1])


def test_metadata_words_respect_unicode_boundaries():
    from phase3.discovery import _metadata_match
    assert not _metadata_match("cafe", "café")  # truncation is not exact spelling
    assert not _metadata_match("caf", "café")
    assert not _metadata_match("row", "arrow")
    assert _metadata_match("row", "row_count")
