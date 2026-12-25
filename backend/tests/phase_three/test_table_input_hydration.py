import pytest
from phase2.embedding.preparation.serializers.evidence import typed_content
from phase3.hydration import _table_input_positions, reconstruct_verified_table_rows, UnboundSearchHit

def test_ranking_partition_cannot_hydrate_unranked_or_forged_rows():
    block={"id":"t","type":"table","page":4,"status":"evidence","grid_verified":True,
           "headers":["Signal","Value"],"rows":[[{"text":"A"},{"text":"7"}],
             [{"text":"B"},{"text":"8"}],[{"text":"C"},{"text":"9"}]]}
    _,context,lines,_=typed_content(block,"sample.pdf","Table 3: Signals")
    prefix="\n".join(context)+"\n\n"
    assert _table_input_positions(prefix+lines[1]+"\n"+lines[2],lines)==(1,2)
    with pytest.raises(UnboundSearchHit):_table_input_positions(prefix+lines[0]+"\n"+lines[2],lines)
    with pytest.raises(UnboundSearchHit):_table_input_positions(prefix+lines[1].replace('"8"','"999"'),lines)
    rows=reconstruct_verified_table_rows(block,"sample.pdf","Table 3: Signals")
    assert all(row[3].startswith("Table 3: Signals\nHeaders:") for row in rows)
    assert rows[1][2]==((2,1,4),(2,2,4))

def test_exact_ranked_table_row_with_uncertainty_requires_matching_row_and_header():
    from phase3.support import table_row_fact
    from phase3.planner import decompose_query
    from phase3.contracts import EvidencePassage
    from phase3.exact_evidence import CitationRef
    def part(text):
        return EvidencePassage(text=text,role="primary",grid_verified=True,citation=CitationRef(
            citation_id="c",document_id="doc",publication_id="pub",source_version="v",published_version="p",
            artifact_sha256="sha",page=2,block_id="t",row_index=1,passage_sha256="s"))
    req=decompose_query("What is the response score and uncertainty with no filter?").requirements[0]
    text='Table 4: Mean response score over repeated tests.\nHeaders: ["Mode","Response"]\nRow 1: ["No filter","7.4 ± 0.2"]'
    assert table_row_fact(req,part(text))==("response","no filter","7.4 ± 0.2")
    assert table_row_fact(req,part(text.replace("No filter","Adaptive filter"))) is None
    assert table_row_fact(req,part(text.replace("7.4 ± 0.2","7.4"))) is None
    assert table_row_fact(req,part(text.replace("response score","speed score"))) is None

def test_interval_table_row_binds_both_bounds_subject_and_measure():
    from phase3.support import table_row_fact
    from phase3.planner import decompose_query
    from phase3.contracts import EvidencePassage
    from phase3.exact_evidence import CitationRef
    base='Annual Fee Table\nSource header context: If quantity ordered is—\nHeaders: ["At least","But less than","Retail"]\nRow 1: ["100","200","27"]'
    def part(text):
        return EvidencePassage(text=text,role="primary",grid_verified=True,citation=CitationRef(
            citation_id="c",document_id="doc",publication_id="pub",source_version="v",published_version="p",
            artifact_sha256="sha",page=2,block_id="t",row_index=1,passage_sha256="s"))
    req=lambda text:decompose_query(text).requirements[0]
    question="In the Annual Fee Table, for quantity ordered at least 100 but less than 200, what is the Retail fee?"
    assert table_row_fact(req(question),part(base))==("retail","100–200","27")
    assert table_row_fact(req(question.replace("200,","201,")),part(base)) is None
    assert table_row_fact(req(question.replace("quantity ordered","unit price")),part(base)) is None
    assert table_row_fact(req(question.replace("Retail fee","Retail tax")),part(base)) is None
    assert table_row_fact(req(question),part(base.replace("Annual Fee Table","Sample Fee Table"))) is None
