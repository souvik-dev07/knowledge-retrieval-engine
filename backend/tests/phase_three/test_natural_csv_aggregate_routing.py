"""Independent synthetic Phase 3 tests for natural CSV aggregate routing.

Every numeric expectation follows from the invented rows immediately below.
No provider, retrieval oracle, answer fixture, or external benchmark is used.
"""
from decimal import Decimal

import pytest

from phase3.slice5_retrieval import Slice5Retriever
from phase3.synthesis_contracts import Slice5QueryRequest
from test_slice4_structured import _auth, _publish_csv, _publish_pdf, _setup


ORCHARD = """Orchard,Harvest_Year,Harvest_Date,Grade,Packed_Kg,Spoiled_Kg,Shift
Bracken,2028,2028-04-01,A,12.5,0.5,Dawn
Bracken,2028,2028-04-03,B,7.5,1.0,Dusk
Mallow,2028,2028-04-01,A,20,2,Dawn
Mallow,2027,2027-04-05,A,30,3,Dusk
Bracken,2027,2027-04-05,A,10,,Dawn
Mallow,2028,2028-04-03,B,,1,Dusk
"""
KILN = """Station,Log Date,Calendar Year,Outcome,Kilowatt Hours,Cycle Minutes
Rook,2026-01-02,2026,Pass,8.0,16
Rook,2026-01-05,2026,Fail,12.0,22
Lark,2026-01-02,2026,Pass,10.0,18
Lark,2025-01-05,2025,Pass,18.0,30
Rook,2025-01-05,2025,Pass,6.0,14
Lark,2026-01-05,2026,Fail,,24
"""
ARCHIVE = """Orchard,Harvest_Year,Harvest_Date,Grade,Packed_Kg
Bracken,2028,2028-04-01,A,888
Mallow,2028,2028-04-03,B,777
"""


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    root = tmp_path_factory.mktemp("natural_csv_aggregate")
    commits, kmap, lexical, _, provider, boundary, pipeline, _ = _setup(root)
    for doc_id, rows in [("orchard_yield", ORCHARD), ("kiln_events", KILN),
                         ("orchard_archive", ARCHIVE), ("expired_kilns", KILN),
                         ("ambiguous_lots", "Section,Weight_kg,Weight kg\nA,1,100\nB,2,200\n")]:
        _publish_csv(pipeline, root, workspace_id="ws_1", doc_id=doc_id, csv_text=rows)
    _publish_csv(pipeline, root, workspace_id="ws_foreign", doc_id="secret_kilns", csv_text=KILN)
    boundary.record_source_tombstone("ws_1", "expired_kilns", "user-1")
    prose = "The fictional Orchard packing manual mentions Grade, Harvest Year, Packed Kg, and Station, but does not report any measured rows."
    _publish_pdf(pipeline, root / "pdf", workspace_id="ws_1", doc_id="packing_manual",
                 md=prose, blocks=[{"id":"p1","type":"paragraph","page":1,"content":prose,"status":"evidence"}])
    yield Slice5Retriever(commits, kmap, lexical, boundary, dataset_provider=provider)
    commits.close(); kmap.close()


def ask(engine, question, scope=()):
    result = engine.execute(_auth("ws_1"), Slice5QueryRequest(
        query=question, route="bm25", allow_synthesis=False, document_ids=scope))
    assert result.telemetry.total_provider_calls == 0
    return result


def exact_execution(result, doc, operation):
    assert result.status == "answered", (result.status, result.coverage, result.rendered_answer)
    supported = [s for s in result.structured_results if s.status == "supported"]
    assert len(supported) == 1, result.structured_results
    data = supported[0]
    assert data.document_id == doc and data.source_kind == "dataset"
    assert data.operation == operation and data.complete and data.lineage
    assert all(ref.document_id == doc and ref.workspace_id == "ws_1" for ref in data.lineage)
    assert data.execution_plan is not None
    return data


# Scalar expectations independently computed from the six source rows above.
# Keep fully explicit source/column/value labels; spelling variants below are
# only case, underscore, hyphen and spaces, never semantic guesses.
@pytest.mark.parametrize("question,doc,operation,value,rows", [
    ("Count rows in orchard_yield where Harvest Year is 2028", "orchard_yield", "count", "4", 4),
    ("How many records in orchard_yield have Harvest Year 2028?", "orchard_yield", "count", "4", 4),
    ("How many rows in orchard_yield are there for Orchard Bracken and Harvest Year 2028?", "orchard_yield", "count", "2", 2),
    ("How many records have Grade A in orchard_yield during Harvest Year 2028?", "orchard_yield", "count", "2", 2),
    ("Count Packed Kg in orchard_yield where Harvest Year is 2028", "orchard_yield", "count", "3", 4),
    ("What is the total Packed Kg in orchard_yield where Orchard is Bracken and Harvest Year is 2028?", "orchard_yield", "sum", "20", 2),
    ("In orchard_yield, what is the total Packed Kg for Orchard Bracken in Harvest Year 2028?", "orchard_yield", "sum", "20", 2),
    ("What is the sum of PACKED-KG for Grade A in orchard_yield for Harvest Year 2027?", "orchard_yield", "sum", "40", 2),
    ("What is the average Packed Kg in orchard_yield for Orchard Mallow and Grade A?", "orchard_yield", "avg", "25", 2),
    ("Average Spoiled Kg in orchard_yield where Harvest Year is 2027", "orchard_yield", "avg", "3", 2),
    ("What is the average Spoiled Kg for Shift Dawn in orchard_yield?", "orchard_yield", "avg", "1.25", 3),
    ("What is the minimum Packed Kg in orchard_yield for Harvest Year 2028?", "orchard_yield", "min", "7.5", 4),
    ("What was the maximum Packed Kg for Grade A in orchard_yield?", "orchard_yield", "max", "30", 4),
    ("What is the total Packed Kg for Harvest Date 2028-04-01 in orchard_yield?", "orchard_yield", "sum", "32.5", 2),
    ("How many records in kiln_events have Log Date 2026-01-02 and Outcome Pass?", "kiln_events", "count", "2", 2),
    ("What is the sum of Kilowatt Hours in kiln_events where Log Date is 2026-01-02?", "kiln_events", "sum", "18", 2),
    ("What is the total kilowatt_hours for Station Rook in kiln_events for Calendar Year 2026?", "kiln_events", "sum", "20", 2),
    ("What is the average Cycle Minutes for Outcome Pass in kiln_events for Calendar Year 2026?", "kiln_events", "avg", "17", 2),
    ("In kiln_events, what is the lowest Cycle Minutes for Station Rook?", "kiln_events", "min", "14", 3),
    ("What was the highest Cycle Minutes in kiln_events for Calendar Year 2025?", "kiln_events", "max", "30", 2),
    ("How many records are in kiln_events where Calendar Year is 2026 and Outcome is Fail?", "kiln_events", "count", "2", 2),
    ("Count Kilowatt Hours in kiln_events where Outcome is Fail", "kiln_events", "count", "1", 2),
    ("What is the total Packed Kg in orchard_archive for Harvest Year 2028?", "orchard_archive", "sum", "1665", 2),
    ("What is the total Kilowatt Hours for Calendar Year 2025?", "kiln_events", "sum", "24", 2),
])
def test_natural_csv_scalar(engine, question, doc, operation, value, rows):
    data = exact_execution(ask(engine, question), doc, operation)
    assert data.scalar_value is not None
    assert Decimal(data.scalar_value) == Decimal(value)
    assert data.matched_rows == rows
    assert not data.groups


@pytest.mark.parametrize("question,doc,expected,rows", [
    ("Sum Packed Kg in orchard_yield where Harvest Year is 2028 group by Orchard", "orchard_yield", {("Bracken",): "20", ("Mallow",): "20"}, 4),
    ("What is the total Packed Kg by Orchard for Harvest Year 2028 in orchard_yield?", "orchard_yield", {("Bracken",): "20", ("Mallow",): "20"}, 4),
    ("How many records per Grade in orchard_yield for Harvest Year 2028?", "orchard_yield", {("A",): "2", ("B",): "2"}, 4),
    ("For each Station, what is the sum of Kilowatt Hours in kiln_events where Calendar Year is 2026?", "kiln_events", {("Rook",): "20", ("Lark",): "10"}, 4),
])
def test_natural_csv_group_aggregates(engine, question, doc, expected, rows):
    data = exact_execution(ask(engine, question), doc, "group_by")
    assert {g.group_key: Decimal(g.value) for g in data.groups} == {k: Decimal(v) for k,v in expected.items()}
    assert data.matched_rows == rows and sum(g.count for g in data.groups) == rows


@pytest.mark.parametrize("question,scope", [
    ("What is the total Packed Kg for Harvest Year 2028?", ()), # two authorized matching datasets
    ("What is the total Kilowatt Hours for Pass in kiln_events?", ()), # unlabeled filter role
    ("How many rows in kiln_events are there for Rook?", ()), # unlabeled filter role
    ("What is the average Cycle Minutes in kiln_events for Calendar Year?", ()), # no value
    ("What is the total Weight kg in ambiguous_lots?", ()), # normalized duplicate headers
    ("What is the maximum Bogus Metric in kiln_events?", ()), # nonexistent column
    ("What is the total Kilowatt Hours in expired_kilns?", ()), # tombstone
    ("How many records in secret_kilns have Calendar Year 2026?", ()), # foreign document
    ("What is the sum of Kilowatt Hours in kiln_events?", ("orchard_yield",)), # caller scope excludes source
    ("What is the total Packed Kg in packing_manual?", ()), # PDF prose isn't dataset
])
def test_natural_csv_ambiguity_and_authority_traps(engine, question, scope):
    result = ask(engine, question, scope)
    assert result.status != "answered", (question, result.rendered_answer)
    assert not any(s.status == "supported" for s in result.structured_results)
    assert not result.claims and not result.citations
    assert all(ref.document_id not in {"expired_kilns", "secret_kilns"}
               for s in result.structured_results for ref in s.lineage)
