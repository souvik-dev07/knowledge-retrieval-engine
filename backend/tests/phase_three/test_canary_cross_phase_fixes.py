"""Regression tests for cross-phase canary blockers fixed after rebuild ea73722."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from phase3.planner import decompose_query
from phase3.structured_binding import _bind_single

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import run_live_canary as rlc  # noqa: E402


def test_leading_source_clause_does_not_crash_regex():
    # LC03 & LC04 previously threw re.PatternError at structured_binding.py:135
    for query in (
        "In Table 1 of the FOMC SEP, what is the median projected Change in real GDP for 2024?",
        "In the 2024 Tax Table, for taxable income at least 2,975 but less than 3,000, what is the Single tax?",
    ):
        assert _bind_single(query, "req-1", (), None, False) is None  # type: ignore[arg-type]


def test_planner_no_blanket_digit_lookup_and_action_intent():
    p_lc02 = decompose_query("How does Mistral 7B achieve faster inference and handle arbitrary sequence lengths?")
    assert p_lc02.requirements[0].kind == "narrative"
    assert p_lc02.requirements[0].intent == "definition"

    p_lc05 = decompose_query("What is the fixed rolling buffer cache size W and position mapping in Mistral 7B?")
    assert p_lc05.requirements[0].kind == "narrative"

    p_lc10 = decompose_query("What action is required for ERR-4012?")
    assert p_lc10.requirements[0].kind == "lookup"
    assert p_lc10.requirements[0].intent == "action"
    assert "ERR-4012" in p_lc10.requirements[0].entity_constraints

    p_lc07 = decompose_query("What does Figure 1 in the Mistral 7B paper illustrate?")
    assert p_lc07.requirements[0].kind == "lookup"

    p_lc12 = decompose_query("What was the Mars colony GDP in 2029?")
    assert p_lc12.requirements[0].kind == "narrative"


def test_canary_scorer_reads_rendered_answer_citation_page_and_operation():
    case_pdf = {
        "case_id": "LC01",
        "category": "pdf_narrative",
        "answerable": True,
        "expected_doc": "unseen_mistral_7b",
        "source_locator": {"document_id": "unseen_mistral_7b", "page": 2},
        "exact_expected_values": ["Apache 2.0"],
        "required_facts": ["Apache 2.0"],
        "forbidden_attributions": ["GPL"],
    }
    res_pdf = SimpleNamespace(
        status="answered",
        rendered_answer="Mistral 7B is released under the Apache 2.0 license.",
        answer=None,
        claims=(),
        citations=(SimpleNamespace(document_id="unseen_mistral_7b", page=2, page_start=None, page_end=None),),
        structured_results=(),
        telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={"req-1": "bm25"})),
    )
    scored = rlc.score_canary_case(case_pdf, res_pdf, {"unseen_mistral_7b"})
    assert scored["passed"] is True
    assert scored["scorer_version"] == "3.0"

    case_csv = {
        "case_id": "LC08",
        "category": "csv_aggregation",
        "answerable": True,
        "expected_doc": "unseen_gdp",
        "expected_operation": "count",
        "exact_expected_values": ["14786"],
        "required_facts": ["14786"],
        "forbidden_attributions": [],
    }
    res_csv_wrong_op = SimpleNamespace(
        status="answered",
        rendered_answer="14786 rows",
        answer=None,
        claims=(),
        citations=(),
        structured_results=(SimpleNamespace(status="supported", operation="schema", document_id="unseen_gdp", lineage=(), source_version="v1", published_version="p1", scalar_value=14786),),
        telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={})),
    )
    assert "missing_expected_operation:count" in rlc.score_canary_case(case_csv, res_csv_wrong_op, {"unseen_gdp"})["errors"]

    res_csv_no_version = SimpleNamespace(
        status="answered",
        rendered_answer="count rows on unseen_gdp: 14786",
        answer=None,
        claims=(),
        citations=(),
        structured_results=(SimpleNamespace(status="supported", operation="count", document_id="unseen_gdp", lineage=(), source_version=None, published_version=None, scalar_value=14786),),
        telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={})),
    )
    assert "missing_versioned_lineage" in rlc.score_canary_case(case_csv, res_csv_no_version, {"unseen_gdp"})["errors"]

    res_csv_wrong_scalar = SimpleNamespace(
        status="answered",
        rendered_answer="count rows on unseen_gdp: 14786",
        answer=None,
        claims=(),
        citations=(),
        structured_results=(SimpleNamespace(status="supported", operation="count", document_id="unseen_gdp", lineage=(), source_version="v1", published_version="p1", scalar_value=999),),
        telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={})),
    )
    assert any(e.startswith("structured_scalar_mismatch:") for e in rlc.score_canary_case(case_csv, res_csv_wrong_scalar, {"unseen_gdp"})["errors"])

    res_csv_ok = SimpleNamespace(
        status="answered",
        rendered_answer="count rows on unseen_gdp: 14786",
        answer=None,
        claims=(),
        citations=(),
        structured_results=(SimpleNamespace(status="supported", operation="count", document_id="unseen_gdp", lineage=(), source_version="v1", published_version="p1", scalar_value=14786),),
        telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={})),
    )
    assert rlc.score_canary_case(case_csv, res_csv_ok, {"unseen_gdp"})["passed"] is True


def test_scorer_v3_exact_numeric_boundaries_and_unanswerable_partial_claims():
    assert rlc._value_present("299", "Tax due is 299 dollars.") is True
    assert rlc._value_present("299", "Order ID 2991 shipped.") is False
    assert rlc._value_present("2.5", "Projection is 2.5 percent.") is True
    assert rlc._value_present("2.5", "Projection is 12.5 percent.") is False
    assert rlc._value_present("2.5", "Projection is 2.50 percent.") is False
    assert rlc._value_present("2,975", "Income at least 2,975.") is True
    assert rlc._value_present("2,975", "Income at least 2,9750.") is False

    unans_case = {
        "case_id": "U01",
        "category": "unanswerable",
        "answerable": False,
        "forbidden_attributions": [],
    }
    res_partial = SimpleNamespace(
        status="insufficient_evidence",
        rendered_answer="",
        claims=(SimpleNamespace(text="Speculative partial claim"),),
        citations=(),
    )
    scored = rlc.score_canary_case(unans_case, res_partial, set())
    assert scored["passed"] is False
    assert "unanswerable_emitted_claims" in scored["errors"]


def test_lazy_bm25_to_dense_escalation_unrelated_domain(tmp_path: Path):
    """Adaptive BM25 query generates 0 embeddings when covered and exactly 1 lazily when uncovered."""
    from phase3.contracts import Slice3QueryRequest
    from phase3.embedding_seam import QueryEmbeddingOutcome
    from phase3.slice3_retrieval import Slice3Retriever
    from tests.phase_three.test_slice3_retrieval import _auth, _build_env, _publish_pdf_with_dense, _unit_vec

    commits, knowledge, lexical, dense, cache_path, pipeline, boundary = _build_env(tmp_path, with_dense=True)
    ws = "ws_1"
    md = (
        "INV-904: Thermal cutout activated. Action: Check cooling fan and clear intake vents.\n\n"
        "Overvoltage protection trips automatically when grid voltage exceeds nominal limits."
    )
    _publish_pdf_with_dense(
        pipeline, tmp_path / "docs", cache_path,
        workspace_id=ws, doc_id="inverter_manual", filename="inverter_manual.pdf",
        md=md,
        blocks=[
            {"id": "p1", "type": "paragraph", "page": 1, "content": "INV-904: Thermal cutout activated. Action: Check cooling fan and clear intake vents.", "status": "evidence"},
            {"id": "p2", "type": "paragraph", "page": 2, "content": "Overvoltage protection trips automatically when grid voltage exceeds nominal limits.", "status": "evidence"},
        ],
        vectors_by_substring={"INV-904": _unit_vec(1), "Overvoltage": _unit_vec(2)},
        default_vec=_unit_vec(3),
    )

    class _CountingEmbedder:
        def __init__(self):
            self.calls = 0

        def embed_query(self, query: str, **_kw) -> QueryEmbeddingOutcome:
            self.calls += 1
            return QueryEmbeddingOutcome(status="cached", vector=_unit_vec(2), latency_ms=1.0)

    embedder = _CountingEmbedder()
    retriever = Slice3Retriever(commits, knowledge, lexical, boundary, dense=dense, embedder=embedder)

    # 1. Covered by BM25 -> 0 embedding calls
    r_cov = retriever.execute(_auth(ws), Slice3QueryRequest(query="What action is required for INV-904?", route="adaptive"))
    assert r_cov.status == "answered"
    assert embedder.calls == 0

    # 2. Uncovered in explicit bm25 mode -> 0 embedding calls (never escalates)
    r_bm25_only = retriever.execute(_auth(ws), Slice3QueryRequest(query='What does "ZZZ-999" say about surge trips?', route="bm25"))
    assert embedder.calls == 0
    assert r_bm25_only.telemetry.effective_routes["req-1"] == "bm25"

    # 3. Uncovered in adaptive mode -> generates exactly 1 embedding lazily & tries dense
    retriever.execute(_auth(ws), Slice3QueryRequest(query='What does "ZZZ-999" say about surge trips?', route="adaptive"))
    assert embedder.calls == 1

    commits.close()
    knowledge.close()
    dense.close()
