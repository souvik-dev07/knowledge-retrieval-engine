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
    assert p_lc02.requirements[0].intent == "cause"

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
    assert scored["scorer_version"] == "2.0"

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
        structured_results=(SimpleNamespace(status="supported", operation="schema", document_id="unseen_gdp", lineage=()),),
        telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={})),
    )
    assert "missing_expected_operation:count" in rlc.score_canary_case(case_csv, res_csv_wrong_op, {"unseen_gdp"})["errors"]

    res_csv_ok = SimpleNamespace(
        status="answered",
        rendered_answer="count rows on unseen_gdp: 14786",
        answer=None,
        claims=(),
        citations=(),
        structured_results=(SimpleNamespace(status="supported", operation="count", document_id="unseen_gdp", lineage=()),),
        telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={})),
    )
    assert rlc.score_canary_case(case_csv, res_csv_ok, {"unseen_gdp"})["passed"] is True
