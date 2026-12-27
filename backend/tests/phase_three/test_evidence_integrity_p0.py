"""P0 offline reproduction and regression tests for evidence integrity and structured ambiguity.

Uses unrelated synthetic documents only (zero benchmark queries or data).
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from phase2.contracts import EvidenceType
from phase3.contracts import CitationRef, EvidencePassage, HydratedEvidence
from phase3.planner import decompose_query
from phase3.structured_binding import _BindingError, _bind_single
from phase3.support import verify_claim


def _cand(text: str, *, ev_type: EvidenceType = EvidenceType.NARRATIVE, doc_id: str = "ledger_doc") -> HydratedEvidence:
    cit = CitationRef(
        citation_id="c1",
        document_id=doc_id,
        publication_id="p1",
        source_version="sv1",
        published_version="pv1",
        artifact_sha256=sha256(text.encode()).hexdigest(),
        page=1,
        block_id="b1",
        start=0,
        end=len(text),
        passage_sha256=sha256(text.encode()).hexdigest(),
    )
    part = EvidencePassage(text=text, role="primary", grid_verified=ev_type == EvidenceType.TABLE, citation=cit)
    return HydratedEvidence(
        requirement_id="req-1",
        document_id=doc_id,
        input_id="in-1",
        evidence_id="ev-1",
        evidence_type=ev_type,
        source_version="sv1",
        published_version="pv1",
        pages=(1,),
        text=text,
        citations=(cit,),
        hydrated_from=("canonical_hit",),
        passages=(part,),
    )


def test_p0_rejects_swapped_table_row_values():
    tbl = "| Item | Cost |\n| --- | --- |\n| Alpha | 10 |\n| Beta | 20 |"
    req = decompose_query("Alpha 20 Beta 10").requirements[0]
    assert verify_claim(req, _cand(tbl, ev_type=EvidenceType.TABLE), "ws_1") is None


def test_p0_rejects_numeric_sign_change():
    txt = "Quarter delta -10% margin shift 25."
    req = decompose_query("Quarter delta 10% margin shift 25").requirements[0]
    assert verify_claim(req, _cand(txt), "ws_1") is None


def test_p0_rejects_percentage_or_unit_removal():
    txt = "Reactor efficiency 60.1% uptime 99.4%."
    req = decompose_query("Reactor efficiency 60.1 uptime 99.4").requirements[0]
    assert verify_claim(req, _cand(txt), "ws_1") is None


def test_p0_rejects_formula_operator_reversal():
    txt = "Balance equals 50 - 20."
    req = decompose_query("Balance equals 20 - 50").requirements[0]
    assert verify_claim(req, _cand(txt), "ws_1") is None


def test_p0_rejects_reused_duplicate_numeric_values():
    txt = "Loss 20 and gain 30."
    req = decompose_query("Loss 20 gain 30 loss 30").requirements[0]
    assert verify_claim(req, _cand(txt), "ws_1") is None


def test_p0_rejects_wrong_entity_row_association():
    tbl = "| Unit | Output |\n| --- | --- |\n| Alpha | 10 |\n| Beta | 20 |"
    req = decompose_query("Alpha 20 10").requirements[0]
    assert verify_claim(req, _cand(tbl, ev_type=EvidenceType.TABLE), "ws_1") is None


def test_p0_positive_control_exact_single_row_match():
    tbl = "| Tier | Min | Max | Tax |\n| --- | --- | --- | --- |\n| Base | 1,200 | 1,500 | 140 |\n| Mid | 1,500 | 1,800 | 175 |"
    req = decompose_query("Base 1,200 1,500 140").requirements[0]
    assert verify_claim(req, _cand(tbl, ev_type=EvidenceType.TABLE), "ws_1") is not None


def test_p0_structured_binding_rejects_ambiguous_sheets():
    col_a = SimpleNamespace(name="Code", id=1, types=("string",))
    col_b = SimpleNamespace(name="Amount", id=2, types=("number",))
    sheet1 = SimpleNamespace(id="s1", name="Sheet1", columns=(col_a, col_b))
    sheet2 = SimpleNamespace(id="s2", name="Sheet2", columns=(col_a, col_b))
    ptr = SimpleNamespace(kind="dataset", document_id="corp_ledger", dataset_artifact_id="art-1")
    doc = SimpleNamespace(filename="corp_ledger.xlsx", dataset=SimpleNamespace(artifact_id="art-1"), sheets=(sheet1, sheet2))
    with pytest.raises(_BindingError, match="ambiguous_structured_sheet"):
        _bind_single("corp_ledger Code Amount", "req-1", ((ptr, doc),), None, False)  # type: ignore[arg-type]


def test_p0_rejects_variable_formula_operator_reversal():
    txt = "Slot mapping position i mod W and offset x - y = 10."
    req1 = decompose_query("Slot mapping position W mod i and offset 10").requirements[0]
    req2 = decompose_query("Slot mapping position i mod W and offset y - x = 10").requirements[0]
    assert verify_claim(req1, _cand(txt), "ws_1") is None
    assert verify_claim(req2, _cand(txt), "ws_1") is None


def test_p0_rejects_swapped_columns_within_same_table_row():
    tbl = "| Tier | Min | Max | Tax |\n| --- | --- | --- | --- |\n| Base | 1,200 | 1,500 | 140 |"
    req = decompose_query("Base 1,500 1,200 140").requirements[0]
    assert verify_claim(req, _cand(tbl, ev_type=EvidenceType.TABLE), "ws_1") is None


def test_p0_rejects_swapped_narrative_numeric_associations():
    txt = "Node alpha 10 and node beta 20."
    req = decompose_query("Node alpha 20 node beta 10").requirements[0]
    assert verify_claim(req, _cand(txt), "ws_1") is None


def test_p0_rejects_physical_unit_mismatch():
    txt = "Pump pressure 40 bar and delay 250 ms."
    req_unit_swap = decompose_query("Pump pressure 40 psi and delay 250 ms").requirements[0]
    req_unit_drop = decompose_query("Pump pressure 40 bar and delay 250 s").requirements[0]
    assert verify_claim(req_unit_swap, _cand(txt), "ws_1") is None
    assert verify_claim(req_unit_drop, _cand(txt), "ws_1") is None


def test_p0_rejects_missing_uncertainty_symbol():
    txt = "Score 6.84 and count 0.07."
    req_sym = decompose_query("Score 6.84 ± 0.07").requirements[0]
    req_words = decompose_query("Score 6.84 plus minus 0.07").requirements[0]
    assert verify_claim(req_sym, _cand(txt), "ws_1") is None
    assert verify_claim(req_words, _cand(txt), "ws_1") is None
