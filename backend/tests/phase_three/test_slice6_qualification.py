"""Offline regression test for Phase 3 Slice 6 full-system qualification."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from qualify_phase3_slice6 import live_qualification_budget_plan, qualify_unseen_corpus  # noqa: E402


def test_slice6_unseen_qualification_and_reliability_gates() -> None:
    report = qualify_unseen_corpus()
    assert report["dense_unseen_status"] == "unavailable_not_fabricated_uses_lexical_fallback"
    assert ".log" in report["unsupported_ingestion_formats"]

    adaptive = report["routes"]["adaptive"]
    assert adaptive["cases"] == 20
    assert adaptive["unsupported_claims"] == 0
    assert adaptive["unanswerable_correctly_withheld"] == 4
    assert adaptive["titan_calls"] == 0
    assert adaptive["llm_calls"] > 0
    assert adaptive["ir"]["mrr"] >= 0.9

    rel = report["reliability_and_security"]
    assert all(rel.values()), f"Reliability gate failed: {rel}"

    live_plan = live_qualification_budget_plan()
    assert live_plan["executed"] is False
    assert live_plan["laya_enabled"] is False
