"""Offline regression tests for Stage C closure: morphological stemming, contradiction robustness, and window sizing."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.kre_core.phase2 import ingest_csv_streaming, normalize_morphological_stem
from src.kre_core.phase3 import (
    AuthorizedSchemaEntry,
    build_request_dataset_ref_map,
    validate_llm_structured_plan,
)
from src.kre_core.phase3.router import RegisteredDatasetEntry
from src.kre_core.phase3 import ConflictingEvidencePair
from src.kre_core.phase4 import (
    CitationCheckStatus,
    ContradictionVerdict,
    VerifiedEvidenceItem,
    assess_contradictions,
)


def _ev(eid: str, sid: str, text: str) -> VerifiedEvidenceItem:
    return VerifiedEvidenceItem(
        workspace_id="ws_sc",
        evidence_id=eid,
        source_id=sid,
        source_version="v1",
        content_hash=f"h_{eid}",
        chunk_id=f"ck_{eid}",
        kind="narrative",
        text=text,
        heading_path=("Page 1",),
        locator={"kind": "pdf_region", "pdf_page_number": 1},
        trust_level="verified",
        disposition="indexed",
        citation_id=f"cit_{eid}",
        citation_status=CitationCheckStatus.VALID,
        support_role="primary_verified",
        requirement_ids=("R1",),
        relevance_score=0.9,
        match_precision="approximate",
    )


class StageCClosureTests(unittest.TestCase):
    def test_morphological_stem_positive_and_negative_controls(self) -> None:
        self.assertEqual(normalize_morphological_stem("sanction"), "sanction")
        self.assertEqual(normalize_morphological_stem("sanctioned"), "sanction")
        self.assertEqual(normalize_morphological_stem("sanctioning"), "sanction")
        self.assertEqual(normalize_morphological_stem("sanctions"), "sanction")
        self.assertEqual(normalize_morphological_stem("entries"), "entry")
        self.assertEqual(normalize_morphological_stem("planned"), "plan")
        self.assertEqual(normalize_morphological_stem("running"), "run")
        # Short / distinct roots must stay separate.
        self.assertEqual(normalize_morphological_stem("need"), "need")
        self.assertEqual(normalize_morphological_stem("loss"), "loss")
        self.assertNotEqual(normalize_morphological_stem("gross"), normalize_morphological_stem("net"))
        self.assertNotEqual(normalize_morphological_stem("revenue"), normalize_morphological_stem("expense"))
        self.assertNotEqual(normalize_morphological_stem("surveyed"), normalize_morphological_stem("attention"))

    def test_metric_binding_accepts_inflected_header_and_rejects_unrelated_or_narrower(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "allocations.csv"
            p.write_text("Division,APPROVE,DENY,PENDING,NetApprove\nAlpha,120,10,5,100\nBeta,80,15,8,70\n", encoding="utf-8")
            ds = ingest_csv_streaming(p, workspace_id="ws_m", source_id="alloc", source_version="v1")
            reg = RegisteredDatasetEntry(workspace_id="ws_m", source_id="alloc", source_version="v1", source_format="csv", dataset=ds)
            se = AuthorizedSchemaEntry(
                workspace_id="ws_m", source_id="alloc", source_version="v1",
                dataset_id=ds.descriptor.dataset_id, sheet_id=ds.descriptor.sheet_id, sheet_name=ds.descriptor.sheet_name,
                columns=tuple({"column_id": c.column_id, "original_header": c.original_header} for c in ds.descriptor.columns),
            )
            rmap = build_request_dataset_ref_map([se])
            # Inflected query "approved" binds to root header "APPROVE".
            ok = validate_llm_structured_plan(
                {"dataset_ref": "d1", "predicate": {"op": "eq", "column_id": "c001", "value": "Alpha"}, "aggregates": [{"alias": "total", "fn": "sum", "column_id": "c002"}]},
                workspace_id="ws_m", registered_datasets=[reg],
                query="What is the total approved count for Alpha?", dataset_ref_map=rmap,
            )
            self.assertEqual(ok.status, "valid")

            # Unrelated metric header ("DENY" for "approved" query) MUST reject.
            bad = validate_llm_structured_plan(
                {"dataset_ref": "d1", "predicate": {"op": "eq", "column_id": "c001", "value": "Alpha"}, "aggregates": [{"alias": "total", "fn": "sum", "column_id": "c003"}]},
                workspace_id="ws_m", registered_datasets=[reg],
                query="What is the total approved count for Alpha?", dataset_ref_map=rmap,
            )
            self.assertEqual(bad.status, "rejected")
            self.assertTrue(bad.error.startswith("ungrounded_metric_column"))

    def test_contradiction_distinguishes_grammar_paraphrase_and_true_conditions(self) -> None:
        # 1. Singular vs plural inflection MUST still confirm genuine numeric conflict.
        c_inf = assess_contradictions((), (
            _ev("e1", "s1", "Operating profit for ApexCorp totaled 10 million USD in Q3 2026."),
            _ev("e2", "s2", "Operating profits for ApexCorp reached 14 million USD in Q3 2026."),
        ))
        self.assertEqual(len(c_inf), 1)
        self.assertEqual(c_inf[0].verdict, ContradictionVerdict.CONFIRMED_NUMERIC)

        # 2. Ordinary paraphrase with differing wording (NOT a distinct condition!) must return UNRESOLVED_HINT,
        #    NOT falsely claim NON_CONFLICT_SCOPE_OR_PERIOD.
        hp = (ConflictingEvidencePair("R1", "e3", "e4", "s1", "s2", ("gateway", "q1", "2026"), "hint"),)
        c_para = assess_contradictions(hp, (
            _ev("e3", "s1", "Gateway average delay reached 30 ms in Q1 2026."),
            _ev("e4", "s2", "Gateway mean latency hit 55 ms in Q1 2026."),
        ))
        self.assertEqual(len(c_para), 1)
        self.assertEqual(c_para[0].verdict, ContradictionVerdict.UNRESOLVED_HINT)
        self.assertTrue(c_para[0].requires_semantic_review)

        # 3. Genuine distinct prepositional condition phrases remain NON_CONFLICT_SCOPE_OR_PERIOD.
        hp2 = (ConflictingEvidencePair("R1", "e5", "e6", "s1", "s2", ("relay", "latency"), "hint"),)
        c_cond = assess_contradictions(hp2, (
            _ev("e5", "s1", "Relay uplink latency measured 315 ms on nominal path."),
            _ev("e6", "s2", "Relay uplink latency measured 180 ms on bypass path."),
        ))
        self.assertEqual(len(c_cond), 1)
        self.assertEqual(c_cond[0].verdict, ContradictionVerdict.NON_CONFLICT_SCOPE_OR_PERIOD)

        # 4. Missing qualifier on one side stays UNRESOLVED_HINT.
        hp3 = (ConflictingEvidencePair("R1", "e7", "e8", "s1", "s2", ("relay", "latency"), "hint"),)
        c_miss = assess_contradictions(hp3, (
            _ev("e7", "s1", "Relay uplink latency measured 315 ms."),
            _ev("e8", "s2", "Relay uplink latency measured 180 ms on bypass path."),
        ))
        self.assertEqual(c_miss[0].verdict, ContradictionVerdict.UNRESOLVED_HINT)


if __name__ == "__main__":
    unittest.main()
