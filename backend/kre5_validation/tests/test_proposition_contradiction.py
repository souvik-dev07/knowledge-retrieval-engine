"""Offline generalization tests for proposition-level numeric and polarity contradiction checks."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.kre_core.phase2 import (
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
)
from src.kre_core.phase3 import ConflictingEvidencePair
from src.kre_core.phase4 import (
    CitationCheckStatus,
    ContradictionVerdict,
    Phase4VerificationRequest,
    Phase4VerifierEngine,
    VerificationDecision,
    VerifiedEvidenceItem,
    assess_contradictions,
)


def _ev(eid: str, sid: str, text: str, *, page: int = 1, kind: str = "narrative") -> VerifiedEvidenceItem:
    return VerifiedEvidenceItem(
        workspace_id="ws_ct",
        evidence_id=eid,
        source_id=sid,
        source_version="v1",
        content_hash=f"h_{eid}",
        chunk_id=f"ck_{eid}",
        kind=kind,
        text=text,
        heading_path=(f"Page {page}",),
        locator={"kind": "pdf_region", "pdf_page_number": page},
        trust_level="verified",
        disposition="indexed",
        citation_id=f"cit_{eid}",
        citation_status=CitationCheckStatus.VALID,
        support_role="primary_verified",
        requirement_ids=("R1",),
        relevance_score=0.9,
        match_precision="approximate",
    )


def _hint(ea: str, eb: str, sa: str, sb: str) -> tuple[ConflictingEvidencePair, ...]:
    return (ConflictingEvidencePair("R1", ea, eb, sa, sb, ("shared", "metric", "context", "value"), "hint"),)


class PropositionContradictionTests(unittest.TestCase):
    def test_distinct_operating_conditions_are_not_contradictions(self) -> None:
        cases = [
            (
                "nominal_vs_bypass",
                "PumpLoop pressure measured 315 ms on nominal path.",
                "PumpLoop pressure measured 180 ms on bypass path.",
            ),
            (
                "experimental_configs_single_letter",
                "Throughput for Config A was 420 ms during load testing.",
                "Throughput for Config B was 610 ms during load testing.",
            ),
            (
                "experimental_stages_digit_variant",
                "Cycle delay for Stage 1 reached 85 ms under load.",
                "Cycle delay for Stage 2 reached 130 ms under load.",
            ),
            (
                "reporting_periods",
                "Operating margin for CrestWorks was 12 million USD in Q1 2026.",
                "Operating margin for CrestWorks was 19 million USD in Q2 2026.",
            ),
            (
                "product_variants",
                "Peak draw for SensorMini totaled 45 W during standby.",
                "Peak draw for SensorPro totaled 92 W during standby.",
            ),
            (
                "baseline_vs_optimized",
                "Kernel runtime for EncoderV3 was 18.4 ms under baseline mode.",
                "Kernel runtime for EncoderV3 was 11.2 ms under optimized mode.",
            ),
        ]
        for label, ta, tb in cases:
            with self.subTest(case=label):
                # Without hint: must NOT emit any confirmed contradiction.
                self.assertEqual(assess_contradictions((), (_ev("e1", "s1", ta), _ev("e2", "s2", tb))), ())
                # With hint: must classify as NON_CONFLICT_SCOPE_OR_PERIOD.
                res = assess_contradictions(_hint("e1", "e2", "s1", "s2"), (_ev("e1", "s1", ta), _ev("e2", "s2", tb)))
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0].verdict, ContradictionVerdict.NON_CONFLICT_SCOPE_OR_PERIOD)

    def test_equivalent_values_in_compatible_units_are_not_contradictions(self) -> None:
        pairs = [
            ("Relay uplink latency measured 1,500 ms on primary fiber.", "Relay uplink latency measured 1.5 s on primary fiber."),
            ("Cable run length totaled 2.5 km across tunnel segment.", "Cable run length totaled 2,500 m across tunnel segment."),
            ("Coolant mass stood at 750 g before test.", "Coolant mass stood at 0.75 kg before test."),
            ("Converter output reached 2,000 W continuously.", "Converter output reached 2 kW continuously."),
            ("Vessel pressure measured 2 bar during ramp.", "Vessel pressure measured 200 kPa during ramp."),
        ]
        for ta, tb in pairs:
            with self.subTest(ta=ta):
                self.assertEqual(assess_contradictions((), (_ev("e1", "s1", ta), _ev("e2", "s2", tb))), ())
                res = assess_contradictions(_hint("e1", "e2", "s1", "s2"), (_ev("e1", "s1", ta), _ev("e2", "s2", tb)))
                self.assertEqual(res[0].verdict, ContradictionVerdict.NON_CONFLICT_SCOPE_OR_PERIOD)
                self.assertEqual(res[0].reason, "equivalent_values_compatible_units")

    def test_genuine_conflicts_under_identical_conditions_are_confirmed(self) -> None:
        # Cross-page / cross-source identical proposition, same unit.
        res_same = assess_contradictions((), (
            _ev("e1", "deck_a", "Operating revenue for NorthGrid totaled 10 million USD in Q4 2026.", page=2),
            _ev("e2", "deck_b", "Operating revenue for NorthGrid reached 14 million USD in Q4 2026.", page=8),
        ))
        self.assertEqual(len(res_same), 1)
        self.assertEqual(res_same[0].verdict, ContradictionVerdict.CONFIRMED_NUMERIC)

        # Identical proposition, conflicting compatible SI units (1.5 s vs 2.4 s).
        res_si = assess_contradictions((), (
            _ev("e3", "doc_a", "Signal roundtrip latency measured 1,500 ms on primary fiber.", page=1),
            _ev("e4", "doc_b", "Signal roundtrip latency measured 2.4 s on primary fiber.", page=4),
        ))
        self.assertEqual(len(res_si), 1)
        self.assertEqual(res_si[0].verdict, ContradictionVerdict.CONFIRMED_NUMERIC)

        # Genuine polarity flip on identical proposition.
        res_pol = assess_contradictions((), (
            _ev("e5", "pol_a", "Backup nodes require hardware attestation certificates for cluster join.", page=1),
            _ev("e6", "pol_b", "Backup nodes do not require hardware attestation certificates for cluster join.", page=3),
        ))
        self.assertEqual(len(res_pol), 1)
        self.assertEqual(res_pol[0].verdict, ContradictionVerdict.CONFIRMED_POLARITY)

        # Polarity flip across DIFFERENT product variants is NOT a contradiction.
        res_pol_diff = assess_contradictions(_hint("e7", "e8", "s1", "s2"), (
            _ev("e7", "s1", "Variant Alpha requires hardware attestation certificates for cluster join."),
            _ev("e8", "s2", "Variant Beta does not require hardware attestation certificates for cluster join."),
        ))
        self.assertEqual(res_pol_diff[0].verdict, ContradictionVerdict.NON_CONFLICT_SCOPE_OR_PERIOD)

    def test_ambiguous_one_sided_scope_is_not_confirmed_deterministically(self) -> None:
        ta = "Gateway uplink latency measured 315 ms."
        tb = "Gateway uplink latency measured 180 ms on backup route."
        self.assertEqual(assess_contradictions((), (_ev("e1", "s1", ta), _ev("e2", "s2", tb))), ())
        res = assess_contradictions(_hint("e1", "e2", "s1", "s2"), (_ev("e1", "s1", ta), _ev("e2", "s2", tb)))
        self.assertEqual(res[0].verdict, ContradictionVerdict.UNRESOLVED_HINT)
        self.assertTrue(res[0].requires_semantic_review)

    def test_multislide_same_deck_comparison_end_to_end_is_verified_not_contradictory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            pipe = Phase2Pipeline(store, vector_store=JsonVectorStore(store))
            ws = "ws_ms"
            r4 = CanonicalRegion(
                evidence_id="ev_ms4", workspace_id=ws, source_id="link_deck", source_version="v1", content_hash="h_ms",
                kind=EvidenceKind.NARRATIVE, order_index=4,
                raw_text="BeaconLink uplink latency measured 315 ms on nominal path.",
                repaired_text="BeaconLink uplink latency measured 315 ms on nominal path.",
                heading_path=("Slide 4",), locator=SourceLocator(kind="pptx_slide", pdf_page_number=4, printed_page_label="Slide 4"),
                trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
            )
            r5 = CanonicalRegion(
                evidence_id="ev_ms5", workspace_id=ws, source_id="link_deck", source_version="v1", content_hash="h_ms",
                kind=EvidenceKind.NARRATIVE, order_index=5,
                raw_text="BeaconLink uplink latency measured 180 ms on bypass path.",
                repaired_text="BeaconLink uplink latency measured 180 ms on bypass path.",
                heading_path=("Slide 5",), locator=SourceLocator(kind="pptx_slide", pdf_page_number=5, printed_page_label="Slide 5"),
                trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
            )
            pipe.ingest_document(CanonicalDocument(
                workspace_id=ws, source_id="link_deck", source_version="v1", content_hash="h_ms",
                source_format="pptx", title="BeaconLink Deck", total_pages=5,
                doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
                regions=(r4, r5), source_artifacts={},
            ))
            pkt = Phase4VerifierEngine(pipe.reader).verify(Phase4VerificationRequest(
                workspace_id=ws,
                query="Compare BeaconLink uplink latency on slides 4 and 5 of BeaconLink Deck.",
                top_k=8,
                token_budget=3000,
            ))
            self.assertIn(pkt.decision, {VerificationDecision.VERIFIED, VerificationDecision.VERIFIED_WITH_WARNINGS})
            self.assertTrue(pkt.ready_for_phase5)
            self.assertEqual(pkt.contradictions, ())


if __name__ == "__main__":
    unittest.main()
