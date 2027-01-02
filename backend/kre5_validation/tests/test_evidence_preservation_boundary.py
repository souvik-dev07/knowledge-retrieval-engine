"""Offline regression tests for requirement-aware evidence preservation across Phase 3, 4, and 5."""

from __future__ import annotations

import sys
import tempfile
import unittest
import uuid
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
from src.kre_core.phase4 import (
    CitationCheckStatus,
    RecoveryTrace,
    RequirementVerification,
    SemanticVerificationResponse,
    VerificationDecision,
    VerificationTelemetry,
    VerifiedEvidenceItem,
    build_evidence_packet,
)
from src.kre_core.phase5 import AnswerGenerationResponse, AnswerRequest, AnswerStatus, Phase5AnswerEngine


def _mk_item(
    eid: str,
    sid: str,
    text: str,
    *,
    req_ids: tuple[str, ...] = ("R1",),
    chunk_id: str | None = None,
    page: int = 1,
    kind: str = "narrative",
    score: float = 0.5,
) -> VerifiedEvidenceItem:
    return VerifiedEvidenceItem(
        workspace_id="ws_1",
        evidence_id=eid,
        source_id=sid,
        source_version="v1",
        content_hash=f"h_{eid}",
        chunk_id=chunk_id,
        kind=kind,
        text=text,
        heading_path=(f"Page {page}",),
        locator={"kind": "pdf_region" if kind != "pptx_slide" else "pptx_slide", "pdf_page_number": page},
        trust_level="verified",
        disposition="indexed",
        citation_id=f"cit_{eid}_{chunk_id or 'none'}",
        citation_status=CitationCheckStatus.VALID,
        support_role="primary_verified",
        requirement_ids=req_ids,
        relevance_score=score,
        match_precision="approximate",
    )


class EvidencePreservationBoundaryTests(unittest.TestCase):
    def test_dedupe_merges_requirement_ids_across_chunk_and_region_hits(self) -> None:
        item_r1 = _mk_item("ev_shared", "doc_a", "RotorX uses magnetic bearings.", req_ids=("R1",), chunk_id=None, score=0.9)
        item_r2 = _mk_item("ev_shared", "doc_a", "RotorX uses magnetic bearings.", req_ids=("R2",), chunk_id="ck_01", score=0.6)
        pkt = build_evidence_packet(
            workspace_id="ws_1", pinned_generation="g1", live_generation="g1",
            query="Compare RotorX and RotorY bearings",
            decision=VerificationDecision.VERIFIED, abstention_reason="", clarification_prompt="",
            primary_verified=(item_r1, item_r2), dependency_context=(), structured_results=(),
            inspection_only=(), rejected_or_excluded=(),
            requirement_verifications=(
                RequirementVerification("R1", "narrative", VerificationDecision.VERIFIED, "supported", verified_evidence_ids=("ev_shared",)),
                RequirementVerification("R2", "narrative", VerificationDecision.VERIFIED, "supported", verified_evidence_ids=("ev_shared",)),
            ),
            contradictions=(), warnings=(), token_budget=2000,
            recovery=RecoveryTrace(), telemetry=VerificationTelemetry(),
            requirement_targets=(("R1", "RotorX bearings"), ("R2", "RotorY bearings")),
        )
        self.assertTrue(pkt.ready_for_phase5)
        self.assertEqual(len(pkt.verified_evidence), 1)
        self.assertEqual(pkt.verified_evidence[0].chunk_id, "ck_01")
        self.assertEqual(pkt.verified_evidence[0].requirement_ids, ("R1", "R2"))
        self.assertEqual(pkt.unmet_requirement_ids, ())

    def test_multi_item_accepted_evidence_preserved_in_reversed_order_and_past_index_8(self) -> None:
        noise = [
            _mk_item(f"ev_noise_{i}", f"noise_{i}", "Generic thermal efficiency baseline report text. " * 4, req_ids=("R1",), score=0.95 - i * 0.01)
            for i in range(10)
        ]
        # Two separate mandatory items supporting R2 placed at the VERY END (reversed order).
        acc_1 = _mk_item("ev_acc_1", "target_b", "Slide 7: DeltaGrid Peak Reserve is 412 MW.", req_ids=("R2",), page=7, score=0.2)
        acc_2 = _mk_item("ev_acc_2", "target_b", "Slide 8: DeltaGrid Off-Peak Reserve is 289 MW.", req_ids=("R2",), page=8, score=0.1)
        pkt = build_evidence_packet(
            workspace_id="ws_1", pinned_generation="g1", live_generation="g1",
            query="Compare slides 7 and 8 of DeltaGrid reserve",
            decision=VerificationDecision.VERIFIED, abstention_reason="", clarification_prompt="",
            primary_verified=(*noise, acc_1, acc_2), dependency_context=(), structured_results=(),
            inspection_only=(), rejected_or_excluded=(),
            requirement_verifications=(
                RequirementVerification("R1", "narrative", VerificationDecision.VERIFIED, "supported", verified_evidence_ids=tuple(n.evidence_id for n in noise)),
                RequirementVerification("R2", "narrative", VerificationDecision.VERIFIED, "supported", verified_evidence_ids=("ev_acc_1", "ev_acc_2")),
            ),
            contradictions=(), warnings=(), token_budget=4000,
            recovery=RecoveryTrace(), telemetry=VerificationTelemetry(),
            accepted_evidence_ids=("ev_acc_1", "ev_acc_2"),
            requirement_targets=(("R1", "slide 7 of DeltaGrid"), ("R2", "slide 8 of DeltaGrid")),
        )
        self.assertTrue(pkt.ready_for_phase5)
        self.assertIn("ev_acc_1", pkt.accepted_evidence_ids)
        self.assertIn("ev_acc_2", pkt.accepted_evidence_ids)
        # Both accepted items must sit ahead of optional noise (index < 2).
        self.assertEqual([e.evidence_id for e in pkt.verified_evidence[:2]], ["ev_acc_1", "ev_acc_2"])

    def test_constrained_token_budget_fails_closed_when_mandatory_items_cannot_fit(self) -> None:
        long_a = _mk_item("ev_m1", "doc_a", "AlphaUnit detailed specification data. " * 120, req_ids=("R1",), score=0.9)
        long_b = _mk_item("ev_m2", "doc_b", "BetaUnit detailed specification data. " * 120, req_ids=("R2",), score=0.9)
        pkt = build_evidence_packet(
            workspace_id="ws_1", pinned_generation="g1", live_generation="g1",
            query="Compare AlphaUnit and BetaUnit",
            decision=VerificationDecision.VERIFIED, abstention_reason="", clarification_prompt="",
            primary_verified=(long_a, long_b), dependency_context=(), structured_results=(),
            inspection_only=(), rejected_or_excluded=(),
            requirement_verifications=(
                RequirementVerification("R1", "narrative", VerificationDecision.VERIFIED, "supported", verified_evidence_ids=("ev_m1",)),
                RequirementVerification("R2", "narrative", VerificationDecision.VERIFIED, "supported", verified_evidence_ids=("ev_m2",)),
            ),
            contradictions=(), warnings=(), token_budget=256,
            recovery=RecoveryTrace(), telemetry=VerificationTelemetry(),
            accepted_evidence_ids=("ev_m1", "ev_m2"),
            requirement_targets=(("R1", "AlphaUnit specification"), ("R2", "BetaUnit specification")),
        )
        self.assertFalse(pkt.ready_for_phase5)
        self.assertEqual(pkt.delivery_mode, "abstain")
        self.assertIn("packet_truncated", pkt.abstention_reason)

    def test_multi_doc_overlap_comparison_passes_without_false_r2_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            pipe = Phase2Pipeline(store, vector_store=JsonVectorStore(store))
            ws = f"ws_cmp_{uuid.uuid4().hex[:6]}"
            def add_doc(sid, title, text, eid, ch):
                reg = CanonicalRegion(
                    evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=ch,
                    kind=EvidenceKind.NARRATIVE, order_index=1, raw_text=text, repaired_text=text,
                    heading_path=("Page 1",), locator=SourceLocator(kind="pdf_region", pdf_page_number=1),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
                )
                pipe.ingest_document(CanonicalDocument(
                    workspace_id=ws, source_id=sid, source_version="v1", content_hash=ch,
                    source_format="pdf", title=title, total_pages=1, doc_publication_gate_pass=True,
                    doc_authoritative_for_phase2=True, doc_defects=(), regions=(reg,), source_artifacts={},
                ))
            add_doc("pump_a", "PumpHelios Note", "PumpHelios reduces cavitation using slotted inducer vanes.", "ev_ph", "ha")
            for k in range(1, 5):
                add_doc(f"pump_b_{k}", f"PumpVesta Report {k}", f"PumpVesta reduces cavitation using pressurized boost stages {k}.", f"ev_pv{k}", f"hb{k}")

            gen_seen = []
            class _CapSem:
                def verify(self, req):
                    return SemanticVerificationResponse(
                        supported=True, contradiction_confirmed=False, decision="supported", reason="ok", model_id="cap", attempts=1,
                        checks=(
                            {"requirement_id": "R1", "verdict": "supported", "supporting_evidence_ids": ["ev_ph"]},
                            {"requirement_id": "R2", "verdict": "supported", "supporting_evidence_ids": ["ev_pv1"]},
                        ),
                    )
            class _CapGen:
                def generate(self, req):
                    gen_seen.append({e["evidence_id"] for e in req.evidence_items})
                    return AnswerGenerationResponse(
                        answer_text="PumpHelios uses slotted inducer vanes [cite:ev_ph], whereas PumpVesta uses pressurized boost stages [cite:ev_pv1].",
                        model_id="cap", attempts=1,
                    )
            eng = Phase5AnswerEngine(pipe.reader, semantic_verifier=_CapSem(), answer_generator=_CapGen())
            resp = eng.answer(AnswerRequest(
                workspace_id=ws, query="How do PumpHelios and PumpVesta reduce cavitation differently?",
                top_k=8, token_budget=3000, enable_semantic_verifier=True, enable_answer_generation=True,
            ))
            self.assertEqual(resp.status, AnswerStatus.ANSWERED)
            self.assertTrue({"ev_ph", "ev_pv1"}.issubset(gen_seen[0]))
            self.assertEqual(resp.invalid_citation_ids, ())

    def test_generator_false_missing_claim_and_omitted_requirement_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "store"
            pipe = Phase2Pipeline(store, vector_store=JsonVectorStore(store))
            ws = "ws_val"
            for sid, eid, txt in [
                ("doc_x", "ev_x", "ModelX reduces latency via sparse routing kernels."),
                ("doc_y", "ev_y", "ModelY reduces latency via quantized matrix tiles."),
            ]:
                reg = CanonicalRegion(
                    evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=f"h_{eid}",
                    kind=EvidenceKind.NARRATIVE, order_index=1, raw_text=txt, repaired_text=txt,
                    heading_path=("Page 1",), locator=SourceLocator(kind="pdf_region", pdf_page_number=1),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
                )
                pipe.ingest_document(CanonicalDocument(
                    workspace_id=ws, source_id=sid, source_version="v1", content_hash=f"h_{eid}",
                    source_format="pdf", title=sid, total_pages=1, doc_publication_gate_pass=True,
                    doc_authoritative_for_phase2=True, doc_defects=(), regions=(reg,), source_artifacts={},
                ))

            class _Sem:
                def verify(self, req):
                    return SemanticVerificationResponse(
                        supported=True, contradiction_confirmed=False, decision="supported", reason="ok", model_id="m", attempts=1,
                        checks=(
                            {"requirement_id": "R1", "verdict": "supported", "supporting_evidence_ids": ["ev_x"]},
                            {"requirement_id": "R2", "verdict": "supported", "supporting_evidence_ids": ["ev_y"]},
                        ),
                    )

            # Case 1: False denial claiming ModelX is not mentioned in evidence despite ev_x delivered.
            class _GenDenial:
                def generate(self, req):
                    return AnswerGenerationResponse(
                        answer_text="ModelY uses quantized matrix tiles [cite:ev_y]. ModelX is not explicitly mentioned in the evidence.",
                        model_id="m", attempts=1,
                    )
            r_deny = Phase5AnswerEngine(pipe.reader, semantic_verifier=_Sem(), answer_generator=_GenDenial()).answer(
                AnswerRequest(workspace_id=ws, query="How do ModelX and ModelY reduce latency differently?", enable_semantic_verifier=True, enable_answer_generation=True)
            )
            self.assertEqual(r_deny.status, AnswerStatus.ABSTAINED)
            self.assertTrue(r_deny.abstention_reason.startswith("post_generation_false_missing_evidence:"))

            # Case 2: Silent omission of R2 (ModelY) downgrades to PARTIAL_ANSWER.
            class _GenOmit:
                def generate(self, req):
                    return AnswerGenerationResponse(
                        answer_text="ModelX reduces latency via sparse routing kernels [cite:ev_x].",
                        model_id="m", attempts=1,
                    )
            r_omit = Phase5AnswerEngine(pipe.reader, semantic_verifier=_Sem(), answer_generator=_GenOmit()).answer(
                AnswerRequest(workspace_id=ws, query="How do ModelX and ModelY reduce latency differently?", enable_semantic_verifier=True, enable_answer_generation=True)
            )
            self.assertEqual(r_omit.status, AnswerStatus.PARTIAL_ANSWER)
            self.assertTrue(any(w.startswith("generator_omitted_requirement:R2") for w in r_omit.warnings))

            # Case 3 (negative control): stating an unrelated extra detail is absent does NOT false-positive.
            class _GenLegitNote:
                def generate(self, req):
                    return AnswerGenerationResponse(
                        answer_text="ModelX uses sparse routing kernels [cite:ev_x] and ModelY uses quantized matrix tiles [cite:ev_y]. Exact manufacturing cost is not provided in the evidence.",
                        model_id="m", attempts=1,
                    )
            r_ok = Phase5AnswerEngine(pipe.reader, semantic_verifier=_Sem(), answer_generator=_GenLegitNote()).answer(
                AnswerRequest(workspace_id=ws, query="How do ModelX and ModelY reduce latency differently?", enable_semantic_verifier=True, enable_answer_generation=True)
            )
            self.assertEqual(r_ok.status, AnswerStatus.ANSWERED)


if __name__ == "__main__":
    unittest.main()
