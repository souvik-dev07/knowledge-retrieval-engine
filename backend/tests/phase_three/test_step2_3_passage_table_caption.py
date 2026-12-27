"""Regression tests for STEP 2B (passage loss), STEP 2C (typed table contract), and STEP 3 (caption preservation)."""

from __future__ import annotations

from hashlib import sha256

from phase2.embedding.preparation.builder import build_embedding_inputs
from phase3.contracts import CitationRef, EvidencePassage, EvidenceType, HydratedEvidence
from phase3.planner import Requirement
from phase3.semantic_verifier import (
    BoundedSemanticVerifier,
    SemanticProviderResult,
    _select_primary_passage,
    _table_header_text,
)
from phase3.support import verify_claim


def _passage(text: str, *, page: int = 1, block_id: str = "blk-1", row_index: int | None = None) -> EvidencePassage:
    loc = {
        "document_id": "doc-synth",
        "publication_id": "pub-1",
        "source_version": "v1",
        "published_version": "p1",
        "artifact_sha256": "a" * 64,
        "page": page,
        "block_id": block_id,
        "start": 0 if row_index is None else None,
        "end": len(text) if row_index is None else None,
        "line_start": None,
        "line_end": None,
        "offset_start": None,
        "offset_end": None,
        "row_index": row_index,
        "col_index": None,
        "cell_coordinates": ((row_index, 1, page),) if row_index is not None else (),
        "passage_sha256": sha256(text.encode()).hexdigest(),
    }
    cit_id = sha256(f"{block_id}:{row_index}:{text}".encode()).hexdigest()
    return EvidencePassage(text=text, role="primary", grid_verified=True, citation=CitationRef(citation_id=cit_id, **loc))


def _table_candidate(rows: list[str]) -> HydratedEvidence:
    passages = tuple(_passage(r, block_id="tbl-1", row_index=i) for i, r in enumerate(rows, 1))
    return HydratedEvidence(
        requirement_id="r1",
        document_id="doc-synth",
        evidence_id="tbl-1",
        input_id="in-1",
        evidence_type=EvidenceType.TABLE,
        pages=(1,),
        section_path=("Results",),
        text="\n".join(rows),
        citations=tuple(p.citation for p in passages),
        hydrated_from=("canonical_hit",),
        passages=passages,
    )


def test_table_header_text_supports_canonical_and_markdown():
    assert _table_header_text("Headers: ['Model', 'Score']\nRow 1: ['Alpha', '88.5']") == "Headers: ['Model', 'Score']"
    assert _table_header_text("Row 2: ['Beta', '91.2']") == ""
    assert _table_header_text("| Model | Score |\n| --- | --- |\n| Alpha | 88.5 |") == "| Model | Score |"


def test_select_primary_passage_picks_second_or_later_row_with_header():
    cand = _table_candidate([
        "Headers: ['Quarter', 'Output', 'Margin']\nRow 1: ['Q1', '120', '11%']",
        "Row 2: ['Q2', '145', '13%']",
        "Row 3: ['Q3', '160', '15%']",
    ])
    req = Requirement(
        id="r1",
        text="What was Q3 Output and Margin?",
        offset_start=0,
        offset_end=29,
        kind="lookup",
        route="bm25",
        terms=("q3", "output", "margin"),
        intent="numeric",
    )
    selected, hdr = _select_primary_passage(req, cand)
    assert selected is not None
    assert "Q3" in selected.text and "160" in selected.text
    assert hdr == "Headers: ['Quarter', 'Output', 'Margin']"


def test_semantic_verifier_uses_later_passage_and_header_without_merging_rows():
    cand = _table_candidate([
        "Headers: ['Plant', 'Units']\nRow 1: ['North', '400']",
        "Row 2: ['South', '725']",
    ])
    req = Requirement(
        id="r1",
        text="How many Units did South produce?",
        offset_start=0,
        offset_end=33,
        kind="lookup",
        route="bm25",
        terms=("south", "units"),
        intent="numeric",
    )
    seen_evidence: list[str] = []

    class FakeClient:
        _max_output_tokens = 256

        def verify(self, *, question: str, evidence_text: str) -> SemanticProviderResult:
            seen_evidence.append(evidence_text)
            return SemanticProviderResult(
                payload={
                    "verdict": "supported",
                    "supporting_span": "Row 2: ['South', '725']",
                    "claimed_entity": "South",
                    "claimed_predicate": "produce",
                    "polarity": "affirmative",
                    "causal_relation_present": False,
                },
                input_tokens=50,
                output_tokens=20,
                stop_reason="end_turn",
            )

    from aws.payroll import UsageLedger

    ledger = UsageLedger()
    verifier = BoundedSemanticVerifier(FakeClient(), ledger=ledger)
    ev, verdict = verifier.verify(req, cand, "ws-1")
    assert verdict == "supported"
    assert ev is not None
    assert len(seen_evidence) == 1
    assert "Headers: ['Plant', 'Units']" in seen_evidence[0]
    assert "Row 2: ['South', '725']" in seen_evidence[0]
    assert "North" not in seen_evidence[0]


def test_verify_claim_canonical_table_accepts_matching_row_and_rejects_cross_row():
    cand = _table_candidate([
        "Headers: ['Metric', '2024', '2025']\nRow 1: ['Latency', '12 ms', '9 ms']",
        "Row 2: ['Throughput', '300 rps', '450 rps']",
    ])
    ok_req = Requirement(
        id="r-ok",
        text="Throughput 300 rps 450 rps",
        offset_start=0,
        offset_end=26,
        kind="lookup",
        route="bm25",
        terms=("throughput", "300", "rps", "450"),
        intent="lookup",
    )
    assert verify_claim(ok_req, cand, "ws-1") is not None

    bad_req = Requirement(
        id="r-bad",
        text="Throughput 12 ms 450 rps",
        offset_start=0,
        offset_end=24,
        kind="lookup",
        route="bm25",
        terms=("throughput", "12", "ms", "450", "rps"),
        intent="lookup",
    )
    assert verify_claim(bad_req, cand, "ws-1") is None


def test_embedding_builder_keeps_bound_caption_excluded_with_parent_figure():
    """Preserves Phase 2 contract: captions bound to an unverified figure remain excluded."""
    doc = {
        "schema_version": "2.0",
        "document_id": "doc-cap",
        "filename": "report.pdf",
        "title": "Report",
        "source_version": "v1",
        "published_version": "p1",
        "status": "PARTIAL",
        "headings": [],
        "sections": [],
        "pages": [{"page": 1, "status": "complete", "block_ids": ["fig-1", "cap-1"]}],
        "blocks": {
            "fig-1": {
                "id": "fig-1",
                "type": "image",
                "status": "evidence",
                "page": 1,
                "order": 1,
                "caption_id": "cap-1",
                "heading_ids": [],
            },
            "cap-1": {
                "id": "cap-1",
                "type": "caption",
                "status": "evidence",
                "page": 1,
                "order": 2,
                "content": "Figure 1: Quarterly operating margin trend across regions.",
                "heading_ids": [],
            },
        },
        "chunks": [],
        "typed_evidence_ids": ["fig-1", "cap-1"],
    }
    manifest = build_embedding_inputs(doc)
    by_anchor = {item["source"]["anchor_id"]: item for item in manifest["inputs"]}
    assert by_anchor["fig-1"]["status"] == "excluded"
    assert by_anchor["fig-1"]["reason"] == "figure_description_or_verified_labels_missing"
    assert by_anchor["cap-1"]["status"] == "excluded"
    assert by_anchor["cap-1"]["reason"] == "bound_caption"
