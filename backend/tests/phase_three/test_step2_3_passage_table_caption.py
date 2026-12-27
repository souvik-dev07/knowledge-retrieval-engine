"""Regression tests for typed table coordinate binding, entity-first passage selection, and Phase 2 caption contract."""

from __future__ import annotations

from hashlib import sha256

from phase2.embedding.preparation.builder import build_embedding_inputs
from phase3.contracts import CitationRef, EvidencePassage, EvidenceType, HydratedEvidence
from phase3.hydration import reconstruct_verified_table_rows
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


def _canonical_table_candidate(block_dict: dict, filename: str = "report.pdf", caption: str | None = None) -> HydratedEvidence:
    rows = reconstruct_verified_table_rows(block_dict, filename, caption)
    assert rows, "Expected reconstruct_verified_table_rows to emit at least one row"
    passages = tuple(_passage(txt, page=pg, block_id=str(block_dict["id"]), row_index=rn) for rn, pg, _, txt in rows)
    return HydratedEvidence(
        requirement_id="r1",
        document_id="doc-synth",
        evidence_id=str(block_dict["id"]),
        input_id="in-1",
        evidence_type=EvidenceType.TABLE,
        pages=tuple(sorted({p.citation.page for p in passages if p.citation.page is not None})),
        section_path=("Metrics",),
        text="\n".join(p.text for p in passages),
        citations=tuple(p.citation for p in passages),
        hydrated_from=("canonical_hit",),
        passages=passages,
    )


def _req(rid: str, text: str, terms: tuple[str, ...], *, intent: str = "lookup", entity_constraints: tuple[str, ...] = ()) -> Requirement:
    return Requirement(
        id=rid,
        text=text,
        offset_start=0,
        offset_end=len(text),
        kind="lookup",
        route="bm25",
        terms=terms,
        intent=intent,
        entity_constraints=entity_constraints,
    )


def test_table_header_text_supports_canonical_and_markdown():
    assert _table_header_text('Headers: ["Model","Score"]\nRow 1: ["Alpha","88.5"]') == 'Headers: ["Model","Score"]'
    assert _table_header_text('Row 2: ["Beta","91.2"]') == ""
    assert _table_header_text("| Model | Score |\n| --- | --- |\n| Alpha | 88.5 |") == "| Model | Score |"


def test_select_primary_passage_picks_later_row_and_ignores_row_metadata():
    block = {
        "id": "tbl-q",
        "type": "table",
        "status": "evidence",
        "page": 1,
        "grid_verified": True,
        "headers": ["Quarter", "Output", "Margin"],
        "rows": [
            ["Q1", "120", "11%"],
            ["Q2", "145", "13%"],
            ["Q3", "160", "15%"],
        ],
    }
    cand = _canonical_table_candidate(block)
    selected, hdr = _select_primary_passage(_req("r1", "What was Q3 Output and Margin?", ("q3", "output", "margin"), intent="numeric"), cand)
    assert selected is not None
    assert "Q3" in selected.text and "160" in selected.text
    assert hdr.startswith("Headers:")

    # 'Row 2:' metadata number must NOT override explicit entity constraint 'Q3'.
    selected_ent, _ = _select_primary_passage(
        _req("r2", "Q3 value 2", ("q3", "value"), intent="numeric", entity_constraints=("Q3",)),
        cand,
    )
    assert selected_ent is not None
    assert "Q3" in selected_ent.text


def test_select_primary_passage_entity_strictly_outranks_numeric_match():
    cand = HydratedEvidence(
        requirement_id="r1",
        document_id="doc-synth",
        evidence_id="nar-1",
        input_id="in-1",
        evidence_type=EvidenceType.NARRATIVE,
        pages=(1,),
        section_path=("Overview",),
        text="...",
        citations=(),
        hydrated_from=("canonical_hit",),
        passages=(
            _passage("Alpha recorded 50 units and 99% uptime in 2024.", block_id="p1"),
            _passage("Beta recorded 12 units in 2024.", block_id="p2"),
        ),
    )
    req = _req("r1", "Beta 50 99% units", ("beta", "units"), intent="numeric", entity_constraints=("Beta",))
    selected, _ = _select_primary_passage(req, cand)
    assert selected is not None
    assert "Beta" in selected.text and "Alpha" not in selected.text


def test_semantic_verifier_uses_later_passage_and_header_without_merging_rows():
    block = {
        "id": "tbl-units",
        "type": "table",
        "status": "evidence",
        "page": 1,
        "grid_verified": True,
        "headers": ["Plant", "Units"],
        "rows": [["North", "400"], ["South", "725"]],
    }
    cand = _canonical_table_candidate(block)
    req = _req("r1", "How many Units did South produce?", ("south", "units"), intent="numeric")
    seen_evidence: list[str] = []

    class FakeClient:
        _max_output_tokens = 256

        def verify(self, *, question: str, evidence_text: str) -> SemanticProviderResult:
            seen_evidence.append(evidence_text)
            return SemanticProviderResult(
                payload={
                    "verdict": "supported",
                    "supporting_span": 'Row 2: ["South","725"]',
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

    verifier = BoundedSemanticVerifier(FakeClient(), ledger=UsageLedger())
    ev, verdict = verifier.verify(req, cand, "ws-1")
    assert verdict == "supported"
    assert ev is not None
    assert len(seen_evidence) == 1
    assert "Headers:" in seen_evidence[0]
    assert 'Row 2: ["South","725"]' in seen_evidence[0]
    assert "North" not in seen_evidence[0]


def test_canonical_table_header_to_cell_binding_positive_and_adversarial():
    block = {
        "id": "tbl-perf",
        "type": "table",
        "status": "evidence",
        "page": 1,
        "grid_verified": True,
        "headers": ["Metric", "Output", "Margin"],
        "rows": [
            ["Latency", "12 ms", "9%"],
            ["Throughput", "300 rps", "15%"],
        ],
    }
    cand = _canonical_table_candidate(block)

    # Positive: exact row + exact header-to-cell pairs.
    assert verify_claim(_req("p1", "Throughput Output 300 rps Margin 15%", ("throughput", "output", "margin", "rps")), cand, "ws-1") is not None

    # Adversarial 1: swapped column labels even though numeric order ['300 rps', '15%'] matches!
    assert verify_claim(_req("a1", "Throughput Margin 300 rps Output 15%", ("throughput", "margin", "output", "rps")), cand, "ws-1") is None

    # Adversarial 2: serialization metadata 'Row 2' must NEVER match as source data.
    assert verify_claim(_req("a2", "Throughput 2 300 rps", ("throughput", "rps")), cand, "ws-1") is None

    # Adversarial 3: cross-row mixing (12 ms from Row 1 + 15% from Row 2).
    assert verify_claim(_req("a3", "Throughput 12 ms 15%", ("throughput", "ms")), cand, "ws-1") is None

    # Adversarial 4: unit mismatch (300 ms instead of 300 rps).
    assert verify_claim(_req("a4", "Throughput Output 300 ms Margin 15%", ("throughput", "output", "margin", "ms")), cand, "ws-1") is None


def test_canonical_table_multilevel_headers_and_ragged_rows():
    multi_hdr_block = {
        "id": "tbl-multi",
        "type": "table",
        "status": "evidence",
        "page": 2,
        "grid_verified": True,
        "header_rows": [
            [{"text": "Segment"}, {"text": "Revenue", "colspan": 2}],
            [{"text": ""}, {"text": "FY24"}, {"text": "FY25"}],
        ],
        "rows": [
            ["Cloud", "100", "140"],
            ["Edge", "50", "50"],
        ],
    }
    cand = _canonical_table_candidate(multi_hdr_block)
    # Positive multilevel header match.
    assert verify_claim(_req("m1", "Cloud FY24 100 FY25 140", ("cloud", "fy24", "fy25")), cand, "ws-1") is not None
    # Swapped FY24/FY25 rejected.
    assert verify_claim(_req("m2", "Cloud FY25 100 FY24 140", ("cloud", "fy25", "fy24")), cand, "ws-1") is None
    # Repeated values on Edge: exact matching still succeeds.
    assert verify_claim(_req("m3", "Edge FY24 50 FY25 50", ("edge", "fy24", "fy25")), cand, "ws-1") is not None

    # Ragged/missing cell fails closed when header label is queried.
    ragged_block = {
        "id": "tbl-rag",
        "type": "table",
        "status": "evidence",
        "page": 2,
        "grid_verified": True,
        "headers": ["Segment", "FY24", "FY25"],
        "rows": [["Cloud", "100"]],
    }
    ragged_cand = _canonical_table_candidate(ragged_block)
    assert verify_claim(_req("r1", "Cloud FY24 100 FY25 140", ("cloud", "fy24", "fy25")), ragged_cand, "ws-1") is None


def test_canonical_table_five_adversarial_integrity_controls():
    # 1. Q3 query supported only by Q4 row with identical numeric values MUST be rejected.
    q_block = {
        "id": "tbl-q4",
        "type": "table",
        "status": "evidence",
        "page": 1,
        "grid_verified": True,
        "headers": ["Period", "Revenue", "Margin"],
        "rows": [["Q4", "160", "15%"]],
    }
    q_cand = _canonical_table_candidate(q_block)
    assert verify_claim(_req("q1", "Q4 Revenue 160 Margin 15%", ("q4", "revenue", "margin")), q_cand, "ws-1") is not None
    assert verify_claim(_req("q2", "Q3 Revenue 160 Margin 15%", ("q3", "revenue", "margin")), q_cand, "ws-1") is None

    # 2. Value-first swapped header-value associations MUST be rejected just like label-first.
    vf_block = {
        "id": "tbl-vf",
        "type": "table",
        "status": "evidence",
        "page": 1,
        "grid_verified": True,
        "headers": ["Segment", "FY24", "FY25"],
        "rows": [["Cloud", "100", "140"]],
    }
    vf_cand = _canonical_table_candidate(vf_block)
    assert verify_claim(_req("vf1", "Cloud 100 FY24 140 FY25", ("cloud", "fy24", "fy25")), vf_cand, "ws-1") is not None
    assert verify_claim(_req("vf2", "Cloud 100 FY25 140 FY24", ("cloud", "fy25", "fy24")), vf_cand, "ws-1") is None

    # 3. Numeric year headers (2024, 2025) are treated as column selectors, not missing cell values.
    yr_block = {
        "id": "tbl-yr",
        "type": "table",
        "status": "evidence",
        "page": 1,
        "grid_verified": True,
        "headers": ["Region", "2024", "2025"],
        "rows": [["North", "100", "140"]],
    }
    yr_cand = _canonical_table_candidate(yr_block)
    assert verify_claim(_req("yr1", "North 2024 100 2025 140", ("north",)), yr_cand, "ws-1") is not None
    assert verify_claim(_req("yr2", "North 2025 100 2024 140", ("north",)), yr_cand, "ws-1") is None

    # 4. Multi-number uncertainty cell ('12.4 ± 0.3 ms') preserved; duplicate reuse rejected.
    unc_block = {
        "id": "tbl-unc",
        "type": "table",
        "status": "evidence",
        "page": 1,
        "grid_verified": True,
        "headers": ["Sensor", "Latency", "Drift"],
        "rows": [["Alpha", "12.4 ± 0.3 ms", "50"]],
    }
    unc_cand = _canonical_table_candidate(unc_block)
    assert verify_claim(_req("u1", "Alpha Latency 12.4 ± 0.3 ms", ("alpha", "latency", "ms")), unc_cand, "ws-1") is not None
    assert verify_claim(_req("u2", "Alpha Latency 12.4 0.3 ms", ("alpha", "latency", "ms")), unc_cand, "ws-1") is not None
    assert verify_claim(_req("u3", "Alpha Drift 50 50", ("alpha", "drift")), unc_cand, "ws-1") is None

    # 5. Rowspan + colspan multilevel header resolution.
    span_block = {
        "id": "tbl-span",
        "type": "table",
        "status": "evidence",
        "page": 3,
        "grid_verified": True,
        "header_rows": [
            [{"text": "Region", "rowspan": 2}, {"text": "Sales", "colspan": 2}],
            [{"text": "FY24"}, {"text": "FY25"}],
        ],
        "rows": [["West", "210", "260"]],
    }
    span_cand = _canonical_table_candidate(span_block)
    assert verify_claim(_req("s1", "West FY24 210 FY25 260", ("west", "fy24", "fy25")), span_cand, "ws-1") is not None
    assert verify_claim(_req("s2", "West FY25 210 FY24 260", ("west", "fy25", "fy24")), span_cand, "ws-1") is None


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
