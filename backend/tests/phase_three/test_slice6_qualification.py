"""Offline controls for the Slice 6 scorer and race qualification."""

from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase3.slice5_retrieval import Slice5Retriever
from phase3.synthesis_contracts import Slice5QueryRequest
from scripts.qualify_phase3_slice6 import (
    _auth, _publish_dataset, _publish_pdf, _schemas, _workspace, qualify_fixture,
)
from scripts.slice6_scoring import audit_passage, ir_metrics, rank_result, read_csv_rows, score_answer


def test_slice6_qualifies_fixtures_and_in_flight_races_separately():
    report = qualify_fixture()
    assert report["source_kind"] == "synthetic_canonical_pdf_and_generated_csv_fixtures"
    assert len(report["direct_executor"]) == 7
    assert all(c["passed"] and c["elapsed_ms"] > 0 for c in report["direct_executor"])
    adaptive = report["routes"]["adaptive"]
    assert adaptive["overall"]["cases"] == 27
    codes = {row["case_id"]: row for row in adaptive["per_case"] if row["case_id"].startswith("C")}
    assert not codes["C01"]["answer_leak_in_legacy_question"]
    assert not codes["C02"]["answer_leak_in_legacy_question"]
    assert codes["C01"]["evidence_ranking"] and codes["C02"]["evidence_ranking"]
    assert not codes["C03"]["emitted_answer_material"] and not codes["C04"]["emitted_answer_material"]
    assert all(row["foreign_hits"] == 0 for row in adaptive["per_case"])
    assert all(row["elapsed_ms"] > 0 for row in adaptive["per_case"])
    assert [(c["status"], c["calls"]) for c in report["presentation_controls"]] == [
        ("ok", 1), ("rejected_validation", 1),
    ]
    assert all(r["passed"] for r in report["in_flight_races"])


def test_slice6_precision_recall_mrr_ndcg_do_not_count_duplicate_or_manual_sources():
    hit = SimpleNamespace(document_id="one", input_id="e")
    record = SimpleNamespace(text="exact judgment", evidence_type="narrative", page_refs=(1,))
    qrels = [{"document_id": "one", "evidence_type": "narrative", "page": 1, "grade": 2,
              "sentence": "exact judgment"}]
    result = rank_result([hit, hit], {"one": 2, "manual": 1}, qrels, {("one", "e"): record})
    assert result["document_ranking"] == ["one"]
    assert len(result["evidence_ranking"]) == 1
    assert result["document_ir"]["Recall@5"] == 0.5
    assert result["document_ir"]["Precision@5"] == 0.2
    assert result["evidence_ir"]["Recall@5"] == 1
    assert ir_metrics([0, 2], [2])["MRR"] == 0.5
    assert ir_metrics([0, 2], [2])["nDCG@3"] < 1
    assert ir_metrics([0], []) is None


def test_slice6_scorer_rejects_wrong_values_units_and_partial_results():
    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        source = root / "inventory.csv"
        source.write_text("Part\nfirst\nsecond\nthird\n", encoding="utf-8")
        pointer = _publish_dataset(pipeline, root, source, "inventory", "ws_qual")
        caller = _auth("ws_qual")
        service = Slice5Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider)
        result = service.execute(caller, Slice5QueryRequest(query="Count rows in inventory"))
        pointers = {"inventory": pointer}
        case = {"answerable": True, "expected_claims": ["req-1"], "evidence_judgments": [],
                "expected_scalar": {"document_id": "inventory", "operation": "count", "value": "3", "unit": None,
                                    "column": None, "where": [], "rows": [2, 3, 4]}}
        def score(response):
            return score_answer(case, response, pointers, {}, {}, {"inventory": read_csv_rows(source)},
                                _schemas(provider, pointers))["complete_grounded_answer"]
        assert score(result)
        sr = result.structured_results[0]
        for mutation in ({"scalar_value": "13"}, {"unit": "ms"}, {"exact_ratio": ("30", "1")},
                         {"lineage": (sr.lineage[0].model_copy(update={"selection_sha256": "f" * 64}),)}):
            assert not score(result.model_copy(update={"structured_results": (sr.model_copy(update=mutation),)}))
        assert not score(result.model_copy(update={"status": "partial"}))
        text = result.claims[0].model_copy(update={"text": result.claims[0].text.replace("= 3", "= 13")})
        assert not score(result.model_copy(update={"claims": (text,), "rendered_answer": text.text}))


def test_slice6_scorer_rejects_swapped_citations_and_fabricated_claims():
    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        sentence = "The pump remains idle when the valve is closed."
        raw = {"schema_version": "2.0", "document_id": "manual", "filename": "manual.pdf",
               "source_version": "source", "published_version": "published", "status": "PARTIAL",
               "blocks": [{"id": "p", "type": "paragraph", "status": "evidence", "page": 1, "content": sentence}]}
        pointer, artifact = _publish_pdf(pipeline, root / "pdf", sentence, raw, "ws_qual")
        outcome = Slice5Retriever(commits, knowledge, lexical, boundary).execute(
            _auth("ws_qual"), Slice5QueryRequest(query="The pump remains idle when the valve is closed"),
        )
        case = {"answerable": True, "expected_claims": ["req-1"],
                "evidence_judgments": [{"document_id": "manual", "page": 1, "sentence": sentence}]}
        def score(response):
            return score_answer(case, response, {"manual": pointer}, {"manual": artifact},
                                {"manual": {1: (sentence,), 2: ("Other source evidence.",)}}, {}, {})
        assert score(outcome)["complete_grounded_answer"]
        wrong_citation = outcome.citations[0].model_copy(update={"page": 2})
        swapped = outcome.model_copy(update={"citations": (wrong_citation,)})
        assert not score(swapped)["complete_grounded_answer"]
        assert "citation_binding_or_original_mismatch" in score(swapped)["errors"]
        part = outcome.claim_evidence[0].passages[0]
        damaged = part.model_copy(update={"citation": part.citation.model_copy(update={"end": part.citation.end + 200})})
        assert audit_passage(damaged, pointer, artifact, {1: (sentence,)}) == "citation_identity_mismatch"
        claim = outcome.claims[0].model_copy(update={"text": outcome.claims[0].text + "\nThe pump must stay active."})
        invented = outcome.model_copy(update={"claims": (claim,), "rendered_answer": claim.text})
        assert "fabricated_or_altered_excerpt" in score(invented)["errors"]
        wrong_expected = {**case, "evidence_judgments": [{"document_id": "manual", "page": 1,
                                                        "sentence": "The pump remains idle"}]}
        assert not score_answer(wrong_expected, outcome, {"manual": pointer}, {"manual": artifact},
                                {"manual": {1: (sentence,)}}, {}, {})["complete_grounded_answer"]
