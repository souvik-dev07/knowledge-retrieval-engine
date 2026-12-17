"""Offline controls for the Slice 6 scorer and race qualification."""

from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from phase3.slice5_retrieval import Slice5Retriever
from phase3.synthesis_contracts import Slice5QueryRequest
from scripts.qualify_phase3_slice6 import (
    _auth, _corpus_specs, _publish_dataset, _publish_pdf, _schemas, _workspace, qualify_fixture, wire,
)
from scripts.slice6_scoring import audit_groups, audit_passage, audit_selection, ir_metrics, rank_result, read_csv_rows, score_answer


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


def test_narrative_aggregation_phrase_falls_back_to_pdf_and_foreign_dataset_abstains():
    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        sentence = "The average outdoor radon level in the United States is 0.4 pCi/L."
        raw = {"schema_version": "2.0", "document_id": "epa_radon", "filename": "epa_radon.pdf",
               "source_version": "s1", "published_version": "p1", "status": "PARTIAL",
               "blocks": [{"id": "p1", "type": "paragraph", "status": "evidence", "page": 1, "content": sentence}]}
        _publish_pdf(pipeline, root / "epa", sentence, raw, "ws_qual")
        foreign_csv = root / "status_codes.csv"
        foreign_csv.write_text("Value,Description\n401,Unauthorized\n", encoding="utf-8")
        _publish_dataset(pipeline, root, foreign_csv, "status_codes", "ws_foreign")

        service = Slice5Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider)
        caller = _auth("ws_qual")

        narrative = service.execute(caller, Slice5QueryRequest(
            query="What is the average outdoor radon level in the United States?",
        ))
        assert narrative.status != "unavailable"
        assert narrative.reason != "authority_unavailable"
        assert narrative.telemetry.retrieval_telemetry.effective_routes.get("req-1") == "bm25"

        foreign = service.execute(caller, Slice5QueryRequest(
            query="Select Description from status_codes where Value is 401",
        ))
        assert foreign.status == "insufficient_evidence"
        assert foreign.reason is None
        assert not foreign.structured_results
        assert not foreign.candidate_hits


def test_group_by_and_non_empty_select_independent_oracles_and_zero_synthetic_cite_failures():
    report = qualify_fixture()
    adaptive = report["routes"]["adaptive"]
    assert adaptive["overall"]["abstention_accuracy"] == 1.0
    assert adaptive["overall"]["incorrect_asserted_answers"] == 0
    assert adaptive["overall"]["grounded_answers"] >= 12
    assert all(row["citation_audit"]["failed"] == 0 for row in adaptive["per_case"])
    assert "stage_latency_ms" in adaptive["overall"]
    assert "llm_simulated_calls" in adaptive["overall"]

    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        csv_path = root / "sales.csv"
        csv_path.write_text("Team,Amount\nalpha,10\nbeta,30\nalpha,20\n", encoding="utf-8")
        pointer = _publish_dataset(pipeline, root, csv_path, "sales", "ws_qual")
        service = Slice5Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider)
        sel = service.execute(_auth("ws_qual"), Slice5QueryRequest(
            query="Select Team, Amount in sales sorted by Amount desc",
        ))
        assert sel.status == "answered"
        assert audit_selection(
            sel.structured_results[0],
            {"document_id": "sales", "select_columns": ("Team", "Amount"),
             "sort_by": (("Amount", "desc"),), "limit": 50, "rows": [3, 4, 2]},
            pointer, read_csv_rows(csv_path), _schemas(provider, {"sales": pointer})["sales"],
        )
        grp = service.execute(_auth("ws_qual"), Slice5QueryRequest(
            query="Sum Amount in sales group by Team",
        ))
        assert grp.status == "answered"
        assert audit_groups(
            grp.structured_results[0],
            {"document_id": "sales", "group_by_columns": ("Team",), "target_column": "Amount",
             "groups": [(("alpha",), "30", 2), (("beta",), "30", 1)], "unit": None},
            pointer, read_csv_rows(csv_path), _schemas(provider, {"sales": pointer})["sales"],
        )


def test_requirement_specific_scoring_rejects_swapped_err_4012_err_4021_even_in_same_chunk():
    from hashlib import sha256
    spec = next(s for s in _corpus_specs() if s["doc_id"] == "app_logs")
    p1_text = spec["blocks"][1]["content"]
    p2_text = spec["blocks"][2]["content"]
    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        raw = {"schema_version": "2.0", "document_id": "app_logs", "filename": spec["filename"],
               "source_version": sha256(wire(spec["blocks"])).hexdigest(),
               "published_version": "fixture-v1", "status": "PARTIAL", "blocks": spec["blocks"]}
        pointer, artifact = _publish_pdf(pipeline, root / "app_logs", spec["md"], raw, "ws_qual")
        pages = {"app_logs": {1: (" ".join(b["content"] for b in spec["blocks"] if b["page"] == 1),)}}
        service = Slice5Retriever(commits, knowledge, lexical, boundary)
        caller = _auth("ws_qual")

        r1 = service.execute(caller, Slice5QueryRequest(query="Upstream TLS handshake timeout on gateway-east"))
        r2 = service.execute(caller, Slice5QueryRequest(query="Downstream auth token expired on gateway-west"))
        # Both passages live in the same chunk; isolated S01/S02 pass requirement-specific scoring
        assert r1.claim_evidence[0].evidence_id == r2.claim_evidence[0].evidence_id
        c1_case = {"answerable": True, "expected_claims": ["req-1"],
                   "evidence_judgments": [{"requirement_id": "req-1", "document_id": "app_logs", "page": 1, "sentence": p1_text}],
                   "excluded_sentences": {"req-1": [{"document_id": "app_logs", "page": 1, "sentence": p2_text}]}}
        assert score_answer(c1_case, r1, {"app_logs": pointer}, {"app_logs": artifact}, pages, {}, {})["complete_grounded_answer"]

        # Swapped attribution (r2's ERR-4021 claim scored against ERR-4012 oracle) must fail
        swapped = score_answer(c1_case, r2, {"app_logs": pointer}, {"app_logs": artifact}, pages, {}, {})
        assert not swapped["complete_grounded_answer"]
        assert "swapped_or_wrong_requirement_attribution" in swapped["errors"]

        # Two-requirement swapped attribution (req-1 gets ERR-4021, req-2 gets ERR-4012) must fail
        dual_case = {
            "answerable": True, "expected_claims": ["req-1", "req-2"],
            "evidence_judgments": [
                {"requirement_id": "req-1", "document_id": "app_logs", "page": 1, "sentence": p1_text},
                {"requirement_id": "req-2", "document_id": "app_logs", "page": 1, "sentence": p2_text},
            ],
        }
        swapped_dual = r1.model_copy(update={
            "claims": (
                r2.claims[0].model_copy(update={"requirement_id": "req-1"}),
                r1.claims[0].model_copy(update={"requirement_id": "req-2"}),
            ),
            "claim_evidence": (
                r2.claim_evidence[0].model_copy(update={"requirement_id": "req-1"}),
                r1.claim_evidence[0].model_copy(update={"requirement_id": "req-2"}),
            ),
            "rendered_answer": r2.claims[0].text + "\n" + r1.claims[0].text,
        })
        dual_score = score_answer(dual_case, swapped_dual, {"app_logs": pointer}, {"app_logs": artifact}, pages, {}, {})
        assert not dual_score["complete_grounded_answer"]
        assert "swapped_or_wrong_requirement_attribution" in dual_score["errors"]

        # Partial multi-requirement answer (only req-1 provided, req-2 missing) must not earn complete credit
        partial_dual = r1.model_copy(update={"status": "partial"})
        partial_score = score_answer(dual_case, partial_dual, {"app_logs": pointer}, {"app_logs": artifact}, pages, {}, {})
        assert not partial_score["complete_grounded_answer"]


def test_saved_vector_embedder_ignores_query_id_and_rejects_conflicts_and_config_mismatch():
    from phase2.embedding.titan import TITAN_V2_MODEL_ID
    from phase3.embedding_seam import SavedVectorQueryEmbedder

    vec = [1.0] + [0.0] * 1023
    other = [0.0, 1.0] + [0.0] * 1022
    embedder = SavedVectorQueryEmbedder(
        {"Actual question": vec}, model_id=TITAN_V2_MODEL_ID, expected_model_id=TITAN_V2_MODEL_ID,
    )
    # Matching only by query_id ("Q01") must fail
    by_id = embedder.embed_query("Different question", workspace_id="ws", query_id="Q01")
    assert by_id.status == "unavailable" and by_id.vector is None and by_id.reason == "saved_vector_not_found"

    # Matching by normalized text succeeds regardless of opaque query_id
    by_text_a = embedder.embed_query("  Actual   question ", workspace_id="ws", query_id="opaque-a")
    by_text_b = embedder.embed_query("Actual question", workspace_id="ws", query_id="opaque-b")
    assert by_text_a.status == "cached" and by_text_a.vector == by_text_b.vector

    # Conflicting vectors for same normalized text must be rejected
    conflict = SavedVectorQueryEmbedder({"Same query": vec, "  Same   query ": other})
    res_conflict = conflict.embed_query("Same query", workspace_id="ws", query_id="opaque")
    assert res_conflict.status == "invalid" and res_conflict.vector is None and res_conflict.reason == "saved_vector_conflict"

    # Model config mismatch must be rejected
    mismatch = SavedVectorQueryEmbedder({"Same query": vec}, model_id="other-model", expected_model_id=TITAN_V2_MODEL_ID)
    res_mismatch = mismatch.embed_query("Same query", workspace_id="ws", query_id="opaque")
    assert res_mismatch.status == "invalid" and res_mismatch.vector is None and res_mismatch.reason == "saved_vector_config_mismatch"


def test_counterfactual_renamed_docs_randomized_codes_modified_csv_and_distractors():
    from hashlib import sha256
    from uuid import uuid4

    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        doc_name = f"edge_log_{uuid4().hex[:6]}"
        c1, c2 = "ERR-9817", "ERR-9823"
        p1 = f"{c1}: Packet queue overflow on edge-north. Drain queue before restart."
        p2 = f"{c2}: Certificate chain expired on edge-south. Rotate leaf cert immediately."
        distractor = "ERR-98170: Legacy debug warning on test-bench. Ignore in production."
        blocks = [
            {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Edge Telemetry", "status": "evidence"},
            {"id": "p1", "type": "paragraph", "page": 1, "content": p1, "status": "evidence"},
            {"id": "p2", "type": "paragraph", "page": 1, "content": p2, "status": "evidence"},
            {"id": "p3", "type": "paragraph", "page": 1, "content": distractor, "status": "evidence"},
        ]
        raw = {"schema_version": "2.0", "document_id": doc_name, "filename": f"{doc_name}.pdf",
               "source_version": sha256(wire(blocks)).hexdigest(), "published_version": "cf-v1",
               "status": "PARTIAL", "blocks": blocks}
        _publish_pdf(pipeline, root / doc_name, f"# Edge Telemetry\n\n{p1}\n\n{p2}\n\n{distractor}", raw, "ws_qual")

        csv_name = f"metrics_cf_{uuid4().hex[:6]}"
        csv_path = root / f"{csv_name}.csv"
        csv_path.write_text("Region,LatencyMs\nedge-north,210\nedge-north,290\nedge-south,50\n", encoding="utf-8")
        _publish_dataset(pipeline, root, csv_path, csv_name, "ws_qual")

        service = Slice5Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider)
        caller = _auth("ws_qual")

        # Identical questions with different opaque query IDs must produce identical retrieval & claims
        r1a = service.execute(caller, Slice5QueryRequest(query="Packet queue overflow on edge-north"), query_id=uuid4().hex)
        r1b = service.execute(caller, Slice5QueryRequest(query="Packet queue overflow on edge-north"), query_id=uuid4().hex)
        assert r1a.status == "answered" and c1 in r1a.rendered_answer and c2 not in r1a.rendered_answer
        assert [c.text for c in r1a.claims] == [c.text for c in r1b.claims]
        assert [(h.document_id, h.input_id) for h in r1a.candidate_hits] == [(h.document_id, h.input_id) for h in r1b.candidate_hits]

        r2 = service.execute(caller, Slice5QueryRequest(query="Certificate chain expired on edge-south"), query_id=uuid4().hex)
        assert r2.status == "answered" and c2 in r2.rendered_answer and c1 not in r2.rendered_answer

        r_dist = service.execute(caller, Slice5QueryRequest(query="ERR-99999 recovery procedure"), query_id=uuid4().hex)
        assert r_dist.status == "insufficient_evidence"

        r_csv = service.execute(caller, Slice5QueryRequest(
            query=f"Average LatencyMs in {csv_name} where Region equals edge-north",
        ), query_id=uuid4().hex)
        assert r_csv.status == "answered" and r_csv.structured_results[0].scalar_value == "250"


def test_remediation2_counterfactual_facts_negation_conflicts_and_partial_coverage():
    from hashlib import sha256
    from uuid import uuid4

    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        code = f"ERR-{int(uuid4().hex[:4], 16) % 9000 + 1000}"
        decoy = f"{code}0"
        svc = f"SVC-{uuid4().hex[:4].upper()}-2"
        blocks_a = [
            {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Runbook A", "status": "evidence"},
            {"id": "p1", "type": "paragraph", "page": 1,
             "content": f"{code}: Socket pool exhausted on node-alpha. Drain connections before restart.", "status": "evidence"},
            {"id": "p2", "type": "paragraph", "page": 1,
             "content": f"{decoy}: Harmless debug notice on node-beta. Ignore safely.", "status": "evidence"},
            {"id": "p3", "type": "paragraph", "page": 1,
             "content": f"{svc} timeout is 400ms under default configuration.", "status": "evidence"},
            {"id": "p4", "type": "paragraph", "page": 1,
             "content": f"{svc} never stores refresh tokens in disk cache.", "status": "evidence"},
        ]
        raw_a = {"schema_version": "2.0", "document_id": "doc_a", "filename": "doc_a.pdf",
                 "source_version": sha256(wire(blocks_a)).hexdigest(), "published_version": "v1",
                 "status": "PARTIAL", "blocks": blocks_a}
        _publish_pdf(pipeline, root / "doc_a", "\n\n".join(b["content"] for b in blocks_a), raw_a, "ws_qual")

        blocks_b = [
            {"id": "h1", "type": "heading", "level": 1, "page": 1, "content": "Runbook B", "status": "evidence"},
            {"id": "p1", "type": "paragraph", "page": 1,
             "content": f"{svc} timeout is 150ms in production override.", "status": "evidence"},
        ]
        raw_b = {"schema_version": "2.0", "document_id": "doc_b", "filename": "doc_b.pdf",
                 "source_version": sha256(wire(blocks_b)).hexdigest(), "published_version": "v1",
                 "status": "PARTIAL", "blocks": blocks_b}
        _publish_pdf(pipeline, root / "doc_b", "\n\n".join(b["content"] for b in blocks_b), raw_b, "ws_qual")

        service = Slice5Retriever(commits, knowledge, lexical, boundary)
        caller = _auth("ws_qual")

        # 1. Compound paraphrase with shared entity propagation resolves both cause and action
        compound = service.execute(caller, Slice5QueryRequest(
            query=f"What happened when the service returned {code}, and what should the operator do next?",
        ), query_id=uuid4().hex)
        assert compound.status == "answered"
        assert code in compound.rendered_answer and decoy not in compound.rendered_answer

        # 2. Qualified numeric question selects default (400ms), unqualified detects conflict (400ms vs 150ms)
        qualified = service.execute(caller, Slice5QueryRequest(
            query=f"What is the default timeout for {svc}?",
        ), query_id=uuid4().hex)
        assert qualified.status == "answered" and "400ms" in qualified.rendered_answer

        unqualified = service.execute(caller, Slice5QueryRequest(
            query=f"What is the timeout for {svc} without specifying the environment?",
        ), query_id=uuid4().hex)
        assert unqualified.status == "insufficient_evidence"
        assert unqualified.coverage[0].status == "conflicting"

        # 3. Negation conflict: affirmative statement against negated source must not verify
        neg_conflict = service.execute(caller, Slice5QueryRequest(
            query=f"{svc} stores refresh tokens in disk cache",
        ), query_id=uuid4().hex)
        assert neg_conflict.status == "insufficient_evidence"

        # 4. Multi-requirement with missing second clause returns partial coverage
        partial = service.execute(caller, Slice5QueryRequest(
            query=f"What is the default timeout for {svc}; and what is the Mars atmospheric pressure?",
        ), query_id=uuid4().hex)
        assert partial.status == "partial"
        assert [c.status for c in partial.coverage] == ["supported", "missing"]

        # 5. Reparsing/replacing doc_a with changed fact changes the verified answer
        blocks_a_v2 = [
            *blocks_a[:3],
            {"id": "p3", "type": "paragraph", "page": 1,
             "content": f"{svc} timeout is 650ms under default configuration.", "status": "evidence"},
            blocks_a[4],
        ]
        raw_a_v2 = {"schema_version": "2.0", "document_id": "doc_a", "filename": "doc_a.pdf",
                    "source_version": sha256(wire(blocks_a_v2)).hexdigest(), "published_version": "v2",
                    "status": "PARTIAL", "blocks": blocks_a_v2}
        _publish_pdf(pipeline, root / "doc_a_v2", "\n\n".join(b["content"] for b in blocks_a_v2), raw_a_v2, "ws_qual")
        updated = service.execute(caller, Slice5QueryRequest(
            query=f"What is the default timeout for {svc}?",
        ), query_id=uuid4().hex)
        assert updated.status == "answered" and "650ms" in updated.rendered_answer and "400ms" not in updated.rendered_answer


def test_remediation2_adversarial_cross_entity_action_subcode_and_unrelated_number():
    from hashlib import sha256
    from uuid import uuid4

    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        code_a = f"ERR-{int(uuid4().hex[:4], 16) % 4000 + 1000}"
        code_b = f"ERR-{int(uuid4().hex[:4], 16) % 4000 + 5000}"
        subcode = f"{code_a}-2"
        svc = f"SVC-{uuid4().hex[:4].upper()}-9"

        def pub(doc_id, text):
            blocks = [{"id": "p1", "type": "paragraph", "page": 1, "content": text, "status": "evidence"}]
            raw = {"schema_version": "2.0", "document_id": doc_id, "filename": f"{doc_id}.pdf",
                   "source_version": sha256(wire(blocks)).hexdigest(), "published_version": "v1",
                   "status": "PARTIAL", "blocks": blocks}
            _publish_pdf(pipeline, root / doc_id, text, raw, "ws_qual")

        pub("d1", f"{code_a}: Upstream TLS handshake timeout on gateway-east. {code_b}: Refresh token before retry.")
        pub("d2", f"{subcode}: Downstream socket reset on gateway-west. Drain pool before retry.")
        pub("d3", f"{svc} has no default timeout, but allows 3 retries.")

        service = Slice5Retriever(commits, knowledge, lexical, boundary)
        caller = _auth("ws_qual")

        # 1. Action belonging to code_b in the same passage must not satisfy code_a
        r_cross_action = service.execute(caller, Slice5QueryRequest(
            query=f"What should the operator do next for {code_a}?", document_ids=("d1",),
        ), query_id=uuid4().hex)
        assert r_cross_action.status == "insufficient_evidence"

        # 2. Asking about code_a cause extracts ONLY code_a's span, excluding code_b
        r_cause = service.execute(caller, Slice5QueryRequest(
            query=f"What happened when the gateway returned {code_a}?", document_ids=("d1",),
        ), query_id=uuid4().hex)
        assert r_cause.status == "answered"
        assert code_a in r_cause.rendered_answer and code_b not in r_cause.rendered_answer

        # 3. Sub-code code_a-2 must not satisfy code_a
        r_sub = service.execute(caller, Slice5QueryRequest(
            query=f"What happened when the gateway returned {code_a}?", document_ids=("d2",),
        ), query_id=uuid4().hex)
        assert r_sub.status == "insufficient_evidence"

        # 4. Negative existential ("no default timeout") + unrelated number ("3 retries") must abstain
        r_neg = service.execute(caller, Slice5QueryRequest(
            query=f"What is the default timeout for {svc}?", document_ids=("d3",),
        ), query_id=uuid4().hex)
        assert r_neg.status == "insufficient_evidence"


def test_remediation2_typed_fact_binding_blocks_cross_clause_lowercase_and_metric_mismatch():
    from hashlib import sha256
    from uuid import uuid4

    with _workspace() as env:
        root, commits, knowledge, lexical, boundary, provider, pipeline = env
        code_a = f"ERR-{int(uuid4().hex[:4], 16) % 4000 + 1000}"
        code_b = f"err-{int(uuid4().hex[:4], 16) % 4000 + 5000}"
        svc_a = f"SVC-{uuid4().hex[:4].upper()}-1"
        svc_b = f"SVC-{uuid4().hex[:4].upper()}-2"

        def pub(doc_id, text):
            blocks = [{"id": "p1", "type": "paragraph", "page": 1, "content": text, "status": "evidence"}]
            raw = {"schema_version": "2.0", "document_id": doc_id, "filename": f"{doc_id}.pdf",
                   "source_version": sha256(wire(blocks)).hexdigest(), "published_version": "v1",
                   "status": "PARTIAL", "blocks": blocks}
            _publish_pdf(pipeline, root / doc_id, text, raw, "ws_qual")

        pub("f1", f"{code_a}: Upstream timeout; {code_b}: Refresh token before retry.")
        pub("f2", f"{svc_b} default timeout is unset; retry interval is 250ms.")
        pub("f3", f"{svc_a} default timeout is 500ms, whereas {svc_b} default timeout is unset.")
        pub("f4", f"{code_a}: Downstream auth token expired on gateway-west. Refresh token before retry.")

        service = Slice5Retriever(commits, knowledge, lexical, boundary)
        caller = _auth("ws_qual")

        # 1. Cross-entity action in same sentence separated by ';' with lowercase foreign id must abstain
        r1 = service.execute(caller, Slice5QueryRequest(
            query=f"What should the operator do next for {code_a}?", document_ids=("f1",),
        ), query_id=uuid4().hex)
        assert r1.status == "insufficient_evidence"

        # 2. Retry interval with identical time unit (250ms) must not satisfy default timeout
        r2 = service.execute(caller, Slice5QueryRequest(
            query=f"What is the default timeout for {svc_b}?", document_ids=("f2",),
        ), query_id=uuid4().hex)
        assert r2.status == "insufficient_evidence"

        # 3. Numeric fact attributed to svc_a in same sentence must not satisfy svc_b
        r3 = service.execute(caller, Slice5QueryRequest(
            query=f"What is the default timeout for {svc_b}?", document_ids=("f3",),
        ), query_id=uuid4().hex)
        assert r3.status == "insufficient_evidence"

        # 4. Inherited action span must preserve canonical entity-binding context passage
        r4 = service.execute(caller, Slice5QueryRequest(
            query=f"What happened when the gateway returned {code_a}, and what should the operator do next?",
            document_ids=("f4",),
        ), query_id=uuid4().hex)
        assert r4.status == "answered"
        req2_ev = [ev for ev in r4.claim_evidence if ev.requirement_id == "req-2"][0]
        assert any(p.role == "parent_section" and code_a in p.text for p in req2_ev.passages)
        assert any(p.role == "primary" and "Refresh token before retry." in p.text for p in req2_ev.passages)
