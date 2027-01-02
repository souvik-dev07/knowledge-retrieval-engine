"""Tests for consolidated Phase 1-5 generic architectural fixes (zero benchmark hardcoding)."""

from __future__ import annotations

import json
import unittest
from typing import Any

from src.kre_core.phase2.bm25 import tokenize_lexical
from src.kre_core.phase2.normalizer import _parse_markdown_table_records
from src.kre_core.phase3.bedrock_planner import (
    COMPACT_PLANNER_PROMPT_VERSION,
    COMPACT_PLANNER_SYSTEM_PROMPT,
)
from src.kre_core.phase4.bedrock_verifier import (
    SEMANTIC_VERIFIER_PROMPT_VERSION,
    BedrockSemanticVerifierProvider,
)
from src.kre_core.phase4.contracts import SemanticVerificationRequest


class _FakeBedrockClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.last_kwargs: dict[str, Any] = {}

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.last_kwargs = kwargs
        return {
            "stopReason": "end_turn",
            "usage": {"inputTokens": 120, "outputTokens": 45},
            "ResponseMetadata": {"RetryAttempts": 0},
            "output": {"message": {"content": [{"text": json.dumps(self.payload)}]}},
        }


class TestConsolidatedArchFixes(unittest.TestCase):
    def _sample_req(self) -> SemanticVerificationRequest:
        return SemanticVerificationRequest(
            query="Compare latency between baseline and optimized runs.",
            requirement_target="Compare latency between baseline and optimized runs.",
            requirements=("R1: baseline latency", "R2: optimized latency"),
            evidence_snippets=(
                {
                    "evidence_id": "ev_0123456789abcdef",
                    "source_id": "doc_alpha",
                    "text": "Baseline latency was 42 ms.",
                },
                {
                    "evidence_id": "ev_fedcba9876543210",
                    "source_id": "doc_beta",
                    "text": "Optimized latency was 19 ms.",
                },
            ),
            contradiction_candidates=(
                {"evidence_ids": ["ev_0123456789abcdef", "ev_fedcba9876543210"], "kind": "numeric"},
            ),
        )

    def test_verifier_uses_compact_request_scoped_refs_and_maps_back(self) -> None:
        client = _FakeBedrockClient(
            {
                "decision": "supported",
                "supported": True,
                "contradiction_confirmed": False,
                "reason": "Both latencies stated.",
                "checks": [
                    {
                        "requirement_id": "R1",
                        "claim_text": "baseline latency",
                        "verdict": "supported",
                        "supporting_evidence_ids": ["e1"],
                        "contradicting_evidence_ids": [],
                        "rationale": "42 ms stated.",
                    },
                    {
                        "requirement_id": "R2",
                        "claim_text": "optimized latency",
                        "verdict": "supported",
                        "supporting_evidence_ids": ["e2"],
                        "contradicting_evidence_ids": [],
                        "rationale": "19 ms stated.",
                    },
                ],
            }
        )
        prov = BedrockSemanticVerifierProvider(client=client, region_name="ap-south-1")
        resp = prov.verify(self._sample_req())
        self.assertEqual(SEMANTIC_VERIFIER_PROMPT_VERSION, "kre-semantic-verify-v3")
        self.assertEqual(resp.error, "")
        self.assertTrue(resp.supported)
        self.assertEqual(
            resp.supporting_evidence_ids,
            ("ev_0123456789abcdef", "ev_fedcba9876543210"),
        )
        wire = json.loads(client.last_kwargs["messages"][0]["content"][0]["text"])
        self.assertEqual([s["ref"] for s in wire["evidence_snippets"]], ["e1", "e2"])
        self.assertNotIn("evidence_id", wire["evidence_snippets"][0])
        self.assertEqual(wire["contradiction_candidates"][0]["evidence_ids"], ["e1", "e2"])

    def test_verifier_rejects_unknown_ref_and_truncated_hex_id(self) -> None:
        for bad_id in ("e99", "ev_0123456789abcde"):
            client = _FakeBedrockClient(
                {
                    "decision": "supported",
                    "supported": True,
                    "contradiction_confirmed": False,
                    "reason": "ok",
                    "checks": [
                        {
                            "requirement_id": "R1",
                            "claim_text": "baseline latency",
                            "verdict": "supported",
                            "supporting_evidence_ids": [bad_id],
                            "contradicting_evidence_ids": [],
                            "rationale": "ok",
                        }
                    ],
                }
            )
            prov = BedrockSemanticVerifierProvider(client=client, region_name="ap-south-1")
            resp = prov.verify(self._sample_req())
            self.assertIn("unknown_or_disallowed_evidence_id", resp.error)
            self.assertIsNone(resp.supported)

    def test_markdown_table_record_recovery_uniform_vs_ragged(self) -> None:
        clean_md = (
            "| Metric | full | sample_a | sample_b |\n"
            "| --- | --- | --- | --- |\n"
            "| Mean Score | 0.812 | 0.640 | 0.775 |\n"
        )
        hdrs, recs, uniform = _parse_markdown_table_records(clean_md)
        self.assertTrue(uniform)
        self.assertEqual(hdrs, ["Metric", "full", "sample_a", "sample_b"])
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["values"]["full"], "0.812")

        ragged_md = (
            "| Metric | full | sample_a |\n"
            "| --- | --- | --- |\n"
            "| Mean Score | 0.812 |\n"
        )
        _, recs2, uniform2 = _parse_markdown_table_records(ragged_md)
        self.assertFalse(uniform2)
        self.assertEqual(recs2, [])

    def test_bm25_preserves_acronyms_and_big_o_notation(self) -> None:
        toks = tokenize_lexical("Quarterly R&D and SG&A spend; complexity O(tLD) vs O(tD) and O(L^2).")
        self.assertIn("r&d", toks)
        self.assertIn("sg&a", toks)
        self.assertIn("o(tld)", toks)
        self.assertIn("o(td)", toks)
        self.assertIn("o(l^2)", toks)

    def test_planner_prompt_v7_header_and_id_rules(self) -> None:
        self.assertEqual(COMPACT_PLANNER_PROMPT_VERSION, "kre-compact-prompt-v7")
        self.assertIn("NEVER use ANY column's header/name as a filter value", COMPACT_PLANNER_SYSTEM_PROMPT)
        self.assertIn("aggregates[].column_id", COMPACT_PLANNER_SYSTEM_PROMPT)
        self.assertIn("sample_rows/distinct values", COMPACT_PLANNER_SYSTEM_PROMPT)

    def test_pseudocode_detector_ignores_english_for_in_prose(self) -> None:
        from src.kre_core.phase2.normalizer import _is_pseudocode_block

        prose_samples = (
            "The framework provides a strong basis for innovation in the healthcare sector.",
            "This mechanism is designed for efficiency in long-sequence training and inference.",
            "The matrix computes a weighting for tokens in the input sequence of size N x N.",
            "We lay out recommendations for research in solving large-scale challenges.",
        )
        for sample in prose_samples:
            self.assertFalse(_is_pseudocode_block(sample), f"False algorithm match: {sample}")

        code_samples = (
            "for i in range(n):\n    total += x[i]",
            "while len(queue) > 0:\n    item = queue.pop()",
            "Input: matrix A, vector b\nOutput: solution x",
            "result = Return(score)",
        )
        for sample in code_samples:
            self.assertTrue(_is_pseudocode_block(sample), f"Missed pseudocode: {sample}")

    def test_generator_prompt_v2_disallows_trailing_insufficient_sentinel(self) -> None:
        from src.kre_core.phase5.bedrock_generator import (
            ANSWER_GENERATOR_PROMPT_VERSION,
            ANSWER_GENERATOR_SYSTEM_PROMPT,
        )

        self.assertEqual(ANSWER_GENERATOR_PROMPT_VERSION, "kre-grounded-answer-v6")
        self.assertIn("ONLY as your entire response", ANSWER_GENERATOR_SYSTEM_PROMPT)
        self.assertIn("NEVER append INSUFFICIENT_EVIDENCE", ANSWER_GENERATOR_SYSTEM_PROMPT)

    def test_generic_metric_lookup_routing_positive_and_negative(self) -> None:
        from src.kre_core.phase3.planner import _extract_structured_spec

        # Positive control (generic entity-scoped metric lookup, NOT count_rows)
        s1 = _extract_structured_spec("the Acme-Survey number of clinics inspected in Springfield")
        self.assertIsNotNone(s1)
        self.assertTrue(s1.is_metric_lookup)
        # Negative controls (ordinary narrative phrasing & financial period prose must NOT be hijacked)
        self.assertIsNone(_extract_structured_spec("What was quarterly SG&A expense for March 2025?"))
        self.assertIsNone(_extract_structured_spec("Explain the number of reasons why models overfit."))
        self.assertIsNone(_extract_structured_spec("How does the number of layers affect generalization?"))

    def test_unfiltered_header_excluded_count_strips_only_structural_clauses(self) -> None:
        from src.kre_core.phase3.hybrid_planner import _strip_non_filter_structural_phrases, _UNPARSED_QUALIFIER_RE

        # Non-filtering header/sheet/dataset clauses clear out cleanly.
        c1 = _strip_non_filter_structural_phrases(
            "How many district data rows excluding the header are in Sheet2 of Beta-Report?",
            sheet_name="Sheet2",
            source_id="Beta_Report_2029",
        )
        self.assertIsNone(_UNPARSED_QUALIFIER_RE.search(c1))

        # Genuine filter qualifiers MUST remain intact.
        for filtered in (
            "How many rows excluding pending are in Sheet2 of Beta-Report?",
            "How many rows in 2028 are in Sheet2 of Beta-Report?",
            "How many rows without nulls are in Sheet2 of Beta-Report?",
        ):
            c = _strip_non_filter_structural_phrases(filtered, sheet_name="Sheet2", source_id="Beta_Report_2029")
            self.assertIsNotNone(_UNPARSED_QUALIFIER_RE.search(c), f"Lost real filter qualifier: {filtered}")

    def test_count_rows_metric_hint_strips_row_noun_and_trailing_verb(self) -> None:
        from src.kre_core.phase3.planner import _extract_structured_spec

        sp = _extract_structured_spec("How many active records excluding the header are in Sheet3 of Sales_Data?")
        self.assertIsNotNone(sp)
        self.assertEqual(sp.agg_fn, "count_rows")
        self.assertIsNone(sp.metric_hint)
        self.assertEqual(sp.sheet_hint, "Sheet3")

    def test_extrema_winning_labels_ties_nulls_and_value_only(self) -> None:
        from src.kre_core.phase2.executor import AggregateSpec, StructuredPlan, execute_structured_plan
        from src.kre_core.phase2.structured import ingest_csv_streaming
        from src.kre_core.phase3.hybrid_planner import format_direct_structured_result
        import tempfile, pathlib

        csv_text = (
            "Region,Score,Notes\n"
            "Alpha,120,ok\n"
            "Beta,450,ok\n"
            "Gamma,,missing\n"
            "Delta,450,tied\n"
            "Epsilon,30,ok\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "metrics.csv"
            p.write_text(csv_text, encoding="utf-8")
            ds = ingest_csv_streaming(p, workspace_id="ws_t", source_id="metrics", source_version="v1")
            score_col = next(c.column_id for c in ds.descriptor.columns if c.original_header == "Score")
            plan = StructuredPlan(
                workspace_id="ws_t",
                dataset_id=ds.descriptor.dataset_id,
                sheet_id=ds.descriptor.sheet_id,
                source_version="v1",
                aggregates=(AggregateSpec(alias="top_score", fn="max", column_id=score_col),),
            )
            ex = execute_structured_plan(ds, plan)
            self.assertEqual(ex.status, "COMPLETE")
            self.assertEqual(ex.aggregates["top_score"], "450")
            self.assertEqual(len(ex.winning_records), 2)

            # Entity query returns BOTH tied winning labels.
            d_ent = format_direct_structured_result(
                ex, source_id="metrics", source_version="v1",
                planning_mode="deterministic_zero_llm", dataset=ds,
                query="Which Region has the highest Score?",
            )
            self.assertEqual(d_ent.extrema_labels, {"top_score": ("Beta", "Delta")})

            # Value-only query omits entity labels.
            d_val = format_direct_structured_result(
                ex, source_id="metrics", source_version="v1",
                planning_mode="deterministic_zero_llm", dataset=ds,
                query="What is the maximum Score?",
            )
            self.assertEqual(d_val.extrema_labels, {})

    def test_period_alias_matching_is_generic_and_exact(self) -> None:
        from src.kre_core.phase2.structured import ingest_csv_streaming
        from src.kre_core.phase3.hybrid_planner import _match_period_aliases_in_datasets
        import tempfile, pathlib

        csv_text = "Series,Period,Amount\nS1,2024-06,10\nS1,2024-09,20\nS2,2025.03,30\n"
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "ts.csv"
            p.write_text(csv_text, encoding="utf-8")
            ds = ingest_csv_streaming(p, workspace_id="ws_p", source_id="ts_src", source_version="v1")
            hits = _match_period_aliases_in_datasets("Show amount for June 2024 and March 2025", [ds])
            vals = {(h["column_id"], h["value"]) for h in hits.get("ts_src", [])}
            self.assertEqual({v for _, v in vals}, {"2024-06", "2025.03"})
            # Absent period must NEVER be invented.
            self.assertEqual(_match_period_aliases_in_datasets("Show amount for December 2029", [ds]), {})

    def test_footnote_digit_stripping_preserves_identifiers(self) -> None:
        toks = tokenize_lexical("matrix of size5 and complexity3 using v1, f1, l2, c001, h01, gpt4.")
        self.assertIn("size5", toks)
        self.assertIn("size", toks)
        self.assertIn("complexity3", toks)
        self.assertIn("complexity", toks)
        # Technical/model/column IDs MUST NOT strip their digits.
        for ident in ("v1", "f1", "l2", "c001", "h01", "gpt4"):
            self.assertIn(ident, toks)
        for stripped in ("v", "f", "l", "c", "h", "gpt"):
            self.assertNotIn(stripped, toks)

    def test_deterministic_share_plan_single_agreeing_and_disagreeing(self) -> None:
        from src.kre_core.phase2.executor import execute_structured_plan
        from src.kre_core.phase2.structured import ingest_csv_streaming
        from src.kre_core.phase3.hybrid_planner import _try_build_deterministic_share_plan
        import tempfile, pathlib

        csv_a = (
            "row_group,line_item,Three Months Ended March 31 2025,Annual 2025\n"
            "Revenue,Hardware,75,300\n"
            "Revenue,Subscriptions,25,100\n"
            "Revenue,Total revenue,100,400\n"
        )
        csv_b_agree = (
            "line_item,Three Months Ended March 31 2025\n"
            "Hardware,75\n"
            "Subscriptions,25\n"
            "Total revenue,100\n"
        )
        csv_c_conflict = (
            "line_item,Three Months Ended March 31 2025\n"
            "Hardware,60\n"
            "Subscriptions,40\n"
            "Total revenue,100\n"
        )
        with tempfile.TemporaryDirectory() as td:
            pa = pathlib.Path(td) / "a.csv"; pa.write_text(csv_a, encoding="utf-8")
            pb = pathlib.Path(td) / "b.csv"; pb.write_text(csv_b_agree, encoding="utf-8")
            pc = pathlib.Path(td) / "c.csv"; pc.write_text(csv_c_conflict, encoding="utf-8")
            dsa = ingest_csv_streaming(pa, workspace_id="ws", source_id="doc_x", source_version="v1")
            dsb = ingest_csv_streaming(pb, workspace_id="ws", source_id="doc_x", source_version="v1")
            dsc = ingest_csv_streaming(pc, workspace_id="ws", source_id="doc_x", source_version="v1")
            q = "What share of Acme's March 2025 quarterly revenue came from Subscriptions? Round to two decimals."
            # Single table exact match.
            m1 = _try_build_deterministic_share_plan(q, workspace_id="ws", datasets=[("doc_x", dsa)])
            self.assertIsNotNone(m1)
            ex1 = execute_structured_plan(m1[1], m1[2])
            self.assertEqual(ex1.aggregates["share_percent"], "25.00")
            # Two agreeing tables in same source -> cross-validated success!
            m2 = _try_build_deterministic_share_plan(q, workspace_id="ws", datasets=[("doc_x", dsa), ("doc_x", dsb)])
            self.assertIsNotNone(m2)
            # Two DISAGREEING tables in same source -> MUST fail closed (None)!
            m3 = _try_build_deterministic_share_plan(q, workspace_id="ws", datasets=[("doc_x", dsa), ("doc_x", dsc)])
            self.assertIsNone(m3)

    def test_generator_prompt_v4_compact_refs_and_scope_qualifiers(self) -> None:
        from src.kre_core.phase5.bedrock_generator import (
            ANSWER_GENERATOR_PROMPT_VERSION,
            ANSWER_GENERATOR_SYSTEM_PROMPT,
            BedrockAnswerGenerator,
            _expand_compact_citations,
        )
        from src.kre_core.phase5.contracts import AnswerGenerationRequest

        self.assertEqual(ANSWER_GENERATOR_PROMPT_VERSION, "kre-grounded-answer-v6")
        self.assertIn("exact stated scope/qualifier", ANSWER_GENERATOR_SYSTEM_PROMPT)
        self.assertIn("[cite:<ref>]", ANSWER_GENERATOR_SYSTEM_PROMPT)
        self.assertIn("plain prose only", ANSWER_GENERATOR_SYSTEM_PROMPT)

        # Exact request-scoped expansion; unknown/spliced refs remain literal (never fuzzy-matched).
        class _FakeGenClient:
            def __init__(self) -> None:
                self.last_kwargs: dict[str, Any] = {}

            def converse(self, **kwargs: Any) -> dict[str, Any]:
                self.last_kwargs = kwargs
                return {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 90, "outputTokens": 30},
                    "ResponseMetadata": {"RetryAttempts": 0},
                    "output": {
                        "message": {
                            "content": [
                                {"text": "Alpha costs $10 [cite:e1]. Total count is 7 [cite:s1]. Bad [cite:e9]."}
                            ]
                        }
                    },
                }

        fake = _FakeGenClient()
        gen = BedrockAnswerGenerator(client=fake, region_name="ap-south-1")
        resp = gen.generate(
            AnswerGenerationRequest(
                query="Cost and count?",
                evidence_items=(
                    {"evidence_id": "ev_aaaaaaaaaaaaaaaa", "source_id": "doc_a", "text": "Alpha costs $10."},
                    {"evidence_id": "ev_bbbbbbbbbbbbbbbb", "source_id": "doc_b", "text": "Beta costs $20."},
                ),
                structured_summaries=(
                    {"evidence_id": "ds_x:s001", "source_id": "ds_x", "computed_values": {"count": 7}},
                ),
            )
        )
        wire = json.loads(fake.last_kwargs["messages"][0]["content"][0]["text"])
        self.assertEqual([e["ref"] for e in wire["evidence_items"]], ["e1", "e2"])
        self.assertNotIn("evidence_id", wire["evidence_items"][0])
        self.assertEqual(wire["structured_summaries"][0]["ref"], "s1")
        self.assertEqual(
            resp.answer_text,
            "Alpha costs $10 [cite:ev_aaaaaaaaaaaaaaaa]. Total count is 7 [cite:ds_x:s001]. Bad [cite:e9].",
        )
        # Spliced hex ID stays literal and cannot map to any real item.
        self.assertEqual(
            _expand_compact_citations("[cite:ev_aaaaaaaabbbbbbbb]", {"e1": "ev_aaaaaaaaaaaaaaaa"}),
            "[cite:ev_aaaaaaaabbbbbbbb]",
        )

    def test_compact_empty_table_columns_promotes_banner_and_preserves_groups(self) -> None:
        from src.kre_core.phase2.normalizer import _compact_empty_table_columns

        headers = [["line_item", "spacer_a", "spacer_b", "Q1 2026", "Q1 2025"]]
        records = [
            {"row_index": 1, "row_group": "Operating", "values": {"row_group": "Operating", "line_item": "Solar Output", "spacer_a": "", "spacer_b": "", "Q1 2026": "120", "Q1 2025": "100"}},
            {"row_index": 2, "row_group": "Operating", "values": {"row_group": "Operating", "line_item": "Wind Output", "spacer_a": "", "spacer_b": "", "Q1 2026": "80", "Q1 2025": "75"}},
            {"row_index": 3, "row_group": "Operating", "values": {"row_group": "Operating", "line_item": "", "spacer_a": "STORAGE:", "spacer_b": "", "Q1 2026": "", "Q1 2025": ""}},
            {"row_index": 4, "row_group": "Operating", "values": {"row_group": "Operating", "line_item": "Battery Charge", "spacer_a": "", "spacer_b": "", "Q1 2026": "40", "Q1 2025": "30"}},
            {"row_index": 5, "row_group": "Reserves", "values": {"row_group": "Reserves", "line_item": "Diesel Backup", "spacer_a": "", "spacer_b": "", "Q1 2026": "15", "Q1 2025": "20"}},
        ]
        ch, cr, cg, cs, comp = _compact_empty_table_columns(headers, records, ["Operating", "Reserves"], 66.8)
        self.assertTrue(comp)
        self.assertEqual(ch[0], ["line_item", "Q1 2026", "Q1 2025"])
        self.assertEqual(len(cr), 4)
        self.assertEqual(cr[2]["row_group"], "STORAGE")
        self.assertEqual(cr[3]["row_group"], "Reserves")
        self.assertEqual(cs, 100.0)
        self.assertIn("STORAGE", cg)

        # Tables without empty spacer columns must stay untouched (no score inflation).
        dense_hdr = [["line_item", "ColA", "ColB"]]
        dense_rec = [
            {"row_index": 1, "row_group": None, "values": {"line_item": "X", "ColA": "10", "ColB": "20"}},
            {"row_index": 2, "row_group": None, "values": {"line_item": "Y", "ColA": "15", "ColB": ""}},
        ]
        ch2, cr2, _, cs2, comp2 = _compact_empty_table_columns(dense_hdr, dense_rec, [], 83.8)
        self.assertFalse(comp2)
        self.assertEqual(cs2, 83.8)
        self.assertEqual(ch2, dense_hdr)
        self.assertEqual(cr2, dense_rec)

    def test_mixed_query_preserves_authoritative_deterministic_result_when_llm_fails(self) -> None:
        from types import SimpleNamespace
        from src.kre_core.phase4.contracts import (
            CitationCheckStatus,
            RequirementVerification,
            StructuredVerificationResult,
            SupportRole,
            VerificationDecision,
            VerifiedEvidenceItem,
        )
        from src.kre_core.phase5.contracts import AnswerGenerationResponse, AnswerRequest, AnswerStatus
        from src.kre_core.phase5.engine import Phase5AnswerEngine

        pkt = SimpleNamespace(
            workspace_id="ws_t",
            pinned_generation="gen_1",
            live_generation="gen_1",
            query="Give the count of maintenance orders in 2024 and the turbine model name.",
            decision=VerificationDecision.VERIFIED_WITH_WARNINGS,
            delivery_mode="partial_restricted",
            ready_for_phase5=True,
            warnings=(),
            clarification_prompt="",
            requirement_targets=(
                ("R1", "count of maintenance orders in 2024"),
                ("R2", "turbine model name"),
            ),
            requirement_verifications=(
                RequirementVerification("R1", "structured", VerificationDecision.VERIFIED, "supported", ("ds_m:s001",)),
                RequirementVerification("R2", "narrative", VerificationDecision.VERIFIED, "supported", ("ev_1",)),
            ),
            verified_evidence=(
                VerifiedEvidenceItem(
                    evidence_id="ev_1",
                    chunk_id="ck_1",
                    citation_id="cit_1",
                    workspace_id="ws_t",
                    source_id="doc_manual",
                    source_version="v1",
                    content_hash="abc123",
                    kind="narrative",
                    trust_level="verified",
                    disposition="indexed",
                    text="The deployed turbine model is Helio-X7.",
                    heading_path=("Specs",),
                    locator={"pdf_page_number": 2},
                    citation_status=CitationCheckStatus.VALID,
                    match_precision="exact",
                    relevance_score=0.9,
                    support_role="direct_support",
                    requirement_ids=("R2",),
                ),
            ),
            accepted_evidence_ids=("ev_1",),
            verified_claim_mappings=(),
            structured_results=(
                StructuredVerificationResult(
                    requirement_id="R1",
                    verified=True,
                    status="ok",
                    direct_answer_eligible=True,
                    planning_mode="deterministic",
                    source_id="orders.csv",
                    source_version="v1",
                    dataset_id="ds_m",
                    sheet_id="s001",
                    computed_values={"count": 14},
                    rows=(),
                    units={},
                    aggregate_matched_counts={"count": 14},
                    null_counts={"count": 0},
                    selection_digest="abcdef123456",
                    record_locators=({"row": 1},),
                    locator_kind="csv_row",
                ),
            ),
            telemetry=SimpleNamespace(semantic_provider_calls=0, input_tokens=0, output_tokens=0),
            semantic_provider_used=False,
        )

        class _StubVerifier:
            _reader_factory = staticmethod(lambda _ws: None)

            def verify(self, _req: Any) -> Any:
                return pkt

        class _BadMixedGen:
            def generate(self, _req: Any) -> AnswerGenerationResponse:
                return AnswerGenerationResponse(
                    answer_text="The count of maintenance orders is not available in the provided evidence. The turbine model is Helio-X7 [cite:ev_1].",
                    model_id="mock",
                    prompt_version="kre-grounded-answer-v4",
                    attempts=1,
                )

        eng = Phase5AnswerEngine(
            lambda _ws: None,  # type: ignore[arg-type,return-value]
            answer_generator=_BadMixedGen(),
            verifier_engine=_StubVerifier(),  # type: ignore[arg-type]
        )
        res = eng.answer(
            AnswerRequest(workspace_id="ws_t", query=pkt.query, enable_answer_generation=True)
        )
        self.assertEqual(res.status, AnswerStatus.PARTIAL_ANSWER)
        self.assertEqual(res.answer_mode, "deterministic_structured")
        self.assertIn("count=14", res.answer_text)
        self.assertNotIn("not available", res.answer_text)
        self.assertEqual([c.evidence_id for c in res.citations], ["ds_m:s001"])
        self.assertTrue(any("generator_rejected_preserved_deterministic" in w for w in res.warnings))

    def test_acronym_expansion_upgrades_existing_bm25_score_and_table_row_diversity(self) -> None:
        from dataclasses import dataclass
        from src.kre_core.phase3.slice3_engine import Phase3Slice3Engine, Slice3QueryRequest

        @dataclass
        class _Hit:
            chunk_id: str
            source_id: str
            source_version: str
            score: float
            trust_level: str = "verified"

        chunks = [
            {"chunk_id": "c_narr", "workspace_id": "ws", "source_id": "doc_g", "source_version": "v1", "content_hash": "h0", "kind": "narrative", "trust_level": "verified", "heading_path": [], "locator": {"pdf_page_number": 5}, "text": 'Operating Reserve Margin ("ORM") increased in Q2.'},
            {"chunk_id": "c_r1", "workspace_id": "ws", "source_id": "doc_g", "source_version": "v1", "content_hash": "h1", "kind": "table_row", "trust_level": "verified", "heading_path": [], "locator": {"pdf_page_number": 2}, "text": "line_item: Other margin | Q2: 11"},
            {"chunk_id": "c_r2", "workspace_id": "ws", "source_id": "doc_g", "source_version": "v1", "content_hash": "h2", "kind": "table_row", "trust_level": "verified", "heading_path": [], "locator": {"pdf_page_number": 2}, "text": "line_item: Total margin | Q2: 50"},
            {"chunk_id": "c_r3", "workspace_id": "ws", "source_id": "doc_g", "source_version": "v1", "content_hash": "h3", "kind": "table_row", "trust_level": "verified", "heading_path": [], "locator": {"pdf_page_number": 2}, "text": "line_item: Operating Reserve Margin | Q2: 39"},
        ]

        class _FakeReader:
            workspace_id = "ws"

            def assert_active_and_authorized(self, source_ids=None):
                return type("S", (), {"workspace_id": "ws", "generation": "g1", "km_revision": "1", "source_ids": ("doc_g",)})()
            def list_sources(self):
                return [{"source_id": "doc_g", "source_version": "v1", "title": "Grid", "format": "pdf"}]
            def get_chunks(self, source_id=None, chunk_ids=None):
                return chunks
            def get_regions(self, source_id=None, trust_level=None):
                return []
            def get_knowledge_map(self):
                return {}
            def score_map_boost(self, q):
                return {}
            def capabilities(self):
                return {"dense_slots": []}
            def search_bm25(self, q, top_k=10, source_ids=None, include_uncertain=False):
                if "Operating Reserve Margin" in q:
                    return [
                        _Hit("c_narr", "doc_g", "v1", 21.0),
                        _Hit("c_r3", "doc_g", "v1", 20.5),
                        _Hit("c_r1", "doc_g", "v1", 15.0),
                        _Hit("c_r2", "doc_g", "v1", 14.0),
                    ]
                return [
                    _Hit("c_r1", "doc_g", "v1", 18.0),
                    _Hit("c_narr", "doc_g", "v1", 17.5),
                    _Hit("c_r2", "doc_g", "v1", 14.0),
                    _Hit("c_r3", "doc_g", "v1", 10.0),
                ]

        eng = Phase3Slice3Engine(lambda _ws: _FakeReader())  # type: ignore[arg-type]
        res = eng.execute(Slice3QueryRequest(workspace_id="ws", query="What was the Q2 ORM?", top_k=4, enable_selective_dense=False))
        ids = [e.citation.evidence_id for e in res.requirement_results[0].primary_evidence]
        # c_r3 was already in raw BM25 with stale score 10.0; expanded score 20.5 MUST upgrade it ahead of c_r1/c_r2!
        self.assertIn("c_r3", ids[:2])

    def test_parse_generator_output_rejects_echoed_and_wrapped_json(self) -> None:
        from src.kre_core.phase5.bedrock_generator import parse_generator_output

        prose, err = parse_generator_output("The boiler efficiency was 92.4% [cite:ev_1].")
        self.assertEqual(err, "")
        self.assertEqual(prose, "The boiler efficiency was 92.4% [cite:ev_1].")

        echo = json.dumps({"question": "Cost?", "delivery_mode": "unrestricted", "evidence_items": [{"ref": "e1", "text": "$10"}]})
        out, err = parse_generator_output(echo)
        self.assertEqual(out, "")
        self.assertEqual(err, "generator_echoed_request_payload")

        wrapped = json.dumps({"answer": "The cost is $10 [cite:ev_1]."})
        out, err = parse_generator_output(wrapped)
        self.assertEqual(out, "")
        self.assertEqual(err, "generator_returned_unexpected_json")

        fenced = '```json\n{"answer": "wrapped"}\n```'
        out, err = parse_generator_output(fenced)
        self.assertEqual(out, "")
        self.assertEqual(err, "generator_returned_unexpected_json")

    def test_signed_value_and_magnitude_unit_fidelity_checks(self) -> None:
        from types import SimpleNamespace
        from src.kre_core.phase4.contracts import CitationCheckStatus, StructuredVerificationResult, VerifiedEvidenceItem
        from src.kre_core.phase5.citation_validator import check_authoritative_values_preserved, check_magnitude_unit_consistency

        pkt = SimpleNamespace(
            verified_evidence=(
                VerifiedEvidenceItem(
                    evidence_id="ev_fin", chunk_id="ck_1", citation_id="cit_1",
                    workspace_id="ws_u", source_id="dock_report", source_version="v1",
                    content_hash="h1", kind="narrative", trust_level="verified",
                    disposition="indexed", text="Operating profit was $412 million, up 3% year over year.",
                    heading_path=(), locator={}, citation_status=CitationCheckStatus.VALID,
                    match_precision="exact", relevance_score=0.9, support_role="direct_support",
                ),
            ),
            structured_results=(
                StructuredVerificationResult(
                    requirement_id="R1", verified=True, status="ok", direct_answer_eligible=True,
                    planning_mode="deterministic", source_id="ledger.csv", source_version="v1",
                    dataset_id="ds_l", sheet_id="s001", computed_values={"delta": "-855"},
                    rows=(), units={}, aggregate_matched_counts={"delta": 2}, null_counts={"delta": 0},
                    selection_digest="abcd1234", record_locators=(), locator_kind="csv_row",
                ),
            ),
        )
        # Dropped minus sign MUST be caught!
        self.assertEqual(check_authoritative_values_preserved("The net change was 855.", pkt), ("delta:-855",))  # type: ignore[arg-type]
        # Signed forms MUST pass.
        self.assertEqual(check_authoritative_values_preserved("The net change was -855.", pkt), ())  # type: ignore[arg-type]
        self.assertEqual(check_authoritative_values_preserved("The net change was ($855).", pkt), ())  # type: ignore[arg-type]

        # Magnitude shift ($412 million -> $412 billion) MUST be flagged!
        self.assertIn(
            "magnitude_mismatch:412:billion",
            check_magnitude_unit_consistency("Operating profit was $412 billion.", pkt),  # type: ignore[arg-type]
        )
        self.assertEqual(
            check_magnitude_unit_consistency("Operating profit was $412 million.", pkt),  # type: ignore[arg-type]
            (),
        )
        # Ungrounded percentage points claim MUST be flagged!
        self.assertIn(
            "unit_mismatch:3:percentage_points",
            check_magnitude_unit_consistency("Profit increased 3 percentage points.", pkt),  # type: ignore[arg-type]
        )


if __name__ == "__main__":
    unittest.main()
