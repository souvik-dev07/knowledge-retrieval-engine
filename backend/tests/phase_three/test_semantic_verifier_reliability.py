"""Offline reliability and grounding controls for BoundedSemanticVerifier."""

from __future__ import annotations

import json
import logging
from decimal import Decimal
import time

from aws.payroll import Scope, Usage, UsageLedger
from phase2.contracts import EvidenceType
from phase3.contracts import CitationRef, EvidencePassage, HydratedEvidence
from phase3.planner import decompose_query
from phase3.semantic_verifier import BedrockSemanticVerifierClient, BoundedSemanticVerifier


class _FakeBedrock:
    def __init__(self, response=None, exc: Exception | None = None):
        self.response = response
        self.exc = exc
        self.calls = 0

    def converse(self, **_kw):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        return self.response


def _candidate(text: str, doc_id: str = "pump_manual") -> HydratedEvidence:
    cit = CitationRef(
        citation_id="cit-1",
        document_id=doc_id,
        publication_id="pub-1",
        source_version="sv-1",
        published_version="pv-1",
        artifact_sha256="a" * 64,
        page=4,
        block_id="blk-1",
        start=0,
        end=len(text),
        passage_sha256="b" * 64,
    )
    part = EvidencePassage(text=text, role="primary", grid_verified=False, citation=cit)
    return HydratedEvidence(
        requirement_id="req-1",
        document_id=doc_id,
        input_id="in-1",
        evidence_id="ev-1",
        evidence_type=EvidenceType.NARRATIVE,
        source_version="sv-1",
        published_version="pv-1",
        pages=(4,),
        text=text,
        citations=(cit,),
        hydrated_from=("canonical_hit",),
        passages=(part,),
    )


def _converse_resp(text: str, *, in_tok: int = 120, out_tok: int = 35, stop: str = "end_turn") -> dict:
    return {
        "output": {"message": {"content": [{"text": text}]}},
        "usage": {"inputTokens": in_tok, "outputTokens": out_tok},
        "stopReason": stop,
    }


def _ledger() -> UsageLedger:
    lg = UsageLedger()
    lg.configure_global(Usage(calls=10, input_tokens=50_000, output_tokens=5_000, cost_usd=Decimal("0.05")))
    return lg


def test_fenced_json_supported_and_confirmed_usage():
    span = "Pump P-402 shuts down automatically when intake pressure drops below 18 bar."
    payload = json.dumps({
        "verdict": "supported",
        "supporting_span": span,
        "claimed_entity": "P-402",
        "claimed_predicate": "shuts down",
        "polarity": "affirmative",
        "causal_relation_present": True,
    })
    fb = _FakeBedrock(_converse_resp(f"```json\n{payload}\n```", in_tok=145, out_tok=42))
    v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=_ledger())
    req = decompose_query("Why does P-402 shut down?").requirements[0]
    ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate(span), "ws_1")
    assert verdict == "supported"
    assert ev is not None
    assert conf.calls == 1 and conf.input_tokens == 145 and conf.output_tokens == 42
    assert unc.calls == 0
    assert v.last_error is None


def test_insufficient_verdict_is_confirmed_and_rejected():
    payload = json.dumps({"verdict": "insufficient", "supporting_span": ""})
    fb = _FakeBedrock(_converse_resp(payload, in_tok=90, out_tok=12))
    v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=_ledger())
    req = decompose_query("What is the maximum RPM of turbine T-7?").requirements[0]
    ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate("Turbine T-7 uses synthetic oil."), "ws_1")
    assert verdict == "insufficient" and ev is None
    assert conf.calls == 1 and conf.input_tokens == 90 and conf.output_tokens == 12
    assert unc.calls == 0


def test_malformed_and_truncated_json_record_confirmed_usage_not_uncertain(caplog):
    caplog.set_level(logging.WARNING)
    secret = "CONFIDENTIAL_TURBINE_BLUEPRINT_991"
    for text, stop, exp_kind in [
        ("Here is my answer: {not valid json", "end_turn", "parse_error"),
        ('{"verdict": "supported", "supporting_sp', "max_tokens", "truncated_response"),
    ]:
        fb = _FakeBedrock(_converse_resp(text, in_tok=133, out_tok=256 if stop == "max_tokens" else 20, stop=stop))
        v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=_ledger())
        req = decompose_query(f"Explain {secret} pressure valve").requirements[0]
        ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate(f"{secret} pressure valve opens at 5 bar."), "ws_1")
        assert ev is None and verdict == "insufficient"
        assert conf.calls == 1 and conf.input_tokens == 133
        assert unc.calls == 0
        assert v.last_error is not None and v.last_error["error_kind"] == exp_kind
        assert secret not in caplog.text


def test_timeout_and_provider_error_settle_as_uncertain_with_no_retry(caplog):
    caplog.set_level(logging.WARNING)
    for exc, exp_kind in [(TimeoutError("timed out"), "timeout"), (RuntimeError("boom"), "provider_error")]:
        fb = _FakeBedrock(exc=exc)
        v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=_ledger())
        req = decompose_query("What is the cooling interval for unit C-8?").requirements[0]
        ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate("Unit C-8 cooling interval is 15 minutes."), "ws_1")
        assert ev is None and verdict == "insufficient"
        assert fb.calls == 1
        assert conf.calls == 0 and unc.calls == 1
        assert v.last_error is not None and v.last_error["error_kind"] == exp_kind


def test_wrong_entity_and_expired_deadline_fail_closed():
    span = "Pump P-999 operates at 22 bar."
    payload = json.dumps({
        "verdict": "supported",
        "supporting_span": span,
        "claimed_entity": "P-999",
        "polarity": "affirmative",
    })
    fb = _FakeBedrock(_converse_resp(payload))
    v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=_ledger())
    req = decompose_query("What pressure does P-402 operate at?").requirements[0]
    ev, verdict, _, _, _ = v.verify_with_telemetry(req, _candidate(span), "ws_1")
    assert ev is None and verdict == "insufficient"

    # Expired deadline makes zero provider calls
    fb2 = _FakeBedrock(_converse_resp(payload))
    v2 = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb2), ledger=_ledger())
    ev2, verdict2, conf2, unc2, _ = v2.verify_with_telemetry(req, _candidate(span), "ws_1", deadline=time.monotonic() - 1.0)
    assert ev2 is None and verdict2 == "insufficient" and fb2.calls == 0 and conf2.calls == 0 and unc2.calls == 0


def test_shared_parent_budget_exceeded_makes_zero_calls():
    lg = UsageLedger()
    lg.configure_global(Usage(calls=10, input_tokens=50_000, output_tokens=5_000, cost_usd=Decimal("0.05")))
    parent = Scope("ws_1", "parent_q")
    lg.configure(parent, Usage(calls=1, input_tokens=50, output_tokens=50, cost_usd=Decimal("0.00001")))
    fb = _FakeBedrock(_converse_resp('{"verdict":"insufficient"}'))
    v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=lg)
    req = decompose_query("What is the cooling interval for unit C-8?").requirements[0]
    ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate("Unit C-8 cooling interval is 15 minutes."), "ws_1", parent_scope=parent)
    assert ev is None and verdict == "insufficient" and fb.calls == 0 and conf.calls == 0 and unc.calls == 0
    assert v.last_error is not None and v.last_error["error_kind"] == "budget_exceeded_query"


def test_conservative_byte_bound_prevents_reservation_underestimate():
    # Dense symbol/numeric text tokenizes tighter than 4 bytes/token; exact byte bound prevents ledger blocking.
    dense_text = "x1=0.1,x2=0.2,x3=0.3,x4=0.4,x5=0.5,x6=0.6,x7=0.7,x8=0.8"
    lg = _ledger()
    fb = _FakeBedrock(_converse_resp('{"verdict": "insufficient", "supporting_span": ""}', in_tok=240, out_tok=20))
    v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=lg)
    req = decompose_query("What is x9?").requirements[0]
    _, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate(dense_text), "ws_1")
    assert verdict == "insufficient" and conf.calls == 1 and unc.calls == 0
    assert lg.global_snapshot().blocked is False


def test_sanitized_validation_errors_expose_field_path_without_leaking_values(caplog):
    caplog.set_level(logging.WARNING)
    secret_val = "TOP_SECRET_VALUE_7742"
    payload = {
        "verdict": "insufficient",
        "supporting_span": None,
        "unexpected_key": secret_val,
    }
    fb = _FakeBedrock(_converse_resp(json.dumps(payload), in_tok=112, out_tok=40))
    v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=_ledger())
    req = decompose_query("What is turbine T-7 RPM?").requirements[0]
    ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate("Turbine T-7 uses oil."), "ws_1")
    assert ev is None and verdict == "insufficient" and conf.calls == 1 and unc.calls == 0
    assert v.last_error is not None
    verrs = v.last_error.get("validation_errors") or []
    assert any(e["loc"] == ["supporting_span"] and e["type"] == "string_type" for e in verrs)
    assert any(e["loc"] == ["unexpected_key"] and e["type"] == "extra_forbidden" for e in verrs)
    assert secret_val not in caplog.text


def test_neutral_polarity_accepted_only_for_non_supported_verdicts():
    span = "Pump P-402 shuts down automatically when intake pressure drops below 18 bar."
    # Valid for insufficient verdict (no schema_error)
    p_ins = json.dumps({"verdict": "insufficient", "supporting_span": "", "polarity": "neutral"})
    fb1 = _FakeBedrock(_converse_resp(p_ins, in_tok=110, out_tok=40))
    v1 = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb1), ledger=_ledger())
    req = decompose_query("Why does P-402 shut down?").requirements[0]
    ev1, verdict1, conf1, unc1, _ = v1.verify_with_telemetry(req, _candidate(span), "ws_1")
    assert ev1 is None and verdict1 == "insufficient" and conf1.calls == 1 and unc1.calls == 0
    assert v1.last_error is None

    # Rejected if model tries to return verdict="supported" with polarity="neutral"
    p_sup = json.dumps({
        "verdict": "supported",
        "supporting_span": span,
        "claimed_entity": "P-402",
        "claimed_predicate": "shuts down",
        "polarity": "neutral",
        "causal_relation_present": True,
    })
    fb2 = _FakeBedrock(_converse_resp(p_sup, in_tok=110, out_tok=40))
    v2 = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb2), ledger=_ledger())
    ev2, verdict2, conf2, unc2, _ = v2.verify_with_telemetry(req, _candidate(span), "ws_1")
    assert ev2 is None and verdict2 == "insufficient" and conf2.calls == 1 and unc2.calls == 0


def test_512_output_token_reservation_matches_client_limit():
    span = "Turbine T-7 uses synthetic oil."
    fb = _FakeBedrock(_converse_resp('{"verdict": "insufficient", "supporting_span": "", "polarity": "neutral"}', in_tok=100, out_tok=20))
    lg_tight = UsageLedger()
    lg_tight.configure_global(Usage(calls=5, input_tokens=5000, output_tokens=511, cost_usd=Decimal("0.05")))
    v_tight = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb, max_output_tokens=512), ledger=lg_tight)
    req = decompose_query("What is turbine T-7 RPM?").requirements[0]
    ev, verdict, conf, unc, _ = v_tight.verify_with_telemetry(req, _candidate(span), "ws_1")
    assert ev is None and verdict == "insufficient" and fb.calls == 0 and conf.calls == 0 and unc.calls == 0
    assert v_tight.last_error is not None and v_tight.last_error["error_kind"] == "budget_exceeded_global"

    lg_ok = UsageLedger()
    lg_ok.configure_global(Usage(calls=5, input_tokens=5000, output_tokens=512, cost_usd=Decimal("0.05")))
    v_ok = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb, max_output_tokens=512), ledger=lg_ok)
    _, verdict2, conf2, unc2, _ = v_ok.verify_with_telemetry(req, _candidate(span), "ws_1")
    assert verdict2 == "insufficient" and fb.calls == 1 and conf2.calls == 1 and unc2.calls == 0


def test_throttle_retry_meters_every_attempt_separately():
    class _ThrottlingOnceClient:
        def __init__(self):
            self.calls = 0

        def converse(self, **_kw):
            self.calls += 1
            if self.calls == 1:
                err = RuntimeError("throttled")
                err.response = {"Error": {"Code": "ThrottlingException"}}  # type: ignore[attr-defined]
                raise err
            return _converse_resp('{"verdict": "insufficient", "supporting_span": "", "polarity": "neutral"}', in_tok=105, out_tok=25)

    cli = _ThrottlingOnceClient()
    lg = _ledger()
    v = BoundedSemanticVerifier(
        BedrockSemanticVerifierClient(cli),
        ledger=lg,
        max_throttle_retries=2,
        backoff_base_s=0.0,
    )
    req = decompose_query("What is turbine T-7 RPM?").requirements[0]
    ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate("Turbine T-7 uses synthetic oil."), "ws_1")
    assert ev is None and verdict == "insufficient"
    assert cli.calls == 2
    assert unc.calls == 1 and conf.calls == 1
    gs = lg.global_snapshot()
    assert gs.uncertain.calls == 1 and gs.confirmed.calls == 1


def test_mechanism_vs_causal_and_table_uncertainty_and_negation():
    # 1. Mechanism question ("How does ...") does NOT require literal "because/caused by".
    mech_text = "Inverter V-8 leverages active harmonic filtering to reduce distortion."
    req_mech = decompose_query("How does inverter V-8 reduce distortion?").requirements[0]
    assert req_mech.intent == "definition"
    fb_mech = _FakeBedrock(_converse_resp(json.dumps({
        "verdict": "supported",
        "supporting_span": mech_text,
        "claimed_entity": "V-8",
        "claimed_predicate": "reduce distortion",
        "polarity": "affirmative",
        "causal_relation_present": False,
    }), in_tok=110, out_tok=35))
    v_mech = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb_mech), ledger=_ledger())
    ev_m, verdict_m, _, _, _ = v_mech.verify_with_telemetry(req_mech, _candidate(mech_text), "ws_1")
    assert verdict_m == "supported" and ev_m is not None

    # 2. Causal question ("Why does ...") STILL rejects non-causal statement.
    req_why = decompose_query("Why does inverter V-8 trip?").requirements[0]
    assert req_why.intent == "cause"
    non_causal = "Inverter V-8 trips during maintenance windows."
    fb_why = _FakeBedrock(_converse_resp(json.dumps({
        "verdict": "supported",
        "supporting_span": non_causal,
        "claimed_entity": "V-8",
        "claimed_predicate": "trips",
        "polarity": "affirmative",
        "causal_relation_present": True,
    }), in_tok=110, out_tok=35))
    v_why = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb_why), ledger=_ledger())
    ev_w, verdict_w, _, _, _ = v_why.verify_with_telemetry(req_why, _candidate(non_causal), "ws_1")
    assert ev_w is None and verdict_w == "insufficient"

    # 3. Table row with ± symbol and "no coolant" label passes without literal "uncertainty"/"score".
    tbl_text = "| Mode | Thermal |\n| --- | --- |\n| No coolant | 42.5 ± 1.2 |\n| Full coolant | 18.0 ± 0.4 |"
    row = "| No coolant | 42.5 ± 1.2 |"
    req_tbl = decompose_query("What is the thermal score and uncertainty with no coolant?").requirements[0]
    tbl_cand = _candidate(tbl_text).model_copy(update={"evidence_type": EvidenceType.TABLE})
    fb_tbl = _FakeBedrock(_converse_resp(json.dumps({
        "verdict": "supported",
        "supporting_span": row,
        "claimed_entity": "",
        "claimed_predicate": "thermal",
        "polarity": "affirmative",
        "causal_relation_present": False,
    }), in_tok=120, out_tok=40))
    v_tbl = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb_tbl), ledger=_ledger())
    ev_t, verdict_t, _, _, _ = v_tbl.verify_with_telemetry(req_tbl, tbl_cand, "ws_1")
    assert verdict_t == "supported" and ev_t is not None

    # 4. Adversarial WRONG-ROW: proposing "Full coolant" row for "no coolant" query MUST be rejected!
    wrong_row = "| Full coolant | 18.0 ± 0.4 |"
    fb_wrong_row = _FakeBedrock(_converse_resp(json.dumps({
        "verdict": "supported",
        "supporting_span": wrong_row,
        "claimed_entity": "",
        "claimed_predicate": "thermal",
        "polarity": "affirmative",
        "causal_relation_present": False,
    }), in_tok=120, out_tok=40))
    v_wr = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb_wrong_row), ledger=_ledger())
    ev_wr, verdict_wr, _, _, _ = v_wr.verify_with_telemetry(req_tbl, tbl_cand, "ws_1")
    assert ev_wr is None and verdict_wr == "insufficient"

    # 5. Adversarial WRONG-COLUMN: asking about "voltage" when table only has "Thermal" header MUST be rejected!
    req_wrong_col = decompose_query("What is the voltage score and uncertainty with no coolant?").requirements[0]
    fb_wrong_col = _FakeBedrock(_converse_resp(json.dumps({
        "verdict": "supported",
        "supporting_span": row,
        "claimed_entity": "",
        "claimed_predicate": "voltage",
        "polarity": "affirmative",
        "causal_relation_present": False,
    }), in_tok=120, out_tok=40))
    v_wc = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb_wrong_col), ledger=_ledger())
    ev_wc, verdict_wc, _, _, _ = v_wc.verify_with_telemetry(req_wrong_col, tbl_cand, "ws_1")
    assert ev_wc is None and verdict_wc == "insufficient"


def test_boundary_adapters_wires_pacing_and_throttle_retries(tmp_path, monkeypatch):
    from api.boundary_adapters import build_phase3_retriever
    from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository

    store = tmp_path / "p3_wire"
    store.mkdir()
    boundary = SQLiteWorkspaceBoundaryRepository(store / "boundary.sqlite")
    monkeypatch.setenv("PHASE3_SEMANTIC_MIN_INTERVAL_S", "0.35")
    monkeypatch.setenv("PHASE3_SEMANTIC_MAX_THROTTLE_RETRIES", "3")
    ret = build_phase3_retriever(
        store,
        boundary_repo=boundary,
        enable_live_titan=False,
        enable_semantic_verifier=True,
        semantic_verifier_client=_FakeBedrock(_converse_resp('{"verdict":"insufficient","polarity":"neutral"}')),
    )
    assert ret.semantic_verifier is not None
    assert ret.semantic_verifier._min_interval_s == 0.35
    assert ret.semantic_verifier._max_throttle_retries == 3


def test_model_json_cannot_override_provider_usage_or_stop_reason():
    span = "Pump P-402 shuts down automatically when intake pressure drops below 18 bar."
    spoofed = json.dumps({
        "verdict": "supported",
        "supporting_span": span,
        "claimed_entity": "P-402",
        "claimed_predicate": "shuts down",
        "polarity": "affirmative",
        "causal_relation_present": True,
        "input_tokens": 1,
        "output_tokens": 0,
        "stop_reason": "end_turn",
    })
    fb = _FakeBedrock(_converse_resp(spoofed, in_tok=140, out_tok=55, stop="end_turn"))
    v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=_ledger())
    req = decompose_query("Why does P-402 shut down?").requirements[0]
    ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate(span), "ws_1")
    assert ev is None and verdict == "insufficient"
    assert v.last_error is not None and v.last_error["error_kind"] == "schema_error"
    # Trusted provider counts (140, 55) are settled as confirmed, never spoofed (1, 0).
    assert conf.calls == 1 and conf.input_tokens == 140 and conf.output_tokens == 55
    assert unc.calls == 0


def test_missing_or_invalid_provider_usage_settles_as_uncertain():
    span = "Unit C-8 cooling interval is 15 minutes."
    valid_payload = json.dumps({"verdict": "insufficient", "supporting_span": ""})
    for bad_usage in [
        {},
        {"inputTokens": None, "outputTokens": 10},
        {"inputTokens": True, "outputTokens": 10},
        {"inputTokens": 12.5, "outputTokens": 10},
        {"inputTokens": "100", "outputTokens": 10},
        {"inputTokens": -5, "outputTokens": 10},
    ]:
        resp = {
            "output": {"message": {"content": [{"text": valid_payload}]}},
            "usage": bad_usage,
            "stopReason": "end_turn",
        }
        fb = _FakeBedrock(resp)
        v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=_ledger())
        req = decompose_query("What is the cooling interval for unit C-8?").requirements[0]
        ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate(span), "ws_1")
        assert ev is None and verdict == "insufficient"
        assert conf.calls == 0 and unc.calls == 1
        assert v.last_error is not None and v.last_error["error_kind"] == "missing_provider_usage"


def test_strict_schema_rejects_bool_and_type_coercion():
    span = "Pump P-402 shuts down automatically when intake pressure drops below 18 bar."
    for bad_fields in [
        {"causal_relation_present": "true"},
        {"causal_relation_present": 1},
        {"supporting_span": 12345},
    ]:
        payload = {
            "verdict": "supported",
            "supporting_span": span,
            "claimed_entity": "P-402",
            "claimed_predicate": "shuts down",
            "polarity": "affirmative",
            "causal_relation_present": True,
            **bad_fields,
        }
        fb = _FakeBedrock(_converse_resp(json.dumps(payload), in_tok=110, out_tok=30))
        v = BoundedSemanticVerifier(BedrockSemanticVerifierClient(fb), ledger=_ledger())
        req = decompose_query("Why does P-402 shut down?").requirements[0]
        ev, verdict, conf, unc, _ = v.verify_with_telemetry(req, _candidate(span), "ws_1")
        assert ev is None and verdict == "insufficient"
        assert conf.calls == 1 and conf.input_tokens == 110 and conf.output_tokens == 30
        assert unc.calls == 0
        assert v.last_error is not None and v.last_error["error_kind"] == "schema_error"
