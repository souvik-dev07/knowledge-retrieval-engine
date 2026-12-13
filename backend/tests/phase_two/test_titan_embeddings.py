import io
import json
import math
import sys
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
from aws.payroll import Usage
from botocore.exceptions import ClientError
from phase2.embedding.cache import EmbeddingCache, embedding_cache_key

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from qualify_titan_embeddings import main as cli_main, qualify_titan_embeddings
from titan_qualification_specs import load_approved_specs, verify_approved_inputs
from phase2.embedding.titan import (
    TITAN_V2_DIMENSIONS,
    TitanEmbeddingClient,
    TitanEmbeddingConfig,
    TitanEmbeddingError,
    TitanEmbeddingThrottled,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "docs" / "reviews" / "2026-12-10-titan-v2-approved-inputs.json"
OUTPUT_DIR = REPO_ROOT / "backend" / "output"

_BUDGET = Usage(calls=30, input_tokens=30_000, output_tokens=0, cost_usd=Decimal("0.005"))


def _unit_vec(seed_idx: int = 0, dims: int = TITAN_V2_DIMENSIONS) -> list[float]:
    vec = [0.0] * dims
    vec[seed_idx % dims] = 1.0
    return vec


def _semantic_vec(angle: float, dims: int = TITAN_V2_DIMENSIONS) -> list[float]:
    vec = [0.0] * dims
    vec[0] = math.cos(angle)
    vec[1] = math.sin(angle)
    return vec


class _FakeInvokeModelBedrock:
    def __init__(self, handler):
        self._handler = handler
        self.calls = 0

    def invoke_model(self, *, modelId, contentType, accept, body):
        self.calls += 1
        return self._handler(self.calls, json.loads(body))


def _body_response(payload: dict | bytes):
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    return {"body": io.BytesIO(raw)}


def test_pinned_manifest_dry_run_and_integrity_checks():
    specs = load_approved_specs(MANIFEST)
    assert len(specs) == 15
    verified = verify_approved_inputs(specs, OUTPUT_DIR)
    assert len(verified) == 15

    report = qualify_titan_embeddings(verified, execute=False)
    assert report.executed is False
    assert report.total_inputs == 15
    assert report.calls_attempted == 0
    assert report.actual_input_tokens is None
    assert 3500 < report.estimated_tokens < 4500
    assert report.reserved_tokens == 15825
    assert cli_main(["--manifest", str(MANIFEST), "--output-dir", str(OUTPUT_DIR)]) == 0

    # Tampered hash fails closed
    bad_spec = replace(specs[0], content_sha256="0" * 64)
    with pytest.raises(ValueError, match="content_sha256_mismatch"):
        verify_approved_inputs((bad_spec,), OUTPUT_DIR)

    bad_ver = replace(specs[0], source_version="bad-version")
    with pytest.raises(ValueError, match="source_version_mismatch"):
        verify_approved_inputs((bad_ver,), OUTPUT_DIR)


def test_live_execution_requires_explicit_budget():
    specs = load_approved_specs(MANIFEST)[:1]
    verified = verify_approved_inputs(specs, OUTPUT_DIR)
    with pytest.raises(ValueError, match="Explicit positive budget"):
        qualify_titan_embeddings(verified, execute=True, budget=None)


def test_malformed_vectors_and_throttling_fail_closed():
    # Wrong dimensions
    bad_dim = _FakeInvokeModelBedrock(lambda _c, _b: _body_response({"embedding": [1.0, 0.0], "inputTextTokenCount": 5}))
    client = TitanEmbeddingClient(bad_dim, config=TitanEmbeddingConfig(min_interval_s=0.0))
    with pytest.raises(TitanEmbeddingError, match="1024 embedding dimensions"):
        client.embed("hello")

    # Non-finite value
    nan_vec = _unit_vec(0)
    nan_vec[1] = float("nan")
    bad_nan = _FakeInvokeModelBedrock(lambda _c, _b: _body_response({"embedding": nan_vec, "inputTextTokenCount": 5}))
    with pytest.raises(TitanEmbeddingError, match="non-finite"):
        TitanEmbeddingClient(bad_nan, config=TitanEmbeddingConfig(min_interval_s=0.0)).embed("hello")

    # Unnormalized vector
    unnorm = [2.0] + [0.0] * (TITAN_V2_DIMENSIONS - 1)
    bad_norm = _FakeInvokeModelBedrock(lambda _c, _b: _body_response({"embedding": unnorm, "inputTextTokenCount": 5}))
    with pytest.raises(TitanEmbeddingError, match="normalized"):
        TitanEmbeddingClient(bad_norm, config=TitanEmbeddingConfig(min_interval_s=0.0)).embed("hello")

    # Throttling retries and raises TitanEmbeddingThrottled
    throttle_err = ClientError({"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}}, "InvokeModel")
    throttled = _FakeInvokeModelBedrock(lambda _c, _b: (_ for _ in ()).throw(throttle_err))
    with pytest.raises(TitanEmbeddingThrottled):
        TitanEmbeddingClient(throttled, config=TitanEmbeddingConfig(max_attempts=2, min_interval_s=0.0)).embed("hello")
    assert throttled.calls == 2


def test_dedup_workspace_cache_partial_failure_and_acceptance_checks():
    specs = load_approved_specs(MANIFEST)
    verified = verify_approved_inputs(specs, OUTPUT_DIR)
    cache = EmbeddingCache()

    def handler(_call, body):
        txt = body["inputText"]
        if "survay.csv" in txt:
            vec = _semantic_vec(1.4)
        elif "Attention" in txt or "Retention" in txt:
            vec = _semantic_vec(0.1)
        else:
            vec = _semantic_vec(0.5)
        return _body_response({"embedding": vec, "inputTextTokenCount": max(1, len(txt) // 4)})

    bedrock = _FakeInvokeModelBedrock(handler)
    r1 = qualify_titan_embeddings(
        verified, execute=True, workspace_id="ws-a", cache=cache, budget=_BUDGET,
        client_factory=lambda: TitanEmbeddingClient(bedrock, config=TitanEmbeddingConfig(min_interval_s=0.0)),
    )
    assert r1.calls_attempted == 16  # 15 primary + 1 fresh repeatability probe bypassing cache
    assert r1.validation_passed == 15
    assert r1.acceptance_checks["vector_integrity"] == "PASS"
    assert r1.acceptance_checks["repeatability"].startswith("PASS")
    assert r1.acceptance_checks["semantic_similarity"].startswith("PASS")
    assert r1.acceptance_checks["unrelated_separation"].startswith("PASS")
    assert Decimal(r1.confirmed_cost_usd) > Decimal(0)

    # Cache hit on repeat in same workspace; only fresh repeatability probe calls provider
    r2 = qualify_titan_embeddings(
        verified, execute=True, workspace_id="ws-a", cache=cache, budget=_BUDGET,
        client_factory=lambda: TitanEmbeddingClient(_FakeInvokeModelBedrock(handler), config=TitanEmbeddingConfig(min_interval_s=0.0)),
    )
    assert r2.cache_hits == 15
    assert r2.calls_attempted == 1

    # Different workspace is isolated
    k_a = embedding_cache_key(workspace_id="ws-a", model_id="m", dimensions=1024, normalize=True, content_sha256="c", source_version="v1")
    k_b = embedding_cache_key(workspace_id="ws-b", model_id="m", dimensions=1024, normalize=True, content_sha256="c", source_version="v1")
    k_v2 = embedding_cache_key(workspace_id="ws-a", model_id="m", dimensions=1024, normalize=True, content_sha256="c", source_version="v2")
    assert len({k_a, k_b, k_v2}) == 3

    # Partial failure + tight budget exhaustion
    def partial_handler(_call, body):
        if "survay.csv" in body["inputText"]:
            return _body_response({"embedding": [0.0] * TITAN_V2_DIMENSIONS, "inputTextTokenCount": 10})
        return _body_response({"embedding": _unit_vec(0), "inputTextTokenCount": 50})

    part_cache = EmbeddingCache()
    r_part = qualify_titan_embeddings(
        verified[:2] + (verified[-1],), execute=True, workspace_id="ws-p", cache=part_cache, budget=_BUDGET,
        client_factory=lambda: TitanEmbeddingClient(_FakeInvokeModelBedrock(partial_handler), config=TitanEmbeddingConfig(min_interval_s=0.0)),
    )
    assert r_part.validation_passed == 2
    assert r_part.failed_count == 1
    assert len(part_cache.keys()) == 2  # Failed item not cached

    tight = Usage(calls=1, input_tokens=1, output_tokens=0, cost_usd=Decimal("0.000001"))
    r_bgt = qualify_titan_embeddings(
        verified[:2], execute=True, workspace_id="ws-bgt", budget=tight,
        client_factory=lambda: TitanEmbeddingClient(_FakeInvokeModelBedrock(handler), config=TitanEmbeddingConfig(min_interval_s=0.0)),
    )
    assert r_bgt.failed_count == 2


def test_repeatability_drift_and_cli_nonzero_exit_on_failed_checks(monkeypatch):
    specs = load_approved_specs(MANIFEST)
    verified = verify_approved_inputs(specs, OUTPUT_DIR)

    # Probe returns drifted vector on 2nd call -> repeatability FAIL
    def drifted_handler(call, body):
        vec = _semantic_vec(0.8 if call == 2 else 0.1)
        return _body_response({"embedding": vec, "inputTextTokenCount": 20})

    r_drift = qualify_titan_embeddings(
        verified[:1], execute=True, workspace_id="ws-drift", budget=_BUDGET,
        client_factory=lambda: TitanEmbeddingClient(_FakeInvokeModelBedrock(drifted_handler), config=TitanEmbeddingConfig(min_interval_s=0.0)),
    )
    assert r_drift.acceptance_checks["repeatability"].startswith("FAIL")
    assert r_drift.acceptance_checks["semantic_similarity"].startswith("FAIL")

    # CLI returns 1 when --execute fails mandatory acceptance checks
    monkeypatch.setattr(
        "qualify_titan_embeddings.qualify_titan_embeddings",
        lambda *a, **kw: r_drift,
    )
    assert cli_main(["--manifest", str(MANIFEST), "--output-dir", str(OUTPUT_DIR), "--execute"]) == 1


def test_numeric_forecast_accounts_for_digit_density_without_changing_reservation():
    from phase2.embedding.batch import estimate_titan_tokens

    prose = "A sentence with ordinary words and 123."
    numeric = ("36,450 36,500 4,145 3,917 4,145 4,060\n" * 24).strip()
    for text, lower_ratio, upper_ratio in [(prose, .24, .28), (numeric, .53, .68)]:
        estimate, reservation = estimate_titan_tokens(text)
        assert lower_ratio <= estimate / reservation <= upper_ratio
        assert reservation == len(text.encode())
