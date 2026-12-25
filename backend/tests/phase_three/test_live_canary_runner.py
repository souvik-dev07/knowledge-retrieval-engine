"""Offline integration tests for run_live_canary.py with zero paid calls."""

from __future__ import annotations

from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.run_live_canary import run_dry_run, run_execute, score_canary_case


def _mini_manifest(tmp_path: Path) -> tuple[Path, Path, Path]:
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    log_file = src_dir / "app.log"
    log_bytes = (
        "2026-12-22T08:00:01Z ERROR canary-gateway ERR-4012: Session store handshake failed. Action: Drain active connections.\n"
        "2026-12-22T08:00:04Z ERROR canary-gateway ERR-4021: Rate limiter bucket exhausted. Action: Wait 60 seconds.\n"
    ).encode("utf-8")
    log_file.write_bytes(log_bytes)
    csv_file = src_dir / "metrics.csv"
    csv_bytes = b"region,count\neast,10\nwest,20\n"
    csv_file.write_bytes(csv_bytes)

    manifest = {
        "schema_version": "2.0",
        "sources": [
            {
                "id": "app_log",
                "kind": "log",
                "filename": "app.log",
                "sha256": sha256(log_bytes).hexdigest(),
                "require_bm25": True,
                "require_dense": False,
            },
            {
                "id": "metrics_csv",
                "kind": "csv",
                "filename": "metrics.csv",
                "sha256": sha256(csv_bytes).hexdigest(),
                "expected_row_count": 2,
                "require_bm25": False,
                "require_dense": False,
            },
        ],
        "cases": [
            {
                "case_id": "T01",
                "category": "log_exact_code",
                "query": "What action is required for ERR-4012?",
                "answerable": True,
                "expected_doc": "app_log",
                "source_locator": {"document_id": "app_log", "line_start": 1, "line_end": 1},
                "exact_expected_values": ["Drain active connections"],
                "required_facts": ["ERR-4012"],
                "forbidden_attributions": ["ERR-4021", "60 seconds"],
            },
            {
                "case_id": "T02",
                "category": "unanswerable",
                "query": "What was the Mars GDP in 2029?",
                "answerable": False,
                "expected_doc": None,
                "source_locator": None,
                "exact_expected_values": [],
                "required_facts": [],
                "forbidden_attributions": [],
            },
        ],
    }
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    return m_path, src_dir, tmp_path / "out"


def test_canary_dry_run_preflight_is_zero_cost(tmp_path: Path):
    out = tmp_path / "preflight_out"
    report = run_dry_run(Path(__file__).resolve().parents[3] / "docs/reviews/fixtures/2026-12-22-phase3-live-canary.json", out)
    assert report["paid_calls"] == 0
    assert report["query_count"] == 12
    assert report["source_count"] == 6
    assert (out / "canary_preflight.json").is_file()


def test_canary_aborts_on_empty_workspace_missing_publications(tmp_path: Path):
    m_path, src_dir, out_dir = _mini_manifest(tmp_path)
    with pytest.raises(RuntimeError, match="missing_publication"):
        run_execute(m_path, src_dir, out_dir, text_dir=src_dir, skip_ingest=True, require_dense=False)


def test_canary_enforces_positive_budget_and_laya_off(tmp_path: Path, monkeypatch):
    m_path, src_dir, out_dir = _mini_manifest(tmp_path)
    with pytest.raises(RuntimeError, match="hard ceiling"):
        run_execute(m_path, src_dir, out_dir, text_dir=src_dir, hard_budget_usd=Decimal("0.001"), require_dense=False)
    monkeypatch.setenv("LAYA_ENABLED", "true")
    with pytest.raises(RuntimeError, match="LAYA_ENABLED"):
        run_execute(m_path, src_dir, out_dir, text_dir=src_dir, require_dense=False)


def test_canary_score_rejects_forbidden_attribution_and_missing_citation():
    case = {
        "case_id": "LC10",
        "category": "log_exact_code",
        "answerable": True,
        "expected_doc": "canary_app",
        "source_locator": {"document_id": "canary_app", "line_start": 1, "line_end": 1},
        "exact_expected_values": ["Drain active connections"],
        "required_facts": ["ERR-4012"],
        "forbidden_attributions": ["ERR-4021"],
    }
    bad_res = SimpleNamespace(
        status="answered",
        rendered_answer="For ERR-4012 drain active connections; ERR-4021 wait 60 seconds.",
        claims=(),
        citations=(SimpleNamespace(document_id="other_doc", line_start=1, line_end=1),),
        structured_results=(),
        telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={"req-1": "bm25"})),
    )
    scored = score_canary_case(case, bad_res, {"canary_app"})
    assert scored["passed"] is False
    assert any("foreign_citation" in e for e in scored["errors"])
    assert any("forbidden_attribution:ERR-4021" in e for e in scored["errors"])
    assert any("missing_expected_source_citation" in e for e in scored["errors"])


def test_canary_ingests_via_production_service_validates_readiness_and_persists_state(tmp_path: Path, monkeypatch):
    import aws.infra as aws_infra
    import config as cfg_mod

    monkeypatch.setattr(aws_infra, "get_resource", lambda *_a, **_kw: SimpleNamespace(Table=lambda *_x: SimpleNamespace()), raising=False)
    monkeypatch.setattr(aws_infra, "get_client", lambda *_a, **_kw: SimpleNamespace(), raising=False)
    monkeypatch.setattr(
        cfg_mod,
        "settings",
        SimpleNamespace(
            **cfg_mod.settings.model_dump(),
            QDRANT_URL="http://localhost:6333",
            QDRANT_API_KEY=None,
            MODEL_PROVIDER=getattr(cfg_mod.settings, "MODEL_PROVIDER", "bedrock"),
            BGE_EMBEDDING_LAMBDA_NAME=None,
            PROD_EMBEDDING_MODEL="amazon.titan-embed-text-v2:0",
        ),
    )
    monkeypatch.setattr(cfg_mod, "CACHE_MIN_CONFIDENCE", 0.5, raising=False)
    monkeypatch.setattr(cfg_mod, "CACHE_TTL_SECONDS", 3600, raising=False)
    from modules.documents.documents_service import DocumentsService

    m_path, src_dir, out_dir = _mini_manifest(tmp_path)
    monkeypatch.setenv("PHASE3_STORE_DIR", str(out_dir))
    monkeypatch.setenv("LAYA_ENABLED", "false")
    monkeypatch.setenv("PHASE3_ENABLE_SEMANTIC_VERIFIER", "false")

    svc = DocumentsService(repo=object())
    # Run genuine _publish_to_phase3_store ingestion before querying!
    report = run_execute(
        m_path, src_dir, out_dir, text_dir=src_dir,
        documents_service=svc, require_dense=False,
    )
    assert (out_dir / "canary_results.json").is_file()
    assert (out_dir / "provider_budget.json").is_file()
    assert (out_dir / "commits.sqlite").is_file()
    assert report["readiness"]["app_log"]["ready"] is True
    assert report["readiness"]["metrics_csv"]["row_count"] == 2
    assert report["answerable_total"] == 1
    assert report["total_count"] == 2

    # All-answerable abstention must be an explicit qualification failure!
    class _AlwaysAbstain:
        def execute(self, auth, request, query_id=None):
            return SimpleNamespace(
                status="insufficient_evidence", rendered_answer="", claims=(), citations=(),
                structured_results=(),
                telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={})),
            )

    fail_report = run_execute(
        m_path, src_dir, out_dir, text_dir=src_dir,
        skip_ingest=True, require_dense=False, retriever_override=_AlwaysAbstain(),
    )
    assert fail_report["qualification_passed"] is False
    assert "all_answerable_abstained" in fail_report["failure_reasons"]


def _count_case():
    return dict(case_id="T03", category="csv_aggregation", answerable=True,
                expected_doc="metrics_csv", exact_expected_values=["14811"],
                expected_operation="count")


def _count_result(**overrides):
    values = dict(
        status="answered", rendered_answer="The count is 14811.", claims=(), citations=(),
        structured_results=(SimpleNamespace(
            document_id="metrics_csv", lineage=(SimpleNamespace(document_id="metrics_csv"),),
            operation="count", status="supported", complete=True,
        ),),
        telemetry=SimpleNamespace(retrieval_telemetry=SimpleNamespace(effective_routes={})),
    )
    return SimpleNamespace(**(values | overrides))


def test_canary_scores_real_rendered_answer():
    assert score_canary_case(_count_case(), _count_result(), {"metrics_csv"})["passed"]


def test_canary_does_not_accept_hidden_claim_or_foreign_structured_lineage():
    bad = _count_result(
        rendered_answer="The count is incorrect.",
        claims=(SimpleNamespace(text="14811"),),
        structured_results=(SimpleNamespace(
            document_id="metrics_csv",
            lineage=(SimpleNamespace(document_id="metrics_csv"), SimpleNamespace(document_id="foreign")),
            operation="sum", status="supported", complete=True,
        ),),
    )
    errors = score_canary_case(_count_case(), bad, {"metrics_csv"})["errors"]
    assert "missing_expected_value:14811" in errors
    assert any("foreign_citation" in error for error in errors)
    assert "missing_expected_operation:count" in errors


def test_canary_rejects_numeric_substrings_and_incomplete_operation():
    bad = _count_result(
        rendered_answer="The count is 148110.",
        structured_results=(SimpleNamespace(
            document_id="metrics_csv", lineage=(SimpleNamespace(document_id="metrics_csv"),),
            operation="count", status="supported", complete=False,
        ),),
    )
    errors = score_canary_case(_count_case(), bad, {"metrics_csv"})["errors"]
    assert "missing_expected_value:14811" in errors
    assert "missing_expected_operation:count" in errors


@pytest.mark.parametrize("status", ["partial", "unavailable"])
def test_canary_unanswerable_control_requires_real_abstention(status):
    case = dict(case_id="T04", category="unanswerable", answerable=False)
    assert not score_canary_case(case, _count_result(status=status, structured_results=()), {"metrics_csv"})["passed"]


def test_canary_default_offline_publisher_does_not_import_legacy_api(tmp_path, monkeypatch):
    monkeypatch.setenv("PHASE3_ENABLE_LIVE_TITAN", "false")
    monkeypatch.setenv("PHASE3_USE_ODL", "false")
    m_path, src_dir, out_dir = _mini_manifest(tmp_path)
    report = run_execute(m_path, src_dir, out_dir, text_dir=src_dir, require_dense=False)
    assert report["readiness"]["app_log"]["ready"]
    assert report["readiness"]["metrics_csv"]["row_count"] == 2


def test_canary_preflight_validates_actual_source_hashes(tmp_path):
    manifest, sources, out = _mini_manifest(tmp_path)
    report = run_dry_run(manifest, out, sources_dir=sources, text_dir=sources)
    assert report["sources_ready"]
    assert len(report["source_checks"]) == 2
    (sources / "app.log").write_text("tampered", encoding="utf-8")
    (sources / "metrics.csv").unlink()
    report = run_dry_run(manifest, out, sources_dir=sources, text_dir=sources)
    assert not report["sources_ready"]
    assert report["source_checks"]["app_log"]["status"] == "hash_mismatch"
    assert report["source_checks"]["metrics_csv"]["status"] == "missing"
    assert report["paid_calls"] == 0


def test_canary_uses_physical_page_field():
    case = dict(case_id="P", category="pdf_narrative", answerable=True, expected_doc="paper",
                exact_expected_values=["Apache 2.0"], source_locator={"page": 2})
    result = _count_result(rendered_answer="Apache 2.0", structured_results=(),
                           citations=(SimpleNamespace(document_id="paper", page=2),))
    assert score_canary_case(case, result, {"paper"})["passed"]
    result.citations[0].page = 3
    assert not score_canary_case(case, result, {"paper"})["passed"]
