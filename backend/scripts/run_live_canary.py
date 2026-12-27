"""Executable 12-query Phase 3 live baseline canary runner.

Defaults to --dry-run (zero paid calls). Live execution requires --execute
AND --confirm-paid-approval. Optional semantic verification, KMap LLM planning,
and LAYA remain disabled for the initial baseline.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from uuid import uuid4

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "docs/reviews/fixtures/2026-12-22-phase3-live-canary.json"
DEFAULT_CANARY_TEXT_DIR = Path(__file__).resolve().parents[2] / "docs/reviews/fixtures/canary_sources"
HARD_BUDGET_USD = Decimal("0.10")
SCORER_VERSION = "3.0"


def _value_present(expected: str, text: str) -> bool:
    """Exact boundary-aware match so '299' never matches '2991' or '2.5' never matches '12.5'."""
    needle = str(expected).strip()
    if not needle:
        return True
    if re.fullmatch(r"[-+]?\d[\d,]*(?:\.\d+)?", needle):
        pattern = rf"(?<![\d.,]){re.escape(needle)}(?!\d|\.\d|,\d)"
        return bool(re.search(pattern, text))
    escaped = re.escape(needle)
    left = r"(?<![A-Za-z0-9])" if needle[0].isalnum() else ""
    right = r"(?![A-Za-z0-9])" if needle[-1].isalnum() else ""
    return bool(re.search(left + escaped + right, text, re.IGNORECASE))

COST_ESTIMATE = {
    "odl_lambda_invocations_max": 3,
    "odl_attempt_cap_per_doc": 2,
    "odl_s3_requests_and_storage_usd_est": "0.0005",
    "odl_lambda_compute_usd_est": "0.0060",
    "titan_v2_doc_chunks_max": 250,
    "titan_v2_doc_tokens_reserved": 120000,
    "titan_v2_doc_cost_usd_max": "0.0024",
    "titan_v2_query_calls_max": 12,
    "titan_v2_query_tokens_reserved": 1500,
    "titan_v2_query_cost_usd_max": "0.00003",
    "llm_semantic_verifier_enabled": False,
    "kmap_llm_planner_enabled": False,
    "laya_enabled": False,
    "bedrock_max_attempts": 1,
    "total_estimated_usd_max": "0.00893",
    "hard_ceiling_usd": str(HARD_BUDGET_USD),
}


def _verify_budget(total_usd: Decimal, ceiling_usd: Decimal) -> None:
    if total_usd <= Decimal("0") or ceiling_usd <= Decimal("0"):
        raise RuntimeError("Configured budget limits must be strictly positive")
    if total_usd > ceiling_usd:
        raise RuntimeError(f"Canary cost estimate ${total_usd} exceeds hard ceiling ${ceiling_usd}")


def _resolve_source_path(source: dict[str, Any], sources_dir: Path, text_dir: Path) -> Path:
    p1 = sources_dir / source["filename"]
    if p1.is_file():
        return p1
    p2 = text_dir / source["filename"]
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Missing canary source file {source['filename']} in {sources_dir} or {text_dir}")


def score_canary_case(case: dict[str, Any], result: Any, authorized_doc_ids: set[str]) -> dict[str, Any]:
    """Score actual rendered answer text, citations, operations, and forbidden attributions."""
    errors: list[str] = []
    rendered = getattr(result, "rendered_answer", None)
    base_answer = rendered if rendered is not None else getattr(result, "answer", "")
    answer_text = " ".join(
        [str(base_answer or "")]
        + [str(getattr(c, "text", "") or "") for c in (getattr(result, "claims", ()) or ())]
    )
    folded = answer_text.casefold()
    cited_docs = {str(getattr(c, "document_id", "")) for c in (getattr(result, "citations", ()) or ())}

    foreign = cited_docs - authorized_doc_ids
    if foreign:
        errors.append(f"foreign_citation:{sorted(foreign)}")

    for forbidden in case.get("forbidden_attributions") or ():
        if str(forbidden).casefold() in folded:
            errors.append(f"forbidden_attribution:{forbidden}")

    if not case["answerable"]:
        if result.status == "answered":
            errors.append("unanswerable_answered")
        if tuple(getattr(result, "claims", ()) or ()):
            errors.append("unanswerable_emitted_claims")
        return {
            "case_id": case["case_id"],
            "category": case["category"],
            "answerable": False,
            "scorer_version": SCORER_VERSION,
            "status": result.status,
            "passed": not errors,
            "errors": errors,
        }

    if result.status != "answered":
        errors.append(f"not_answered:{result.status}")
    else:
        for val in case.get("exact_expected_values") or ():
            if not _value_present(str(val), answer_text):
                errors.append(f"missing_expected_value:{val}")
        for fact in case.get("required_facts") or ():
            if not _value_present(str(fact), answer_text):
                errors.append(f"missing_required_fact:{fact}")
        exp_doc = case.get("expected_doc")
        structured = tuple(getattr(result, "structured_results", ()) or ())
        if exp_doc and exp_doc not in cited_docs:
            # Structured results carry document_id and lineage instead of PDF citations
            lineage_docs = {
                str(getattr(ln, "document_id", ""))
                for sr in structured
                for ln in (getattr(sr, "lineage", ()) or ())
            } | {
                str(getattr(sr, "document_id", ""))
                for sr in structured
                if getattr(sr, "document_id", None)
            }
            if exp_doc not in lineage_docs:
                errors.append(f"missing_expected_source_citation:{exp_doc}")
        exp_op = case.get("expected_operation")
        if exp_op:
            matching_ops = [
                sr for sr in structured
                if getattr(sr, "status", None) == "supported"
                and getattr(sr, "operation", None) == exp_op
                and (
                    not exp_doc
                    or getattr(sr, "document_id", None) == exp_doc
                    or any(getattr(ln, "document_id", None) == exp_doc for ln in (getattr(sr, "lineage", ()) or ()))
                )
            ]
            if not matching_ops:
                errors.append(f"missing_expected_operation:{exp_op}")
            else:
                sr = matching_ops[0]
                has_version = bool(
                    (getattr(sr, "source_version", None) and getattr(sr, "published_version", None))
                    or any(
                        getattr(ln, "source_version", None) and getattr(ln, "published_version", None)
                        for ln in (getattr(sr, "lineage", ()) or ())
                    )
                )
                if not has_version:
                    errors.append("missing_versioned_lineage")
                scalar = getattr(sr, "scalar_value", None)
                exp_vals = case.get("exact_expected_values") or ()
                if scalar is not None and exp_vals:
                    if not any(_value_present(str(v), str(scalar)) for v in exp_vals):
                        errors.append(f"structured_scalar_mismatch:{scalar}")
        loc = case.get("source_locator") or {}
        if loc.get("page") is not None:
            exp_page = int(loc["page"])
            if not any(
                getattr(c, "document_id", None) == exp_doc
                and (
                    getattr(c, "page", None) == exp_page
                    or (
                        getattr(c, "page_start", None) is not None
                        and getattr(c, "page_end", None) is not None
                        and int(getattr(c, "page_start")) <= exp_page <= int(getattr(c, "page_end"))
                    )
                )
                for c in (getattr(result, "citations", ()) or ())
            ):
                errors.append(f"missing_expected_page:{exp_page}")
        if loc.get("line_start") is not None:
            exp_line = int(loc["line_start"])
            if not any(
                getattr(c, "document_id", None) == exp_doc
                and (getattr(c, "line_start", None) or 0) <= exp_line <= (getattr(c, "line_end", None) or 0)
                for c in (getattr(result, "citations", ()) or ())
            ):
                errors.append(f"missing_expected_line:{exp_line}")

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "answerable": True,
        "scorer_version": SCORER_VERSION,
        "status": result.status,
        "passed": not errors,
        "errors": errors,
        "effective_routes": result.telemetry.retrieval_telemetry.effective_routes,
    }


def validate_publication_readiness(
    manifest: dict[str, Any],
    commits: Any,
    lexical: Any,
    dataset_provider: Any,
    workspace_id: str,
    *,
    require_dense: bool = True,
) -> dict[str, Any]:
    """Abort on missing publications, missing canonical digests, missing indexes, or bad CSV row counts."""
    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for src in manifest["sources"]:
        doc_id = src["id"]
        ptr = commits.get_pointer(workspace_id, doc_id)
        if ptr is None:
            failures.append(f"missing_publication:{doc_id}")
            checks[doc_id] = {"ready": False, "reason": "missing_publication"}
            continue
        doc_info: dict[str, Any] = {
            "kind": ptr.kind,
            "source_version": ptr.source_version,
            "published_version": ptr.published_version,
            "bm25_generation": ptr.bm25_generation,
            "dense_generation": ptr.dense_generation,
        }
        if src["kind"] == "csv":
            if not ptr.dataset_id:
                failures.append(f"missing_dataset_id:{doc_id}")
                doc_info["ready"] = False
            else:
                sheet_profile, actual_cols = dataset_provider.get_schema(workspace_id, ptr.dataset_id)
                row_count = (
                    sheet_profile.record_count - (1 if sheet_profile.header_row is not None else 0)
                    if sheet_profile is not None
                    else None
                )
                doc_info["row_count"] = row_count
                doc_info["columns"] = list(actual_cols)
                exp_rows = src.get("expected_row_count")
                exp_cols = src.get("expected_columns")
                if exp_rows is not None and row_count != exp_rows:
                    failures.append(f"row_count_mismatch:{doc_id}:{row_count}!={exp_rows}")
                    doc_info["ready"] = False
                elif exp_cols is not None and list(actual_cols) != list(exp_cols):
                    failures.append(f"columns_mismatch:{doc_id}:{list(actual_cols)}!={list(exp_cols)}")
                    doc_info["ready"] = False
                else:
                    doc_info["ready"] = True
        else:
            if not ptr.canonical_digest:
                failures.append(f"missing_canonical_digest:{doc_id}")
            if src.get("require_bm25") and (
                not ptr.bm25_generation or not lexical.list_generation_records(workspace_id, doc_id, ptr.bm25_generation)
            ):
                failures.append(f"missing_bm25_generation:{doc_id}")
            if require_dense and src.get("require_dense") and not ptr.dense_generation:
                failures.append(f"missing_dense_generation:{doc_id}")
            doc_info["ready"] = not any(f.endswith(f":{doc_id}") for f in failures)
        checks[doc_id] = doc_info
    if failures:
        raise RuntimeError(f"Canary readiness gate failed: {failures}")
    return checks


def run_dry_run(manifest_path: Path, out_dir: Path | None) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    _verify_budget(Decimal(COST_ESTIMATE["total_estimated_usd_max"]), HARD_BUDGET_USD)
    report = {
        "mode": "dry_run",
        "paid_calls": 0,
        "manifest": str(manifest_path),
        "source_count": len(manifest["sources"]),
        "query_count": len(cases),
        "categories": sorted({c["category"] for c in cases}),
        "cost_estimate": COST_ESTIMATE,
        "abort_conditions": [
            "Any PersistentUsageLedger reservation exceeds $0.10 hard ceiling",
            "Any missing source hash, missing committed publication, or CSV row count mismatch",
            "Any foreign workspace citation or tombstone disclosure",
            "More than 1 Bedrock retry or more than 2 ODL attempts per document",
            "Empty workspace or all answerable cases abstaining",
            "Any unanswerable or negation control returns status=answered",
            "LAYA_ENABLED=true or PHASE3_ENABLE_SEMANTIC_VERIFIER=true detected",
        ],
        "resumable_artifacts": [
            "provider_budget.json",
            "titan_cache.sqlite",
            "commits.sqlite",
            "kmap.sqlite",
            "bm25/",
            "qdrant/",
            "canary_results.json",
        ],
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "canary_preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_execute(
    manifest_path: Path,
    sources_dir: Path,
    out_dir: Path,
    *,
    text_dir: Path = DEFAULT_CANARY_TEXT_DIR,
    documents_service: Any = None,
    skip_ingest: bool = False,
    require_dense: bool = True,
    enable_semantic_verifier: bool = False,
    diagnostic_verifier_budget: bool = False,
    hard_budget_usd: Decimal = HARD_BUDGET_USD,
    retriever_override: Any = None,
) -> dict[str, Any]:
    if os.getenv("LAYA_ENABLED", "false").lower() == "true":
        raise RuntimeError("Aborting: LAYA_ENABLED must be false for the Phase 3 live canary")
    if not enable_semantic_verifier and os.getenv("PHASE3_ENABLE_SEMANTIC_VERIFIER", "false").lower() == "true":
        raise RuntimeError("Aborting: PHASE3_ENABLE_SEMANTIC_VERIFIER must be false for initial baseline canary")
    _verify_budget(Decimal(COST_ESTIMATE["total_estimated_usd_max"]), hard_budget_usd)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    resolved_sources: list[tuple[dict[str, Any], Path, bytes]] = []
    for src in manifest["sources"]:
        path = _resolve_source_path(src, sources_dir, text_dir)
        raw = path.read_bytes()
        actual_sha = sha256(raw).hexdigest()
        if src.get("sha256") and actual_sha != src["sha256"]:
            raise ValueError(f"Source SHA-256 mismatch for {src['filename']}: {actual_sha} != {src['sha256']}")
        resolved_sources.append((src, path, raw))

    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PHASE3_STORE_DIR"] = str(out_dir)

    from api.boundary_adapters import build_phase3_retriever
    from aws.payroll import Usage
    from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
    from phase2.indexing import BM25LexicalIndexStore
    from phase2.pipeline import PublicationCommitStore
    from phase3.provider_budget import shared_provider_ledger
    from phase3.synthesis_contracts import Slice5QueryRequest
    from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
    from src.schemas.contracts.envelope import TrustedAuthContext

    ws = "ws_live_canary"
    # Validate shared durable ledger ceiling BEFORE any provider dispatch.
    ledger = shared_provider_ledger(out_dir)
    gsnap = ledger.global_snapshot()
    if gsnap is None or gsnap.limit.cost_usd <= Decimal("0") or gsnap.limit.cost_usd > hard_budget_usd:
        raise RuntimeError(f"Global provider budget limit invalid or exceeds hard ceiling ${hard_budget_usd}")

    boundary = SQLiteWorkspaceBoundaryRepository(out_dir / "boundary.sqlite")
    if boundary.get_workspace(ws) is None:
        boundary.create_workspace("Live Canary", "canary_operator", workspace_id=ws)

    # 1. Ingest all 6 sources through the authenticated production DocumentsService
    if not skip_ingest:
        svc = documents_service
        if svc is None:
            from modules.documents.documents_service import DocumentsService
            svc = DocumentsService()
        for src, path, raw in resolved_sources:
            svc._publish_to_phase3_store(
                temp_path=path,
                workspace_id=ws,
                doc_id=src["id"],
                filename=src["filename"],
                content=raw,
                incoming_version=src["sha256"],
                confidential=False,
            )

    # 2. Verify committed publications and capability readiness BEFORE querying
    commits = PublicationCommitStore(out_dir / "commits.sqlite")
    lexical = BM25LexicalIndexStore(path=out_dir / "bm25")
    provider = JsonlDatasetProvider(DatasetRegistry(out_dir / "datasets.sqlite"))
    readiness = validate_publication_readiness(
        manifest, commits, lexical, provider, ws, require_dense=require_dense,
    )

    # 3. Execute and score all 12 queries
    retriever = retriever_override or build_phase3_retriever(
        out_dir,
        boundary_repo=boundary,
        enable_live_titan=require_dense,
        enable_semantic_verifier=enable_semantic_verifier,
    )
    if diagnostic_verifier_budget and retriever_override is None and hasattr(retriever, "query_budget"):
        from aws.payroll import Usage
        # Bounded diagnostic budget: 1 embedding + up to 3 semantic verifier calls + 1 optional synthesis.
        retriever.query_budget = Usage(
            calls=5,
            input_tokens=32000,
            output_tokens=2048,
            cost_usd=Decimal("0.05"),
        )
    auth = TrustedAuthContext(principal_id="canary_operator", authorized_workspace_id=ws, access_policy_version="1")
    authorized_ids = {s["id"] for s in manifest["sources"]}
    results = []
    answerable_answered = 0
    answerable_total = 0
    for case in manifest["cases"]:
        res = retriever.execute(auth, Slice5QueryRequest(query=case["query"], route="adaptive"), query_id=uuid4().hex)
        scored = score_canary_case(case, res, authorized_ids)
        if case["answerable"]:
            answerable_total += 1
            if res.status == "answered":
                answerable_answered += 1
        results.append(scored)

    failure_reasons: list[str] = []
    if answerable_total > 0 and answerable_answered == 0:
        failure_reasons.append("all_answerable_abstained")
    if any(not r["passed"] for r in results):
        failure_reasons.append("case_scoring_failures")

    report = {
        "mode": "execute",
        "manifest": str(manifest_path),
        "workspace_id": ws,
        "readiness": readiness,
        "answerable_total": answerable_total,
        "answerable_answered": answerable_answered,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_count": len(results),
        "qualification_passed": not failure_reasons,
        "failure_reasons": failure_reasons,
        "results": results,
    }
    (out_dir / "canary_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    commits.close()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--sources-dir", type=Path, default=Path("/home/swyra/kre-pre-phase3-qual-ccea806/sources"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-paid-approval", action="store_true")
    parser.add_argument("--semantic-mode", choices=("off", "on"), default="off")
    parser.add_argument("--diagnostic-verifier-budget", action="store_true")
    parser.add_argument("--skip-ingest", action="store_true")
    args = parser.parse_args()
    if args.execute:
        if not args.confirm_paid_approval:
            print("Refusing paid execution without --confirm-paid-approval", file=sys.stderr)
            return 2
        if args.out_dir is None:
            print("--out-dir is required for --execute", file=sys.stderr)
            return 2
        report = run_execute(
            args.manifest,
            args.sources_dir,
            args.out_dir,
            skip_ingest=args.skip_ingest,
            enable_semantic_verifier=args.semantic_mode == "on",
            diagnostic_verifier_budget=args.diagnostic_verifier_budget,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["qualification_passed"] else 1
    report = run_dry_run(args.manifest, args.out_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
