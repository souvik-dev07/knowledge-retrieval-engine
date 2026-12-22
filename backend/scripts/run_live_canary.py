"""Executable 12-query Phase 3 live baseline canary runner.

Defaults to --dry-run (zero paid calls). Live execution requires --execute
AND --confirm-paid-approval. Optional semantic verification, KMap LLM planning,
and LAYA remain disabled for the initial baseline.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "docs/reviews/fixtures/2026-12-22-phase3-live-canary.json"
HARD_BUDGET_USD = Decimal("0.10")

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
    if total_usd > ceiling_usd:
        raise RuntimeError(f"Canary cost estimate ${total_usd} exceeds hard ceiling ${ceiling_usd}")


def run_dry_run(manifest_path: Path, out_dir: Path | None) -> dict:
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
            "Any foreign workspace citation or tombstone disclosure",
            "More than 1 Bedrock retry or more than 2 ODL attempts per document",
            "Any unanswerable or negation control returns status=answered",
            "LAYA_ENABLED=true detected in environment",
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


def run_execute(manifest_path: Path, sources_dir: Path, out_dir: Path) -> dict:
    if os.getenv("LAYA_ENABLED", "false").lower() == "true":
        raise RuntimeError("Aborting: LAYA_ENABLED must be false for the Phase 3 live baseline canary")
    if os.getenv("PHASE3_ENABLE_SEMANTIC_VERIFIER", "false").lower() == "true":
        raise RuntimeError("Aborting: PHASE3_ENABLE_SEMANTIC_VERIFIER must be false for initial baseline canary")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing = [s["filename"] for s in manifest["sources"] if not (sources_dir / s["filename"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing canary source files in {sources_dir}: {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    from api.boundary_adapters import build_phase3_retriever
    from phase3.synthesis_contracts import Slice5QueryRequest
    from src.db.workspace_boundary_repo import SQLiteWorkspaceBoundaryRepository
    from src.schemas.contracts.envelope import TrustedAuthContext

    # Resumable execution expects pre-configured AWS credentials and PHASE3_USE_ODL=true.
    boundary = SQLiteWorkspaceBoundaryRepository(out_dir / "boundary.sqlite")
    ws = "ws_live_canary"
    if boundary.get_workspace(ws) is None:
        boundary.create_workspace("Live Canary", "canary_operator", workspace_id=ws)
    retriever = build_phase3_retriever(
        out_dir,
        boundary_repo=boundary,
        enable_live_titan=True,
        enable_semantic_verifier=False,
    )
    auth = TrustedAuthContext(principal_id="canary_operator", authorized_workspace_id=ws, access_policy_version="1")
    results = []
    for case in manifest["cases"]:
        res = retriever.execute(auth, Slice5QueryRequest(query=case["query"], route="adaptive"), query_id=uuid4().hex)
        if not case["answerable"] and res.status == "answered":
            raise RuntimeError(f"Abort condition triggered: unanswerable control {case['case_id']} returned answered")
        results.append({
            "case_id": case["case_id"],
            "category": case["category"],
            "status": res.status,
            "reason": res.reason,
            "citations": len(res.citations),
            "effective_routes": res.telemetry.retrieval_telemetry.effective_routes,
        })
    report = {"mode": "execute", "manifest": str(manifest_path), "results": results}
    (out_dir / "canary_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--sources-dir", type=Path, default=Path("/home/swyra/kre-pre-phase3-qual-ccea806/sources"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-paid-approval", action="store_true")
    args = parser.parse_args()
    if args.execute:
        if not args.confirm_paid_approval:
            print("Refusing paid execution without --confirm-paid-approval", file=sys.stderr)
            return 2
        if args.out_dir is None:
            print("--out-dir is required for --execute", file=sys.stderr)
            return 2
        report = run_execute(args.manifest, args.sources_dir, args.out_dir)
    else:
        report = run_dry_run(args.manifest, args.out_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
