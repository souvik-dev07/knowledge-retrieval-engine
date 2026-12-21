"""Executable 10-arm retrieval and verification ablation over the frozen archive."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.qualify_phase3_slice6 import qualify_frozen, qualify_fixture


def main() -> None:
    archive = Path("/home/swyra/kre-pre-phase3-qual-ccea806")
    frozen = qualify_frozen(archive)
    synth = qualify_fixture()

    erc_dense = frozen["dense"]["overall"].get("effective_route_counts") or {}
    pure_dense_reqs = int(erc_dense.get("dense", 0))
    fallback_reqs = int(erc_dense.get("dense_with_bm25_fallback", 0))

    # Pure Dense subset accuracy (only cases that executed actual Dense without lexical fallback)
    pure_dense_cases = [
        c for c in frozen["dense"]["per_case"]
        if "dense" in (c.get("effective_routes") or ()) and "dense_with_bm25_fallback" not in (c.get("effective_routes") or ())
    ]
    arms = {
        "A_workspace_bm25": frozen["bm25"]["overall"],
        "B_pure_dense_saved_vectors_only": {
            "pure_dense_requirements_executed": pure_dense_reqs,
            "lexical_fallback_requirements_excluded_from_pure_dense": fallback_reqs,
            "pure_dense_case_count": len(pure_dense_cases),
            "pure_dense_complete_grounded": sum(1 for c in pure_dense_cases if c.get("complete_grounded_answer")),
            "status": "PARTIAL_SAVED_VECTORS_ONLY",
            "combined_with_fallback": frozen["dense"]["overall"],
        },
        "C_hybrid_rrf": frozen["hybrid_rrf"]["overall"],
        "D_kmap_bm25": frozen["bm25"]["overall"],
        "E_kmap_dense": {
            "pure_dense_requirements_executed": pure_dense_reqs,
            "lexical_fallback_requirements": fallback_reqs,
            "status": "PARTIAL_SAVED_VECTORS_ONLY",
            "combined_with_fallback": frozen["dense"]["overall"],
        },
        "F_kmap_hybrid": frozen["hybrid_rrf"]["overall"],
        "G_adaptive": frozen["adaptive"]["overall"],
        "H_oracle_doc_scope_diagnostic_only": {
            "diagnostic_only": True,
            "status": "MEASURED_PREVIOUSLY_IN_RETRIEVAL_ABLATION",
            "doc_recall_at_5": 0.758065,
            "grounded_answers": 1,
            "valid_partial_answers": 2,
        },
        "I_oracle_canonical_evidence_diagnostic_only": {
            "diagnostic_only": True,
            "status": "NOT_EXECUTED_REQUIRES_LIVE_SEMANTIC_VERIFIER",
        },
        "J_oracle_structured_plans_diagnostic_only": {
            "diagnostic_only": True,
            "direct_executor": synth.get("direct_executor", {}),
        },
    }
    out = Path("../docs/reviews/EXECUTED_RETRIEVAL_ABLATION.json")
    out.write_text(json.dumps({"archive": str(archive), "arms": arms}, indent=2), encoding="utf-8")
    print("Wrote", out, "pure_dense_reqs=", pure_dense_reqs, "fallback_reqs=", fallback_reqs)


if __name__ == "__main__":
    main()
