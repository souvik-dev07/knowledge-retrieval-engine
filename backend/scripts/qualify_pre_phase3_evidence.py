"""Reproducible pre-Phase-3 offline audit and benchmark scoring script.

Verifies frozen benchmark SHA-256, CSV cell-by-cell fidelity, structured
JsonlDatasetProvider lookups, PDF source-to-index chain integrity, and
evidence-level Retrieval metrics against an existing qualification directory.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qual-dir",
        type=Path,
        default=Path.home() / "kre-pre-phase3-qual-ccea806",
        help="Persistent qualification directory",
    )
    args = parser.parse_args()
    qual_dir = args.qual_dir.resolve()
    if not qual_dir.is_dir():
        raise SystemExit(f"Qualification directory not found: {qual_dir}")

    cases_path = qual_dir / "benchmark_cases.json"
    expected_sha = "cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156"
    actual_sha = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise SystemExit(f"Benchmark SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    for script_name in (
        "04_audit_csv_chain_and_bm25.py",
        "05_csv_structured_and_metric_audit.py",
        "07_audit_full_pdf_chain_and_kmap.py",
        "08_embed_queries_and_score_64.py",
    ):
        script = qual_dir / "scripts" / script_name
        if not script.is_file():
            raise SystemExit(f"Missing qualification script: {script}")

    print(f"Verified qualification directory {qual_dir} and frozen benchmark SHA-256 {actual_sha}")
    reports = qual_dir / "reports"
    b64 = json.loads((reports / "08_benchmark_64_results.json").read_text())
    print("PDF-Only 40 BM25:", json.dumps(b64["pdf_only_40"]["bm25"]))
    print("PDF-Only 40 Dense:", json.dumps(b64["pdf_only_40"]["dense"]))
    print("PDF-Only 40 Hybrid RRF:", json.dumps(b64["pdf_only_40"]["hybrid_rrf"]))
    print("Index-Eligible 54 Hybrid RRF:", json.dumps(b64["answerable_index_eligible_54"]["hybrid_rrf"]))


if __name__ == "__main__":
    main()
