import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_scorer_replays_saved_indexes_without_historical_reports(tmp_path):
    saved = Path.home() / "kre-pre-phase3-qual-ccea806"
    if not (saved / "store/query_vectors.json").is_file():
        pytest.skip("Saved pre-Phase 3 qualification archive is unavailable")
    for name in ("benchmark_cases.json", "store", "artifacts"):
        (tmp_path / name).symlink_to(saved / name, target_is_directory=name != "benchmark_cases.json")
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, str(root / "backend/scripts/qualify_pre_phase3_evidence.py"), "--qual-dir", str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(root / "backend/src")}, capture_output=True, text=True, check=True,
    )
    replay = json.loads(result.stdout)
    assert len(replay["per_case"]) == 64
    history = json.loads((saved / "reports/11_benchmark_64_results_v2.json").read_bytes())
    for key in ("pdf_only_40", "index_eligible_54", "csv_schema_6", "all_60_answerable"):
        assert replay[key] == history[key]
    comparable = [{k: v for k, v in row.items() if k not in {"unanswerable", "structured_exact"}}
                  for row in replay["per_case"] if not row["unanswerable"]]
    assert comparable == history["per_case"]
    assert replay["structured_exact"]["matched"] == 6
    assert not (tmp_path / "reports").exists()
