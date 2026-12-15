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


def test_scorer_rejects_missing_canonical_files_even_when_other_pdfs_exist(tmp_path):
    from scripts.qualify_pre_phase3_evidence import build_canonical_locator_map

    (tmp_path / "missing").mkdir()
    with pytest.raises(FileNotFoundError, match="missing.*chunked.json"):
        build_canonical_locator_map(tmp_path, {"missing": ("missing", "s1", "p1")})


def test_scorer_rejects_manifest_span_past_the_canonical_anchor(tmp_path):
    from hashlib import sha256
    from scripts.qualify_pre_phase3_evidence import build_canonical_locator_map

    saved = Path.home() / "kre-pre-phase3-qual-ccea806/artifacts/pdfs/unseen_mistral_7b"
    if not (saved / "chunked.json").is_file():
        pytest.skip("Saved PDF qualification archive is unavailable")
    directory = tmp_path / saved.name
    directory.mkdir()
    canonical = (saved / "chunked.json").read_bytes()
    (directory / "chunked.json").write_bytes(canonical)
    manifest = json.loads((saved / "embedding_inputs.json").read_bytes())
    item = next(item for item in manifest["inputs"] if item["status"] == "eligible" and item["type"] == "narrative")
    item["source"]["spans"][0]["end"] += 1_000_000
    assert manifest["canonical_artifact"]["sha256"] == sha256(canonical).hexdigest()
    (directory / "embedding_inputs.json").write_text(json.dumps(manifest))
    identity = manifest["document"]
    with pytest.raises(ValueError, match="Invalid canonical input span"):
        build_canonical_locator_map(tmp_path, {saved.name: (
            identity["document_id"], identity["source_version"], identity["published_version"],
        )})
