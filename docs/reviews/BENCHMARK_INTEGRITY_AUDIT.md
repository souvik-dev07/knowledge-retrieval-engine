# Benchmark Integrity Audit

This audit verifies that all production retrieval and grounding paths remain isolated from benchmark ground truth.

## Anti Overfitting Controls Verified
1. **Zero oracle injection**: Production modules (`documents_service.py`, `boundary_adapters.py`, `planner.py`, `support.py`, `slice3_retrieval.py`) contain zero hardcoded document IDs, benchmark case IDs, expected answers, or benchmark filenames.
2. **Saved vector key binding**: `SavedVectorQueryEmbedder` resolves query vectors strictly by verified normalized query text and `TITAN_V2_MODEL_ID`, never by case ID.
3. **Opaque query identifiers**: Qualification runs assign fresh UUID query IDs and preserve strict workspace and publication isolation (`foreign_hits = 0`, `incorrect_asserted_answers = 0`, `false_positives = 0`, `abstention_accuracy = 1.0`).
4. **Blind corpus recovered and SHA-256 verified**: All 4 files in `/home/swyra/kre-blind-sources` (`epa_radon.pdf`, `epa_guides.pdf`, `penguins.csv`, `status_codes.csv`) match the frozen manifest SHA-256 hashes.
5. **Final holdout untouched**: No holdout files were read or evaluated during development or tuning.
