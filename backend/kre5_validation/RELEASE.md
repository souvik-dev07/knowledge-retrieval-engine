# Rebuild migration lock — 2027-01-02

The five-phase engine lives in backend/src/kre_core/phase1 through phase5. The
core's 87 Python files match the SHA-256 manifest recorded at the completed
bounded-ranking live run. The old serving contracts are bridged by
backend/src/api/kre5_adapter.py and kre5_service.py.

The rebuild branch now selects KRE5 by default. No automatic fallback is allowed.
Legacy source modules remain as compatibility dependencies and explicit rollback
(KRE_ENGINE_MODE=legacy); they are not the default query/ingest execution path.
This is a repository migration, not production deployment. The existing
production identity/store guard remains fail-closed; the local compatibility API
is deterministic-first, and the bounded live runner explicitly enables the
qualified Bedrock adapters. Production authentication and deployment remain
unqualified.

Last measured frozen run: 50/60 strict grounded, 57/60 gold delivered, 35/36 all
annotated PDF/slide positions reached, 33/36 delivered. All 10 non-grounded
queries reached their measurable target locations; that is not 60/60 grounded.
76 confirmed Nova Lite calls; zero fresh Titan calls; conservative $0.02988096.
Retrieval shortlist capped at 20 and model evidence capped at 10.

The public evidence directory contains case-level redacted receipts, frozen
scoring and independent routing reports, source audit, and hashes of exact raw
artifacts. The complete raw evidence, PDF parser receipts, tenant-workspace
indexes, and vector files are retained in the local validation vault; not
published to the public repository. The existing original corpus is tracked at
repository data/. Exact local input copies can differ in newline bytes and must
match benchmark manifest SHA-256 before replay. The local vault is necessary for
the fixture-dependent suite and provider-free receipt replay.

Validation command from backend (with fixture vault present):
KRE_AUTH_MODE=test ENVIRONMENT=test KRE_ENGINE_MODE=kre5 PYTHONPATH=.:src python -m unittest discover -s kre5_validation/tests -p 'test_*.py'

The random post-push qualification script samples uniformly without replacement
from the 120 question IDs not used in the prior frozen 60, seals question-only
and ground-truth files, and creates a new durable local workspace. It checks the
same source byte hashes; re-associates only matching authentic contextual vector
inputs under the new workspace; uses the guarded runner for new query embeddings
and Nova. No new PDF parsing calls are implied by cached receipt replay.

### Post-push independent random 60

See [new workspace live evidence](release_evidence/20270102-random60-new-workspace/live_scored_report.json) and the [routing-only report](release_evidence/20270102-random60-new-workspace/routing_independent_report.json). The independent sample scored 32/60 grounded (41/60 grounded-or-correct-measurable-location) rather than the earlier fixed sample's 50/60. Production qualification is not achieved. Exact code and raw evidence remain locked; this commit only records the result.
