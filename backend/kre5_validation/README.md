# Five-phase KRE qualification

See [RELEASE.md](RELEASE.md) for the active rebuild migration, [MIGRATION_REPORT.md](MIGRATION_REPORT.md) for repair history and limitations, and [release evidence](release_evidence/20270102-bounded-rank/) for frozen metrics, per-case answers, sanitized source locations, and SHA-256 locks. REFACTOR.md is the historical design reference; RELEASE.md describes the actual current implementation.

Raw local evidence/fixture vault: data/, src/output/, fixtures/, and live_replay_*/. These are intentionally ignored on the public repository. The release lock records exact raw artifact hashes. The isolated validation runner requires these artifacts for a full cached replay; it will fail rather than synthesize missing source inputs or vectors. Fixture-dependent tests require the same local vault.

Post-push random-workspace qualification is documented in RELEASE.md. The sample script freezes disjoint question and answer-key files before indexing/query execution. The query runner never reads the gold answer key, and the independent scorer only starts after the full run has settled.
