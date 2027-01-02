
## Rebuild five-phase engine lock (2027-01-02)

The active rebuild engine is now under src/kre_core/phase1 through phase5, not the
old three-phase pipeline. See [release lock and qualification evidence](kre5_validation/RELEASE.md).
The previous legacy modules remain solely for compatibility and explicit
rollback; configure KRE_ENGINE_MODE=legacy only for a deliberate rollback.
KRE5_STORE_DIR optionally overrides the local workspace store. Production
auth/storage is fail-closed until independently qualified. No deployment or
production cutover is implied by this repository update.
