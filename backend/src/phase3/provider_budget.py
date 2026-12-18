"""Shared durable provider budget and ledger coordination across Phase 1-3."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from aws.payroll import Usage, UsageLedger
from phase2.embedding.persistence import PersistentUsageLedger

DEFAULT_GLOBAL_QUALIFICATION_BUDGET = Usage(
    calls=500,
    input_tokens=500_000,
    output_tokens=100_000,
    cost_usd=Decimal("0.10"),
    image_requests=50,
)


def shared_provider_ledger(
    store_root: Path | None,
    *,
    global_budget: Usage = DEFAULT_GLOBAL_QUALIFICATION_BUDGET,
) -> UsageLedger:
    """Return a durable PersistentUsageLedger enforcing the shared global ceiling."""
    if store_root is None:
        ledger = UsageLedger()
        ledger.configure_global(global_budget)
        return ledger
    state_path = Path(store_root) / "provider_budget.json"
    ledger = PersistentUsageLedger(state_path)
    if ledger.global_snapshot() is None:
        ledger.configure_global(global_budget)
    return ledger
