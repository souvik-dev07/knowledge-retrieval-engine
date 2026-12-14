"""Restart and competing-worker controls for the repair budget."""

import os
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from aws.payroll import BudgetExceeded, Scope, Usage
from phase2.embedding.persistence import PersistentUsageLedger


_LIMIT = Usage(calls=2, input_tokens=20, output_tokens=10, cost_usd=Decimal("1"), image_requests=2)
_ATTEMPT = Usage(calls=1, input_tokens=10, output_tokens=5, image_requests=1)


@pytest.mark.parametrize("component", ["calls", "input_tokens", "output_tokens", "image_requests", "cost_usd"])
def test_crash_reservation_blocks_fresh_job_across_all_limits(tmp_path, component):
    state = tmp_path / "usage.json"
    amount = replace(_ATTEMPT, **{component: getattr(_LIMIT, component)})
    script = '''
import os
from decimal import Decimal
from pathlib import Path
from sys import argv
from aws.payroll import Scope, Usage
from phase2.embedding.persistence import PersistentUsageLedger
ledger = PersistentUsageLedger(Path(argv[1]))
limit = eval(argv[2])
scope = Scope("workspace", "initial")
ledger.configure_global(limit)
ledger.configure(scope, limit)
ledger._reserve(scope, eval(argv[3]))
os._exit(0)
'''
    subprocess.run([sys.executable, "-c", script, str(state), repr(_LIMIT), repr(amount)], check=True,
                   env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")})
    recovered = PersistentUsageLedger(state)
    scope = Scope("workspace", "after-restart")
    recovered.configure_global(_LIMIT)
    recovered.configure(scope, _LIMIT)
    assert recovered.global_snapshot().uncertain == amount
    with pytest.raises(BudgetExceeded):
        recovered._reserve(scope, replace(_ATTEMPT, cost_usd=Decimal(".01")))


def test_competing_ledgers_cannot_overwrite_reservations_or_settlements(tmp_path):
    state = tmp_path / "usage.json"
    first, second, third = (PersistentUsageLedger(state) for _ in range(3))
    a, b = Scope("workspace", "a"), Scope("workspace", "b")
    first.configure_global(_LIMIT)
    first.configure(a, _LIMIT)
    ticket = first._reserve(a, _ATTEMPT)
    second.configure_global(_LIMIT)
    second.configure(b, _LIMIT)
    second_ticket = second._reserve(b, _ATTEMPT)
    with pytest.raises(BudgetExceeded):
        first._reserve(a, _ATTEMPT)
    first._settle(a, ticket, _ATTEMPT)
    second._settle(b, second_ticket, None)
    snapshot = third.global_snapshot()
    assert snapshot.confirmed == snapshot.uncertain == _ATTEMPT
    assert snapshot.reserved == Usage()


def test_pdf_repair_shares_journal_across_new_jobs(tmp_path):
    from aws.bedrock import BedrockClient
    from phase1.repair.service import PDFRepair
    from tests.phase_one.test_pdf_repair import _ASSET_URL, _IMAGE_LINE, _extraction, _response
    from tests.phase_one.test_phase1_comprehensive import _make_pdf_from_quadrant_image

    pdf = _make_pdf_from_quadrant_image(tmp_path / "figure.pdf")
    extraction = _extraction(_IMAGE_LINE, elements=[
        {"id": "figure", "type": "image", "source": _ASSET_URL, "page number": 1,
         "bounding box": [10, 10, 90, 90]},
    ])
    state = tmp_path / "usage.json"
    limit = Usage(calls=1, input_tokens=20_000, output_tokens=1_000, cost_usd=Decimal("1"), image_requests=1)
    attempts = []

    class Runtime:
        def converse(self, **_):
            # Inspect the journal from a second instance while the call is in flight.
            reserved = PersistentUsageLedger(state).global_snapshot().uncertain
            assert reserved.calls == reserved.image_requests == 1
            assert reserved.input_tokens > 0 and reserved.output_tokens > 0
            attempts.append(reserved)
            return _response("Four coloured panels.")

    first, second = [
        PDFRepair(lambda: BedrockClient(Runtime())).repair(
            extraction, source_pdf=pdf, budget=limit, budget_state_path=state, stubbed=True,
        )
        for _ in range(2)
    ]
    assert first.telemetry.job_id != second.telemetry.job_id
    assert first.telemetry.calls_attempted == 1 and second.telemetry.calls_attempted == 0
    assert second.telemetry.pages_rendered == 0
    assert len(attempts) == 1
    assert PersistentUsageLedger(state).global_snapshot().confirmed.input_tokens == 15
