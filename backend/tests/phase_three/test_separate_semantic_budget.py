"""Independent provider ledgers must retain aggregate spend across query scopes."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from threading import Lock

from aws.payroll import BudgetExceeded, Scope, Usage, UsageLedger
from aws.payroll_persistence import PersistentUsageLedger
from phase3.semantic_verifier import BoundedSemanticVerifier
from phase3.slice5_retrieval import Slice5Retriever
from phase3.synthesis_contracts import Slice5QueryRequest
from test_slice2_retrieval import _auth, _publish_pdf, _setup_env


PER_QUERY = Usage(calls=1, input_tokens=5000, output_tokens=256, cost_usd=Decimal("0.01"))
GLOBAL = Usage(calls=3, input_tokens=15000, output_tokens=1000, cost_usd=Decimal("0.02"))
REQUEST = Slice5QueryRequest(query="When did the industrial kiln begin operation?", route="bm25",
                             allow_synthesis=False)


class FakeSemantic:
    def __init__(self):
        self.calls = 0
        self.raise_first = False
        self.lock = Lock()

    def verify(self, **kwargs):
        with self.lock:
            self.calls += 1
            first = self.calls == 1
        if first and self.raise_first:
            raise RuntimeError("uncertain provider result")
        return {"verdict": "insufficient", "input_tokens": 200, "output_tokens": 20}


def environment(tmp_path: Path):
    pipeline, commits, kmap, lexical, boundary, _ = _setup_env(tmp_path)
    source = "The industrial kiln processes ceramic tiles."
    _publish_pdf(pipeline, tmp_path / "docs", workspace_id="ws_1", doc_id="kiln", filename="kiln.pdf",
                 md=source, blocks=[{"type": "paragraph", "id": "b", "page": 1,
                                     "content": source, "status": "evidence"}])
    return commits, kmap, lexical, boundary


def build(env, fake, engine_ledger, sem_ledger, sem_limit=PER_QUERY):
    return Slice5Retriever(*env, ledger=engine_ledger, query_budget=PER_QUERY,
                           semantic_verifier=BoundedSemanticVerifier(fake, ledger=sem_ledger),
                           separate_semantic_query_budget=sem_limit)


def reason(result):
    return next(iter(result.telemetry.semantic_decisions.values()))["reason"]


def test_separate_semantic_ledger_query_ids_and_global_uncertainty_survive_reopen(tmp_path):
    env = environment(tmp_path)
    engine = UsageLedger()
    engine.configure_global(GLOBAL)
    path = tmp_path / "semantic.json"
    sem = PersistentUsageLedger(path)
    sem.configure_global(GLOBAL)

    # An already exhausted historical standalone account must neither block
    # independent new queries nor be erased from the same global ledger.
    legacy = Scope("ws_1", "semantic_verifier")
    sem.configure(legacy, PER_QUERY)
    old = Usage(calls=1, input_tokens=120, output_tokens=10, cost_usd=Decimal("0.00001"))
    sem._settle(legacy, sem._reserve(legacy, old), old)

    fake = FakeSemantic()
    fake.raise_first = True
    retriever = build(env, fake, engine, sem)
    first = retriever.execute(_auth("ws_1"), REQUEST, query_id="first")
    assert reason(first) == "provider_error_uncertain" and fake.calls == 1
    first_scope = Scope("ws_1", "phase3_query:first")
    uncertain = sem.snapshot(first_scope).uncertain
    assert uncertain.calls == 1 and sem.global_snapshot().uncertain == uncertain
    assert sem.global_snapshot().confirmed == old
    assert reason(retriever.execute(_auth("ws_1"), REQUEST, query_id="first")) == "budget_denied"
    assert fake.calls == 1

    reopened = PersistentUsageLedger(path)
    rebuilt = build(env, fake, engine, reopened)
    second = rebuilt.execute(_auth("ws_1"), REQUEST, query_id="second")
    assert reason(second) == "provider_verdict" and fake.calls == 2
    assert reopened.snapshot(first_scope).uncertain == uncertain
    assert reopened.snapshot(legacy).confirmed == old
    aggregate = reopened.global_snapshot()
    assert aggregate.confirmed.calls == 2 and aggregate.uncertain.calls == 1
    assert reason(rebuilt.execute(_auth("ws_1"), REQUEST, query_id="third")) == "budget_denied"
    assert fake.calls == 2 and reopened.global_snapshot() == aggregate
    assert engine.global_snapshot().confirmed.calls == 0


def test_separate_ledgers_without_explicit_limits_fail_closed_and_repeated_scope_cannot_change(tmp_path):
    env = environment(tmp_path)
    fake = FakeSemantic()
    engine, sem = UsageLedger(), UsageLedger()
    engine.configure_global(GLOBAL)
    no_cap = build(env, fake, engine, sem)
    result = no_cap.execute(_auth("ws_1"), REQUEST, query_id="no-cap")
    assert reason(result) == "separate_provider_global_budget_required" and fake.calls == 0
    sem.configure_global(GLOBAL)
    no_query_cap = build(env, fake, engine, sem, sem_limit=None)
    assert reason(no_query_cap.execute(_auth("ws_1"), REQUEST, query_id="no-query-cap")) == "separate_semantic_query_budget_required"
    assert fake.calls == 0
    ret = build(env, fake, engine, sem)
    assert reason(ret.execute(_auth("ws_1"), REQUEST, query_id="bounded")) == "provider_verdict"
    assert fake.calls == 1
    wider = Usage(calls=2, input_tokens=6000, output_tokens=256, cost_usd=Decimal("0.01"))
    conflict = build(env, fake, engine, sem, wider)
    assert reason(conflict.execute(_auth("ws_1"), REQUEST, query_id="bounded")) == "semantic_query_budget_conflict"
    assert fake.calls == 1 and sem.global_snapshot().confirmed.calls == 1


def test_separate_semantic_query_parents_keep_atomic_persistent_global_reserves(tmp_path):
    env = environment(tmp_path)
    path = tmp_path / "concurrent-semantic.json"
    engine = UsageLedger()
    engine.configure_global(GLOBAL)
    sem = PersistentUsageLedger(path)
    sem.configure_global(PER_QUERY)
    fake = FakeSemantic()
    ret = build(env, fake, engine, sem)
    scopes = [Scope("ws_1", f"phase3_query:concurrent-{i}") for i in range(2)]
    for scope in scopes:
        assert ret._semantic_parent_scope(scope) == (scope, None)

    # Independent ledger instances competing against one durable global limit.
    def reserve(scope):
        instance = PersistentUsageLedger(path)
        try:
            ticket = instance._reserve(scope, PER_QUERY)
        except BudgetExceeded:
            return False
        instance._settle(scope, ticket, None)
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(reserve, scopes)) == [False, True]
    snapshot = PersistentUsageLedger(path).global_snapshot()
    assert snapshot.uncertain == PER_QUERY and snapshot.confirmed == Usage()
