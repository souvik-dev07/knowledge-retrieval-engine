"""Durable provider reservations shared by extraction repair and embedding."""

from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
import fcntl
import json
import os

from aws.payroll import Scope, Usage, UsageLedger, _Account


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically using a same-directory temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(serialized)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _usage_to_dict(u: Usage) -> dict[str, Any]:
    return {
        "calls": u.calls,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cost_usd": str(u.cost_usd),
        "image_requests": u.image_requests,
    }


def _dict_to_usage(raw: dict[str, Any]) -> Usage:
    return Usage(
        calls=int(raw.get("calls", 0)),
        input_tokens=int(raw.get("input_tokens", 0)),
        output_tokens=int(raw.get("output_tokens", 0)),
        cost_usd=Decimal(str(raw.get("cost_usd", "0"))),
        image_requests=int(raw.get("image_requests", 0)),
    )


def _account_to_dict(acc: _Account) -> dict[str, Any]:
    return {
        "limit": _usage_to_dict(acc.limit),
        "confirmed": _usage_to_dict(acc.confirmed),
        "uncertain": _usage_to_dict(acc.uncertain),
        "pending": {tid: _usage_to_dict(u) for tid, u in acc.pending.items()},
        "blocked": acc.blocked,
        **({"parent": [acc.parent.workspace_id, acc.parent.job_id]} if acc.parent is not None else {}),
    }


def _dict_to_account(raw: dict[str, Any]) -> _Account:
    acc = _Account(_dict_to_usage(raw["limit"]), Scope(*raw["parent"]) if "parent" in raw else None)
    acc.confirmed = _dict_to_usage(raw.get("confirmed", {}))
    acc.uncertain = _dict_to_usage(raw.get("uncertain", {}))
    acc.pending = {ticket: _dict_to_usage(usage) for ticket, usage in raw.get("pending", {}).items()}
    acc.blocked = bool(raw.get("blocked", False))
    return acc


class PersistentUsageLedger(UsageLedger):
    """Serialize budget updates across workers and retain interrupted reservations."""

    def __init__(self, state_path: Path) -> None:
        super().__init__()
        self._state_path = state_path.resolve()
        self._lock_path = self._state_path.with_name(f"{self._state_path.name}.lock")
        self._owned_tickets: set[str] = set()

    @contextmanager
    def _transaction(self):
        with self._lock:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock_path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    self._load()
                    yield
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def _load(self) -> None:
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self._global = None
            self._accounts = {}
            return
        if raw["schema_version"] != "1.0":
            raise ValueError("Unsupported provider budget journal schema")
        self._global = _dict_to_account(raw["global"]) if raw["global"] is not None else None
        self._accounts = {
            Scope(item["workspace_id"], item["job_id"]): _dict_to_account(item["account"])
            for item in raw["accounts"]
        }

    def _save(self) -> None:
        atomic_write_json(self._state_path, {
            "schema_version": "1.0",
            "global": _account_to_dict(self._global) if self._global is not None else None,
            "accounts": [
                {"workspace_id": scope.workspace_id, "job_id": scope.job_id, "account": _account_to_dict(account)}
                for scope, account in self._accounts.items()
            ],
        })

    def _snapshot(self, account):
        # Tickets dispatched by another instance remain recoverable by their
        # owner. This instance conservatively reports and charges them as uncertain.
        snapshot = account.snapshot()
        uncertain = sum((usage for ticket, usage in account.pending.items() if ticket not in self._owned_tickets), Usage())
        reserved = sum((usage for ticket, usage in account.pending.items() if ticket in self._owned_tickets), Usage())
        return replace(snapshot, uncertain=snapshot.uncertain + uncertain, reserved=reserved)

    def snapshot(self, scope: Scope):
        with self._transaction():
            return self._snapshot(self._accounts[scope])

    def global_snapshot(self):
        with self._transaction():
            return self._snapshot(self._global) if self._global is not None else None

    def configure(self, scope: Scope, limit: Usage, *, parent: Scope | None = None) -> None:
        with self._transaction():
            super().configure(scope, limit, parent=parent)
            self._save()

    def configure_global(self, limit: Usage) -> None:
        with self._transaction():
            super().configure_global(limit)
            self._save()

    def _check_call_capacity(self, scope: Scope) -> None:
        with self._transaction():
            super()._check_call_capacity(scope)

    def _reserve(self, scope: Scope, amount: Usage) -> str:
        with self._transaction():
            ticket = super()._reserve(scope, amount)
            self._save()
            self._owned_tickets.add(ticket)
            return ticket

    def _settle(self, scope: Scope, ticket: str, actual: Usage | None) -> None:
        with self._transaction():
            super()._settle(scope, ticket, actual)
            self._save()
            self._owned_tickets.discard(ticket)
