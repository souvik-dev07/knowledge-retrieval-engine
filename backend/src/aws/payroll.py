"""Process-local shared LLM budget. All monetary values are USD Decimal."""
from dataclasses import dataclass
from decimal import Decimal
from threading import RLock
from typing import Protocol
from uuid import uuid4


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: Decimal = Decimal(0)
    image_requests: int = 0

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in
               (self.calls, self.input_tokens, self.output_tokens, self.image_requests)):
            raise ValueError('Token, call, and image counts must be nonnegative integers')
        if not isinstance(self.cost_usd, Decimal) or not self.cost_usd.is_finite() or self.cost_usd < 0:
            raise ValueError('Cost must be a finite nonnegative Decimal')

    def __add__(self, other):
        return Usage(
            self.calls + other.calls,
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost_usd + other.cost_usd,
            self.image_requests + other.image_requests,
        )

    def fits(self, limit):
        return (
            self.calls <= limit.calls
            and self.input_tokens <= limit.input_tokens
            and self.output_tokens <= limit.output_tokens
            and self.cost_usd <= limit.cost_usd
            and (limit.image_requests == 0 or self.image_requests <= limit.image_requests)
        )


@dataclass(frozen=True)
class Pricing:
    input_per_million: Decimal
    output_per_million: Decimal

    def __post_init__(self):
        for price in (self.input_per_million, self.output_per_million):
            if not isinstance(price, Decimal) or not price.is_finite() or price < 0:
                raise ValueError('Supply actual nonnegative Decimal prices')

    def usage(self, input_tokens, output_tokens, image_requests: int = 0):
        return Usage(
            1,
            input_tokens,
            output_tokens,
            (input_tokens * self.input_per_million + output_tokens * self.output_per_million)
            / Decimal(1_000_000),
            image_requests=image_requests,
        )


@dataclass(frozen=True)
class ModelReply:
    text: str
    input_tokens: int
    output_tokens: int


class Model(Protocol):
    model_id: str
    pricing: Pricing

    def count_input_upper_bound(self, request: object) -> int:
        """Conservative bound including prompt, wrapper and image tokens."""
        ...

    def generate(self, request: object, *, max_output_tokens: int) -> ModelReply:
        """One provider attempt, no hidden retries. Return actual billed token usage."""
        ...


@dataclass(frozen=True)
class Scope:
    workspace_id: str
    job_id: str

    def __post_init__(self):
        if not self.workspace_id or not self.job_id:
            raise ValueError('Workspace and job IDs are required')


@dataclass(frozen=True)
class LedgerSnapshot:
    confirmed: Usage
    uncertain: Usage
    reserved: Usage
    limit: Usage
    blocked: bool


class _Account:
    def __init__(self, limit, parent: Scope | None = None):
        self.limit = limit
        self.parent = parent
        self.confirmed = Usage()
        self.uncertain = Usage()
        self.pending = {}
        self.blocked = False

    def snapshot(self):
        return LedgerSnapshot(self.confirmed, self.uncertain,
                              sum(self.pending.values(), Usage()), self.limit, self.blocked)

    def permits(self, amount):
        s = self.snapshot()
        return not s.blocked and (s.confirmed + s.uncertain + s.reserved + amount).fits(s.limit)


class UsageLedger:
    """Thread-safe within one Python process; not a distributed budget."""
    def __init__(self):
        self._lock = RLock()
        self._accounts = {}
        self._global = None

    def configure(self, scope: Scope, limit: Usage, *, parent: Scope | None = None):
        with self._lock:
            if parent is not None and (
                scope == parent or parent.workspace_id != scope.workspace_id
                or parent not in self._accounts or self._accounts[parent].parent is not None
            ):
                raise ValueError('Invalid parent budget')
            current = self._accounts.get(scope)
            if current is None:
                self._accounts[scope] = _Account(limit, parent)
            elif current.limit != limit or current.parent != parent:
                raise ValueError('Existing job budget cannot be changed or reset')

    def configure_global(self, limit: Usage):
        with self._lock:
            if self._global is not None:
                if self._global.limit != limit:
                    raise ValueError('Global budget already configured')
                return
            global_account = _Account(limit)
            if self._accounts:
                roots = [a for a in self._accounts.values() if a.parent is None]
                existing_confirmed = sum((a.confirmed for a in roots), Usage())
                existing_uncertain = sum((a.uncertain for a in roots), Usage())
                existing_pending = {k: v for a in roots for k, v in a.pending.items()}
                existing_total = existing_confirmed + existing_uncertain + sum(existing_pending.values(), Usage())
                if not existing_total.fits(limit):
                    raise BudgetExceeded('Existing job usage exceeds global budget limit')
                global_account.confirmed = existing_confirmed
                global_account.uncertain = existing_uncertain
                global_account.pending = existing_pending
            self._global = global_account

    def snapshot(self, scope: Scope):
        with self._lock:
            return self._accounts[scope].snapshot()

    def global_snapshot(self):
        with self._lock:
            return self._global.snapshot() if self._global else None

    def _charging_accounts(self, scope: Scope):
        account = self._accounts[scope]
        accounts = [account]
        if account.parent is not None:
            accounts.append(self._accounts[account.parent])
        if self._global is not None:
            accounts.append(self._global)
        return accounts

    def _reserve(self, scope, amount):
        with self._lock:
            accounts = self._charging_accounts(scope)
            if not all(a.permits(amount) for a in accounts):
                raise BudgetExceeded('Call would exceed the configured budget')
            ticket = uuid4().hex
            for a in accounts:
                a.pending[ticket] = amount
            return ticket

    def _settle(self, scope, ticket, actual):
        with self._lock:
            accounts = self._charging_accounts(scope)
            for a in accounts:
                reserved = a.pending.pop(ticket)
                if actual is None:
                    # A timeout may still be billed. Do not release uncertain capacity.
                    a.uncertain += reserved
                else:
                    a.confirmed += actual
                    if not actual.fits(reserved):
                        a.blocked = True

    def _check_call_capacity(self, scope: Scope) -> None:
        with self._lock:
            accounts = self._charging_accounts(scope)
            if not all(a.permits(Usage(calls=1)) for a in accounts):
                raise BudgetExceeded('No call capacity remaining')

    def invoke(self, scope: Scope, model: Model, request: object, *, max_output_tokens: int):
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError('Positive output limit required')
        self._check_call_capacity(scope)
        bound = model.count_input_upper_bound(request)
        image_requests = 1 if getattr(request, 'image', None) else 0
        reserved = model.pricing.usage(bound, max_output_tokens, image_requests=image_requests)
        ticket = self._reserve(scope, reserved)
        actual = None
        try:
            reply = model.generate(request, max_output_tokens=max_output_tokens)
            actual = model.pricing.usage(reply.input_tokens, reply.output_tokens, image_requests=image_requests)
        finally:
            self._settle(scope, ticket, actual)
        if not actual.fits(reserved):
            raise BudgetExceeded('Provider exceeded reservation; further calls blocked')
        return reply
