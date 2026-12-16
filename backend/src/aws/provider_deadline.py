"""Bound synchronous provider waits without scheduling retries."""

from concurrent.futures import Future
from threading import BoundedSemaphore, Thread
from time import monotonic

_slots = BoundedSemaphore(4)


class ProviderNotDispatched(RuntimeError):
    """The provider could not be started within local capacity or time."""


class ProviderDeadlineExceeded(TimeoutError):
    """The caller stopped waiting, so dispatched usage may be billable."""


def call_before(deadline, call):
    if monotonic() >= deadline or not _slots.acquire(blocking=False):
        raise ProviderNotDispatched("Provider capacity or time exhausted")
    future = Future()

    def run():
        try:
            if monotonic() >= deadline:
                raise ProviderNotDispatched("Provider deadline expired before dispatch")
            future.set_result(call())
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            _slots.release()

    try:
        Thread(target=run, daemon=True, name="phase3-provider").start()
    except RuntimeError as exc:
        _slots.release()
        raise ProviderNotDispatched("Provider worker unavailable") from exc
    try:
        return future.result(timeout=max(0.0, deadline - monotonic()))
    except TimeoutError as exc:
        raise ProviderDeadlineExceeded("Provider response deadline exceeded") from exc


def has_single_sdk_attempt(client) -> bool:
    """Injected offline adapters have no SDK. Real clients must disable SDK retries."""
    metadata = getattr(client, "meta", None)
    return metadata is None or (metadata.config.retries or {}).get("total_max_attempts") == 1
