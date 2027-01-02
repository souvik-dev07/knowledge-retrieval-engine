"""Bounded, generation-scoped LRU cache for immutable snapshot JSON artifacts.

Never caches authorization decisions (active_commit.json is always read live).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

__all__ = ["CacheStats", "SnapshotArtifactCache"]

CacheKey = tuple[str, str, str, int, int]  # (workspace_id, generation, artifact_name, mtime_ns, size_bytes)


@dataclass(frozen=True)
class CacheStats:
    entries: int
    cached_bytes: int
    hits: int
    misses: int
    evictions: int
    max_entries: int
    max_bytes: int


class SnapshotArtifactCache:
    """Thread-safe bounded LRU cache invalidated automatically by generation, mtime, or size."""

    def __init__(self, *, max_entries: int = 32, max_bytes: int = 64 * 1024 * 1024) -> None:
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("max_entries and max_bytes must be positive.")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._items: OrderedDict[CacheKey, tuple[Any, int]] = OrderedDict()
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get_or_load(
        self,
        *,
        workspace_id: str,
        generation: str,
        artifact_name: str,
        path: Path,
        loader: Callable[[], Any],
    ) -> Any:
        try:
            st = path.stat()
        except OSError:
            return loader()
        key: CacheKey = (workspace_id, generation, artifact_name, st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._items.get(key)
            if hit is not None:
                self._items.move_to_end(key)
                self._hits += 1
                return hit[0]
            self._misses += 1

        value = loader()
        size_est = max(1, st.st_size)
        if size_est > self.max_bytes:
            return value

        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key][0]
            while self._items and (len(self._items) >= self.max_entries or self._bytes + size_est > self.max_bytes):
                _, (_, old_sz) = self._items.popitem(last=False)
                self._bytes -= old_sz
                self._evictions += 1
            self._items[key] = (value, size_est)
            self._bytes += size_est
        return value

    def invalidate_workspace(self, workspace_id: str) -> int:
        removed = 0
        with self._lock:
            for key in [k for k in self._items if k[0] == workspace_id]:
                _, sz = self._items.pop(key)
                self._bytes -= sz
                removed += 1
        return removed

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                entries=len(self._items),
                cached_bytes=self._bytes,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                max_entries=self.max_entries,
                max_bytes=self.max_bytes,
            )
