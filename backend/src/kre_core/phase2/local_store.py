"""Atomic local JSON persistence, exclusive workspace locking, and staged-dir crash recovery."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

__all__ = [
    "atomic_write_json",
    "cleanup_orphaned_staged_dirs",
    "read_json",
    "workspace_lock",
]


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = None) -> None:
    """Write JSON atomically via same-directory temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=indent)
            if indent is not None:
                fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def read_json(path: Path, default: Any = None) -> Any:
    """Read JSON from `path` if present, otherwise return `default`."""
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def workspace_lock(lock_path: Path) -> Iterator[None]:
    """Exclusive local process lock (flock) protecting CAS revisions and pointer swaps."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def cleanup_orphaned_staged_dirs(ws_dir: Path, *, keep_generation: str | None) -> int:
    """Remove abandoned generation/stage directories left after an interrupted write."""
    removed = 0
    gens_dir = ws_dir / "generations"
    if gens_dir.is_dir():
        for child in list(gens_dir.iterdir()):
            if child.is_dir() and child.name != keep_generation:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
    staged_dir = ws_dir / "staged_km"
    if staged_dir.is_dir():
        for child in list(staged_dir.iterdir()):
            child.unlink(missing_ok=True)
            removed += 1
    return removed
