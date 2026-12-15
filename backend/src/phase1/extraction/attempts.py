"""Durable, fail-closed invocation accounting for a bounded ODL run."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path


class ODLAttemptJournal:
    def __init__(
        self,
        path: Path,
        limit: int,
        *,
        cumulative_path: Path | None = None,
        cumulative_limit: int | None = None,
    ):
        if limit < 1:
            raise ValueError("ODL attempt limit must be positive")
        if (cumulative_path is None) != (cumulative_limit is None):
            raise ValueError("Configure both the cumulative ODL journal and its limit")
        if cumulative_limit is not None and cumulative_limit < 1:
            raise ValueError("Cumulative ODL attempt limit must be positive")
        self.path = path
        self.limit = limit
        self.cumulative_path = cumulative_path
        self.cumulative_limit = cumulative_limit
        path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(path, os.O_CREAT | os.O_RDONLY, 0o600))
        if cumulative_path is not None:
            cumulative_path.parent.mkdir(parents=True, exist_ok=True)
            os.close(os.open(cumulative_path, os.O_CREAT | os.O_RDONLY, 0o600))

    @staticmethod
    def _reserve_in_db(db: sqlite3.Connection, limit: int, identity: str, *, label: str) -> dict | None:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS quota (id INTEGER PRIMARY KEY CHECK (id = 1), capacity INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS attempts (identity TEXT PRIMARY KEY, response TEXT)")
        db.execute("INSERT OR IGNORE INTO quota VALUES (1, ?)", (limit,))
        if db.execute("SELECT capacity FROM quota").fetchone()[0] != limit:
            raise ValueError(f"{label} limit differs from the existing journal")
        row = db.execute("SELECT response FROM attempts WHERE identity = ?", (identity,)).fetchone()
        if row is not None:
            if row[0] is None:
                raise RuntimeError("ODL attempt is pending or uncertain; reconcile it before retrying")
            return json.loads(row[0])
        if db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] >= limit:
            raise RuntimeError(f"{label} invocation limit exhausted")
        db.execute("INSERT INTO attempts VALUES (?, NULL)", (identity,))
        return None

    def invoke(self, identity: str, invoke):
        with closing(sqlite3.connect(self.path)) as db:
            with db:
                cached = self._reserve_in_db(db, self.limit, identity, label="ODL")
                if cached is not None:
                    return cached

            if self.cumulative_path is not None and self.cumulative_limit is not None:
                try:
                    with closing(sqlite3.connect(self.cumulative_path)) as cum_db:
                        with cum_db:
                            cum_cached = self._reserve_in_db(
                                cum_db, self.cumulative_limit, identity, label="ODL cumulative"
                            )
                            if cum_cached is not None:
                                with db:
                                    db.execute(
                                        "UPDATE attempts SET response = ? WHERE identity = ?",
                                        (json.dumps(cum_cached), identity),
                                    )
                                return cum_cached
                except Exception:
                    with db:
                        db.execute("DELETE FROM attempts WHERE identity = ? AND response IS NULL", (identity,))
                    raise

            # Any failure or interruption after the reservation remains chargeable.
            result = invoke()
            encoded = json.dumps(result)
            with db:
                db.execute("UPDATE attempts SET response = ? WHERE identity = ?", (encoded, identity))
            if self.cumulative_path is not None:
                with closing(sqlite3.connect(self.cumulative_path)) as cum_db:
                    with cum_db:
                        cum_db.execute("UPDATE attempts SET response = ? WHERE identity = ?", (encoded, identity))
            return result
