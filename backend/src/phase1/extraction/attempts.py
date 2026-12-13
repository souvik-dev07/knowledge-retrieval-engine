"""Durable, fail-closed invocation accounting for a bounded ODL run."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path


class ODLAttemptJournal:
    def __init__(self, path: Path, limit: int):
        if limit < 1:
            raise ValueError("ODL attempt limit must be positive")
        self.path = path
        self.limit = limit
        path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(path, os.O_CREAT | os.O_RDONLY, 0o600))

    def invoke(self, identity: str, invoke):
        with closing(sqlite3.connect(self.path)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS quota (id INTEGER PRIMARY KEY CHECK (id = 1), capacity INTEGER)")
                db.execute("CREATE TABLE IF NOT EXISTS attempts (identity TEXT PRIMARY KEY, response TEXT)")
                db.execute("INSERT OR IGNORE INTO quota VALUES (1, ?)", (self.limit,))
                if db.execute("SELECT capacity FROM quota").fetchone()[0] != self.limit:
                    raise ValueError("ODL attempt limit differs from the existing journal")
                row = db.execute("SELECT response FROM attempts WHERE identity = ?", (identity,)).fetchone()
                if row is not None:
                    if row[0] is None:
                        raise RuntimeError("ODL attempt is pending or uncertain; reconcile it before retrying")
                    return json.loads(row[0])
                if db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] >= self.limit:
                    raise RuntimeError("ODL invocation limit exhausted")
                db.execute("INSERT INTO attempts VALUES (?, NULL)", (identity,))
            # Any failure or interruption after the reservation remains chargeable.
            result = invoke()
            with db:
                db.execute("UPDATE attempts SET response = ? WHERE identity = ?", (json.dumps(result), identity))
            return result
