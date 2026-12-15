"""Durable authoritative commit pointer store and snapshot-consistent readers."""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from phase2.datasets.contracts import RecordPage, SheetProfile
from phase2.datasets.provider import JsonlDatasetProvider
from phase2.datasets.registry import DatasetRegistry
from phase2.indexing.contracts import DenseIndexConfig, DenseIndexSearchHit
from phase2.indexing.lexical_contracts import LexicalSearchHit
from phase2.indexing.lexical_service import search_lexical_index
from phase2.indexing.lexical_store import BM25LexicalIndexStore
from phase2.indexing.service import search_dense_index
from phase2.indexing.store import QdrantDenseIndexStore
from phase2.knowledge_map.contracts import (
    DocumentMap,
    EndpointRef,
    IndexRef,
    SourceSummary,
    VerifiedRelationship,
    VersionedEndpoint,
)
from phase2.knowledge_map.discovery import NodeHit, Page, RelationshipHit
from phase2.knowledge_map.store import KnowledgeMapStore
from phase2.pipeline.canonical import CanonicalPublication
from phase2.pipeline.contracts import (
    CommitPointer,
    ExecutionState,
    PublicationConflictError,
    UnauthorizedPublicationError,
    WorkspaceDocumentRef,
    WorkspaceSnapshot,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bounded_limit(limit: int) -> int:
    if limit <= 0 or limit > 200:
        raise ValueError("Knowledge Map pagination limit must be between 1 and 200")
    return limit


def _params_digest(payload: object) -> str:
    return sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _pointers_digest(pointers: tuple[CommitPointer, ...] | list[CommitPointer]) -> str:
    rows = [
        (
            p.document_id,
            p.publication_id,
            p.source_version,
            p.published_version,
            p.knowledge_map_digest,
            p.fence_revision,
            p.status,
        )
        for p in sorted(pointers, key=lambda item: item.document_id)
    ]
    return sha256(json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _encode_cursor(op: str, workspace_id: str, params_hash: str, snapshot_hash: str, after: tuple[str, ...]) -> str:
    raw = json.dumps(
        {"v": 1, "op": op, "ws": workspace_id, "p": params_hash, "s": snapshot_hash, "a": list(after)},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_cursor(
    cursor: str,
    *,
    op: str,
    workspace_id: str,
    params_hash: str,
    snapshot_hash: str,
    key_len: int,
) -> tuple[str, ...]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Invalid Knowledge Map cursor") from exc
    if not isinstance(data, dict) or data.get("v") != 1:
        raise ValueError("Invalid Knowledge Map cursor")
    if data.get("op") != op or data.get("ws") != workspace_id or data.get("p") != params_hash:
        raise ValueError("Knowledge Map cursor does not match workspace or query parameters")
    if data.get("s") != snapshot_hash:
        raise ValueError("Stale Knowledge Map cursor: committed snapshot changed")
    after = data.get("a")
    if not isinstance(after, list) or len(after) != key_len or not all(isinstance(x, str) for x in after):
        raise ValueError("Invalid Knowledge Map cursor position")
    return tuple(after)


class PublicationCommitStore:
    """SQLite WAL store holding the single authoritative commit pointer per (workspace, document)."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._writer_locks: dict[str, threading.RLock] = {}
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None, timeout=10)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if str(db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS commit_pointers_v1 (
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    pointer_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, document_id)
                );
                CREATE TABLE IF NOT EXISTS canonical_publications_v1 (
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    publication_id TEXT NOT NULL,
                    chunked BLOB NOT NULL,
                    manifest BLOB NOT NULL,
                    PRIMARY KEY (workspace_id, document_id, publication_id)
                );
                CREATE TABLE IF NOT EXISTS execution_states_v1 (
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    source_version TEXT NOT NULL,
                    published_version TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, document_id, source_version, published_version)
                );
                CREATE TABLE IF NOT EXISTS reader_pins_v1 (
                    pin_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    generation TEXT NOT NULL,
                    pinned_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cleanup_claims_v1 (
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    generation TEXT NOT NULL,
                    claimed_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, document_id, generation)
                );
                CREATE TABLE IF NOT EXISTS workspace_snapshots_v1 (
                    workspace_id TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    snapshot_digest TEXT NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, snapshot_id)
                );
                CREATE TABLE IF NOT EXISTS workspace_pointers_v1 (
                    workspace_id TEXT PRIMARY KEY,
                    active_snapshot_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workspace_pins_v1 (
                    pin_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    pinned_at TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def workspace_writer_lock(self, workspace_id: str) -> threading.RLock:
        with self._lock:
            lock = self._writer_locks.get(workspace_id)
            if lock is None:
                lock = threading.RLock()
                self._writer_locks[workspace_id] = lock
            return lock

    def _active_workspace_snapshot_tx(self, workspace_id: str) -> tuple[WorkspaceSnapshot | None, bool]:
        ptr = self._conn.execute(
            "SELECT active_snapshot_id, revoked FROM workspace_pointers_v1 WHERE workspace_id=?",
            (workspace_id,),
        ).fetchone()
        if ptr is None:
            return None, False
        row = self._conn.execute(
            "SELECT snapshot_json FROM workspace_snapshots_v1 WHERE workspace_id=? AND snapshot_id=?",
            (workspace_id, ptr["active_snapshot_id"]),
        ).fetchone()
        snap = None if row is None else WorkspaceSnapshot.model_validate_json(row["snapshot_json"])
        return snap, bool(ptr["revoked"])

    def _advance_workspace_snapshot_tx(
        self,
        workspace_id: str,
        *,
        upsert_pointer: CommitPointer | None = None,
        remove_document_id: str | None = None,
        revoked: bool = False,
        now: str,
    ) -> WorkspaceSnapshot:
        current_snap, current_revoked = self._active_workspace_snapshot_tx(workspace_id)
        next_rev = (current_snap.revision if current_snap is not None else 0) + 1
        entries_by_doc: dict[str, WorkspaceDocumentRef] = (
            dict(current_snap.entry_map()) if current_snap is not None else {}
        )
        if remove_document_id is not None:
            entries_by_doc.pop(remove_document_id, None)
        if upsert_pointer is not None and upsert_pointer.status != "DELETED":
            entries_by_doc[upsert_pointer.document_id] = WorkspaceDocumentRef.from_pointer(upsert_pointer)
        if revoked or current_revoked:
            entries_by_doc.clear()
        ordered = tuple(entries_by_doc[k] for k in sorted(entries_by_doc))
        digest = WorkspaceSnapshot.compute_digest(ordered, revoked=(revoked or current_revoked))
        next_snap = WorkspaceSnapshot(
            workspace_id=workspace_id,
            snapshot_id=f"wsnap:{uuid.uuid4().hex[:16]}",
            revision=next_rev,
            entries=ordered,
            snapshot_digest=digest,
            revoked=(revoked or current_revoked),
            created_at=now,
        )
        self._conn.execute(
            """
            INSERT INTO workspace_snapshots_v1 (workspace_id, snapshot_id, revision, snapshot_digest, snapshot_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (workspace_id, next_snap.snapshot_id, next_snap.revision, next_snap.snapshot_digest, next_snap.model_dump_json(), now),
        )
        self._conn.execute(
            """
            INSERT INTO workspace_pointers_v1 (workspace_id, active_snapshot_id, revision, revoked, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(workspace_id) DO UPDATE SET
                active_snapshot_id=excluded.active_snapshot_id,
                revision=excluded.revision,
                revoked=excluded.revoked,
                updated_at=excluded.updated_at
            """,
            (workspace_id, next_snap.snapshot_id, next_snap.revision, 1 if next_snap.revoked else 0, now),
        )
        return next_snap

    def get_workspace_snapshot(
        self, workspace_id: str, snapshot_id: str | None = None,
    ) -> WorkspaceSnapshot | None:
        with self._lock:
            if snapshot_id is None:
                ptr = self._conn.execute(
                    "SELECT active_snapshot_id FROM workspace_pointers_v1 WHERE workspace_id=?",
                    (workspace_id,),
                ).fetchone()
                if ptr is None:
                    return None
                snapshot_id = str(ptr["active_snapshot_id"])
            row = self._conn.execute(
                "SELECT snapshot_json FROM workspace_snapshots_v1 WHERE workspace_id=? AND snapshot_id=?",
                (workspace_id, snapshot_id),
            ).fetchone()
            return None if row is None else WorkspaceSnapshot.model_validate_json(row["snapshot_json"])

    def list_workspace_snapshots(self, workspace_id: str) -> tuple[WorkspaceSnapshot, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT snapshot_json FROM workspace_snapshots_v1 WHERE workspace_id=? ORDER BY revision",
                (workspace_id,),
            ).fetchall()
            return tuple(WorkspaceSnapshot.model_validate_json(r["snapshot_json"]) for r in rows)

    def revoke_workspace(self, workspace_id: str) -> WorkspaceSnapshot:
        """Immediately revoke a workspace by atomically switching to an empty revoked WorkspaceSnapshot."""
        with self.workspace_writer_lock(workspace_id), self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                now = _utc_now()
                snap = self._advance_workspace_snapshot_tx(workspace_id, revoked=True, now=now)
                self._conn.commit()
                return snap
            except BaseException:
                self._conn.rollback()
                raise

    def cleanup_unreferenced_workspace_snapshots(self, workspace_id: str) -> int:
        """Delete old workspace_snapshots_v1 rows not active or pinned by any reader."""
        with self.workspace_writer_lock(workspace_id), self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                keep: set[str] = set()
                ptr = self._conn.execute(
                    "SELECT active_snapshot_id FROM workspace_pointers_v1 WHERE workspace_id=?",
                    (workspace_id,),
                ).fetchone()
                if ptr is not None:
                    keep.add(str(ptr["active_snapshot_id"]))
                for row in self._conn.execute(
                    "SELECT snapshot_id FROM workspace_pins_v1 WHERE workspace_id=?",
                    (workspace_id,),
                ).fetchall():
                    keep.add(str(row["snapshot_id"]))
                all_rows = self._conn.execute(
                    "SELECT snapshot_id FROM workspace_snapshots_v1 WHERE workspace_id=?",
                    (workspace_id,),
                ).fetchall()
                stale = [(workspace_id, str(r["snapshot_id"])) for r in all_rows if str(r["snapshot_id"]) not in keep]
                if stale:
                    self._conn.executemany(
                        "DELETE FROM workspace_snapshots_v1 WHERE workspace_id=? AND snapshot_id=?",
                        stale,
                    )
                self._conn.commit()
                return len(stale)
            except BaseException:
                self._conn.rollback()
                raise

    def get_pointer(self, workspace_id: str, document_id: str) -> CommitPointer | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT pointer_json FROM commit_pointers_v1 WHERE workspace_id=? AND document_id=?",
                (workspace_id, document_id),
            ).fetchone()
            return None if row is None else CommitPointer.model_validate_json(row["pointer_json"])

    def list_active_pointers(self, workspace_id: str) -> tuple[CommitPointer, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT pointer_json FROM commit_pointers_v1 WHERE workspace_id=? ORDER BY document_id",
                (workspace_id,),
            ).fetchall()
            pointers = [CommitPointer.model_validate_json(r["pointer_json"]) for r in rows]
            return tuple(p for p in pointers if p.status != "DELETED")

    def canonical_publication(self, pointer: CommitPointer) -> CanonicalPublication | None:
        """Read retained bytes only under a pointer's committed digest."""
        if pointer.canonical_digest is None or pointer.status == "DELETED":
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT chunked, manifest FROM canonical_publications_v1 "
                "WHERE workspace_id=? AND document_id=? AND publication_id=?",
                (pointer.workspace_id, pointer.document_id, pointer.publication_id),
            ).fetchone()
        if row is None:
            return None
        publication = CanonicalPublication(row["chunked"], row["manifest"])
        return publication if publication.digest == pointer.canonical_digest else None

    def publication_is_current(self, pointer: CommitPointer) -> bool:
        """Check the citation dependency and workspace revocation in one read."""
        with self._lock:
            row = self._conn.execute(
                "SELECT cp.pointer_json FROM commit_pointers_v1 cp "
                "JOIN workspace_pointers_v1 wp ON wp.workspace_id=cp.workspace_id "
                "WHERE cp.workspace_id=? AND cp.document_id=? AND wp.revoked=0",
                (pointer.workspace_id, pointer.document_id),
            ).fetchone()
        return row is not None and CommitPointer.model_validate_json(row["pointer_json"]) == pointer

    def publications_are_current(
        self, workspace_id: str, pointers: tuple[CommitPointer, ...],
    ) -> bool:
        """Check every cited publication and workspace revocation in one SQLite read."""
        expected = {p.document_id: p for p in pointers}
        if not expected or any(p.workspace_id != workspace_id or p.status == "DELETED" for p in pointers):
            return False
        placeholders = ", ".join("?" for _ in expected)
        with self._lock:
            rows = self._conn.execute(
                "SELECT cp.pointer_json FROM commit_pointers_v1 cp "
                "JOIN workspace_pointers_v1 wp ON wp.workspace_id=cp.workspace_id "
                f"WHERE cp.workspace_id=? AND wp.revoked=0 AND cp.document_id IN ({placeholders})",
                (workspace_id, *expected),
            ).fetchall()
        current = (CommitPointer.model_validate_json(row["pointer_json"]) for row in rows)
        return {p.document_id: p for p in current} == expected

    def commit(
        self,
        pointer: CommitPointer,
        *,
        expected_previous_publication_id: str | None = None,
        expected_fence_revision: int | None = None,
        canonical: CanonicalPublication | None = None,
    ) -> CommitPointer:
        """Atomically publish the single authoritative commit pointer using CAS + monotonic fencing."""
        with self.workspace_writer_lock(pointer.workspace_id), self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                ws_ptr = self._conn.execute(
                    "SELECT revoked FROM workspace_pointers_v1 WHERE workspace_id=?",
                    (pointer.workspace_id,),
                ).fetchone()
                if ws_ptr is not None and bool(ws_ptr["revoked"]):
                    raise UnauthorizedPublicationError(
                        f"Workspace {pointer.workspace_id} is revoked and cannot accept publications"
                    )
                for gen in (pointer.dense_generation, pointer.bm25_generation):
                    if gen:
                        claimed = self._conn.execute(
                            "SELECT 1 FROM cleanup_claims_v1 WHERE workspace_id=? AND document_id=? AND generation=?",
                            (pointer.workspace_id, pointer.document_id, gen),
                        ).fetchone()
                        if claimed is not None:
                            raise PublicationConflictError(
                                f"Generation {gen} for {pointer.workspace_id}:{pointer.document_id} "
                                "is claimed for cleanup and cannot be committed"
                            )
                row = self._conn.execute(
                    "SELECT pointer_json FROM commit_pointers_v1 WHERE workspace_id=? AND document_id=?",
                    (pointer.workspace_id, pointer.document_id),
                ).fetchone()
                current = None if row is None else CommitPointer.model_validate_json(row["pointer_json"])
                current_pub_id = None if current is None else current.publication_id
                current_fence = 0 if current is None else current.fence_revision
                if expected_fence_revision is not None and current_fence != expected_fence_revision:
                    raise PublicationConflictError(
                        f"Fencing revision conflict for {pointer.workspace_id}:{pointer.document_id}: "
                        f"expected fence {expected_fence_revision}, found {current_fence} "
                        f"(status={current.status if current else 'NONE'})"
                    )
                if expected_previous_publication_id != current_pub_id:
                    raise PublicationConflictError(
                        f"Concurrent publication conflict for {pointer.workspace_id}:{pointer.document_id}: "
                        f"expected {expected_previous_publication_id!r}, found {current_pub_id!r}"
                    )
                next_pointer = pointer.model_copy(update={"fence_revision": current_fence + 1})
                if canonical is not None:
                    if canonical.digest != next_pointer.canonical_digest:
                        raise ValueError("Retained bytes must match the commit digest")
                    key = (pointer.workspace_id, pointer.document_id, pointer.publication_id)
                    self._conn.execute(
                        "INSERT OR IGNORE INTO canonical_publications_v1 VALUES (?, ?, ?, ?, ?)",
                        (*key, canonical.chunked, canonical.manifest),
                    )
                    if self.canonical_publication(next_pointer) is None:
                        raise PublicationConflictError("Publication ID already binds different canonical bytes")
                elif next_pointer.canonical_digest is not None:
                    raise ValueError("Canonical digest requires retained publication bytes")
                now = _utc_now()
                self._conn.execute(
                    """
                    INSERT INTO commit_pointers_v1 (workspace_id, document_id, pointer_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(workspace_id, document_id) DO UPDATE SET
                        pointer_json=excluded.pointer_json,
                        updated_at=excluded.updated_at
                    """,
                    (next_pointer.workspace_id, next_pointer.document_id, next_pointer.model_dump_json(), now),
                )
                self._advance_workspace_snapshot_tx(
                    next_pointer.workspace_id,
                    upsert_pointer=next_pointer,
                    now=now,
                )
                self._conn.commit()
                return next_pointer
            except BaseException:
                self._conn.rollback()
                raise

    def mark_deleted(
        self,
        workspace_id: str,
        document_id: str,
        *,
        reason: str = "deleted",
    ) -> CommitPointer:
        """Atomically fence and override any prior or in-flight publication with a DELETED tombstone."""
        with self.workspace_writer_lock(workspace_id), self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT pointer_json FROM commit_pointers_v1 WHERE workspace_id=? AND document_id=?",
                    (workspace_id, document_id),
                ).fetchone()
                now = _utc_now()
                if row is None:
                    tombstone = CommitPointer(
                        workspace_id=workspace_id,
                        document_id=document_id,
                        search_key=document_id,
                        source_version="",
                        published_version="",
                        publication_id=f"deleted:{document_id}:1",
                        kind="document",
                        status="DELETED",
                        fence_revision=1,
                        limitations=(reason,),
                        committed_at=now,
                    )
                else:
                    prev = CommitPointer.model_validate_json(row["pointer_json"])
                    next_fence = prev.fence_revision + 1
                    tombstone = prev.model_copy(
                        update={
                            "status": "DELETED",
                            "publication_id": f"deleted:{document_id}:{next_fence}",
                            "fence_revision": next_fence,
                            "dense_generation": None,
                            "dense_status": "UNAVAILABLE",
                            "dense_digest": None,
                            "bm25_generation": None,
                            "bm25_status": "UNAVAILABLE",
                            "bm25_digest": None,
                            "limitations": (reason,),
                            "committed_at": now,
                        }
                    )
                self._conn.execute(
                    """
                    INSERT INTO commit_pointers_v1 (workspace_id, document_id, pointer_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(workspace_id, document_id) DO UPDATE SET
                        pointer_json=excluded.pointer_json,
                        updated_at=excluded.updated_at
                    """,
                    (workspace_id, document_id, tombstone.model_dump_json(), now),
                )
                self._advance_workspace_snapshot_tx(
                    workspace_id,
                    remove_document_id=document_id,
                    now=now,
                )
                self._conn.commit()
                return tombstone
            except BaseException:
                self._conn.rollback()
                raise

    def save_execution_state(self, state: ExecutionState) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO execution_states_v1
                        (workspace_id, document_id, source_version, published_version, state_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(workspace_id, document_id, source_version, published_version) DO UPDATE SET
                        state_json=excluded.state_json,
                        updated_at=excluded.updated_at
                    """,
                    (
                        state.workspace_id,
                        state.document_id,
                        state.source_version,
                        state.published_version,
                        state.model_dump_json(),
                        _utc_now(),
                    ),
                )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def load_execution_state(
        self,
        workspace_id: str,
        document_id: str,
        source_version: str,
        published_version: str,
    ) -> ExecutionState | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT state_json FROM execution_states_v1
                WHERE workspace_id=? AND document_id=? AND source_version=? AND published_version=?
                """,
                (workspace_id, document_id, source_version, published_version),
            ).fetchone()
            return None if row is None else ExecutionState.model_validate_json(row["state_json"])

    def pin_generation(self, pin_id: str, workspace_id: str, document_id: str, generation: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                claiming = self._conn.execute(
                    "SELECT 1 FROM cleanup_claims_v1 WHERE workspace_id=? AND document_id=? AND generation=?",
                    (workspace_id, document_id, generation),
                ).fetchone()
                if claiming is not None:
                    raise ValueError(f"Generation {generation} is currently claimed for cleanup")
                self._conn.execute(
                    """
                    INSERT INTO reader_pins_v1 (pin_id, workspace_id, document_id, generation, pinned_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(pin_id) DO UPDATE SET generation=excluded.generation, pinned_at=excluded.pinned_at
                    """,
                    (pin_id, workspace_id, document_id, generation, _utc_now()),
                )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def try_claim_cleanup(self, workspace_id: str, document_id: str, generation: str) -> bool:
        """Atomically verify a generation is unprotected and claim it for deletion."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT pointer_json FROM commit_pointers_v1 WHERE workspace_id=? AND document_id=?",
                    (workspace_id, document_id),
                ).fetchone()
                if row is not None:
                    pointer = CommitPointer.model_validate_json(row["pointer_json"])
                    if generation in {pointer.dense_generation, pointer.bm25_generation}:
                        self._conn.rollback()
                        return False
                pinned = self._conn.execute(
                    "SELECT 1 FROM reader_pins_v1 WHERE workspace_id=? AND document_id=? AND generation=? LIMIT 1",
                    (workspace_id, document_id, generation),
                ).fetchone()
                if pinned is not None:
                    self._conn.rollback()
                    return False
                for st_row in self._conn.execute(
                    "SELECT state_json FROM execution_states_v1 WHERE workspace_id=? AND document_id=?",
                    (workspace_id, document_id),
                ).fetchall():
                    st = ExecutionState.model_validate_json(st_row["state_json"])
                    if st.status == "IN_PROGRESS" and generation in {st.staged_dense_gen, st.staged_bm25_gen}:
                        self._conn.rollback()
                        return False
                if generation in self._workspace_referenced_generations_tx(workspace_id, document_id):
                    self._conn.rollback()
                    return False
                self._conn.execute(
                    """
                    INSERT INTO cleanup_claims_v1 (workspace_id, document_id, generation, claimed_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(workspace_id, document_id, generation) DO NOTHING
                    """,
                    (workspace_id, document_id, generation, _utc_now()),
                )
                self._conn.commit()
                return True
            except BaseException:
                self._conn.rollback()
                raise

    def release_cleanup(self, workspace_id: str, document_id: str, generation: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "DELETE FROM cleanup_claims_v1 WHERE workspace_id=? AND document_id=? AND generation=?",
                    (workspace_id, document_id, generation),
                )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def unpin_generation(self, pin_id: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM reader_pins_v1 WHERE pin_id=?", (pin_id,))
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def _workspace_referenced_generations_tx(self, workspace_id: str, document_id: str) -> set[str]:
        referenced: set[str] = set()
        snap_ids: set[str] = set()
        ptr = self._conn.execute(
            "SELECT active_snapshot_id FROM workspace_pointers_v1 WHERE workspace_id=?",
            (workspace_id,),
        ).fetchone()
        if ptr is not None:
            snap_ids.add(str(ptr["active_snapshot_id"]))
        for pin_row in self._conn.execute(
            "SELECT snapshot_id FROM workspace_pins_v1 WHERE workspace_id=?",
            (workspace_id,),
        ).fetchall():
            snap_ids.add(str(pin_row["snapshot_id"]))
        for sid in snap_ids:
            srow = self._conn.execute(
                "SELECT snapshot_json FROM workspace_snapshots_v1 WHERE workspace_id=? AND snapshot_id=?",
                (workspace_id, sid),
            ).fetchone()
            if srow is None:
                continue
            snap = WorkspaceSnapshot.model_validate_json(srow["snapshot_json"])
            entry = snap.entry_map().get(document_id)
            if entry is not None:
                if entry.dense_generation:
                    referenced.add(entry.dense_generation)
                if entry.bm25_generation:
                    referenced.add(entry.bm25_generation)
        return referenced

    def protected_generations(self, workspace_id: str, document_id: str) -> set[str]:
        """Return committed, workspace-referenced, in-progress staged, and reader-pinned generations."""
        with self._lock:
            protected: set[str] = set()
            pointer = self.get_pointer(workspace_id, document_id)
            if pointer is not None:
                if pointer.dense_generation:
                    protected.add(pointer.dense_generation)
                if pointer.bm25_generation:
                    protected.add(pointer.bm25_generation)
            for row in self._conn.execute(
                "SELECT generation FROM reader_pins_v1 WHERE workspace_id=? AND document_id=?",
                (workspace_id, document_id),
            ).fetchall():
                protected.add(str(row["generation"]))
            for row in self._conn.execute(
                "SELECT state_json FROM execution_states_v1 WHERE workspace_id=? AND document_id=?",
                (workspace_id, document_id),
            ).fetchall():
                st = ExecutionState.model_validate_json(row["state_json"])
                if st.status == "IN_PROGRESS":
                    if st.staged_dense_gen:
                        protected.add(st.staged_dense_gen)
                    if st.staged_bm25_gen:
                        protected.add(st.staged_bm25_gen)
            protected.update(self._workspace_referenced_generations_tx(workspace_id, document_id))
            return protected

    @contextmanager
    def pinned_pointer(self, workspace_id: str, document_id: str) -> Iterator[CommitPointer | None]:
        """Atomically acquire CommitPointer and pin its generations before yielding."""
        pin_ids: list[str] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                ws_ptr = self._conn.execute(
                    "SELECT revoked FROM workspace_pointers_v1 WHERE workspace_id=?",
                    (workspace_id,),
                ).fetchone()
                if ws_ptr is not None and bool(ws_ptr["revoked"]):
                    pointer = None
                else:
                    row = self._conn.execute(
                        "SELECT pointer_json FROM commit_pointers_v1 WHERE workspace_id=? AND document_id=?",
                        (workspace_id, document_id),
                    ).fetchone()
                    pointer = None if row is None else CommitPointer.model_validate_json(row["pointer_json"])
                if pointer is not None and pointer.status != "DELETED":
                    now = _utc_now()
                    for gen in (pointer.dense_generation, pointer.bm25_generation):
                        if gen:
                            pid = f"auto:{uuid.uuid4().hex[:16]}"
                            pin_ids.append(pid)
                            self._conn.execute(
                                "INSERT INTO reader_pins_v1 (pin_id, workspace_id, document_id, generation, pinned_at) "
                                "VALUES (?, ?, ?, ?, ?)",
                                (pid, workspace_id, document_id, gen, now),
                            )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        try:
            yield pointer
        finally:
            if pin_ids:
                with self._lock:
                    self._conn.execute("BEGIN IMMEDIATE")
                    try:
                        self._conn.executemany("DELETE FROM reader_pins_v1 WHERE pin_id=?", [(pid,) for pid in pin_ids])
                        self._conn.commit()
                    except BaseException:
                        self._conn.rollback()
                        raise

    @contextmanager
    def pinned_workspace_pointers(self, workspace_id: str) -> Iterator[tuple[CommitPointer, ...]]:
        with self.pinned_workspace_view(workspace_id) as (_, pointers):
            yield pointers

    @contextmanager
    def pinned_workspace_view(
        self, workspace_id: str,
    ) -> Iterator[tuple[WorkspaceSnapshot | None, tuple[CommitPointer, ...]]]:
        """Acquire the snapshot identity and generation pins in one transaction."""
        pin_ids: list[str] = []
        ws_pin_id: str | None = None
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                ws_snap, ws_revoked = self._active_workspace_snapshot_tx(workspace_id)
                if ws_revoked:
                    pointers: tuple[CommitPointer, ...] = ()
                else:
                    rows = self._conn.execute(
                        "SELECT pointer_json FROM commit_pointers_v1 WHERE workspace_id=? ORDER BY document_id",
                        (workspace_id,),
                    ).fetchall()
                    pointers = tuple(
                        p for p in (CommitPointer.model_validate_json(r["pointer_json"]) for r in rows)
                        if p.status != "DELETED"
                    )
                    now = _utc_now()
                    if ws_snap is not None:
                        ws_pin_id = f"wspin:{uuid.uuid4().hex[:16]}"
                        self._conn.execute(
                            "INSERT INTO workspace_pins_v1 (pin_id, workspace_id, snapshot_id, pinned_at) VALUES (?, ?, ?, ?)",
                            (ws_pin_id, workspace_id, ws_snap.snapshot_id, now),
                        )
                    for pointer in pointers:
                        for gen in (pointer.dense_generation, pointer.bm25_generation):
                            if gen:
                                pid = f"auto:{uuid.uuid4().hex[:16]}"
                                pin_ids.append(pid)
                                self._conn.execute(
                                    "INSERT INTO reader_pins_v1 (pin_id, workspace_id, document_id, generation, pinned_at) "
                                    "VALUES (?, ?, ?, ?, ?)",
                                    (pid, workspace_id, pointer.document_id, gen, now),
                                )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        try:
            yield ws_snap, pointers
        finally:
            if pin_ids or ws_pin_id is not None:
                with self._lock:
                    self._conn.execute("BEGIN IMMEDIATE")
                    try:
                        if pin_ids:
                            self._conn.executemany("DELETE FROM reader_pins_v1 WHERE pin_id=?", [(pid,) for pid in pin_ids])
                        if ws_pin_id is not None:
                            self._conn.execute("DELETE FROM workspace_pins_v1 WHERE pin_id=?", (ws_pin_id,))
                        self._conn.commit()
                    except BaseException:
                        self._conn.rollback()
                        raise


class CommittedSnapshotReader:
    """Resolves Knowledge Map, Dense, BM25, and Dataset reads strictly through CommitPointer."""

    def __init__(
        self,
        commit_store: PublicationCommitStore,
        *,
        knowledge_map: KnowledgeMapStore,
        dense_store: QdrantDenseIndexStore | None = None,
        lexical_store: BM25LexicalIndexStore | None = None,
        dataset_provider: JsonlDatasetProvider | None = None,
        dataset_registry: DatasetRegistry | None = None,
        dense_config: DenseIndexConfig | None = None,
    ) -> None:
        self._commits = commit_store
        self._map = knowledge_map
        self._dense = dense_store
        self._lexical = lexical_store
        self._provider = dataset_provider
        self._registry = dataset_registry
        self._dense_config = dense_config or DenseIndexConfig()

    def workspace_snapshot(self, workspace_id: str) -> WorkspaceSnapshot | None:
        """Return the active non-revoked immutable WorkspaceSnapshot for workspace_id."""
        snap = self._commits.get_workspace_snapshot(workspace_id)
        if snap is None or snap.revoked:
            return None
        return snap

    def _snapshot_doc(self, pointer: CommitPointer) -> DocumentMap | None:
        return self._map.get_snapshot_document(
            pointer.workspace_id,
            pointer.document_id,
            pointer.source_version,
            pointer.published_version,
            digest=pointer.knowledge_map_digest,
        )

    def get_source(self, workspace_id: str, document_id: str) -> SourceSummary | None:
        with self._commits.pinned_pointer(workspace_id, document_id) as pointer:
            if pointer is None or pointer.status == "DELETED":
                return None
            snapshot = self._map.get_snapshot(
                workspace_id,
                document_id,
                pointer.source_version,
                pointer.published_version,
                digest=pointer.knowledge_map_digest,
            )
            if snapshot is not None:
                return snapshot
            source = self._map.get_source(workspace_id, document_id)
            if source is None:
                return None
            if (source.source_version, source.published_version) != (pointer.source_version, pointer.published_version):
                return None
            return source

    def search_dense(
        self,
        workspace_id: str,
        query_vector: list[float],
        *,
        top_k: int = 10,
    ) -> list[DenseIndexSearchHit]:
        if self._dense is None:
            return []
        with self._commits.pinned_workspace_pointers(workspace_id) as pointers:
            committed = [p.dense_generation for p in pointers if p.dense_generation]
            if not committed:
                return []
            return search_dense_index(
                query_vector,
                workspace_id=workspace_id,
                store=self._dense,
                config=self._dense_config,
                limit=top_k,
                allowed_generations=committed,
            )

    def search_lexical(self, workspace_id: str, query: str, *, top_k: int = 10) -> list[LexicalSearchHit]:
        if self._lexical is None:
            return []
        with self._commits.pinned_workspace_pointers(workspace_id) as pointers:
            gen_by_doc = {p.search_key: p.bm25_generation for p in pointers if p.bm25_generation}
            if not gen_by_doc:
                return []
            return search_lexical_index(
                query,
                workspace_id=workspace_id,
                store=self._lexical,
                limit=top_k,
                generation_by_document=gen_by_doc,
            )

    def find_sections(
        self,
        workspace_id: str,
        query: str,
        *,
        document_id: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> Page[NodeHit, str]:
        limit = _bounded_limit(limit)
        q = query.casefold()
        params_hash = _params_digest({"query": query, "document_id": document_id})
        with self._commits.pinned_workspace_pointers(workspace_id) as pointers:
            scoped = tuple(p for p in pointers if document_id is None or p.document_id == document_id)
            snapshot_hash = _pointers_digest(scoped)
            after = (
                _decode_cursor(
                    cursor,
                    op="find_sections",
                    workspace_id=workspace_id,
                    params_hash=params_hash,
                    snapshot_hash=snapshot_hash,
                    key_len=2,
                )
                if cursor is not None
                else None
            )
            hits: list[NodeHit] = []
            for p in scoped:
                doc = self._snapshot_doc(p)
                if doc is None:
                    continue
                for sec in doc.sections:
                    if not q or q in sec.title.casefold():
                        ref = VersionedEndpoint(
                            workspace_id=workspace_id, document_id=doc.document_id,
                            source_version=doc.source_version, published_version=doc.published_version,
                            endpoint=EndpointRef(kind="section", id=sec.id),
                        )
                        hits.append(NodeHit(ref, sec))
            hits.sort(key=lambda h: (h.document_id, h.reference.endpoint.id))
            if after is not None:
                hits = [h for h in hits if (h.document_id, h.reference.endpoint.id) > after]
            page_hits = tuple(hits[:limit])
            next_cursor = (
                _encode_cursor(
                    "find_sections",
                    workspace_id,
                    params_hash,
                    snapshot_hash,
                    (page_hits[-1].document_id, page_hits[-1].reference.endpoint.id),
                )
                if len(hits) > limit
                else None
            )
            return Page(page_hits, next_cursor)

    def find_columns(
        self,
        workspace_id: str,
        query: str,
        *,
        document_id: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> Page[NodeHit, str]:
        limit = _bounded_limit(limit)
        q = query.casefold()
        params_hash = _params_digest({"query": query, "document_id": document_id})
        with self._commits.pinned_workspace_pointers(workspace_id) as pointers:
            scoped = tuple(p for p in pointers if document_id is None or p.document_id == document_id)
            snapshot_hash = _pointers_digest(scoped)
            after = (
                _decode_cursor(
                    cursor,
                    op="find_columns",
                    workspace_id=workspace_id,
                    params_hash=params_hash,
                    snapshot_hash=snapshot_hash,
                    key_len=2,
                )
                if cursor is not None
                else None
            )
            hits: list[NodeHit] = []
            for p in scoped:
                doc = self._snapshot_doc(p)
                if doc is None:
                    continue
                for sheet in doc.sheets:
                    for col in sheet.columns:
                        if not q or q in col.name.casefold():
                            ref = VersionedEndpoint(
                                workspace_id=workspace_id, document_id=doc.document_id,
                                source_version=doc.source_version, published_version=doc.published_version,
                                endpoint=EndpointRef(kind="column", id=col.id),
                            )
                            hits.append(NodeHit(ref, col, sheet_id=sheet.id))
            hits.sort(key=lambda h: (h.document_id, h.reference.endpoint.id))
            if after is not None:
                hits = [h for h in hits if (h.document_id, h.reference.endpoint.id) > after]
            page_hits = tuple(hits[:limit])
            next_cursor = (
                _encode_cursor(
                    "find_columns",
                    workspace_id,
                    params_hash,
                    snapshot_hash,
                    (page_hits[-1].document_id, page_hits[-1].reference.endpoint.id),
                )
                if len(hits) > limit
                else None
            )
            return Page(page_hits, next_cursor)

    def list_sheets(
        self, workspace_id: str, document_id: str, *, limit: int = 50, cursor: str | None = None,
    ) -> Page[NodeHit, str]:
        limit = _bounded_limit(limit)
        params_hash = _params_digest({"document_id": document_id})
        with self._commits.pinned_pointer(workspace_id, document_id) as pointer:
            active = (pointer,) if pointer is not None and pointer.status != "DELETED" else ()
            snapshot_hash = _pointers_digest(active)
            after = (
                _decode_cursor(
                    cursor,
                    op="list_sheets",
                    workspace_id=workspace_id,
                    params_hash=params_hash,
                    snapshot_hash=snapshot_hash,
                    key_len=1,
                )
                if cursor is not None
                else None
            )
            if not active:
                return Page((), None)
            doc = self._snapshot_doc(active[0])
            if doc is None:
                return Page((), None)
            hits = sorted(
                (
                    NodeHit(
                        VersionedEndpoint(
                            workspace_id=workspace_id, document_id=doc.document_id,
                            source_version=doc.source_version, published_version=doc.published_version,
                            endpoint=EndpointRef(kind="sheet", id=sheet.id),
                        ),
                        sheet,
                    )
                    for sheet in doc.sheets
                ),
                key=lambda h: (h.reference.endpoint.id,),
            )
            if after is not None:
                hits = [h for h in hits if (h.reference.endpoint.id,) > after]
            page_hits = tuple(hits[:limit])
            next_cursor = (
                _encode_cursor("list_sheets", workspace_id, params_hash, snapshot_hash, (page_hits[-1].reference.endpoint.id,))
                if len(hits) > limit
                else None
            )
            return Page(page_hits, next_cursor)

    def list_evidence(
        self, workspace_id: str, document_id: str, *, limit: int = 50, cursor: str | None = None,
    ) -> Page[NodeHit, str]:
        limit = _bounded_limit(limit)
        params_hash = _params_digest({"document_id": document_id})
        with self._commits.pinned_pointer(workspace_id, document_id) as pointer:
            active = (pointer,) if pointer is not None and pointer.status != "DELETED" else ()
            snapshot_hash = _pointers_digest(active)
            after = (
                _decode_cursor(
                    cursor,
                    op="list_evidence",
                    workspace_id=workspace_id,
                    params_hash=params_hash,
                    snapshot_hash=snapshot_hash,
                    key_len=1,
                )
                if cursor is not None
                else None
            )
            if not active:
                return Page((), None)
            doc = self._snapshot_doc(active[0])
            if doc is None:
                return Page((), None)
            hits = sorted(
                (
                    NodeHit(
                        VersionedEndpoint(
                            workspace_id=workspace_id, document_id=doc.document_id,
                            source_version=doc.source_version, published_version=doc.published_version,
                            endpoint=EndpointRef(kind="evidence", id=ev.id),
                        ),
                        ev,
                    )
                    for ev in doc.evidence
                ),
                key=lambda h: (h.reference.endpoint.id,),
            )
            if after is not None:
                hits = [h for h in hits if (h.reference.endpoint.id,) > after]
            page_hits = tuple(hits[:limit])
            next_cursor = (
                _encode_cursor("list_evidence", workspace_id, params_hash, snapshot_hash, (page_hits[-1].reference.endpoint.id,))
                if len(hits) > limit
                else None
            )
            return Page(page_hits, next_cursor)

    def resolve_sheet(self, workspace_id: str, document_id: str, reference: str | int | None) -> NodeHit | None:
        with self._commits.pinned_pointer(workspace_id, document_id) as pointer:
            if pointer is None or pointer.status == "DELETED":
                return None
            doc = self._snapshot_doc(pointer)
            if doc is None:
                return None
            match = None
            if reference is None:
                if len(doc.sheets) == 1:
                    match = doc.sheets[0]
            elif type(reference) is int:
                match = next((s for s in doc.sheets if s.source_sheet == reference), None)
            elif isinstance(reference, str):
                match = next((s for s in doc.sheets if s.id == reference or s.name == reference), None)
            if match is None:
                return None
            return NodeHit(
                VersionedEndpoint(
                    workspace_id=workspace_id, document_id=doc.document_id,
                    source_version=doc.source_version, published_version=doc.published_version,
                    endpoint=EndpointRef(kind="sheet", id=match.id),
                ),
                match,
            )

    def resolve_evidence(self, workspace_id: str, reference: VersionedEndpoint) -> NodeHit | None:
        if workspace_id != reference.workspace_id:
            raise ValueError("Knowledge Map reference belongs to another workspace")
        with self._commits.pinned_pointer(workspace_id, reference.document_id) as pointer:
            if pointer is None or pointer.status == "DELETED":
                return None
            if (pointer.source_version, pointer.published_version) != (
                reference.source_version, reference.published_version,
            ):
                return None
            doc = self._snapshot_doc(pointer)
            if doc is None:
                return None
            kind = reference.endpoint.kind
            eid = reference.endpoint.id
            if kind == "section":
                node = next((s for s in doc.sections if s.id == eid), None)
            elif kind == "evidence":
                node = next((e for e in doc.evidence if e.id == eid), None)
            elif kind == "block":
                node = next((b for b in doc.blocks if b.id == eid), None)
            elif kind == "sheet":
                node = next((s for s in doc.sheets if s.id == eid), None)
            elif kind == "column":
                for sheet in doc.sheets:
                    col = next((c for c in sheet.columns if c.id == eid), None)
                    if col is not None:
                        return NodeHit(reference, col, sheet_id=sheet.id)
                return None
            else:
                return None
            return None if node is None else NodeHit(reference, node)

    def resolve_index_input(
        self,
        workspace_id: str,
        document_id: str,
        *,
        source_version: str,
        published_version: str,
        input_id: str,
        index_generation: str | None = None,
    ) -> NodeHit | None:
        with self._commits.pinned_pointer(workspace_id, document_id) as pointer:
            if pointer is None or pointer.status == "DELETED":
                return None
            if (pointer.source_version, pointer.published_version) != (source_version, published_version):
                return None
            if index_generation is not None and index_generation not in {
                pointer.dense_generation, pointer.bm25_generation,
            }:
                return None
            doc = self._snapshot_doc(pointer)
            if doc is None:
                return None
            ev = next((e for e in doc.evidence if input_id in e.embedding_input_ids), None)
            if ev is None:
                return None
            ref = VersionedEndpoint(
                workspace_id=workspace_id, document_id=doc.document_id,
                source_version=doc.source_version, published_version=doc.published_version,
                endpoint=EndpointRef(kind="evidence", id=ev.id),
            )
            return NodeHit(ref, ev)

    def relationships(
        self,
        workspace_id: str,
        reference: VersionedEndpoint,
        *,
        limit: int = 50,
        cursor: str | None = None,
    ) -> Page[RelationshipHit, str]:
        limit = _bounded_limit(limit)
        params_hash = _params_digest(reference.model_dump(mode="json"))
        with self._commits.pinned_workspace_pointers(workspace_id) as pointers:
            snapshot_hash = _pointers_digest(pointers)
            after = (
                _decode_cursor(
                    cursor,
                    op="relationships",
                    workspace_id=workspace_id,
                    params_hash=params_hash,
                    snapshot_hash=snapshot_hash,
                    key_len=1,
                )
                if cursor is not None
                else None
            )
            if reference.workspace_id != workspace_id:
                return Page((), None)
            if self.resolve_evidence(workspace_id, reference) is None:
                return Page((), None)
            pointer = next((p for p in pointers if p.document_id == reference.document_id), None)
            if pointer is None or pointer.status == "DELETED":
                return Page((), None)
            doc = self._snapshot_doc(pointer)
            if doc is None:
                return Page((), None)
            hits: list[RelationshipHit] = [
                RelationshipHit(f"local:{idx}", edge)
                for idx, edge in enumerate(doc.edges)
                if edge.source == reference.endpoint or edge.target == reference.endpoint
            ]
            for link_id, edge in self._map.list_verified_relationships(
                workspace_id, reference.document_id, reference.endpoint,
            ):
                if (
                    edge.source.workspace_id != workspace_id
                    or edge.target.workspace_id != workspace_id
                    or not edge.verification_ref
                ):
                    continue
                if (
                    self.resolve_evidence(workspace_id, edge.source) is None
                    or self.resolve_evidence(workspace_id, edge.target) is None
                ):
                    continue
                hits.append(RelationshipHit(f"verified:{link_id}", edge))
            hits.sort(key=lambda h: (h.id,))
            if after is not None:
                hits = [h for h in hits if (h.id,) > after]
            page_hits = tuple(hits[:limit])
            next_cursor = (
                _encode_cursor("relationships", workspace_id, params_hash, snapshot_hash, (page_hits[-1].id,))
                if len(hits) > limit
                else None
            )
            return Page(page_hits, next_cursor)

    def capabilities(self, workspace_id: str, document_id: str) -> SourceSummary | None:
        """Resolve committed capabilities strictly from CommitPointer and pre-commit generations."""
        with self._commits.pinned_pointer(workspace_id, document_id) as pointer:
            if pointer is None or pointer.status == "DELETED":
                return None
            summary = self._map.get_snapshot(
                workspace_id,
                document_id,
                pointer.source_version,
                pointer.published_version,
                digest=pointer.knowledge_map_digest,
            )
            if summary is None:
                return None
            dense = (
                IndexRef(
                    status=pointer.dense_status,
                    generation=pointer.dense_generation,
                    digest=pointer.dense_digest,
                    indexed_count=summary.dense.indexed_count,
                )
                if pointer.dense_generation
                else IndexRef(reason="dense_publication_unavailable")
            )
            bm25 = (
                IndexRef(
                    status=pointer.bm25_status,
                    generation=pointer.bm25_generation,
                    digest=pointer.bm25_digest,
                    indexed_count=summary.bm25.indexed_count,
                )
                if pointer.bm25_generation
                else IndexRef(reason="bm25_publication_unavailable")
            )
            dataset = summary.dataset
            if dataset is not None and self._registry is not None and pointer.dataset_id is not None:
                reg = self._registry.get_dataset_generation(
                    workspace_id,
                    pointer.dataset_id,
                    artifact_id=pointer.dataset_artifact_id or dataset.artifact_id,
                    source_version=pointer.source_version,
                )
                if reg is None:
                    caps = replace(
                        dataset.capabilities,
                        schema_discovery=False,
                        record_streaming=False,
                        column_projection=False,
                        pagination=False,
                        dense_discovery=False,
                        lexical_discovery=False,
                        exact_calculations=False,
                    )
                else:
                    caps = replace(
                        reg.capabilities,
                        dense_discovery=dense.generation is not None,
                        lexical_discovery=bm25.generation is not None,
                    )
                dataset = dataset.model_copy(update={"capabilities": caps})
            return summary.model_copy(update={"dense": dense, "bm25": bm25, "dataset": dataset})

    def get_dataset_schema(
        self, workspace_id: str, document_id: str, sheet_ref: str | int | None = None,
    ) -> tuple[SheetProfile, tuple[str, ...]] | None:
        with self._commits.pinned_pointer(workspace_id, document_id) as pointer:
            if pointer is None or pointer.status == "DELETED" or pointer.dataset_id is None or self._provider is None:
                return None
            return self._provider.get_schema(
                workspace_id,
                pointer.dataset_id,
                sheet_ref,
                expected_artifact_id=pointer.dataset_artifact_id,
                expected_source_version=pointer.source_version,
            )

    def read_dataset_page(
        self,
        workspace_id: str,
        document_id: str,
        sheet_ref: str | int | None = None,
        *,
        page_size: int = 100,
        cursor: str | None = None,
    ) -> RecordPage | None:
        with self._commits.pinned_pointer(workspace_id, document_id) as pointer:
            if pointer is None or pointer.status == "DELETED" or pointer.dataset_id is None or self._provider is None:
                return None
            return self._provider.read_page(
                workspace_id,
                pointer.dataset_id,
                sheet_ref,
                page_size=page_size,
                cursor=cursor,
                expected_artifact_id=pointer.dataset_artifact_id,
                expected_source_version=pointer.source_version,
            )


__all__ = ["CommittedSnapshotReader", "PublicationCommitStore"]
