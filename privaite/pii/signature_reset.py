"""One-time, operator-confirmed cleanup of legacy adaptive signatures."""

from __future__ import annotations

import hmac
import os
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

from filelock import FileLock

from privaite.pii.learning_queue import DiskLearningQueue
from privaite.pii.signatures import SignatureStore

MIGRATION = "content-address-signatures-v1"


def reset_legacy_signatures(database: Path, key_file: Path, backup: Path | None = None) -> dict:
    """Preview when backup is None; otherwise reset once after an exclusive snapshot.

    All proxies and the learner must be stopped by the operator. The queue lock
    prevents a consumer starting, but does not establish that producers stopped.
    """
    database, key_file = database.resolve(), key_file.resolve()
    if database == key_file or not database.is_file():
        raise ValueError("An existing signature database and separate key are required")
    key = key_file.read_bytes()
    queue = DiskLearningQueue.checked_path(database, key_file)
    if backup is None:
        with SignatureStore(str(database), key, read_only=True) as store:
            counts = store.counts_by_kind()
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("Signature database integrity check failed")
            has_markers = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='maintenance_migrations'"
            ).fetchone()
            done = bool(
                has_markers
                and db.execute(
                    "SELECT 1 FROM maintenance_migrations WHERE name=?", (MIGRATION,)
                ).fetchone()
            )
        return {
            "migration": MIGRATION,
            "already_done": done,
            "by_kind": counts,
            "total": sum(counts.values()),
            "applied": False,
        }
    if backup is not None:
        backup = backup.resolve()
        reserved = {database, key_file, queue, Path(str(database) + ".reset.lock")}
        reserved |= {
            Path(str(p) + s)
            for p in (database, queue)
            for s in ("-wal", "-shm", "-journal", ".lock")
        }
        if backup in reserved:
            raise ValueError("Backup must be a separate file")
    with ExitStack() as stack:
        stack.enter_context(FileLock(str(queue) + ".lock", timeout=0))
        stack.enter_context(FileLock(str(database) + ".reset.lock", timeout=0))
        if queue.exists():
            q = stack.enter_context(
                closing(sqlite3.connect(queue.resolve().as_uri() + "?mode=rw", uri=True))
            )
            q.execute("BEGIN IMMEDIATE")
            expected = hmac.digest(key, b"privaite/learning-queue/v1/identity", "sha256")
            row = q.execute("SELECT keycheck FROM identity").fetchone()
            if row is None or not hmac.compare_digest(row[0], expected):
                raise ValueError("Learning queue key mismatch")
            if q.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]:
                raise ValueError("Learning queue is not empty")
        with SignatureStore(str(database), key, read_only=True) as store:
            counts = store.counts_by_kind()
        db = stack.enter_context(closing(sqlite3.connect(database.as_uri() + "?mode=rw", uri=True)))
        db.execute("BEGIN IMMEDIATE")
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Signature database integrity check failed")
        has_markers = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='maintenance_migrations'"
        ).fetchone()
        done = bool(
            has_markers
            and db.execute(
                "SELECT 1 FROM maintenance_migrations WHERE name=?", (MIGRATION,)
            ).fetchone()
        )
        # Recount under the write lock so the preview reflects the transaction.
        counts = dict(db.execute("SELECT kind, COUNT(*) FROM signatures GROUP BY kind"))
        result = {
            "migration": MIGRATION,
            "already_done": done,
            "by_kind": counts,
            "total": sum(counts.values()),
            "applied": False,
        }
        if backup is None or done:
            return result
        fd = os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        try:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as source:
                with closing(sqlite3.connect(backup)) as dest:
                    source.backup(dest)
                    if dest.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                        raise ValueError("Backup integrity check failed")
            db.execute("CREATE TABLE IF NOT EXISTS maintenance_migrations (name TEXT PRIMARY KEY)")
            db.execute("DELETE FROM signatures")
            db.execute("INSERT INTO maintenance_migrations(name) VALUES (?)", (MIGRATION,))
            db.commit()
        except BaseException:
            db.rollback()
            # Preserve even a possibly incomplete backup: a commit failure can
            # be ambiguous and deleting the only snapshot could lose recovery.
            raise
        result["applied"] = True
        return result
