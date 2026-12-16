"""Durable, authenticated-encrypted queue for a single local learning worker."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from filelock import FileLock

Job = tuple[str, str, tuple[tuple[int, int], ...], bytes, int]
QueueResult = Literal["accepted", "duplicate", "full"]
DEFAULT_DISK_QUEUE_BYTES = 1024 * 1024 * 1024


class DiskLearningQueue:
    """Only ciphertext and keyed digests enter SQLite; one active job in RAM.

    A row remains pending until learning succeeds. SQLite serializes durable
    inserts/acks; filesystem and encryption work can run in a thread.
    """

    @staticmethod
    def path_for(database: str | Path) -> Path:
        return Path(str(Path(database).resolve()) + ".learning-queue.sqlite3")

    @classmethod
    def checked_path(cls, database: str | Path, key_file: str | Path) -> Path:
        path = cls.path_for(database)
        reserved = {Path(database).resolve(), Path(key_file).resolve()}
        # Validate every file either SQLite or the owner lock can create or
        # truncate. A configured key path must not become a rollback journal.
        files = {
            Path(str(path) + suffix).resolve()
            for suffix in ("", ".lock", "-journal", "-wal", "-shm")
        }
        if files & reserved:
            raise ValueError("Learning queue and sidecars must be separate from database and key")
        return path

    def __init__(
        self,
        path: Path,
        key: bytes,
        max_bytes: int = DEFAULT_DISK_QUEUE_BYTES,
        *,
        producer_only: bool = False,
    ):
        if len(key) != 32 or max_bytes <= 0:
            raise ValueError("Invalid learning queue key or budget")
        self.max_bytes = max_bytes
        self._cipher = AESGCM(hmac.digest(key, b"privaite/learning-queue/v1/encryption", "sha256"))
        self._digest_key = hmac.digest(key, b"privaite/learning-queue/v1/dedup", "sha256")
        self._coverage_digest_key = hmac.digest(
            key, b"privaite/learning-queue/v1/coverage-dedup", "sha256"
        )
        self._lock = threading.Lock()
        self._producer_only = producer_only
        # Exactly one worker may consume the same queue, across processes.
        self._owner = (
            None if producer_only else FileLock(str(path) + ".lock", timeout=0, thread_local=False)
        )
        if self._owner is not None:
            self._owner.acquire()
        try:
            if not producer_only and not path.exists():
                with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"):
                    pass
            self._db = sqlite3.connect(
                path.resolve().as_uri() + "?mode=rw", uri=True, check_same_thread=False
            )
        except BaseException:
            if self._owner is not None:
                self._owner.release()
            raise
        try:
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.execute("PRAGMA secure_delete=ON")
            if producer_only:
                check = hmac.digest(key, b"privaite/learning-queue/v1/identity", "sha256")
                row = self._db.execute("SELECT keycheck FROM identity").fetchone()
                if row is None or not hmac.compare_digest(row[0], check):
                    raise ValueError("Learning queue key mismatch")
                row = self._db.execute("SELECT budget FROM queue_meta WHERE id=1").fetchone()
                if row is None or row[0] != max_bytes:
                    raise ValueError("Shared learning queue budget mismatch")
            else:
                self._db.execute("PRAGMA journal_mode=DELETE")
                self._initialize(key)
        except BaseException:
            self._db.close()
            if self._owner is not None:
                self._owner.release()
            raise

    def _initialize(self, key: bytes) -> None:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._db.execute("CREATE TABLE IF NOT EXISTS identity (keycheck BLOB NOT NULL)")
            check = hmac.digest(key, b"privaite/learning-queue/v1/identity", "sha256")
            row = self._db.execute("SELECT keycheck FROM identity").fetchone()
            if row is None:
                if self._db.execute("SELECT 1 FROM sqlite_master WHERE name='jobs'").fetchone():
                    raise ValueError("Learning queue identity missing")
                self._db.execute("INSERT INTO identity VALUES (?)", (check,))
            elif not hmac.compare_digest(row[0], check):
                raise ValueError("Learning queue key mismatch")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS jobs ("
                "seq INTEGER PRIMARY KEY, digest BLOB NOT NULL UNIQUE, "
                "payload BLOB NOT NULL, size INTEGER NOT NULL, "
                "attempts INTEGER NOT NULL DEFAULT 0, ready_at REAL NOT NULL DEFAULT 0)"
            )
            # Transactional counters stay correct across independent producer
            # connections and the single consumer. Reconcile old queues once.
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS queue_meta (id INTEGER PRIMARY KEY CHECK(id=1), "
                "budget INTEGER NOT NULL, jobs INTEGER NOT NULL, bytes INTEGER NOT NULL)"
            )
            self._db.execute(
                "INSERT OR REPLACE INTO queue_meta "
                "SELECT 1, ?, COUNT(*), COALESCE(SUM(size),0) FROM jobs",
                (self.max_bytes,),
            )
            self._db.execute(
                "CREATE TRIGGER IF NOT EXISTS queue_insert AFTER INSERT ON jobs BEGIN "
                "UPDATE queue_meta SET jobs=jobs+1, bytes=bytes+NEW.size WHERE id=1; END"
            )
            self._db.execute(
                "CREATE TRIGGER IF NOT EXISTS queue_delete AFTER DELETE ON jobs BEGIN "
                "UPDATE queue_meta SET jobs=jobs-1, bytes=bytes-OLD.size WHERE id=1; END"
            )

    @property
    def pending_jobs(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT jobs FROM queue_meta WHERE id=1").fetchone()[0])

    @property
    def pending_bytes(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT bytes FROM queue_meta WHERE id=1").fetchone()[0])

    def digest(
        self, text: str, language: str, coverage: tuple[tuple[int, int], ...] | None = None
    ) -> bytes:
        # Shared proxies can have different rule coverage of identical text.
        # A distinct job is necessary when one proxy left a gap the other did
        # not. Domain-separate this encoding from existing local/API jobs.
        digest = hashlib.blake2b(
            key=self._digest_key if coverage is None else self._coverage_digest_key,
            digest_size=32,
        )
        if coverage is not None:
            digest.update(len(coverage).to_bytes(8, "big"))
            for start, end in coverage:
                digest.update(start.to_bytes(8, "big"))
                digest.update(end.to_bytes(8, "big"))
        digest.update(language.encode())
        digest.update(b"\0")
        digest.update(text.encode())
        return digest.digest()

    def put(
        self, text: str, language: str, coverage: tuple[tuple[int, int], ...], digest: bytes
    ) -> QueueResult:
        return self.put_many([(text, language, coverage, digest)])[0]

    def put_many(
        self, items: Sequence[tuple[str, str, tuple[tuple[int, int], ...], bytes]]
    ) -> list[QueueResult]:
        sealed: list[tuple[bytes, bytes, int]] = []
        for text, language, coverage, digest in items:
            plain = json.dumps([text, language, coverage], ensure_ascii=False).encode()
            nonce = os.urandom(12)
            data = nonce + self._cipher.encrypt(nonce, plain, digest)
            # Conservative per-record metadata/page overhead, in addition to ciphertext.
            sealed.append((digest, data, len(data) + 512))
        results: list[QueueResult] = []
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            for digest, data, size in sealed:
                if self._db.execute("SELECT 1 FROM jobs WHERE digest=?", (digest,)).fetchone():
                    results.append("duplicate")
                    continue
                budget, pending = self._db.execute(
                    "SELECT budget, bytes FROM queue_meta WHERE id=1"
                ).fetchone()
                if pending + size > min(self.max_bytes, budget):
                    results.append("full")
                    continue
                self._db.execute(
                    "INSERT INTO jobs(digest,payload,size) VALUES (?,?,?)", (digest, data, size)
                )
                results.append("accepted")
        return results

    def get(self) -> Job | None:
        if self._producer_only:
            raise RuntimeError("Learning queue producer cannot consume jobs")
        with self._lock:
            row = self._db.execute(
                "SELECT digest,payload,size FROM jobs WHERE ready_at<=? ORDER BY seq LIMIT 1",
                (time.time(),),
            ).fetchone()
        if row is None:
            return None
        digest, data, size = row
        try:
            text, language, spans = json.loads(self._cipher.decrypt(data[:12], data[12:], digest))
            coverage = tuple((int(start), int(end)) for start, end in spans)
            return text, language, coverage, digest, size
        except Exception:
            # Preserve a damaged record for operator inspection, without blocking
            # other jobs or exposing ciphertext/plaintext via the exception.
            self.retry(digest)
            raise ValueError("Learning queue record unavailable") from None

    def ack(self, digest: bytes) -> None:
        if self._producer_only:
            raise RuntimeError("Learning queue producer cannot acknowledge jobs")
        with self._lock, self._db:
            self._db.execute("DELETE FROM jobs WHERE digest=?", (digest,))

    def retry(self, digest: bytes) -> None:
        if self._producer_only:
            raise RuntimeError("Learning queue producer cannot retry jobs")
        with self._lock, self._db:
            self._db.execute(
                "UPDATE jobs SET attempts=attempts+1, ready_at=? + "
                "MIN(60, 1 << MIN(attempts, 6)) WHERE digest=?",
                (time.time(), digest),
            )

    def close(self) -> None:
        with self._lock:
            try:
                self._db.close()
            finally:
                if self._owner is not None:
                    self._owner.release()
