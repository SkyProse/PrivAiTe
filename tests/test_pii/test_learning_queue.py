import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from filelock import Timeout

from privaite.pii.learning_queue import DiskLearningQueue


def test_queue_path_and_sidecars_cannot_alias_key(tmp_path):
    db = tmp_path / "signatures.db"
    queue = DiskLearningQueue.path_for(db)
    for suffix in ("", ".lock", "-journal", "-wal", "-shm"):
        key = queue.with_name(queue.name + suffix)
        with pytest.raises(ValueError, match="separate"):
            DiskLearningQueue.checked_path(db, key)


def test_encrypted_queue_is_bounded_and_survives_restart(tmp_path):
    path = tmp_path / "queue"
    key = os.urandom(32)
    text = "synthetic private document"
    queue = DiskLearningQueue(path, key, max_bytes=2048)
    try:
        digest = queue.digest(text, "en")
        assert queue.put(text, "en", ((0, 9),), digest) == "accepted"
        assert queue.put(text, "en", (), digest) == "duplicate"
        assert queue.put("x" * 3000, "en", (), queue.digest("x" * 3000, "en")) == "full"
        assert queue.pending_jobs == 1
        assert text.encode() not in path.read_bytes()
        with pytest.raises(Timeout):
            DiskLearningQueue(path, key)
    finally:
        queue.close()
    with pytest.raises(ValueError, match="key mismatch"):
        DiskLearningQueue(path, os.urandom(32))
    queue = DiskLearningQueue(path, key)
    try:
        assert queue.pending_jobs == 1
        job = queue.get()
        assert job is not None and job[:4] == (text, "en", ((0, 9),), digest)
        queue.ack(digest)
        assert queue.pending_jobs == queue.pending_bytes == 0
        assert queue.get() is None
        assert text.encode() not in path.read_bytes()
    finally:
        queue.close()


def test_multiple_producers_share_budget_and_one_consumer(tmp_path):
    path = tmp_path / "shared-queue"
    key = os.urandom(32)
    consumer = DiskLearningQueue(path, key, max_bytes=1800)
    first = DiskLearningQueue(path, key, max_bytes=1800, producer_only=True)
    second = DiskLearningQueue(path, key, max_bytes=1800, producer_only=True)
    try:
        with pytest.raises(Timeout):
            DiskLearningQueue(path, key)
        with pytest.raises(ValueError, match="budget"):
            DiskLearningQueue(path, key, max_bytes=1801, producer_only=True)
        text = "synthetic shared job " + "x" * 800
        with ThreadPoolExecutor(2) as workers:
            outcomes = list(
                workers.map(lambda q: q.put(text, "en", (), q.digest(text, "en")), (first, second))
            )
        assert sorted(outcomes) == ["accepted", "duplicate"]
        other = "another job " + "y" * 800
        assert second.put(other, "en", (), second.digest(other, "en")) == "full"
        assert first.pending_jobs == second.pending_jobs == consumer.pending_jobs == 1
        with pytest.raises(RuntimeError):
            first.get()
        consumer.ack(first.digest(text, "en"))
        assert first.pending_jobs == second.pending_bytes == 0
        consumer.close()
        assert second.put(other, "en", (), second.digest(other, "en")) == "accepted"
        consumer = DiskLearningQueue(path, key, max_bytes=1800)
        assert consumer.get()[0] == other
        assert other.encode() not in path.read_bytes()
    finally:
        first.close()
        second.close()
        consumer.close()
