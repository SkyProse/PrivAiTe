from __future__ import annotations

import asyncio
import threading
import time

from privaite.pii.adaptive import AdaptiveQueueProducer
from privaite.pii.learning_queue import DiskLearningQueue

KEY = b"k" * 32


def make(tmp_path, **kwargs):
    path = tmp_path / "queue"
    consumer = DiskLearningQueue(path, KEY)
    producer = AdaptiveQueueProducer(
        DiskLearningQueue(path, KEY, producer_only=True), lambda: True, lambda: b"s", **kwargs
    )
    return consumer, producer


async def test_submit_does_not_wait_for_the_durable_write(tmp_path):
    consumer, producer = make(tmp_path)
    gate = threading.Event()
    real = producer.queue.put_many

    def slow(items):
        gate.wait(10)
        return real(items)

    producer.queue.put_many = slow
    try:
        started = time.perf_counter()
        for index in range(50):
            assert await producer.submit_async(f"synthetic text {index}", "en", [])
        elapsed = time.perf_counter() - started
        assert elapsed < 1.0
        assert consumer.pending_jobs == 0
        assert producer.stats()["buffered_bytes"] > 0
        gate.set()
        assert await producer.flush()
        assert consumer.pending_jobs == 50
        assert producer.accepted == 50 and producer.dropped == 0
        assert producer.stats()["buffered_bytes"] == 0
    finally:
        gate.set()
        await producer.close()
        consumer.close()


async def test_writes_are_batched_in_one_transaction(tmp_path):
    consumer, producer = make(tmp_path)
    batches: list[int] = []
    gate = threading.Event()
    real = producer.queue.put_many

    def record(items):
        gate.wait(10)
        batches.append(len(items))
        return real(items)

    producer.queue.put_many = record
    try:
        for index in range(20):
            await producer.submit_async(f"synthetic batch {index}", "en", [])
        gate.set()
        assert await producer.flush()
        assert sum(batches) == 20
        assert len(batches) < 20
    finally:
        gate.set()
        await producer.close()
        consumer.close()


def test_put_many_reports_each_job(tmp_path):
    queue = DiskLearningQueue(tmp_path / "queue", KEY, max_bytes=2048)
    try:
        first = ("a" * 10, "en", (), queue.digest("a" * 10, "en"))
        big = ("x" * 3000, "en", (), queue.digest("x" * 3000, "en"))
        assert queue.put_many([first, first, big]) == ["accepted", "duplicate", "full"]
    finally:
        queue.close()


async def test_full_buffer_drops_and_never_raises(tmp_path):
    consumer, producer = make(tmp_path, buffer_bytes=600)
    gate = threading.Event()
    real = producer.queue.put_many
    producer.queue.put_many = lambda items: (gate.wait(10), real(items))[1]
    try:
        results = [await producer.submit_async("y" * 200 + str(i), "en", []) for i in range(6)]
        assert results[0] is True
        assert results.count(False) >= 1
        assert producer.dropped == results.count(False)
    finally:
        gate.set()
        await producer.close()
        consumer.close()


async def test_failed_write_is_counted_and_retried_on_resubmit(tmp_path):
    consumer, producer = make(tmp_path)
    real = producer.queue.put_many
    state = {"fail": True}

    def flaky(items):
        if state["fail"]:
            raise RuntimeError("synthetic disk failure")
        return real(items)

    producer.queue.put_many = flaky
    try:
        assert await producer.submit_async("synthetic retry text", "en", [])
        assert await producer.flush()
        assert producer.errors == 1 and producer.dropped == 1 and producer.accepted == 0
        state["fail"] = False
        assert await producer.submit_async("synthetic retry text", "en", [])
        assert await producer.flush()
        assert producer.accepted == 1 and consumer.pending_jobs == 1
    finally:
        await producer.close()
        consumer.close()


async def test_close_flushes_buffered_jobs(tmp_path):
    consumer, producer = make(tmp_path)
    try:
        for index in range(10):
            await producer.submit_async(f"synthetic close {index}", "en", [])
        await producer.close()
        assert consumer.pending_jobs == 10
    finally:
        consumer.close()


async def test_jobs_survive_a_restart_with_no_consumer_running(tmp_path):
    consumer, producer = make(tmp_path)
    consumer.close()
    started = time.perf_counter()
    for index in range(30):
        assert await producer.submit_async(f"synthetic restart {index}", "en", [])
    assert time.perf_counter() - started < 1.0
    await producer.close()
    reopened = DiskLearningQueue(tmp_path / "queue", KEY)
    try:
        assert reopened.pending_jobs == 30
    finally:
        reopened.close()


async def test_close_with_a_stalled_writer_times_out_without_double_counting(tmp_path):
    consumer, producer = make(tmp_path)
    stall = threading.Event()
    real = producer.queue.put_many
    producer.queue.put_many = lambda items: (stall.wait(10), real(items))[1]
    try:
        for index in range(70):
            assert await producer.submit_async(f"synthetic stalled {index}", "en", [])
        started = time.perf_counter()
        await producer.close(timeout=0.3)
        assert time.perf_counter() - started < 3.0
        held = producer.unconfirmed_at_shutdown
        assert held >= 1
        assert producer.dropped + held == 70
        assert producer.accepted == 0
        dropped = producer.dropped
        stall.set()
        producer._writer.join(5)
        assert not producer._writer.is_alive()
        assert producer.accepted == held and producer.dropped == dropped
    finally:
        stall.set()
        consumer.close()


async def test_close_does_not_wait_for_the_queue_lock_a_stalled_write_holds(tmp_path):
    consumer, producer = make(tmp_path)
    try:
        producer.queue._lock.acquire()
        for index in range(5):
            assert await producer.submit_async(f"synthetic locked {index}", "en", [])
        await asyncio.sleep(0.2)
        started = time.perf_counter()
        await producer.close(timeout=0.3)
        assert time.perf_counter() - started < 3.0
        held = producer.unconfirmed_at_shutdown
        assert held >= 1
        assert producer.dropped + held == 5
        dropped = producer.dropped
        producer.queue._lock.release()
        producer._writer.join(5)
        assert not producer._writer.is_alive()
        assert producer.accepted == held and producer.dropped == dropped
        assert consumer.pending_jobs == held
    finally:
        consumer.close()


async def test_writer_metrics_measure_time_to_durable_write(tmp_path):
    consumer, producer = make(tmp_path)
    gate = threading.Event()
    real = producer.queue.put_many
    producer.queue.put_many = lambda items: (gate.wait(10), real(items))[1]
    try:
        assert await producer.submit_async("synthetic metrics text", "en", [])
        await asyncio.sleep(0.25)
        gate.set()
        assert await producer.flush()
        stats = producer.stats()
        assert stats["write_batches"] == 1
        assert stats["enqueue_delay_ms_max"] >= 200
        assert stats["write_ms_max"] >= 200
    finally:
        gate.set()
        await producer.close()
        consumer.close()
