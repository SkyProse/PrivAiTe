"""Background learning for a local instance."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from privaite.pii.allow_list import AllowRule, content_address_spans, in_content_address
from privaite.pii.detector_base import PIIDetector
from privaite.pii.entity import PIIEntity
from privaite.pii.learning_queue import DiskLearningQueue, Job, QueueResult
from privaite.pii.signatures import SignatureStore

logger = logging.getLogger(__name__)

FAST_EXCLUDED_ENTITY_TYPES = frozenset({"DATE_TIME"})
BUFFER_BYTES = 16 * 1024 * 1024
BATCH_JOBS = 64


@dataclass(frozen=True)
class _Pending:
    text: str
    language: str
    coverage: tuple[tuple[int, int], ...]
    digest: bytes
    key: tuple[bytes, bytes]
    remembered: tuple[tuple[int, int], ...]
    size: int
    queued_at: float


def _found_by_cue_only(entity: PIIEntity) -> bool:
    """Whether the rules report this value only next to the word that names it.

    The learner skips what the foreground already covers, which is right for a
    value that a rule finds anywhere. A plate or a device number that needs its
    cue would then never be learned, and its next mention without the cue would
    go out in clear, so for the learner it does not count as covered.
    """
    if entity.entity_type == "LICENSE_PLATE":
        from privaite.pii.recognizer_license_plate import is_distinctive_plate

        return not is_distinctive_plate(entity.text)
    if entity.entity_type in ("IMEI", "ICCID"):
        from privaite.pii.recognizer_device_id import is_distinctive_device_id

        return not is_distinctive_device_id(entity.entity_type, entity.text)
    return False


def _coverage(effective_spans: Sequence[PIIEntity]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((e.start, e.end) for e in effective_spans if not _found_by_cue_only(e)))


def _covers(current: tuple[tuple[int, int], ...], previous: tuple[tuple[int, int], ...]) -> bool:
    """A prior job covers every current gap if all its covered spans remain."""
    index = 0
    for left, right in previous:
        while index < len(current) and current[index][1] <= left:
            index += 1
        if index == len(current) or current[index][0] > left or current[index][1] < right:
            return False
    return True


class AdaptiveQueueProducer:
    """Submit encrypted work to a different process; never load or run a model.

    A request never waits for the durable write: a job goes into a bounded
    in-memory buffer and one writer thread commits it in batches. A job still in
    the buffer is lost if the process dies. On shutdown, close() waits up to
        imeout for the buffer to drain, counts what is still unwritten as dropped,
    then waits up to 	imeout more for the writer. A batch the writer still holds then is
    reported as unconfirmed, not dropped: its outcome is counted when the write ends, and
    the writer, not close(), closes the connection. Learning is best effort and never
    gates a response.
    """

    def __init__(
        self,
        queue: DiskLearningQueue,
        learning_enabled: Callable[[], bool],
        settings: Callable[[], bytes],
        *,
        buffer_bytes: int = BUFFER_BYTES,
    ) -> None:
        self.queue = queue
        self._learning_enabled = learning_enabled
        self._settings = settings
        self._submitted: OrderedDict[tuple[bytes, bytes], tuple[tuple[int, int], ...]] = (
            OrderedDict()
        )
        self.accepted = self.dropped = self.errors = 0
        self.write_batches = 0
        self.unconfirmed_at_shutdown = 0
        self.write_ms_max = 0.0
        self.enqueue_delay_ms_max = 0.0
        self._buffer_limit = buffer_bytes
        self._buffer: deque[_Pending] = deque()
        self._buffered = 0
        self._writing = 0
        self._closing = False
        self._cond = threading.Condition()
        self._writer: threading.Thread | None = None

    async def submit_async(
        self, text: str, language: str, effective_spans: Sequence[PIIEntity]
    ) -> bool:
        if not self._learning_enabled():
            return False
        coverage = _coverage(effective_spans)
        digest = self.queue.digest(text, language, coverage)
        # A signature commit may extend coverage on an exact replay. The
        # previous job already learns all those gaps. Retain only a bounded
        # number of offsets per memo entry; big coverage sets use exact hashes.
        remember_spans = len(coverage) <= 64
        key = (self.queue.digest(text, language) if remember_spans else digest, self._settings())
        remembered = coverage if remember_spans else ()
        size = len(text) + 64 * len(coverage) + 256
        with self._cond:
            previous = self._submitted.get(key)
            if previous is not None and (not remember_spans or _covers(coverage, previous)):
                self._submitted.move_to_end(key)
                return False
            if self._closing or self._buffered + size > self._buffer_limit:
                self.dropped += 1
                return False
            self._submitted[key] = remembered
            if len(self._submitted) > 4096:
                self._submitted.popitem(last=False)
            self._buffer.append(
                _Pending(text, language, coverage, digest, key, remembered, size, time.monotonic())
            )
            self._buffered += size
            if self._writer is None:
                self._writer = threading.Thread(
                    target=self._write_loop, name="privaite-learning-writer", daemon=True
                )
                self._writer.start()
            self._cond.notify_all()
        return True

    def _write_loop(self) -> None:
        try:
            self._write_jobs()
        finally:
            self.queue.close()

    def _write_jobs(self) -> None:
        while True:
            with self._cond:
                while not self._buffer and not self._closing:
                    self._cond.wait()
                if not self._buffer:
                    return
                batch = [self._buffer.popleft() for _ in range(min(BATCH_JOBS, len(self._buffer)))]
                self._writing = len(batch)
            results: list[QueueResult] | None
            started = time.monotonic()
            try:
                results = self.queue.put_many(
                    [(job.text, job.language, job.coverage, job.digest) for job in batch]
                )
            except Exception:
                logger.warning("Adaptive learning queue write failed")
                results = None
            finished = time.monotonic()
            with self._cond:
                self.write_batches += 1
                self.write_ms_max = max(self.write_ms_max, (finished - started) * 1000)
                for index, job in enumerate(batch):
                    result = results[index] if results is not None else None
                    if result == "accepted":
                        self.accepted += 1
                    elif result != "duplicate":
                        self.dropped += 1
                        if result is None:
                            self.errors += 1
                        if self._submitted.get(job.key) == job.remembered:
                            del self._submitted[job.key]
                    self._buffered -= job.size
                    if result is not None:
                        delay = (finished - job.queued_at) * 1000
                        self.enqueue_delay_ms_max = max(self.enqueue_delay_ms_max, delay)
                self._writing = 0
                self._cond.notify_all()

    def _drain(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._buffer or self._writing:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
        return True

    async def flush(self, timeout: float = 10.0) -> bool:
        return await asyncio.to_thread(self._drain, timeout)

    def stats(self) -> dict[str, int]:
        return {
            "accepted": self.accepted,
            "dropped": self.dropped,
            "errors": self.errors,
            "buffered_bytes": self._buffered,
            "write_batches": self.write_batches,
            "unconfirmed_at_shutdown": self.unconfirmed_at_shutdown,
            "write_ms_max": int(self.write_ms_max),
            "enqueue_delay_ms_max": int(self.enqueue_delay_ms_max),
            "pending_bytes": self.queue.pending_bytes,
            "disk_queue_jobs": self.queue.pending_jobs,
            "disk_queue_budget": self.queue.max_bytes,
        }

    async def close(self, timeout: float = 10.0) -> None:
        await self.flush(timeout)
        with self._cond:
            self._closing = True
            lost = len(self._buffer)
            self._buffered -= sum(job.size for job in self._buffer)
            self._buffer.clear()
            self.dropped += lost
            self._submitted.clear()
            self._cond.notify_all()
            writer = self._writer
        if writer is None:
            await asyncio.to_thread(self.queue.close)
            if lost:
                logger.warning("Adaptive learning jobs were not written before shutdown")
            return
        # The writer closes the connection when it exits: closing it here would wait
        # for the lock a stalled write still holds, and the timeout would bound nothing.
        await asyncio.to_thread(writer.join, timeout)
        stalled = writer.is_alive()
        if stalled:
            with self._cond:
                self.unconfirmed_at_shutdown = self._writing
        if lost or stalled:
            logger.warning("Adaptive learning jobs were not written before shutdown")


class AdaptiveLearner:
    def __init__(
        self,
        store: SignatureStore,
        model: PIIDetector,
        rules: Sequence[AllowRule],
        protected: frozenset[str],
        *,
        queue_bytes: int = 4 * 1024 * 1024,
        disk_queue: DiskLearningQueue | None = None,
        lock: asyncio.Lock | None = None,
        learning_enabled: Callable[[], bool] = lambda: True,
        detect_model: Callable[[str, str], Awaitable[list[PIIEntity]]] | None = None,
        settings: Callable[[], bytes] | None = None,
        excluded_types: frozenset[str] = frozenset(),
        exempt_content_addresses: bool | Callable[[], bool] = False,
        blocked: frozenset[str] = frozenset(),
    ) -> None:
        self.store = store
        self.model = model
        self.rules = rules
        self.protected = protected
        self._lock = lock
        self._learning_enabled = learning_enabled
        self._detect_model = detect_model
        self._settings = settings
        self._excluded_types = excluded_types
        # A callable keeps the learner in step with in-place config mutation,
        # the same reason the detector fingerprint includes the flag.
        self._exempt_content_addresses = (
            exempt_content_addresses
            if callable(exempt_content_addresses)
            else lambda: exempt_content_addresses
        )
        self._blocked = blocked
        self._budget = queue_bytes
        self._disk_queue = disk_queue
        self._wake = asyncio.Event()
        self._queue: asyncio.Queue[Job | None] = asyncio.Queue()
        self._salt = os.urandom(32)
        self._pending: set[bytes] = set()
        self._learned_jobs: OrderedDict[tuple[bytes, bytes | None], None] = OrderedDict()
        self._pending_bytes = 0
        self.accepted = self.dropped = self.errors = self.learned = self.unsearchable = 0
        self._closed = False
        self._worker = asyncio.create_task(self._run_disk() if disk_queue else self._run())

    @property
    def pending_bytes(self) -> int:
        return self._disk_queue.pending_bytes if self._disk_queue else self._pending_bytes

    def stats(self) -> dict[str, int]:
        stats = {
            "accepted": self.accepted,
            "dropped": self.dropped,
            "errors": self.errors,
            "learned": self.learned,
            "unsearchable": self.unsearchable,
            "pending_bytes": self.pending_bytes,
        }
        if self._disk_queue is not None:
            stats["disk_queue_jobs"] = self._disk_queue.pending_jobs
            stats["disk_queue_budget"] = self._disk_queue.max_bytes
        return stats

    async def submit_async(
        self, text: str, language: str, effective_spans: Sequence[PIIEntity]
    ) -> bool:
        """Durably queue the job without waiting for a model run."""
        return await self.enqueue(text, language, effective_spans) == "accepted"

    async def enqueue(
        self, text: str, language: str, effective_spans: Sequence[PIIEntity]
    ) -> Literal["accepted", "duplicate", "full", "unavailable"]:
        disk = self._disk_queue
        if disk is None:
            dropped = self.dropped
            if self.submit(text, language, effective_spans):
                return "accepted"
            return "full" if self.dropped != dropped else "duplicate"
        if self._closed or self._worker.done() or not self._learning_enabled():
            return "unavailable"
        key = disk.digest(text, language)
        settings = self._settings() if self._settings else None
        if (key, settings) in self._learned_jobs:
            return "duplicate"
        coverage = _coverage(effective_spans)
        try:
            result = await asyncio.to_thread(disk.put, text, language, coverage, key)
        except Exception:
            self.errors += 1
            self.dropped += 1
            logger.warning("Adaptive learning queue write failed")
            return "unavailable"
        if result == "full":
            self.dropped += 1
        if result != "accepted":
            return result
        self.accepted += 1
        self._wake.set()
        return "accepted"

    def submit(
        self,
        text: str,
        language: str,
        effective_spans: Sequence[PIIEntity],
        *,
        refill_detection: bool = False,
    ) -> bool:
        if self._disk_queue is not None:
            raise RuntimeError("Disk learning queue requires async submission")
        if self._closed or not self._learning_enabled():
            return False
        # Account for Unicode storage conservatively, span offsets and queue overhead.
        cost = 512 + 4 * (len(text) + len(language)) + 128 * len(effective_spans)
        if cost + self.pending_bytes > self._budget:
            self.dropped += 1
            return False
        digest = hashlib.blake2b(key=self._salt, digest_size=32)
        digest.update(language.encode())
        digest.update(b"\0")
        digest.update(text.encode())
        key = digest.digest()
        if key in self._pending:
            return False
        if not refill_detection:
            settings = self._settings() if self._settings else None
            if (key, settings) in self._learned_jobs:
                return False
        coverage = _coverage(effective_spans)
        self._pending.add(key)
        self._pending_bytes += cost
        self.accepted += 1
        self._queue.put_nowait((text, language, coverage, key, cost))
        return True

    async def _analyze(self, job: Job) -> bool:
        text, language, coverage, key, cost = job
        try:
            detect = self._detect_model or self.model.detect
            if self._lock is None:
                settings = self._settings() if self._settings else None
                entities = await detect(text, language)
            else:
                async with self._lock:
                    if not self._learning_enabled():
                        return False
                    settings = self._settings() if self._settings else None
                    entities = await detect(text, language)
            if not self._learning_enabled() or (
                self._settings is not None and settings != self._settings()
            ):
                return False
            # A cache refill may need detection again, but not the same learning work.
            learned_key = (key, settings)
            if learned_key in self._learned_jobs:
                return True
            gaps = []
            addresses = content_address_spans(text) if self._exempt_content_addresses() else ()
            for entity in entities:
                if entity.entity_type in self._excluded_types:
                    continue
                start = entity.start
                for left, right in coverage:
                    if right <= start:
                        continue
                    if left > start:
                        break
                    start = max(start, right)
                    if start >= entity.end:
                        break
                if start >= entity.end:
                    continue
                if any(
                    rule.allows(entity.entity_type, text[entity.start : entity.end], self.protected)
                    for rule in self.rules
                ) or in_content_address(entity, addresses, self._blocked):
                    continue
                gaps.append(entity)
            inserted, unsearchable = self.store.learn_gaps(text, gaps)
            self.learned += inserted
            self.unsearchable += unsearchable
            self._learned_jobs[learned_key] = None
            if len(self._learned_jobs) > 4096:
                self._learned_jobs.popitem(last=False)
            return True
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            self.errors += 1
            logger.warning("Adaptive background detection cancelled")
            return False
        except Exception:
            self.errors += 1
            logger.warning("Adaptive background detection failed")
            return False

    async def _run(self) -> None:
        while True:
            job = await self._queue.get()
            try:
                if job is None:
                    return
                await self._analyze(job)
            finally:
                if job is not None:
                    self._pending.remove(job[3])
                    self._pending_bytes -= job[4]
                self._queue.task_done()
                del job

    async def _run_disk(self) -> None:
        disk = self._disk_queue
        assert disk is not None
        while not self._closed:
            self._wake.clear()
            try:
                if self._learning_enabled():
                    job = await asyncio.to_thread(disk.get)
                    if job is not None:
                        try:
                            if await self._analyze(job):
                                await asyncio.to_thread(disk.ack, job[3])
                            else:
                                await asyncio.to_thread(disk.retry, job[3])
                        finally:
                            del job
                        continue
            except Exception:
                self.errors += 1
                logger.warning("Adaptive learning queue read or update failed")
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=1)
            except TimeoutError:
                pass

    async def drain(self) -> None:
        if self._disk_queue is not None:
            while self._disk_queue.pending_jobs:
                if self._worker.done():
                    raise RuntimeError("Adaptive learner unavailable")
                await asyncio.sleep(0.05)
        else:
            await self._queue.join()

    async def close(self, *, shutdown_model: bool = True) -> None:
        if not self._closed:
            self._closed = True
            if self._disk_queue is not None:
                self._wake.set()
            else:
                while not self._queue.empty():
                    job = self._queue.get_nowait()
                    if job is not None:
                        self._pending.remove(job[3])
                        self._pending_bytes -= job[4]
                    self._queue.task_done()
                    del job
                self._queue.put_nowait(None)
        try:
            await self._worker
        finally:
            if self._disk_queue is not None:
                self._disk_queue.close()
                self._disk_queue = None
            self._learned_jobs.clear()
            if shutdown_model:
                await self.model.shutdown()
