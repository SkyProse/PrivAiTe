"""A value that a rule finds only next to its cue has to be learned all the same.

The learner skips what the foreground covers. Counting a plate behind "license
plate" as covered left it unlearned, and its next mention with no cue went out
in clear, although the model had recognised it the first time.
"""

from __future__ import annotations

import pytest

from privaite.config.schema import PIIConfig
from privaite.pii.adaptive import AdaptiveLearner, AdaptiveQueueProducer
from privaite.pii.engine import PIIEngine
from privaite.pii.entity import PIIEntity
from privaite.pii.learning_queue import DiskLearningQueue
from privaite.pii.recognizer_device_id import is_imei
from privaite.pii.signatures import SignatureStore

IMEI = next(v for v in (f"35209900000001{d}" for d in range(10)) if is_imei(v))


@pytest.fixture
def fake_model(monkeypatch):
    """Finds the value only in the text that names it, like the real model."""

    class Model:
        value = ""

        def __init__(self, *args, **kwargs):
            pass

        @property
        def name(self):
            return "minilm"

        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def detect(self, text, language="en"):
            start = text.find(self.value)
            if start < 0 or "is" not in text:
                return []
            end = start + len(self.value)
            return [PIIEntity("RECORD_ID", self.value, start, end, 0.99, "minilm")]

    monkeypatch.setattr("privaite.pii.detector_minilm.MiniLMDetector", Model)
    return Model


@pytest.mark.parametrize("profile", ["fast", "standard"])
@pytest.mark.parametrize(
    "cue, value, learned",
    [
        ("license plate", "KL 07 CD 1234", 1),
        ("IMEI", "35209900000001", 1),
        ("ICCID", "893407690000000000", 1),
        # Found with no cue as well, so there is no gap to learn.
        ("license plate", "AB-123-CD", 0),
        ("IMEI", IMEI, 0),
    ],
)
async def test_a_later_mention_without_the_cue_is_masked(
    tmp_path, fake_model, profile, cue, value, learned
):
    (tmp_path / "key").write_bytes(b"k" * 32)
    fake_model.value = value
    engine = PIIEngine(
        PIIConfig.model_validate(
            {
                "preset": "minilm",
                "detectors": {"presidio": {"languages": ["en"], "nlp_engine": "blank"}},
                "adaptive": {
                    "enabled": True,
                    "pre_scan": False,
                    "foreground_profile": profile,
                    "database": str(tmp_path / "signatures.db"),
                    "key_file": str(tmp_path / "key"),
                },
            }
        )
    )
    await engine.initialize()
    try:
        first, _ = await engine.scrub_document(f"The {cue} is {value}.")
        assert value not in first
        await engine._learner.drain()
        assert engine._learner.learned == learned
        later, _ = await engine.scrub_document(f"Call the driver of {value} today.")
        assert value not in later
    finally:
        await engine.shutdown()


TEXT = "license plate KL 07 CD 1234, plate no. AB-123-CD"
SPANS = [
    PIIEntity("LICENSE_PLATE", "KL 07 CD 1234", 14, 27, 1.0, "presidio"),
    PIIEntity("LICENSE_PLATE", "AB-123-CD", 39, 48, 1.0, "presidio"),
]
# Only the French form is found with no cue, so only it counts as covered.
COVERED = ((39, 48),)


async def test_the_queue_producer_reports_the_same_coverage(tmp_path):
    path = tmp_path / "queue"
    consumer = DiskLearningQueue(path, b"k" * 32)
    producer = AdaptiveQueueProducer(
        DiskLearningQueue(path, b"k" * 32, producer_only=True), lambda: True, lambda: b"s"
    )
    try:
        await producer.submit_async(TEXT, "en", SPANS)
        assert await producer.flush()
        assert consumer.get()[2] == COVERED
    finally:
        await producer.close()


async def test_the_in_memory_learner_reports_the_same_coverage(tmp_path, fake_model):
    with SignatureStore(str(tmp_path / "signatures.db"), b"k" * 32) as store:
        learner = AdaptiveLearner(store, fake_model(), (), frozenset())
        jobs = []

        async def analyze(job):
            jobs.append(job)
            return True

        learner._analyze = analyze
        try:
            assert learner.submit(TEXT, "en", SPANS)
            await learner.drain()
        finally:
            await learner.close()
    assert [job[2] for job in jobs] == [COVERED]
