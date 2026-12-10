import asyncio

import pytest

from privaite.config.schema import PIIConfig
from privaite.pii.adaptive import AdaptiveLearner
from privaite.pii.engine import PIIEngine, PIIProcessingError
from privaite.pii.entity import PIIEntity
from privaite.pii.signatures import SignatureStore

VALUE = "Sampleword Testword"


class Model:
    async def detect(self, text, language="en"):
        start = text.find(VALUE)
        return (
            []
            if start < 0
            else [PIIEntity("PERSON", VALUE, start, start + len(VALUE), 0.95, "minilm")]
        )

    async def initialize(self):
        pass

    async def shutdown(self):
        pass


@pytest.mark.parametrize(
    "overrides",
    [
        {"block_entities": ["PERSON"]},
        {"on_error": "allow"},
        {"merge_strategy": "intersection"},
        {"preset": "light"},
        {"enabled": False},
    ],
)
def test_unsafe_config(overrides):
    args = dict(
        preset="minilm",
        adaptive=dict(enabled=True, database="test.db", key_file="key", pre_scan=True),
    )
    args.update(overrides)
    with pytest.raises(ValueError, match="Adaptive"):
        PIIConfig(**args)


def test_adaptive_requires_explicit_pre_scan():
    with pytest.raises(ValueError, match="pre_scan"):
        PIIConfig(
            preset="minilm",
            adaptive={"enabled": True, "database": "db", "key_file": "key"},
        )


@pytest.mark.parametrize("pre_scan", [True, False])
def test_adaptive_accepts_explicit_pre_scan(pre_scan):
    config = PIIConfig(
        preset="minilm",
        adaptive={
            "enabled": True,
            "database": "db",
            "key_file": "key",
            "pre_scan": pre_scan,
        },
    )
    assert config.adaptive.pre_scan is pre_scan


@pytest.mark.parametrize("budget", [-1, 100 * 1024 * 1024 + 1])
def test_signature_cache_budget_rejected(budget):
    with pytest.raises(ValueError, match="cache_bytes"):
        PIIConfig(adaptive={"cache_bytes": budget})


def test_read_only_adaptive_cannot_learn():
    with pytest.raises(ValueError, match="Read-only"):
        PIIConfig(
            preset="minilm",
            adaptive={
                "enabled": True,
                "pre_scan": True,
                "database_read_only": True,
                "learning": True,
                "database": "db",
                "key_file": "key",
            },
        )


def test_legacy_scope_rejected():
    with pytest.raises(ValueError, match="scope"):
        PIIConfig(preset="minilm", adaptive={"scope": "project"})


async def test_learn_and_restore(tmp_path, monkeypatch):
    from privaite.pii import detector_minilm, detector_presidio

    class Fast(Model):
        name = "fast"

        def __init__(self, *args, **kwargs):
            pass

        async def detect(self, text, language="en"):
            return []

    class Slow(Model):
        name = "minilm"

        def __init__(self, *args):
            pass

    monkeypatch.setattr(detector_minilm, "MiniLMDetector", Slow)
    monkeypatch.setattr(detector_presidio, "PresidioDetector", Fast)
    key = tmp_path / "key"
    key.write_bytes(b"a" * 32)
    cfg = PIIConfig(
        preset="minilm",
        detection_cache={"enabled": True},
        adaptive={
            "enabled": True,
            "database": str(tmp_path / "test.db"),
            "key_file": str(key),
            "learning": True,
            "pre_scan": True,
        },
    )
    engine = PIIEngine(cfg)
    await engine.initialize()
    await engine.warmup()
    try:
        assert await engine.inspect_text(VALUE)
        assert not engine._signatures.detect(VALUE)
        assert engine._signatures._budget == 100 * 1024 * 1024
        first, _ = await engine.scrub_document(VALUE)
        assert VALUE not in first
        assert [e.text for e in engine._signatures.detect(VALUE)] == [VALUE]
        masked, mapping = await engine.scrub_document(VALUE)
        assert VALUE not in masked
        assert engine.restore_document(masked, mapping) == VALUE
        from privaite.gateway.restore import restore_tree
        from privaite.gateway.scrub import scrub_anthropic_request

        request = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "test", "input": {"value": VALUE}}
                    ],
                }
            ]
        }
        scrubbed, mapping = await scrub_anthropic_request(engine, request)
        assert scrubbed["messages"][0]["content"][0]["input"]["value"] != VALUE
        assert restore_tree(engine, scrubbed, mapping, frozenset()) == request
        engine._signatures.close()
        with pytest.raises(PIIProcessingError):
            await engine.scrub_document(VALUE)
    finally:
        await engine.shutdown()

    with SignatureStore(str(tmp_path / "test.db"), key.read_bytes()) as store:
        assert [e.text for e in store.detect(VALUE)] == [VALUE]

    # Offline learning uses the same namespace as the running engine.
    import io
    import json

    from privaite.pii.adaptive_import import import_records

    database = tmp_path / "candidate.db"
    records = [{"session": 1, "text": VALUE}, {"session": 2, "text": "held out"}]
    stream = io.BytesIO(b"".join(json.dumps(record).encode() + b"\n" for record in records))
    result = await import_records(cfg, stream, database=database, key_file=key, cutoff=2)
    assert result["training_records"] == 1
    with SignatureStore(str(database), key.read_bytes()) as store:
        assert [e.text for e in store.detect(VALUE)] == [VALUE]


async def test_queue_and_failure(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()

    class Slow(Model):
        async def detect(self, text, language="en"):
            entered.set()
            await release.wait()
            raise RuntimeError(text)

    with SignatureStore(str(tmp_path / "db"), b"a" * 32) as store:
        learner = AdaptiveLearner(store, Slow(), (), frozenset(), queue_bytes=1024)
        assert learner.submit(VALUE, "en", [])
        await entered.wait()
        assert not learner.submit("x" * 1024, "en", [])
        assert learner.dropped == 1
        release.set()
        await learner.drain()
        assert learner.errors == 1
        assert learner.pending_bytes == 0
        await learner.close()


async def test_allowed_and_covered_are_not_learned(tmp_path):
    from privaite.config.schema import AllowListEntry
    from privaite.pii.allow_list import compile_rules

    with SignatureStore(str(tmp_path / "db"), b"a" * 32) as store:
        learner = AdaptiveLearner(
            store,
            Model(),
            compile_rules([AllowListEntry(value=VALUE, entity_types=["PERSON"])]),
            frozenset(),
        )
        learner.submit(VALUE, "en", [])
        await learner.drain()
        assert not store.detect(VALUE)
        await learner.close()
        learner = AdaptiveLearner(store, Model(), (), frozenset())
        learner.submit(VALUE, "en", [PIIEntity("OTHER", VALUE, 0, len(VALUE), 1, "fast")])
        await learner.drain()
        assert not store.detect(VALUE)
        await learner.close()


async def test_unsearchable_and_duplicate(tmp_path):
    class Punctuation(Model):
        async def detect(self, text, language="en"):
            return [PIIEntity("SECRET", text, 0, len(text), 1, "model")]

    with SignatureStore(str(tmp_path / "db"), b"a" * 32) as store:
        learner = AdaptiveLearner(store, Punctuation(), (), frozenset())
        learner.submit("sample/value", "en", [])
        await learner.drain()
        assert learner.unsearchable == 1
        assert learner.learned == 0
        assert not learner.submit("sample/value", "en", [])
        await learner.drain()
        assert learner.unsearchable == 1
        await learner.close()


def test_multiworker_rejected():
    from privaite.config.schema import PrivAiTeConfig

    with pytest.raises(ValueError, match="Adaptive"):
        PrivAiTeConfig(
            server={"workers": 2},
            pii={
                "preset": "minilm",
                "adaptive": {
                    "enabled": True,
                    "database": "db",
                    "key_file": "key",
                    "pre_scan": True,
                },
            },
        )


async def test_shutdown_releases_queued_text(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    class Slow(Model):
        async def detect(self, text, language="en"):
            calls.append(text)
            entered.set()
            await release.wait()
            return []

    with SignatureStore(str(tmp_path / "db"), b"a" * 32) as store:
        learner = AdaptiveLearner(store, Slow(), (), frozenset())
        learner.submit(VALUE, "en", [])
        await entered.wait()
        learner.submit("Otherword Example", "en", [])
        closing = asyncio.create_task(learner.close())
        await asyncio.sleep(0)
        release.set()
        await closing
        assert calls == [VALUE]
        assert learner.pending_bytes == 0
        assert not learner.submit(VALUE, "en", [])
