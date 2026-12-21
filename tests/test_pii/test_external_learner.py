import asyncio

import pytest

from privaite.config.schema import PIIConfig
from privaite.pii.engine import PIIEngine
from privaite.pii.entity import PIIEntity
from privaite.pii.learning_service import create_learning_app


def config(tmp_path, **overrides):
    return {
        "preset": "minilm",
        "detectors": {"presidio": {"languages": ["en"], "nlp_engine": "blank"}},
        "adaptive": {
            "enabled": True,
            "pre_scan": False,
            "foreground_profile": "fast",
            "external_learner": True,
            "learning": True,
            "database_read_only": True,
            "database": str(tmp_path / "db"),
            "key_file": str(tmp_path / "key"),
            **overrides,
        },
    }


@pytest.mark.parametrize(
    "override",
    [{"pre_scan": True}, {"database_read_only": False}, {"learning": False}, {"enabled": False}],
)
def test_external_learner_requires_shared_reader_and_no_pre_scan(tmp_path, override):
    with pytest.raises(ValueError, match="external learner"):
        PIIConfig.model_validate(config(tmp_path, **override))


def test_external_learner_rejects_unshared_allow_policy(tmp_path):
    raw = config(tmp_path)
    raw["allow_list"] = [{"value": "synthetic"}]
    with pytest.raises(ValueError, match="external learner"):
        PIIConfig.model_validate(raw)


def test_shared_policy_requires_external_learner(tmp_path):
    raw = config(tmp_path, external_learner=False, database_read_only=False, shared_policy=True)
    with pytest.raises(ValueError, match="shared_policy"):
        PIIConfig.model_validate(raw)


async def test_shared_policy_filters_disallowed_signature_types_and_allow_list(tmp_path):
    from privaite.pii.signatures import SignatureStore

    raw = config(tmp_path, shared_policy=True)
    raw["allow_list"] = [{"value": "Claude Code", "entity_types": ["PERSON"]}]
    raw["detectors"]["minilm"] = {
        "enabled": True,
        "label_mapping": {"PERSON": "PERSON", "SECRET": "SECRET"},
    }
    pii_cfg = PIIConfig.model_validate(raw)

    class Model:
        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def detect(self, text, language="en"):
            out = []
            for span, kind in (
                ("Claude Code", "PERSON"),
                ("Marie Dupont", "PERSON"),
                ("config", "CONTACT"),
            ):
                if span in text:
                    idx = text.index(span)
                    out.append(PIIEntity(kind, span, idx, idx + len(span), 0.95, "minilm"))
            return out

    service = create_learning_app(
        tmp_path / "db",
        tmp_path / "key",
        model=Model(),
        foreground_profile="fast",
        pii_config=pii_cfg,
    )
    async with service.router.lifespan_context(service):
        # Even if an old database already contains a CONTACT or GOV_ID signature,
        # a proxy whose minilm.label_mapping only keeps PERSON and SECRET ignores it.
        with SignatureStore(str(tmp_path / "db"), (tmp_path / "key").read_bytes()) as writer:
            writer.learn("config", [PIIEntity("CONTACT", "config", 0, 6, 0.99, "legacy")])
            writer.learn("12345678", [PIIEntity("GOV_ID", "12345678", 0, 8, 0.99, "legacy")])

        proxy = PIIEngine(pii_cfg)
        await proxy.initialize()
        try:
            sample = "Check config 12345678 in Claude Code with Marie Dupont"
            first, _ = await proxy.scrub_document(sample)
            assert "config" in first
            assert "12345678" in first
            assert "Claude Code" in first
            assert await proxy._learning_producer.flush()
            await asyncio.wait_for(service.state.learner.drain(), 3)
            second, mapping = await proxy.scrub_document(sample)
            assert "config" in second
            assert "12345678" in second
            assert "Claude Code" in second
            assert "Marie Dupont" not in second
            assert proxy.restore_document(second, mapping) == sample
        finally:
            await proxy.shutdown()


async def test_content_address_not_learned_via_external_learner(tmp_path):
    from privaite.pii.signatures import SignatureStore

    pii_cfg = PIIConfig.model_validate(config(tmp_path))
    text = "uses: actions/example@" + "a1" * 20
    value = text[text.index("@") + 1 :]

    class Model:
        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def detect(self, text, language="en"):
            if value not in text:
                return []
            start = text.index(value)
            return [PIIEntity("SECRET", value, start, start + len(value), 0.99, "minilm")]

    service = create_learning_app(
        tmp_path / "db",
        tmp_path / "key",
        model=Model(),
        foreground_profile="fast",
        pii_config=pii_cfg,
    )
    async with service.router.lifespan_context(service):
        proxy = PIIEngine(pii_cfg)
        await proxy.initialize()
        try:
            masked, _ = await proxy.scrub_document(text)
            assert masked == text
            assert await proxy._learning_producer.flush()
            await asyncio.wait_for(service.state.learner.drain(), 3)
            with SignatureStore(
                str(tmp_path / "db"), (tmp_path / "key").read_bytes(), read_only=True
            ) as store:
                assert store.counts_by_kind() == {}
        finally:
            await proxy.shutdown()


async def test_reset_then_restart_and_relearn(tmp_path):
    from privaite.pii.signature_reset import reset_legacy_signatures
    from privaite.pii.signatures import SignatureStore

    pii_cfg = PIIConfig.model_validate(config(tmp_path))
    db, key = tmp_path / "db", tmp_path / "key"
    name = "Sampleword Testword"

    class Model:
        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def detect(self, text, language="en"):
            if name not in text:
                return []
            start = text.index(name)
            return [PIIEntity("PERSON", name, start, start + len(name), 0.99, "minilm")]

    service = create_learning_app(
        db, key, model=Model(), foreground_profile="fast", pii_config=pii_cfg
    )
    async with service.router.lifespan_context(service):
        with SignatureStore(str(db), key.read_bytes()) as store:
            store.learn("legacy", [PIIEntity("LOCATION", "legacy", 0, 6, 0.99, "legacy")])
    assert reset_legacy_signatures(db, key, tmp_path / "backup.db")["applied"]
    assert reset_legacy_signatures(db, key)["total"] == 0

    service = create_learning_app(
        db, key, model=Model(), foreground_profile="fast", pii_config=pii_cfg
    )
    async with service.router.lifespan_context(service):
        proxy = PIIEngine(pii_cfg)
        await proxy.initialize()
        try:
            text = f"Meet {name}"
            await proxy.scrub_document(text)
            assert await proxy._learning_producer.flush()
            await asyncio.wait_for(service.state.learner.drain(), 3)
            masked, mapping = await proxy.scrub_document(text)
            assert name not in masked
            assert proxy.restore_document(masked, mapping) == text
        finally:
            await proxy.shutdown()
    assert reset_legacy_signatures(db, key, tmp_path / "second.db")["already_done"]
    assert reset_legacy_signatures(db, key)["total"] > 0


async def test_direct_router_use_one_model_and_shared_durable_queue(tmp_path, monkeypatch):
    from privaite.pii import detector_minilm

    value = "Sampleword Testword"

    class Model:
        def __init__(self):
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def detect(self, text, language="en"):
            self.entered.set()
            await self.release.wait()
            if value in text:
                left = text.index(value)
                return [PIIEntity("LOCATION", value, left, left + len(value), 0.99, "minilm")]
            return []

    def forbidden(*args, **kwargs):
        pytest.fail("Proxy must not construct its own model")

    monkeypatch.setattr(detector_minilm, "MiniLMDetector", forbidden)
    model = Model()
    service = create_learning_app(tmp_path / "db", tmp_path / "key", model=model)
    async with service.router.lifespan_context(service):
        direct = PIIEngine(PIIConfig.model_validate(config(tmp_path)))
        router = PIIEngine(PIIConfig.model_validate(config(tmp_path)))
        await direct.initialize()
        await router.initialize()
        try:
            assert direct._learner is router._learner is None
            assert direct.adaptive_stats()["external_learner"] is True
            text = value + "; password: syntheticPassword123"
            result, mapping = await asyncio.wait_for(direct.scrub_document(text), 1)
            assert "syntheticPassword123" not in result and value in result
            assert direct.restore_document(result, mapping) == text
            result, _ = await asyncio.wait_for(router.scrub_document(text), 1)
            assert value in result
            for engine in (direct, router):
                assert await engine._learning_producer.flush()
            assert direct.adaptive_stats()["accepted"] == 1
            assert router.adaptive_stats()["accepted"] == 0
            assert direct.adaptive_stats()["disk_queue_jobs"] == 1
            await asyncio.wait_for(model.entered.wait(), 3)
            model.release.set()
            await asyncio.wait_for(service.state.learner.drain(), 3)
            for engine in (direct, router):
                masked, mapping = await engine.scrub_document(text)
                assert value not in masked
                assert engine.restore_document(masked, mapping) == text
                assert engine.adaptive_stats()["disk_queue_jobs"] == 0
        finally:
            model.release.set()
            await direct.shutdown()
            await router.shutdown()


async def test_different_foreground_coverage_does_not_hide_learner_gap(tmp_path):
    from privaite.pii.adaptive import AdaptiveLearner, AdaptiveQueueProducer
    from privaite.pii.learning_queue import DiskLearningQueue
    from privaite.pii.signatures import SignatureStore

    value = "Sampleword Testword"
    key = b"k" * 32
    path = tmp_path / "queue"
    queue = DiskLearningQueue(path, key)
    first = AdaptiveQueueProducer(
        DiskLearningQueue(path, key, producer_only=True), lambda: True, lambda: b"same"
    )
    second = AdaptiveQueueProducer(
        DiskLearningQueue(path, key, producer_only=True), lambda: True, lambda: b"same"
    )

    class Model:
        async def detect(self, text, language):
            return [PIIEntity("LOCATION", text, 0, len(text), 0.99, "minilm")]

        async def shutdown(self):
            pass

    covered = PIIEntity("LOCATION", value, 0, len(value), 1.0, "rules")
    with SignatureStore(str(tmp_path / "db"), key) as store:
        try:
            assert await first.submit_async(value, "en", [covered])
            assert await second.submit_async(value, "en", [])
            assert await first.flush() and await second.flush()
            assert queue.pending_jobs == 2
            learner = AdaptiveLearner(store, Model(), (), frozenset(), disk_queue=queue)
            try:
                await asyncio.wait_for(learner.drain(), 3)
                assert store.detect(value)
            finally:
                await learner.close()
        finally:
            await first.close()
            await second.close()
