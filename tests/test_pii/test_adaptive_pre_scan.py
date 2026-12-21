import asyncio

import pytest

from privaite.config.schema import PIIConfig
from privaite.pii.engine import PIIEngine, PIIProcessingError
from privaite.pii.entity import PIIEntity

VALUE = "Sampleword Testword"
UNSUPPORTED = "test/value+suffix"
ALLOWED = "Allowedword"
TEXT = f"{VALUE}; {UNSUPPORTED}; {ALLOWED}"


@pytest.fixture
async def make_engine(tmp_path, monkeypatch):
    from privaite.pii import detector_minilm, detector_presidio

    class Fast:
        name = "fast"

        def __init__(self, *args, **kwargs):
            pass

        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def detect(self, text, language="en"):
            return []

    class Model(Fast):
        name = "minilm"
        calls = 0

        def __init__(self, config):
            self.schedule = (config.onnx_intra_op_num_threads, config.onnx_window_workers)

        async def detect(self, text, language="en"):
            self.calls += 1
            return [
                PIIEntity(
                    "PERSON",
                    value,
                    text.index(value),
                    text.index(value) + len(value),
                    0.95,
                    "minilm",
                )
                for value in (VALUE, UNSUPPORTED, ALLOWED)
                if value in text
            ]

    monkeypatch.setattr(detector_minilm, "MiniLMDetector", Model)
    monkeypatch.setattr(detector_presidio, "PresidioDetector", Fast)
    key = tmp_path / "key"
    key.write_bytes(b"a" * 32)
    engines = []

    async def make(learning=True, read_only=False, pre_scan=True, cache=True):
        cfg = PIIConfig(
            preset="minilm",
            detection_cache={"enabled": cache},
            detectors={"minilm": {"onnx_intra_op_num_threads": 2, "onnx_window_workers": 4}},
            allow_list=[{"value": ALLOWED}],
            adaptive={
                "enabled": True,
                "pre_scan": pre_scan,
                "learning": learning,
                "database_read_only": read_only,
                "database": str(tmp_path / "test.db"),
                "key_file": str(key),
            },
        )
        engine = PIIEngine(cfg)
        await engine.initialize()
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        await engine.shutdown()


async def test_no_pre_scan_learns_in_background_and_keeps_rules_fail_closed(
    make_engine, monkeypatch
):
    engine = await make_engine(pre_scan=False)
    assert engine._learner is not None
    entered, release = asyncio.Event(), asyncio.Event()
    model = engine._learner.model
    detect = model.detect

    async def delayed(text, language="en"):
        entered.set()
        await release.wait()
        return await detect(text, language)

    monkeypatch.setattr(model, "detect", delayed)
    try:
        masked, _ = await asyncio.wait_for(engine.scrub_document(TEXT), timeout=1)
        assert VALUE in masked
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert not engine._signatures.detect(TEXT)
    finally:
        release.set()
    await asyncio.wait_for(engine._learner.drain(), timeout=1)
    masked, mapping = await engine.scrub_document(TEXT)
    assert VALUE not in masked
    assert engine.restore_document(masked, mapping) == TEXT

    async def fail(*args, **kwargs):
        raise RuntimeError("synthetic mandatory detector failure")

    monkeypatch.setattr(engine.detectors[0], "detect", fail)
    with pytest.raises(PIIProcessingError):
        await engine.scrub_document("different input")


@pytest.mark.parametrize("learning", [True, False])
async def test_first_occurrence(make_engine, learning):
    from privaite.gateway.scrub import scrub_anthropic_request

    engine = await make_engine(learning)
    await engine.inspect_text(TEXT)
    assert not engine._signatures.detect(TEXT)
    messages, mapping = await engine.process_request([{"role": "user", "content": TEXT}])
    masked = messages[0]["content"]
    assert VALUE not in masked and UNSUPPORTED not in masked
    assert ALLOWED in masked
    assert engine.restore_document(masked, mapping) == TEXT
    assert [e.text for e in engine._signatures.detect(TEXT)] == ([VALUE] if learning else [])
    body = {"messages": [{"role": "user", "content": TEXT}]}
    scrubbed, mapping = await scrub_anthropic_request(engine, body)
    assert VALUE not in scrubbed["messages"][0]["content"]
    assert UNSUPPORTED not in scrubbed["messages"][0]["content"]
    calls = engine.detectors[-1].calls
    await scrub_anthropic_request(engine, body)
    assert engine.detectors[-1].calls == calls


async def test_two_read_only_engines_refresh_after_external_learning(make_engine, tmp_path):
    from privaite.pii.signatures import SignatureStore

    value = "Anotherword Sampleword"
    with SignatureStore(str(tmp_path / "test.db"), b"a" * 32) as writer:
        direct = await make_engine(learning=False, read_only=True)
        router = await make_engine(learning=False, read_only=True)
        for reader in (direct, router):
            await reader.inspect_text(value)
            assert not reader._signatures.detect(value)
            # A read-only shared database does not replace the model's scan.
            masked, _ = await reader.scrub_document(TEXT)
            assert VALUE not in masked and UNSUPPORTED not in masked
        writer.learn(value, [PIIEntity("PERSON", value, 0, len(value), 0.95, "model")])
        for reader in (direct, router):
            masked, mapping = await reader.scrub_document(value)
            assert value not in masked
            assert reader.restore_document(masked, mapping) == value
            with pytest.raises(ValueError, match="read-only"):
                reader._signatures.learn(value, [])


async def test_session_budget(make_engine):
    engine = await make_engine()
    assert engine.pre_scan_budget("one") == 10
    assert engine.pre_scan_budget("one") == 5
    assert engine.pre_scan_budget("two") == 10
    assert engine.pre_scan_budget(None) == 10
    assert engine.pre_scan_budget(None) == 10


async def test_content_address_is_not_learned_by_pre_scan(make_engine, monkeypatch):
    engine = await make_engine()
    text = "actions/example@" + "a1" * 20
    value = text[8:]

    async def detect(text, language="en"):
        return [PIIEntity("LOCATION", value, 8, len(text), 0.99, "minilm")]

    monkeypatch.setattr(engine.detectors[-1], "detect", detect)
    masked, _ = await engine.scrub_document(text)
    assert masked == text
    assert engine._signatures.counts_by_kind() == {}


async def test_deferred_content_address_is_not_learned(make_engine, monkeypatch):
    from privaite.pii.engine import pre_scan_end

    engine = await make_engine()
    text = "actions/example@" + "a1" * 20
    value = text[8:]
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow(text, language="en"):
        entered.set()
        await release.wait()
        finished.set()
        return [PIIEntity("LOCATION", value, 8, len(text), 0.99, "minilm")]

    monkeypatch.setattr(engine.detectors[-1], "detect", slow)
    token = pre_scan_end.set(asyncio.get_running_loop().time() + 0.05)
    try:
        assert await engine._pre_scan_model(text, "en") is None
        assert entered.is_set()
    finally:
        pre_scan_end.reset(token)
        release.set()
    await asyncio.wait_for(finished.wait(), 1)
    await asyncio.sleep(0)
    assert engine._signatures.counts_by_kind() == {}


async def test_timeout_does_not_cancel_active_detection(make_engine, monkeypatch):
    from privaite.pii.engine import PIIProcessingError

    engine = await make_engine()
    entered = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def slow(text, language):
        entered.set()
        await release.wait()
        finished.set()
        return []

    monkeypatch.setattr(engine.detectors[-1], "detect", slow)
    try:
        with pytest.raises((TimeoutError, PIIProcessingError)):
            async with asyncio.timeout(0.02):
                await engine.scrub_document(TEXT)
        assert entered.is_set() and not finished.is_set()
    finally:
        release.set()
    await engine.shutdown()
    assert finished.is_set()


@pytest.mark.parametrize(
    "failure", ["model_error", "model_timeout_error", "model_cancel", "rules_error"]
)
async def test_gateway_rejects_before_forward(make_engine, monkeypatch, failure):
    from httpx import ASGITransport, AsyncClient

    from tests.test_gateway.conftest import make_gateway_app

    engine = await make_engine()
    app, upstream = make_gateway_app()
    app.state.pii_engine = engine
    app.state.config.pii = engine.config
    monkeypatch.setattr(engine, "pre_scan_budget", lambda session: 0.07)

    async def slow(text, language):
        if failure == "model_timeout_error":
            raise TimeoutError(text)
        if failure == "model_cancel":
            raise asyncio.CancelledError
        raise RuntimeError(text)

    monkeypatch.setattr(engine.detectors[0 if failure == "rules_error" else -1], "detect", slow)
    body = {
        "model": "test",
        "max_tokens": 10,
        "messages": [
            {"role": "user", "content": VALUE},
            {"role": "assistant", "content": UNSUPPORTED},
        ],
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/messages", json=body)
    assert response.status_code == 500
    assert upstream.request is None


async def test_budget_blocks_forwarding_and_learns(make_engine, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from tests.test_gateway.conftest import make_gateway_app

    engine = await make_engine()
    app, upstream = make_gateway_app()
    app.state.pii_engine = engine
    app.state.config.pii = engine.config
    monkeypatch.setattr(engine, "pre_scan_budget", lambda session: 0.02)
    real_detect = engine.detectors[-1].detect
    release = asyncio.Event()
    finished = asyncio.Event()

    async def slow(text, language):
        await release.wait()
        result = await real_detect(text, language)
        finished.set()
        return result

    async def rules(text, language):
        if "Ruleword" in text:
            start = text.index("Ruleword")
            return [PIIEntity("PERSON", "Ruleword", start, start + 8, 1, "fast")]
        return []

    monkeypatch.setattr(engine.detectors[0], "detect", rules)
    monkeypatch.setattr(engine.detectors[-1], "detect", slow)
    body = {
        "model": "test",
        "max_tokens": 10,
        "messages": [
            {"role": "user", "content": TEXT + "; Ruleword"},
            {"role": "assistant", "content": TEXT + " Ruleword"},
        ],
    }
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/v1/messages", json=body)
        assert response.status_code == 500
        assert upstream.request is None
        assert not finished.is_set()
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 1)
    if engine._pre_scan_task is not None:
        await engine._pre_scan_task
    await engine._learner.drain()
    # Rejection need not wait for local learning. A subsequent request must
    # still complete all scans before the mock upstream receives its body.
    monkeypatch.setattr(engine, "pre_scan_budget", lambda session: 10)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/messages", json=body)
    assert response.status_code == 200
    for message in upstream.sent_json()["messages"]:
        assert VALUE not in message["content"]
        assert UNSUPPORTED not in message["content"]
        assert "Ruleword" not in message["content"]
    assert VALUE in [e.text for e in engine._signatures.detect(TEXT)]


async def test_chat_rejects_incomplete_scan(make_engine, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from tests.test_api.test_chat_endpoint import _make_app

    engine = await make_engine()
    app, router = _make_app()
    app.state.pii_engine = engine
    app.state.config.pii = engine.config
    monkeypatch.setattr(engine, "pre_scan_budget", lambda session: 0)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "test", "messages": [{"role": "user", "content": TEXT}]},
        )
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "pii_error"
    assert router.received_messages is None


async def test_disabling_pre_scan_after_initialization_blocks(make_engine):
    engine = await make_engine()
    await engine.scrub_document(TEXT)
    engine.config.adaptive.pre_scan = False
    with pytest.raises(PIIProcessingError):
        await engine.scrub_document(TEXT)


@pytest.mark.parametrize("cache", [True, False])
async def test_disabling_pre_scan_during_rules_blocks(make_engine, monkeypatch, cache):
    engine = await make_engine(cache=cache)
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed_rules(text, language):
        entered.set()
        await release.wait()
        return []

    monkeypatch.setattr(engine.detectors[0], "detect", delayed_rules)
    task = asyncio.create_task(engine.scrub_document(TEXT))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        engine.config.adaptive.pre_scan = False
    finally:
        release.set()
    with pytest.raises(PIIProcessingError):
        await asyncio.wait_for(task, timeout=1)
    assert engine._learner.model.calls == 1


async def test_rules_failure_after_budget_still_blocks(make_engine, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from tests.test_gateway.conftest import make_gateway_app

    engine = await make_engine()
    app, upstream = make_gateway_app()
    app.state.pii_engine = engine
    app.state.config.pii = engine.config
    monkeypatch.setattr(engine, "pre_scan_budget", lambda session: 0)

    async def broken(text, language):
        raise RuntimeError(text)

    monkeypatch.setattr(engine.detectors[0], "detect", broken)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/messages",
            json={
                "model": "test",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": TEXT}],
            },
        )
    assert response.status_code == 500 and upstream.request is None


@pytest.mark.parametrize("failure", ["signatures", "anonymizer"])
async def test_mandatory_processing_failure_after_budget(make_engine, monkeypatch, failure):
    from privaite.pii.engine import PIIProcessingError, pre_scan_end

    engine = await make_engine()

    def broken(*args, **kwargs):
        raise RuntimeError("synthetic")

    target, method = (
        (engine._signatures, "detect")
        if failure == "signatures"
        else (engine.anonymizer, "anonymize")
    )
    monkeypatch.setattr(target, method, broken)
    token = pre_scan_end.set(asyncio.get_running_loop().time() + 1)
    try:
        with pytest.raises(PIIProcessingError):
            await engine.scrub_document(TEXT)
    finally:
        pre_scan_end.reset(token)


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_background_failure_is_counted(make_engine, monkeypatch, failure):
    from privaite.pii.engine import pre_scan_end

    engine = await make_engine()
    model = engine.detectors[-1]
    real_detect = model.detect

    async def broken(text, language):
        raise failure("synthetic")

    monkeypatch.setattr(model, "detect", broken)
    token = pre_scan_end.set(asyncio.get_running_loop().time())
    try:
        with pytest.raises(PIIProcessingError):
            await engine.scrub_document(TEXT)
    finally:
        pre_scan_end.reset(token)
    await engine._learner.drain()
    assert engine.adaptive_stats()["errors"] == 1
    monkeypatch.setattr(model, "detect", real_detect)
    assert VALUE not in (await engine.scrub_document(TEXT))[0]


async def test_frozen_timeout_does_not_learn(make_engine):
    from privaite.pii.engine import pre_scan_end

    engine = await make_engine(learning=False)
    token = pre_scan_end.set(asyncio.get_running_loop().time())
    try:
        with pytest.raises(PIIProcessingError):
            await engine.scrub_document(TEXT)
    finally:
        pre_scan_end.reset(token)
    await engine._learner.drain()
    assert not engine._signatures.detect(TEXT)
    assert engine.detectors[-1].calls == 0


async def test_http_inspection_read_only_and_bounded(make_engine, monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from tests.test_api.test_inspect_endpoint import _make_app

    engine = await make_engine()
    app, router = _make_app()
    app.state.pii_engine = engine
    app.state.config.pii = engine.config
    engine.config.inspect.enabled = True
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/pii/inspect", json={"text": TEXT})
        assert response.status_code == 200
        assert VALUE not in response.json()["anonymized"]
        assert not engine._signatures.detect(TEXT)
        monkeypatch.setattr(engine, "pre_scan_budget", lambda session: 0)
        response = await client.post("/v1/pii/inspect", json={"text": TEXT})
        assert response.status_code == 500
    assert router.calls == 0


async def test_learning_keeps_original_model_span(make_engine, monkeypatch):
    engine = await make_engine()
    text = f"Prefixword {VALUE}"

    async def rules(text, language):
        return [PIIEntity("PERSON", text[:17], 0, 17, 0.1, "fast")]

    monkeypatch.setattr(engine.detectors[0], "detect", rules)
    await engine.inspect_text(text)  # Learning must also work from span-only cache.
    masked, _ = await engine.scrub_document(text)
    assert VALUE not in masked and "Prefixword" not in masked
    assert [e.text for e in engine._signatures.detect(text)] == [VALUE]


async def test_freezing_learning_invalidates_cached_eligibility(make_engine):
    engine = await make_engine()
    await engine.inspect_text(TEXT)
    engine.config.adaptive.learning = False
    masked, _ = await engine.scrub_document(TEXT)
    assert VALUE not in masked and not engine._signatures.detect(TEXT)
    engine.config.adaptive.learning = True
    await engine.scrub_document(TEXT)
    assert [e.text for e in engine._signatures.detect(TEXT)] == [VALUE]


@pytest.mark.parametrize("cached", [True, False])
async def test_short_budget_not_held_by_other_model_scan(make_engine, monkeypatch, cached):
    from privaite.pii.engine import pre_scan_end

    engine = await make_engine()
    engine._detections = asyncio.Semaphore(1)
    if not cached:
        engine._cache = None
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow(text, language):
        entered.set()
        await release.wait()
        return []

    monkeypatch.setattr(engine.detectors[-1], "detect", slow)
    owner = asyncio.create_task(engine.scrub_document(TEXT))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        token = pre_scan_end.set(asyncio.get_running_loop().time())
        try:
            with pytest.raises(PIIProcessingError):
                await asyncio.wait_for(engine.scrub_document(TEXT), 0.2)
        finally:
            pre_scan_end.reset(token)
        assert not owner.done()
    finally:
        release.set()
        await owner


async def test_signature_revision_does_not_discard_completed_model(make_engine, monkeypatch):
    from privaite.pii.engine import pre_scan_end

    engine = await make_engine()
    original = engine.detectors[-1].detect

    async def detect(text, language):
        other = "Otherword"
        engine._signatures.learn_gaps(
            other, [PIIEntity("PERSON", other, 0, len(other), 1, "minilm")]
        )
        return await original(text, language)

    monkeypatch.setattr(engine.detectors[-1], "detect", detect)
    token = pre_scan_end.set(asyncio.get_running_loop().time() + 1)
    try:
        masked, _ = await engine.scrub_document(TEXT)
    finally:
        pre_scan_end.reset(token)
    assert UNSUPPORTED not in masked
    assert engine.detectors[-1].calls == 1


@pytest.mark.parametrize("revision_during_scan", [False, True])
async def test_waiter_keeps_completed_model_after_signature_revision(
    make_engine, monkeypatch, revision_during_scan
):
    from privaite.pii.engine import pre_scan_end

    engine = await make_engine()
    fresh = "Freshword"
    text = f"{TEXT}; {fresh}"
    entered = asyncio.Event()
    waiting = asyncio.Event()
    release = asyncio.Event()
    original_detect = engine.detectors[-1].detect
    original_learn = engine._signatures.learn_gaps
    original_wait = asyncio.wait

    async def detect(text, language):
        entered.set()
        await release.wait()
        if revision_during_scan:
            other = "Otherword"
            original_learn(other, [PIIEntity("PERSON", other, 0, len(other), 1, "minilm")])
        return await original_detect(text, language)

    def learn(text, entities):
        result = original_learn(text, entities)
        original_learn(fresh, [PIIEntity("PERSON", fresh, 0, len(fresh), 1, "minilm")])
        return result

    async def wait(*args, **kwargs):
        if asyncio.current_task() is waiter:
            waiting.set()
            result = await original_wait(*args, **kwargs)
            # The shared result arrived before this request resumed past its budget.
            pre_scan_end.set(asyncio.get_running_loop().time() - 1)
            return result
        return await original_wait(*args, **kwargs)

    async def scrub_waiter():
        token = pre_scan_end.set(asyncio.get_running_loop().time() + 10)
        try:
            return await engine.scrub_document(text)
        finally:
            pre_scan_end.reset(token)

    monkeypatch.setattr(engine.detectors[-1], "detect", detect)
    monkeypatch.setattr(engine._signatures, "learn_gaps", learn)
    monkeypatch.setattr(asyncio, "wait", wait)
    owner = asyncio.create_task(engine.scrub_document(text))
    await asyncio.wait_for(entered.wait(), 1)
    waiter = asyncio.create_task(scrub_waiter())
    try:
        await asyncio.wait_for(waiting.wait(), 1)
    finally:
        release.set()
        (owner_masked, _), (waiter_masked, _) = await asyncio.gather(owner, waiter)

    assert UNSUPPORTED not in owner_masked
    assert UNSUPPORTED not in waiter_masked
    assert fresh not in waiter_masked
    assert ALLOWED in waiter_masked
    assert engine.detectors[-1].calls == 1


async def test_signature_revision_during_lookup_keeps_completed_model(make_engine, monkeypatch):
    engine = await make_engine()
    fresh = "Freshword"
    original = engine._signatures.detect

    def detect(text):
        result = original(text)
        engine._signatures.learn_gaps(
            fresh, [PIIEntity("PERSON", fresh, 0, len(fresh), 1, "minilm")]
        )
        return result

    monkeypatch.setattr(engine._signatures, "detect", detect)
    masked, _ = await engine.scrub_document(f"{TEXT}; {fresh}")
    assert fresh not in masked
    assert UNSUPPORTED not in masked
    assert ALLOWED in masked
    assert engine.detectors[-1].calls == 1


async def test_replay_after_learning_revision(make_engine):
    from privaite.pii.engine import pre_scan_end

    engine = await make_engine()
    fresh = "Freshword"
    text = f"{TEXT}; {fresh}"
    await engine.scrub_document(text)
    engine._signatures.learn_gaps(fresh, [PIIEntity("PERSON", fresh, 0, len(fresh), 1, "minilm")])
    token = pre_scan_end.set(asyncio.get_running_loop().time() - 1)
    try:
        masked, mapping = await engine.scrub_document(text)
    finally:
        pre_scan_end.reset(token)
    assert UNSUPPORTED not in masked and fresh not in masked and VALUE not in masked
    assert ALLOWED in masked
    assert engine.restore_document(masked, mapping) == text
    assert engine.detectors[-1].calls == 1


@pytest.mark.parametrize("cache", [True, False])
async def test_async_adaptive_revision_reuses_completed_rules(make_engine, monkeypatch, cache):
    engine = await make_engine(learning=False, pre_scan=False, cache=cache)
    original = engine.detectors[0].detect
    calls = 0

    async def counted(text, language="en"):
        nonlocal calls
        calls += 1
        return await original(text, language)

    monkeypatch.setattr(engine.detectors[0], "detect", counted)
    first, _ = await engine.scrub_document(TEXT)
    assert VALUE in first
    engine._signatures.learn_gaps(VALUE, [PIIEntity("PERSON", VALUE, 0, len(VALUE), 1, "minilm")])
    masked, mapping = await engine.scrub_document(TEXT)
    assert VALUE not in masked
    assert engine.restore_document(masked, mapping) == TEXT
    # New signature must change the verdict, not repeat the unchanged rules.
    assert calls == (1 if cache else 2)


async def test_async_adaptive_revision_during_rules_keeps_new_signature(make_engine, monkeypatch):
    engine = await make_engine(learning=False, pre_scan=False)
    calls = 0

    async def change_revision(text, language="en"):
        nonlocal calls
        calls += 1
        engine._signatures.learn_gaps(
            VALUE, [PIIEntity("PERSON", VALUE, 0, len(VALUE), 1, "minilm")]
        )
        return []

    monkeypatch.setattr(engine.detectors[0], "detect", change_revision)
    masked, mapping = await engine.scrub_document(TEXT)
    assert VALUE not in masked
    assert engine.restore_document(masked, mapping) == TEXT
    assert calls == 1


@pytest.mark.parametrize("cache", [True, False])
async def test_async_adaptive_revision_during_finalization_refreshed(
    make_engine, monkeypatch, cache
):
    engine = await make_engine(learning=False, pre_scan=False, cache=cache)
    original = engine._finalize_detection
    changed = False

    def finalize(*args, **kwargs):
        nonlocal changed
        result = original(*args, **kwargs)
        if not changed:
            changed = True
            engine._signatures.learn_gaps(
                VALUE, [PIIEntity("PERSON", VALUE, 0, len(VALUE), 1, "minilm")]
            )
        return result

    monkeypatch.setattr(engine, "_finalize_detection", finalize)
    masked, mapping = await engine.scrub_document(TEXT)
    assert VALUE not in masked
    assert engine.restore_document(masked, mapping) == TEXT


async def test_async_adaptive_revision_during_cache_hit_refreshed(make_engine, monkeypatch):
    engine = await make_engine(learning=False, pre_scan=False)
    await engine.scrub_document(TEXT)
    original = engine._cache.get
    changed = False

    def get(key):
        nonlocal changed
        cached = original(key)
        if cached is not None and not changed:
            changed = True
            engine._signatures.learn_gaps(
                VALUE, [PIIEntity("PERSON", VALUE, 0, len(VALUE), 1, "minilm")]
            )
        return cached

    monkeypatch.setattr(engine._cache, "get", get)
    masked, mapping = await engine.scrub_document(TEXT)
    assert VALUE not in masked
    assert engine.restore_document(masked, mapping) == TEXT


async def test_async_adaptive_cached_rules_do_not_hide_signature_failure(make_engine, monkeypatch):
    engine = await make_engine(learning=False, pre_scan=False)
    await engine.scrub_document(TEXT)
    engine._signatures.learn_gaps(VALUE, [PIIEntity("PERSON", VALUE, 0, len(VALUE), 1, "minilm")])

    def fail(_text):
        raise RuntimeError("synthetic lookup error")

    monkeypatch.setattr(engine._signatures, "detect", fail)
    with pytest.raises(PIIProcessingError):
        await engine.scrub_document(TEXT)


async def test_adaptive_respects_model_scheduling(make_engine):
    engine = await make_engine()
    assert engine.detectors[-1].schedule == (2, 4)


@pytest.mark.parametrize("invalidate", ["disabled", "expired", "settings"])
async def test_raw_cache_respects_invalidation(make_engine, invalidate):
    from privaite.pii.cache import DetectionCache

    engine = await make_engine()
    now = 0.0
    engine._cache = DetectionCache(16, 60, time_fn=lambda: now)
    model = engine.detectors[-1]
    assert UNSUPPORTED not in (await engine.scrub_document(TEXT))[0]
    if invalidate == "disabled":
        engine._cache = None
    elif invalidate == "expired":
        now = 61.0
    else:
        engine.config.detectors.minilm.score_threshold = 0.8
    assert UNSUPPORTED not in (await engine.scrub_document(TEXT))[0]
    assert model.calls == 2
    # A known exact value must never certify an unseen leaf as complete.
    assert UNSUPPORTED not in (await engine.scrub_document(TEXT + "; more"))[0]
    assert model.calls == 3


@pytest.mark.parametrize("queued", [False, True])
async def test_deferred_learning_respects_changed_settings(make_engine, monkeypatch, queued):
    from privaite.pii.engine import pre_scan_end

    engine = await make_engine()
    model = engine.detectors[-1]
    original = model.detect
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow(text, language):
        entered.set()
        await release.wait()
        return await original(text, language)

    monkeypatch.setattr(model, "detect", slow)
    token = pre_scan_end.set(asyncio.get_running_loop().time() + (0 if queued else 0.02))
    try:
        with pytest.raises(PIIProcessingError):
            await engine.scrub_document(TEXT)
        await asyncio.wait_for(entered.wait(), 1)
        engine.config.detectors.minilm.score_threshold = 0.8
    finally:
        pre_scan_end.reset(token)
        release.set()
    if engine._pre_scan_task is not None:
        await engine._pre_scan_task
    await engine._learner.drain()
    assert not engine._signatures.detect(TEXT)
    assert UNSUPPORTED not in (await engine.scrub_document(TEXT))[0]
    assert model.calls == 2


@pytest.mark.parametrize("invalidate", ["expired", "evicted", "settings"])
async def test_background_refills_model_cache(make_engine, monkeypatch, invalidate):
    from privaite.pii.cache import DetectionCache
    from privaite.pii.engine import pre_scan_end

    engine = await make_engine()
    now = 0.0
    engine._cache = DetectionCache(2, 60, time_fn=lambda: now)
    model = engine.detectors[-1]
    token = pre_scan_end.set(asyncio.get_running_loop().time() - 1)
    try:
        with pytest.raises(PIIProcessingError):
            await engine.scrub_document(TEXT)
        await engine._learner.drain()
        assert model.calls == 1
        assert UNSUPPORTED not in (await engine.scrub_document(TEXT))[0]
        unsearchable = engine._learner.unsearchable
        if invalidate == "expired":
            now = 61.0
        elif invalidate == "evicted":
            with pytest.raises(PIIProcessingError):
                await engine.scrub_document("Independent leaf")
            await engine._learner.drain()
        else:
            engine.config.detectors.minilm.score_threshold = 0.8
        calls = model.calls
        accepted = engine._learner.accepted
        entered = asyncio.Event()
        release = asyncio.Event()
        original = model.detect

        async def slow(text, language):
            entered.set()
            await release.wait()
            return await original(text, language)

        monkeypatch.setattr(model, "detect", slow)
        try:
            with pytest.raises(PIIProcessingError):
                await engine.scrub_document(TEXT)
            assert engine._learner.accepted == accepted + 1
            await asyncio.wait_for(entered.wait(), 1)
            results = await asyncio.gather(
                *(engine.scrub_document(TEXT) for _ in range(4)), return_exceptions=True
            )
            assert all(isinstance(result, PIIProcessingError) for result in results)
            assert engine._learner.accepted == accepted + 1
        finally:
            release.set()
        await engine._learner.drain()
        masked, mapping = await engine.scrub_document(TEXT)
        assert UNSUPPORTED not in masked and VALUE not in masked and ALLOWED in masked
        assert engine.restore_document(masked, mapping) == TEXT
        assert model.calls == calls + 1
        assert engine._learner.unsearchable == unsearchable + (invalidate == "settings")
    finally:
        pre_scan_end.reset(token)


async def test_signatures_run_before_optional_model(make_engine, monkeypatch):
    engine = await make_engine()
    original = engine.detectors[-1].detect
    lookup = engine._signatures.detect
    looked_up = False

    def detect_signatures(text):
        nonlocal looked_up
        looked_up = True
        return lookup(text)

    async def detect_model(text, language):
        assert looked_up
        return await original(text, language)

    monkeypatch.setattr(engine._signatures, "detect", detect_signatures)
    monkeypatch.setattr(engine.detectors[-1], "detect", detect_model)
    masked, mapping = await engine.scrub_document(TEXT)
    assert VALUE not in masked and UNSUPPORTED not in masked and ALLOWED in masked
    assert engine.restore_document(masked, mapping) == TEXT


async def test_stable_adaptive_replay_reuses_final_verdict(make_engine, monkeypatch):
    engine = await make_engine(learning=False)
    masked, _ = await engine.scrub_document(TEXT)

    def unexpected_lookup(text):
        pytest.fail("Stable complete replay should not repeat signature lookup")

    monkeypatch.setattr(engine._signatures, "detect", unexpected_lookup)
    replay, mapping = await engine.scrub_document(TEXT)
    assert replay == masked
    assert engine.restore_document(replay, mapping) == TEXT
