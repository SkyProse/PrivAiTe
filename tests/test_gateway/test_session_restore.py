from __future__ import annotations

import json
import sqlite3

import pytest
from httpx import ASGITransport, AsyncClient

from privaite.config.schema import SessionRestoreConfig
from privaite.pii.session_store import SessionRestoreStore
from tests.test_gateway.conftest import FakeDetector, make_gateway_app

_SESSION = {"x-privaite-session": "a" * 64}
_OTHER = {"x-privaite-session": "b" * 64}
_NAME = "Synthetic Customer Name"


def _app(store):
    app, upstream = make_gateway_app(detector=FakeDetector({_NAME: "PERSON"}))
    app.state.session_restore_store = store
    return app, upstream


def _client(app):
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def store_config(tmp_path):
    key_file = tmp_path / "key"
    key_file.write_bytes(bytes(range(32)))
    return SessionRestoreConfig(
        enabled=True, database=str(tmp_path / "mapping.db"), key_file=str(key_file)
    )


@pytest.mark.asyncio
async def test_messages_restores_old_placeholder_from_signed_thinking_across_restart(store_config):
    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    body = {
        "model": "claude-test",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": _NAME}],
    }
    upstream.set_json({"content": [{"type": "text", "text": "ok"}]})
    async with _client(app) as c:
        response = await c.post("/v1/messages", json=body, headers=_SESSION)
    assert response.status_code == 200
    issued = upstream.sent_json()["messages"][0]["content"]
    assert issued.startswith("<PERSON_") and _NAME not in issued
    assert "x-privaite-session" not in upstream.request.headers
    store.close()
    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    thinking = {"type": "thinking", "thinking": "about " + issued, "signature": "fixture"}
    body["messages"].extend(
        [{"role": "assistant", "content": [thinking]}, {"role": "user", "content": "Continue."}]
    )
    upstream.set_json({"content": [{"type": "text", "text": issued}]})
    async with _client(app) as c:
        response = await c.post("/v1/messages", json=body, headers=_SESSION)
    assert response.json()["content"][0]["text"] == _NAME
    sent = upstream.sent_json()["messages"]
    assert sent[0]["content"] == issued
    assert sent[1]["content"][0] == thinking
    store.close()


@pytest.mark.asyncio
async def test_history_can_restore_across_routes_but_not_sessions_or_input_literals(store_config):
    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    upstream.set_json({"output": []})
    async with _client(app) as c:
        response = await c.post(
            "/v1/responses", json={"model": "test", "input": _NAME}, headers=_SESSION
        )
        assert response.status_code == 200
        issued = upstream.sent_json()["input"]
        upstream.set_json({"content": [{"type": "text", "text": issued}]})
        for headers, text, expected in [
            (_SESSION, "Continue.", _NAME),
            (_OTHER, "Continue.", issued),
            ({}, "Continue.", issued),
            (_SESSION, issued, issued),
        ]:
            body = {
                "model": "test",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": text}],
            }
            response = await c.post("/v1/messages", json=body, headers=headers)
            assert response.status_code == 200
            assert response.json()["content"][0]["text"] == expected
    store.close()


@pytest.mark.asyncio
async def test_history_expiration_and_encrypted_storage(store_config, monkeypatch):
    from privaite.pii import session_store

    now = [1000000.0]
    monkeypatch.setattr(session_store.time, "time", lambda: now[0])
    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    upstream.set_json({"output": []})
    async with _client(app) as c:
        response = await c.post(
            "/v1/responses", json={"model": "test", "input": _NAME}, headers=_SESSION
        )
        assert response.status_code == 200
        issued = upstream.sent_json()["input"]
        with sqlite3.connect(store_config.database) as db:
            assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
        assert _NAME.encode() not in store.path.read_bytes()
        assert issued.encode() not in store.path.read_bytes()
        now[0] += 7 * 24 * 3600 + 1
        upstream.set_json(
            {"output": [{"type": "message", "content": [{"type": "output_text", "text": issued}]}]}
        )
        response = await c.post(
            "/v1/responses", json={"model": "test", "input": "Continue."}, headers=_SESSION
        )
        assert response.json()["output"][0]["content"][0]["text"] == issued
        with sqlite3.connect(store_config.database) as db:
            assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    store.close()


@pytest.mark.asyncio
async def test_historical_placeholder_restored_in_split_sse(store_config):
    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    upstream.set_json({"output": []})
    async with _client(app) as c:
        await c.post("/v1/responses", json={"model": "test", "input": _NAME}, headers=_SESSION)
        issued = upstream.sent_json()["input"]
        upstream.set_sse(
            [
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": part},
                    },
                )
                for part in [issued[:8], issued[8:]]
            ]
            + [("content_block_stop", {"type": "content_block_stop", "index": 0})]
        )
        response = await c.post(
            "/v1/messages",
            json={
                "model": "test",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "Continue."}],
            },
            headers=_SESSION,
        )
        deltas = [
            json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")
        ]
        assert (
            "".join(e["delta"]["text"] for e in deltas if e["type"] == "content_block_delta")
            == _NAME
        )
    store.close()


@pytest.mark.asyncio
async def test_shared_local_history_without_credentials_on_core_and_gateway(store_config):
    first = SessionRestoreStore(store_config)
    second = SessionRestoreStore(store_config)
    direct, upstream = _app(first)
    router, _ = _app(second)

    class Provider:
        def has_model(self, model):
            return model == "test"

        async def completion(self, **kwargs):
            return {"choices": [{"message": {"role": "assistant", "content": issued}}]}

        async def text_completion(self, **kwargs):
            return {"choices": [{"text": issued}]}

    router.state.provider_router = Provider()
    upstream.set_json({"output": []})
    async with _client(direct) as c:
        response = await c.post("/v1/responses", json={"model": "test", "input": _NAME})
        assert response.status_code == 200
        issued = upstream.sent_json()["input"]
    async with _client(router) as c:
        chat = await c.post(
            "/v1/chat/completions",
            json={"model": "test", "messages": [{"role": "user", "content": "Continue."}]},
        )
        assert chat.status_code == 200
        assert chat.json()["choices"][0]["message"]["content"] == _NAME
        completion = await c.post("/v1/completions", json={"model": "test", "prompt": "Continue."})
        assert completion.status_code == 200
        assert completion.json()["choices"][0]["text"] == _NAME
    first.close()
    second.close()


@pytest.mark.asyncio
async def test_nonlocal_requests_never_access_the_store(store_config):
    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    async with AsyncClient(
        transport=ASGITransport(app=app, client=("192.0.2.1", 1234)), base_url="http://test"
    ) as c:
        response = await c.post("/v1/responses", json={"model": "test", "input": _NAME})
    assert response.status_code == 400
    assert upstream.request is None
    store.close()


@pytest.mark.parametrize("method", ["mask", "redact"])
@pytest.mark.asyncio
async def test_irreversible_values_never_enter_session_database(store_config, method):
    from privaite.config.schema import EntityOverride

    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    app.state.config.pii.anonymization.entity_overrides["PERSON"] = EntityOverride(method=method)
    upstream.set_json({"output": []})
    async with _client(app) as c:
        response = await c.post("/v1/responses", json={"model": "test", "input": _NAME})
    assert response.status_code == 200
    assert _NAME not in upstream.sent_json()["input"]
    with sqlite3.connect(store_config.database) as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    store.close()


def test_session_restore_rejects_nonlocal_binding(store_config):
    from privaite.config.schema import PIIConfig, PrivAiTeConfig

    with pytest.raises(ValueError, match="loopback"):
        PrivAiTeConfig(pii=PIIConfig(session_restore=store_config))


@pytest.mark.asyncio
async def test_count_tokens_does_not_create_a_session(store_config):
    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    upstream.set_json({"input_tokens": 7})
    async with _client(app) as c:
        response = await c.post(
            "/v1/messages/count_tokens",
            json={"model": "test", "messages": [{"role": "user", "content": _NAME}]},
        )
    assert response.status_code == 200
    with sqlite3.connect(store_config.database) as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    store.close()


@pytest.mark.asyncio
async def test_unrelated_local_requests_do_not_extend_a_placeholders_lifetime(
    store_config, monkeypatch
):
    from privaite.pii import session_store

    now = [1000000.0]
    monkeypatch.setattr(session_store.time, "time", lambda: now[0])
    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    upstream.set_json({"output": []})
    async with _client(app) as c:
        await c.post("/v1/responses", json={"model": "test", "input": _NAME})
        issued = upstream.sent_json()["input"]
        now[0] += 6 * 86400
        await c.post("/v1/responses", json={"model": "test", "input": "Unrelated text."})
        now[0] += 86401
        upstream.set_json(
            {"output": [{"type": "message", "content": [{"type": "output_text", "text": issued}]}]}
        )
        response = await c.post("/v1/responses", json={"model": "test", "input": "Continue."})
        assert response.json()["output"][0]["content"][0]["text"] == issued
    store.close()


@pytest.mark.asyncio
async def test_chat_stream_restores_history_with_empty_detection_map(store_config):
    from tests.test_api.test_chat_endpoint import FakeProviderRouter, _sse_payloads

    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    router = FakeProviderRouter()
    app.state.provider_router = router
    upstream.set_json({"output": []})
    async with _client(app) as c:
        await c.post("/v1/responses", json={"model": "test", "input": _NAME})
        issued = upstream.sent_json()["input"]
        router.stream_deltas = [{"content": issued[:8]}, {"content": issued[8:]}]
        response = await c.post(
            "/v1/chat/completions",
            json={
                "model": "test",
                "stream": True,
                "messages": [{"role": "user", "content": "Continue."}],
            },
        )
        assert response.status_code == 200
        assert (
            "".join(
                event["choices"][0]["delta"].get("content") or ""
                for event in _sse_payloads(response.text)
            )
            == _NAME
        )
    store.close()


def test_concurrent_shared_database_merges_updates_and_refreshes_cache(store_config):
    from privaite.config.schema import PIIConfig

    first = SessionRestoreStore(store_config)
    second = SessionRestoreStore(store_config)
    scope = first.scope({}, PIIConfig())
    a = first.begin(scope, {})
    b = second.begin(scope, {})
    for mapping, original in [(a, "Fixture Alpha"), (b, "Fixture Beta")]:
        fake = mapping.numbered_placeholder("PERSON", original)
        mapping.add(original, fake, "PERSON")
    first.finish(a)
    second.finish(b)
    restored = first.begin(scope, {}).for_restore().get_all_fakes()
    assert set(restored.values()) == {"Fixture Alpha", "Fixture Beta"}
    first.close()
    second.close()


def test_configuration_can_enable_shared_restore_from_environment(
    store_config, monkeypatch, tmp_path
):
    from privaite.config.loader import load_config

    config_file = tmp_path / "config.yaml"
    config_file.write_text("server:\n  host: 127.0.0.1\n", encoding="utf-8")
    monkeypatch.setenv("PRIVAITE_SESSION_RESTORE", "true")
    monkeypatch.setenv("PRIVAITE_SESSION_RESTORE_DATABASE", store_config.database)
    monkeypatch.setenv("PRIVAITE_SESSION_RESTORE_KEY_FILE", store_config.key_file)
    config = load_config(config_file)
    assert config.pii.session_restore == store_config


@pytest.mark.asyncio
async def test_responses_opaque_reasoning_preserves_stable_alias_and_restores_visible_text(
    store_config,
):
    store = SessionRestoreStore(store_config)
    app, upstream = _app(store)
    upstream.set_json({"output": []})
    async with _client(app) as c:
        await c.post("/v1/responses", json={"model": "test", "input": _NAME})
        issued = upstream.sent_json()["input"]
        reasoning = {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": issued}],
            "encrypted_content": "opaque",
        }
        upstream.set_json(
            {"output": [{"type": "message", "content": [{"type": "output_text", "text": issued}]}]}
        )
        response = await c.post(
            "/v1/responses",
            json={"model": "test", "input": [reasoning, {"role": "user", "content": _NAME}]},
        )
        assert response.status_code == 200
        assert upstream.sent_json()["input"] == [reasoning, {"role": "user", "content": issued}]
        assert response.json()["output"][0]["content"][0]["text"] == _NAME
    store.close()


def test_persistent_numbered_restore_rejects_fake_replacement_configuration(store_config):
    from privaite.config.schema import AnonymizationConfig, EntityOverride, PIIConfig

    for anonymization in [
        AnonymizationConfig(method="fake_replacement"),
        AnonymizationConfig(entity_overrides={"PERSON": EntityOverride(method="fake_replacement")}),
    ]:
        with pytest.raises(ValueError, match="fake_replacement"):
            PIIConfig(session_restore=store_config, anonymization=anonymization)
