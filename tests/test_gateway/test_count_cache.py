from __future__ import annotations

import httpx
import pytest

from tests.test_gateway.conftest import BoomDetector, make_gateway_app

PATH = "/v1/messages/count_tokens"
BODY = {"model": "claude-test", "messages": [{"role": "user", "content": "hello"}]}
HEADERS = {"x-api-key": "synthetic-test-key", "anthropic-version": "2023-06-01"}


async def test_count_cache_enabled_returns_exact_previous_count():
    app, upstream = make_gateway_app(count_cache=True)
    upstream.set_json({"input_tokens": 123})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        first = await client.post(PATH, json=BODY, headers=HEADERS)
        upstream.set_json({"input_tokens": 456})
        second = await client.post(PATH, json=BODY, headers=HEADERS)
        assert first.json() == second.json() == {"input_tokens": 123}
        assert upstream.sent_json() == BODY


@pytest.mark.parametrize("change", ["auth", "model", "beta", "query", "body", "upstream"])
async def test_count_cache_isolates_effective_requests(change):
    app, upstream = make_gateway_app(count_cache=True)
    upstream.set_json({"input_tokens": 123})
    headers = dict(HEADERS)
    body = dict(BODY)
    path = PATH
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.post(path, json=body, headers=headers)).json() == {"input_tokens": 123}
        upstream.set_json({"input_tokens": 456})
        if change == "auth":
            headers["x-api-key"] = "another-synthetic-key"
        elif change == "model":
            body["model"] = "another-model"
        elif change == "beta":
            headers["anthropic-beta"] = "test-beta"
        elif change == "query":
            path += "?beta=true"
        elif change == "upstream":
            app.state.config.gateway.anthropic.base_url = "https://other.test/v1"
        else:
            body["messages"] = [{"role": "user", "content": "different text"}]
        assert (await client.post(path, json=body, headers=headers)).json() == {"input_tokens": 456}


@pytest.mark.parametrize("case", ["disabled", "anonymous", "error", "extra", "media", "generation"])
async def test_ineligible_counts_are_never_reused(case):
    app, upstream = make_gateway_app(count_cache=case != "disabled")
    headers = {} if case == "anonymous" else HEADERS
    body = dict(BODY)
    path = "/v1/messages" if case == "generation" else PATH
    if case == "media":
        body["messages"] = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {"type": "url", "url": "https://example.test/doc"},
                    }
                ],
            }
        ]
    if case == "error":
        upstream.status = 429
    upstream.set_json(
        {"input_tokens": 123, "extra": "value"} if case == "extra" else {"input_tokens": 123}
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        await client.post(path, json=body, headers=headers)
        upstream.status = 200
        upstream.set_json({"input_tokens": 456})
        assert (await client.post(path, json=body, headers=headers)).json() == {"input_tokens": 456}


@pytest.mark.parametrize("directive", ["no-store", "no-cache", "private, No-Cache"])
async def test_count_cache_respects_upstream_cache_control(directive):
    app, upstream = make_gateway_app(count_cache=True)
    upstream.set_json({"input_tokens": 123})
    upstream.headers["cache-control"] = directive
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.post(PATH, json=BODY, headers=HEADERS)).json() == {"input_tokens": 123}
        upstream.set_json({"input_tokens": 456})
        assert (await client.post(PATH, json=BODY, headers=HEADERS)).json() == {"input_tokens": 456}


async def test_count_cache_closes_upstream_on_early_stream_exit():
    from privaite.config.schema import CountTokensCacheConfig
    from privaite.gateway.count_cache import CountTokensCache

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"input_tokens":'
            yield b"123}"

    cache = CountTokensCache(CountTokensCacheConfig())
    upstream = httpx.Response(200, stream=Stream(), headers={"content-type": "application/json"})
    key = b"synthetic-key"
    stream = cache.stream(key, upstream)
    assert await anext(stream) == b'{"input_tokens":'
    await stream.aclose()
    assert upstream.is_closed
    assert cache.get(key) is None


async def test_count_cache_never_bypasses_scrub():
    app, upstream = make_gateway_app(count_cache=True)
    upstream.set_json({"input_tokens": 123})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.post(PATH, json=BODY, headers=HEADERS)).status_code == 200
        app.state.pii_engine.detectors = [BoomDetector()]
        assert (await client.post(PATH, json=BODY, headers=HEADERS)).status_code == 500


async def test_count_cache_ttl_and_lru(monkeypatch):
    from privaite.gateway import count_cache

    now = [100.0]
    monkeypatch.setattr(count_cache, "time", type("Clock", (), {"monotonic": lambda: now[0]}))
    app, upstream = make_gateway_app(count_cache=True)
    cfg = app.state.config.gateway.count_tokens_cache
    cfg.max_entries = 2
    cfg.ttl_seconds = 60
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:

        async def count(model, value):
            upstream.set_json({"input_tokens": value})
            response = await client.post(PATH, json={**BODY, "model": model}, headers=HEADERS)
            return response.json()["input_tokens"]

        assert await count("a", 1) == 1
        assert await count("b", 2) == 2
        assert await count("a", 3) == 1
        assert await count("c", 4) == 4
        assert await count("b", 5) == 5
        now[0] += 60
        assert await count("b", 6) == 6


async def test_count_cache_handles_scrubbed_content_and_drops_old_response_headers():
    app, upstream = make_gateway_app(count_cache=True)
    upstream.set_json({"input_tokens": 17})
    upstream.headers["request-id"] = "old-request"
    body = {**BODY, "messages": [{"role": "user", "content": "mail marie@acme.com"}]}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        first = await client.post(PATH, json=body, headers=HEADERS)
        assert first.headers["request-id"] == "old-request"
        assert upstream.sent_json()["messages"][0]["content"] == "mail <EMAIL_ADDRESS_1>"
        upstream.set_json({"input_tokens": 99})
        second = await client.post(PATH, json=body, headers=HEADERS)
        assert second.json() == {"input_tokens": 17}
        assert "request-id" not in second.headers


async def test_count_cache_diagnostics_classify_requests_and_responses():
    app, upstream = make_gateway_app(count_cache=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        upstream.set_json({"input_tokens": 123})
        await client.post(PATH, json=BODY, headers=HEADERS)
        await client.post(PATH, json=BODY, headers=HEADERS)
        upstream.headers["cache-control"] = "no-store"
        await client.post(PATH, json=BODY, headers={**HEADERS, "x-request-id": "different"})
        upstream.set_json({"input_tokens": 123, "other": 1})
        await client.post(PATH, json={**BODY, "model": "different"}, headers=HEADERS)
        await client.post(PATH, json={**BODY, "stream": True}, headers=HEADERS)
        await client.post(PATH, json=BODY)
        counters = (await client.get("/stats")).json()["count_tokens_cache"]
        assert counters["hit"] == 1
        assert counters["miss"] == 3
        assert counters["stored"] == 1
        assert counters["response_policy"] == 1
        assert counters["response_shape"] == 1
        assert counters["bypass_body"] == 1
        assert counters["bypass_credentials"] == 1
        assert counters["same_request"] == 1
        assert counters["body_changed"] == 1
        assert counters["headers_changed"] == 2


async def test_count_cache_diagnostics_do_not_grow_with_unique_requests():
    app, upstream = make_gateway_app(count_cache=True)
    app.state.config.gateway.count_tokens_cache.max_entries = 2
    upstream.set_json({"input_tokens": 123})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        before = (await client.get("/stats")).json()["count_tokens_cache"]
        for i in range(20):
            await client.post(PATH, json={**BODY, "model": str(i)}, headers=HEADERS)
            await client.post(PATH, json={**BODY, f"field_{i}": i}, headers=HEADERS)
        after = (await client.get("/stats")).json()["count_tokens_cache"]
        assert after.keys() == before.keys()
        assert after["miss"] == after["stored"] == after["bypass_body"] == 20
        assert after["body_changed"] == 19
        assert after["headers_changed"] == 1  # content-length changes at 10
        assert after["entries"] == 2
        assert max(after.values()) <= 2**64 - 1


async def test_count_cache_diagnostics_reset_and_saturate():
    app, upstream = make_gateway_app(count_cache=True)
    cache = app.state.count_tokens_cache
    cache._counters["bypass_body"] = 2**64 - 1
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        await client.post(PATH, json={**BODY, "extra": True}, headers=HEADERS)
        assert (await client.get("/stats")).json()["count_tokens_cache"]["bypass_body"] == 2**64 - 1
    fresh, _ = make_gateway_app(count_cache=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fresh), base_url="http://test"
    ) as client:
        assert (await client.get("/stats")).json()["count_tokens_cache"]["bypass_body"] == 0


@pytest.mark.parametrize(
    "status, policy, reason",
    [
        (429, False, "response_status"),
        (200, True, "response_policy"),
        (200, False, "response_shape"),
    ],
)
async def test_count_cache_diagnostics_classify_restored_sse(status, policy, reason):
    app, upstream = make_gateway_app(count_cache=True)
    upstream.set_sse([])
    upstream.status = status
    if policy:
        upstream.headers["cache-control"] = "no-store"
    body = {**BODY, "messages": [{"role": "user", "content": "mail marie@acme.com"}]}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.post(PATH, json=body, headers=HEADERS)).status_code == status
        counters = (await client.get("/stats")).json()["count_tokens_cache"]
        assert counters[reason] == 1
        assert counters["stored"] == 0


async def test_count_cache_diagnostics_count_incomplete_buffered_response():
    app, _ = make_gateway_app(count_cache=True)

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"input_tokens":'
            raise httpx.ReadError("interrupted")

    await app.state.gateway_client.aclose()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, stream=BrokenStream(), headers={"content-type": "application/json"}
            )
        )
    ) as upstream:
        app.state.gateway_client = upstream
        body = {**BODY, "messages": [{"role": "user", "content": "mail marie@acme.com"}]}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            assert (await client.post(PATH, json=body, headers=HEADERS)).status_code == 500
            counters = (await client.get("/stats")).json()["count_tokens_cache"]
            assert counters["incomplete_response"] == 1
            assert counters["stored"] == 0
