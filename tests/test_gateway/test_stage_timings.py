from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from tests.test_gateway.conftest import BoomDetector, make_gateway_app

BODY = {"model": "test-model", "messages": [{"role": "user", "content": "marie@acme.com"}]}
PATH = "/v1/messages"
LOGGER = "privaite.gateway.timings"


@pytest.fixture
def records(caplog, monkeypatch):
    logger = logging.getLogger(LOGGER)
    monkeypatch.setattr(logger, "propagate", False)
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger=LOGGER)
    try:
        yield lambda: [json.loads(r.getMessage()) for r in caplog.records if r.name == LOGGER]
    finally:
        logger.removeHandler(caplog.handler)


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.parametrize("enabled", [False, True])
async def test_json_timing_is_opt_in_and_value_free(records, enabled):
    app, upstream = make_gateway_app(stage_timings=enabled)
    upstream.set_json({"content": [{"type": "text", "text": "<EMAIL_ADDRESS_1>"}]})
    async with client(app) as c:
        response = await c.post(PATH + "?private=synthetic-query", json=BODY)
        await c.get("/health")
    assert response.json()["content"][0]["text"] == "marie@acme.com"
    assert upstream.sent_json()["messages"][0]["content"] == "<EMAIL_ADDRESS_1>"
    if not enabled:
        assert records() == []
        return
    [record] = records()
    assert record["route"] == PATH
    assert record["status"] == 200 and record["complete"] is True
    for stage in ("scrub_ms", "upstream_ms", "restore_ms", "first_body_ms", "total_ms"):
        assert 0 <= record[stage] <= record["total_ms"]
    assert set(record) == {
        "route",
        "status",
        "complete",
        "scrub_ms",
        "upstream_ms",
        "restore_ms",
        "first_body_ms",
        "total_ms",
    }
    assert "marie@acme.com" not in json.dumps(record)
    assert "synthetic-query" not in json.dumps(record)


async def test_cache_hit_and_scrub_failure_skip_upstream(records):
    app, upstream = make_gateway_app(stage_timings=True, count_cache=True)
    upstream.set_json({"input_tokens": 17})
    headers = {"x-api-key": "synthetic-test-key", "anthropic-version": "2023-06-01"}
    async with client(app) as c:
        assert (await c.post(PATH + "/count_tokens", json=BODY, headers=headers)).json() == {
            "input_tokens": 17
        }
        original_request = upstream.request
        assert (await c.post(PATH + "/count_tokens", json=BODY, headers=headers)).json() == {
            "input_tokens": 17
        }
        app.state.pii_engine.detectors = [BoomDetector()]
        assert (await c.post(PATH + "/count_tokens", json=BODY, headers=headers)).status_code == 500
    assert upstream.request is original_request
    first, hit, failure = records()
    assert first["upstream_ms"] is not None
    for record, status in [(hit, 200), (failure, 500)]:
        assert record["status"] == status and record["complete"] is True
        assert record["scrub_ms"] is not None
        assert record["upstream_ms"] is None and record["restore_ms"] is None


async def test_transport_failure(records):
    app, _ = make_gateway_app(stage_timings=True)

    def fail(request):
        raise httpx.ConnectError("synthetic failure", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as upstream:
        app.state.gateway_client = upstream
        async with client(app) as c:
            assert (await c.post(PATH, json=BODY)).status_code == 502
    [record] = records()
    assert record["status"] == 502 and record["complete"] is True
    assert record["upstream_ms"] is not None and record["restore_ms"] is None


async def test_body_read_failure_before_response_start(records):
    app, _ = make_gateway_app(stage_timings=True)

    class BrokenBody(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b"{"
            raise httpx.ReadError("synthetic body failure")

        async def aclose(self):
            self.closed = True

    stream = BrokenBody()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, stream=stream, headers={"content-type": "application/json"}
            )
        )
    ) as upstream:
        app.state.gateway_client = upstream
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as c:
            assert (await c.post(PATH, json=BODY)).status_code == 500
    assert stream.closed
    [record] = records()
    assert record["status"] is None and record["complete"] is False
    assert record["first_body_ms"] is None and record["restore_ms"] is None
    assert record["upstream_ms"] is not None


@pytest.mark.parametrize("broken", [False, True])
async def test_sse_timing_excludes_network_wait_and_tracks_completion(records, monkeypatch, broken):
    from privaite.gateway import timings

    now = 0.0

    def clock():
        nonlocal now
        now += 0.001
        return now

    monkeypatch.setattr(timings, "perf_counter", clock)
    app, _ = make_gateway_app(stage_timings=True)

    class Stream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            nonlocal now
            for text in ("<EMAIL_", "ADDRESS_1>"):
                now += 1
                data = {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": text},
                }
                yield f"event: content_block_delta\ndata: {json.dumps(data)}\n\n".encode()
            now += 1
            if broken:
                raise httpx.ReadError("synthetic stream failure")
            yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'

        async def aclose(self):
            self.closed = True

    stream = Stream()

    def handle(request):
        nonlocal now
        now += 0.5
        return httpx.Response(200, stream=stream, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as upstream:
        app.state.gateway_client = upstream
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as c:
            response = await c.post(PATH, json={**BODY, "stream": True})
    assert stream.closed
    [record] = records()
    assert record["status"] == 200
    assert record["complete"] is not broken
    assert 500 <= record["upstream_ms"] < 510
    assert 0 < record["restore_ms"] < 20
    assert 1500 <= record["first_body_ms"] < record["total_ms"]
    assert record["total_ms"] >= 3500
    if not broken:
        assert "marie@acme.com" in response.text
        assert "<EMAIL_ADDRESS_1>" not in response.text
        assert response.text.count('"type": "message_stop"') == 1


async def test_prefixed_gateway_route(records):
    app, upstream = make_gateway_app(stage_timings=True)
    upstream.set_json({"content": [{"type": "text", "text": "<EMAIL_ADDRESS_1>"}]})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, root_path="/proxy"), base_url="http://test"
    ) as c:
        response = await c.post("/proxy" + PATH, json=BODY)
    assert response.json()["content"][0]["text"] == "marie@acme.com"
    [record] = records()
    assert record["route"] == PATH and record["complete"] is True


async def test_client_disconnect_is_incomplete(records):
    app, _ = make_gateway_app(stage_timings=True)
    first_body = asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'event: message_start\ndata: {"type":"message_start"}\n\n'
            await asyncio.Future()

        async def aclose(self):
            self.closed = True

    stream = Stream()
    received = False

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": json.dumps({**BODY, "stream": True}).encode()}
        await first_body.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            first_body.set()

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, stream=stream, headers={"content-type": "text/event-stream"}
            )
        )
    ) as upstream:
        app.state.gateway_client = upstream
        await asyncio.wait_for(
            app(
                {
                    "type": "http",
                    "asgi": {"version": "3.0", "spec_version": "2.3"},
                    "http_version": "1.1",
                    "method": "POST",
                    "scheme": "http",
                    "path": PATH,
                    "root_path": "",
                    "query_string": b"",
                    "headers": [],
                    "server": ("test", 80),
                    "client": ("test", 1),
                },
                receive,
                send,
            ),
            timeout=2,
        )
    assert stream.closed
    [record] = records()
    assert record["status"] == 200 and record["complete"] is False
    assert record["first_body_ms"] is not None
