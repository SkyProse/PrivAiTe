from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from privaite.config.schema import SessionRestoreConfig
from privaite.pii.session_store import SessionRestoreStore
from tests.test_gateway.conftest import BoomDetector, FakeDetector, make_gateway_app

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
        "scrub_aliases",
        "restore_aliases",
        "visible_text",
        "scrub_detail",
    }
    detail = record["scrub_detail"]
    assert set(detail) == {
        "texts",
        "chars",
        "max_chars",
        "slowest_chars",
        "slowest_ms",
        "cache_hits",
        "cache_misses",
        "miss_chars",
        "flight_joins",
        "detect_ms",
        "known_ms",
        "anonymize_ms",
        "submit_ms",
    }
    assert detail["texts"] == 1
    assert (
        detail["chars"] == detail["max_chars"] == detail["slowest_chars"] == len("marie@acme.com")
    )
    assert 0 <= detail["detect_ms"] <= record["scrub_ms"]
    assert detail["slowest_ms"] <= record["scrub_ms"]
    assert detail["cache_hits"] == 0 and detail["cache_misses"] == 0
    assert record["scrub_aliases"] == record["restore_aliases"] == 1
    assert record["visible_text"] == {"final": {"known": 1, "unknown": 0, "remaining": 0}}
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
    for record in (first, hit, failure):
        assert record["scrub_aliases"] is None and record["restore_aliases"] is None
        assert record["visible_text"] == {}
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
    assert record["visible_text"] == {"delta": {"known": 1, "unknown": 0, "remaining": 0}}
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


@pytest.mark.parametrize("terminal", ["response.completed", "response.incomplete"])
async def test_responses_stream_alias_diagnostics(records, terminal):
    app, upstream = make_gateway_app(stage_timings=True)
    known = "<EMAIL_ADDRESS_1>"
    unknown = "<PERSON_" + "9" * 29 + ">"
    text = known + " / " + unknown
    channel = {"item_id": "synthetic-item", "output_index": 0, "content_index": 0}
    events = []
    # Split both known and unknown placeholders, including the closing delimiter.
    for fragment in (known[:7], known[7:], " / ", unknown[:12], unknown[12:-1], ">"):
        kind = "response.output_text.delta"
        events.append((kind, {"type": kind, **channel, "delta": fragment}))
    for kind in ("response.reasoning_text.delta", "response.custom_tool_call_input.delta"):
        events.append((kind, {"type": kind, **channel, "delta": unknown}))
    kind = "response.output_text.done"
    events.append((kind, {"type": kind, **channel, "text": text}))
    kind = "response.output_item.done"
    item = {"type": "message", "content": [{"type": "output_text", "text": unknown}]}
    events.append((kind, {"type": kind, "item": item}))
    completed = {
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]
    }
    events.append((terminal, {"type": terminal, "response": completed}))
    upstream.set_sse(events)
    async with client(app) as c:
        response = await c.post(
            "/v1/responses",
            json={"model": "test", "input": BODY["messages"][0]["content"], "stream": True},
        )
    assert response.status_code == 200
    [record] = records()
    assert record["scrub_aliases"] == record["restore_aliases"] == 1
    counts = {"known": 1, "unknown": 1, "remaining": 1}
    assert record["visible_text"] == {
        "delta": counts,
        "done": counts,
        "item_done": {"known": 0, "unknown": 1, "remaining": 1},
        "final": counts,
    }
    assert unknown not in json.dumps(record)
    assert known not in json.dumps(record)
    assert "synthetic-item" not in json.dumps(record)
    data = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
    assert (
        "".join(e["delta"] for e in data if e["type"] == "response.output_text.delta")
        == BODY["messages"][0]["content"] + " / " + unknown
    )


async def test_responses_final_visible_text_excludes_opaque_and_tool_items(records):
    app, upstream = make_gateway_app(stage_timings=True)
    known = "<EMAIL_ADDRESS_1>"
    unknown = "<PERSON_987654321>"
    upstream.set_json(
        {
            "output": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": unknown}]},
                {"type": "function_call", "arguments": json.dumps({"value": unknown})},
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": known + " " + unknown}],
                },
            ]
        }
    )
    async with client(app) as c:
        response = await c.post(
            "/v1/responses", json={"model": "test", "input": BODY["messages"][0]["content"]}
        )
    assert response.status_code == 200
    [record] = records()
    assert record["visible_text"] == {"final": {"known": 1, "unknown": 1, "remaining": 1}}


@pytest.mark.parametrize("pii_enabled,deanonymize", [(False, True), (True, False), (True, True)])
async def test_passthrough_has_no_visible_alias_observation(records, pii_enabled, deanonymize):
    app, upstream = make_gateway_app(
        stage_timings=True, pii_enabled=pii_enabled, deanonymize=deanonymize
    )
    upstream.set_json({"content": [{"type": "text", "text": "<PERSON_987654321>"}]})
    async with client(app) as c:
        response = await c.post(
            PATH, json={"model": "test", "messages": [{"role": "user", "content": "Continue."}]}
        )
    assert response.status_code == 200
    [record] = records()
    assert record["visible_text"] == {}
    expected = 0 if pii_enabled else None
    assert record["scrub_aliases"] == record["restore_aliases"] == expected


async def test_history_and_protected_literal_alias_diagnostics(records, tmp_path):
    key = tmp_path / "key"
    key.write_bytes(bytes(range(32)))
    store = SessionRestoreStore(
        SessionRestoreConfig(enabled=True, database=str(tmp_path / "restore.db"), key_file=str(key))
    )
    names = {"Fixture First": "PERSON", "Fixture Second": "PERSON"}
    app, upstream = make_gateway_app(stage_timings=True, detector=FakeDetector(names))
    app.state.session_restore_store = store
    try:
        async with client(app) as c:
            path = "/v1/responses"
            response = await c.post(path, json={"model": "test", "input": "Fixture First"})
            assert response.status_code == 200
            issued = upstream.sent_json()["input"]
            upstream.set_json(
                {
                    "output": [
                        {"type": "message", "content": [{"type": "output_text", "text": issued}]}
                    ]
                }
            )
            protected = await c.post(
                path, json={"model": "test", "input": issued + " Fixture Second"}
            )
            history = await c.post(path, json={"model": "test", "input": "Continue."})
        assert protected.json()["output"][0]["content"][0]["text"] == issued
        assert history.json()["output"][0]["content"][0]["text"] == "Fixture First"
        _, literal_record, history_record = records()
        assert literal_record["scrub_aliases"] == literal_record["restore_aliases"] == 1
        assert literal_record["visible_text"] == {
            "final": {"known": 0, "unknown": 1, "remaining": 1}
        }
        assert history_record["scrub_aliases"] == 0 and history_record["restore_aliases"] == 2
        assert history_record["visible_text"] == {
            "final": {"known": 1, "unknown": 0, "remaining": 0}
        }
        assert issued not in json.dumps(records())
    finally:
        store.close()


async def test_scrub_detail_counts_cache_hits_and_misses(records):
    app, upstream = make_gateway_app(stage_timings=True, detection_cache=True)
    upstream.set_json({"content": [{"type": "text", "text": "ok"}]})
    async with client(app) as c:
        assert (await c.post(PATH, json=BODY)).status_code == 200
        assert (await c.post(PATH, json=BODY)).status_code == 200
    first, second = (r["scrub_detail"] for r in records())
    assert first["cache_hits"] == 0 and first["cache_misses"] == 1
    assert first["miss_chars"] == len("marie@acme.com")
    assert second["cache_hits"] == 1 and second["cache_misses"] == 0
    assert second["miss_chars"] == 0


async def test_upstream_connections_are_kept_alive_between_agent_turns():
    from privaite.gateway.relay import create_gateway_client

    upstream = create_gateway_client()
    try:
        assert upstream._transport._pool._keepalive_expiry == 60.0
    finally:
        await upstream.aclose()
