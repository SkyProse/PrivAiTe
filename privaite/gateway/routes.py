"""Gateway endpoints: scrub -> relay -> restore.

Opt-in routes that let agent CLIs (Claude Code, Codex) point their base URL at
PrivAiTe. The client's own provider token is relayed verbatim upstream; the
request is scrubbed under the same fail-closed policy as the OpenAI-compatible
endpoints, and the response (streaming or not) is restored before it reaches
the client. With PII off, or nothing detected, the relay is a pure passthrough
that streams without buffering.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from privaite.api.dependencies import get_config, get_pii_engine, record_pii_stats
from privaite.api.pipeline import SSE_HEADERS, resolve_input
from privaite.config.schema import GatewayUpstreamConfig, PrivAiTeConfig
from privaite.gateway.count_cache import CountTokensCache, cacheable_body
from privaite.gateway.protocols import ANTHROPIC_MESSAGES, OPENAI_RESPONSES, ProtocolSpec
from privaite.gateway.relay import (
    forward_request_headers,
    passthrough_stream,
    relay_response_headers,
    send_upstream,
)
from privaite.gateway.restore import restore_sse_stream, restore_tree
from privaite.gateway.scrub import scrub_anthropic_request, scrub_responses_request
from privaite.gateway.timings import StageTimings, measure
from privaite.pii.engine import PIIEngine
from privaite.pii.mapping import PIIMapping
from privaite.utils.errors import openai_error

logger = logging.getLogger("privaite.gateway")

ScrubFn = Callable[[PIIEngine, dict[str, Any]], Awaitable[tuple[dict[str, Any], PIIMapping]]]


def build_gateway_router(
    config: PrivAiTeConfig, count_cache: CountTokensCache | None
) -> APIRouter | None:
    """The gateway routes, or None when gateway mode is disabled (the app is
    then byte-for-byte identical to a gateway-less build)."""
    if not config.gateway.enabled:
        return None
    router = APIRouter(tags=["gateway"])
    wiring: tuple[tuple[ProtocolSpec, GatewayUpstreamConfig, ScrubFn], ...] = (
        (ANTHROPIC_MESSAGES, config.gateway.anthropic, scrub_anthropic_request),
        (OPENAI_RESPONSES, config.gateway.openai_responses, scrub_responses_request),
    )
    for spec, upstream, scrub in wiring:
        for local_path, upstream_path in spec.routes:
            route_cache = count_cache if local_path == "/v1/messages/count_tokens" else None
            router.add_api_route(
                local_path,
                _make_handler(spec, upstream, upstream_path, scrub, route_cache),
                methods=["POST"],
                response_model=None,
            )
    return router


def _make_handler(
    spec: ProtocolSpec,
    upstream: GatewayUpstreamConfig,
    upstream_path: str,
    scrub: ScrubFn,
    count_cache: CountTokensCache | None,
) -> Callable[[Request], Awaitable[Response]]:
    async def handler(request: Request) -> Response:
        return await _gateway_call(request, spec, upstream, upstream_path, scrub, count_cache)

    handler.__name__ = f"gateway_{spec.name}{upstream_path.replace('/', '_')}"
    return handler


async def _gateway_call(
    request: Request,
    spec: ProtocolSpec,
    upstream: GatewayUpstreamConfig,
    upstream_path: str,
    scrub: ScrubFn,
    count_cache: CountTokensCache | None,
) -> Response:
    config = get_config(request)
    timing: StageTimings | None = getattr(request.state, "gateway_timing", None)
    alias_timing = timing if upstream_path != "/messages/count_tokens" else None
    engine = get_pii_engine(request)
    raw = await request.body()
    mapping: PIIMapping | None = None
    content = raw
    wants_stream = False
    cacheable = False

    if config.pii.enabled and engine is not None:
        try:
            body = json.loads(raw)
        except ValueError:
            if count_cache is not None:
                count_cache.record("bypass_body")
            return openai_error("Request body must be valid JSON.", "invalid_request_error", 400)
        if not isinstance(body, dict):
            if count_cache is not None:
                count_cache.record("bypass_body")
            return openai_error("Request body must be a JSON object.", "invalid_request_error", 400)
        wants_stream = bool(body.get("stream"))

        async def _anonymize() -> tuple[dict[str, Any], PIIMapping]:
            scrubbed, new_mapping = await scrub(engine, body)
            record_pii_stats(request, new_mapping)
            if alias_timing is not None:
                alias_timing.scrub_aliases = new_mapping.alias_count
            return scrubbed, new_mapping

        # Fail closed: on a scrub error the request is rejected here and nothing
        # is forwarded (unless pii.on_error is the explicit "allow" opt-out, in
        # which case resolve_input hands back the raw body).
        with measure(timing, "scrub_ms"):
            payload, mapping, error = await resolve_input(
                True,
                body,
                _anonymize,
                config,
                logger,
                request,
                persist_session=upstream_path != "/messages/count_tokens",
            )
        if error is not None:
            if count_cache is not None:
                count_cache.record("bypass_scrub")
            return error
        content = json.dumps(payload, ensure_ascii=False).encode()
        if alias_timing is not None and mapping is not None:
            alias_timing.restore_aliases = mapping.alias_count
        cacheable = count_cache is not None and mapping is not None and cacheable_body(payload)

    if count_cache is not None and not cacheable:
        count_cache.record("bypass_scrub" if mapping is None else "bypass_body")

    url = upstream.base_url.rstrip("/") + upstream_path
    headers = forward_request_headers(request.headers, upstream.forward_headers)
    cache_key = None
    if cacheable and count_cache is not None:
        effective_request = request.app.state.gateway_client.build_request(
            "POST", url, params=request.url.query or None, headers=headers, content=content
        )
        cache_key = count_cache.key(effective_request)
        if cache_key is not None:
            count = count_cache.get(cache_key)
            if count is not None:
                logger.info("gateway %s -> 200 (count cache hit)", request.url.path)
                return JSONResponse({"input_tokens": count})
    with measure(timing, "upstream_ms"):
        upstream_resp = await send_upstream(
            request.app.state.gateway_client, url, request.url.query, headers, content
        )
    if isinstance(upstream_resp, JSONResponse):
        if count_cache is not None and cache_key is not None:
            count_cache.record("transport_error")
        return upstream_resp

    do_restore = (
        engine is not None
        and mapping is not None
        and not mapping.is_empty
        and config.pii.deanonymization.enabled
    )
    resp_headers = relay_response_headers(upstream_resp.headers)
    logger.info(
        "gateway %s -> %d (%s)",
        request.url.path,
        upstream_resp.status_code,
        "restore" if do_restore else "passthrough",
    )

    if not do_restore or engine is None or mapping is None:
        return StreamingResponse(
            count_cache.stream(cache_key, upstream_resp)
            if count_cache is not None and cache_key is not None
            else passthrough_stream(upstream_resp),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
        )

    # Trust the client's own `stream: true` over the response content-type: some
    # provider backends (the ChatGPT Codex backend) send an SSE body with no
    # text/event-stream content-type, and routing that into the JSON path would
    # relay it unrestored. Errors come back as JSON, so a non-200 always takes
    # the JSON path regardless of what was requested.
    content_type = upstream_resp.headers.get("content-type", "")
    is_stream = "text/event-stream" in content_type or (
        wants_stream and upstream_resp.status_code == 200
    )

    if is_stream:
        if count_cache is not None and cache_key is not None:
            count_cache.record(count_cache.response_rejection(upstream_resp) or "response_shape")
        return StreamingResponse(
            restore_sse_stream(upstream_resp, engine, mapping, spec, timing),
            status_code=upstream_resp.status_code,
            headers={**resp_headers, **SSE_HEADERS},
        )

    try:
        data = await upstream_resp.aread()
    except BaseException:
        if count_cache is not None and cache_key is not None:
            count_cache.record("incomplete_response")
        raise
    finally:
        await upstream_resp.aclose()
    if count_cache is not None and cache_key is not None:
        count_cache.remember(cache_key, upstream_resp, data)
    try:
        parsed = json.loads(data)
    except ValueError:
        # Non-JSON body: placeholders cannot appear outside JSON text payloads
        # from these APIs, relay it unchanged.
        return Response(content=data, status_code=upstream_resp.status_code, headers=resp_headers)
    try:
        with measure(timing, "restore_ms"):
            restored = restore_tree(engine, parsed, mapping, spec.skip_restore_types)
            if alias_timing is not None:
                alias_timing.observe_payload(mapping, parsed, restored, spec.name)
    except Exception:
        # Withhold the response rather than relay a half-restored body, and keep
        # the documented error shape: an unexpected restore failure used to reach
        # the client as a bare 500 with a traceback on stdout. The SSE path
        # already funnels everything through PIIProcessingError this way.
        logger.error("gateway restore failed; response withheld")
        return openai_error(
            "PII restore failed. Response withheld for privacy.", "server_error", 500, "pii_error"
        )
    return Response(
        content=json.dumps(restored, ensure_ascii=False).encode(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
    )


async def relay_models(request: Request) -> Response:
    """Answer GET /v1/models from the Responses upstream, with the caller's own
    credentials, exactly as the POST routes relay them.

    Codex refreshes its model catalog here before and during a session. PrivAiTe's
    own list is the core proxy's provider aliases, empty in a gateway-only
    deployment and in a shape Codex does not parse, so answering it made the CLI
    log a 401 on every turn (an older Codex exited on the equivalent 404). The
    route carries no user text: nothing to scrub on the way out, nothing to
    restore on the way back, so it is a pure passthrough.
    """
    config = get_config(request)
    upstream = config.gateway.openai_responses
    url = upstream.base_url.rstrip("/") + "/models"
    headers = forward_request_headers(request.headers, upstream.forward_headers)
    upstream_resp = await send_upstream(
        request.app.state.gateway_client, url, request.url.query, headers, None, method="GET"
    )
    if isinstance(upstream_resp, JSONResponse):
        return upstream_resp
    logger.info("gateway %s -> %d (passthrough)", request.url.path, upstream_resp.status_code)
    return StreamingResponse(
        passthrough_stream(upstream_resp),
        status_code=upstream_resp.status_code,
        headers=relay_response_headers(upstream_resp.headers),
    )
