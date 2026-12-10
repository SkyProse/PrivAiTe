"""Opt-in, value-free timings for gateway POST requests."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from time import perf_counter
from typing import Literal

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from privaite.gateway.protocols import GATEWAY_ROUTE_PATHS

logger = logging.getLogger(__name__)
Stage = Literal["scrub_ms", "upstream_ms", "restore_ms"]


class StageTimings:
    def __init__(self) -> None:
        self.started = perf_counter()
        self.stages: dict[Stage, float | None] = dict.fromkeys(
            ("scrub_ms", "upstream_ms", "restore_ms")
        )

    @contextmanager
    def measure(self, stage: Stage) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            self.stages[stage] = (self.stages[stage] or 0) + (perf_counter() - start) * 1000


def measure(timing: StageTimings | None, stage: Stage) -> AbstractContextManager[None]:
    return timing.measure(stage) if timing is not None else nullcontext()


class GatewayTimingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        route = scope["path"]
        root = scope.get("root_path", "")
        if root and route.startswith(root + "/"):
            route = route[len(root) :]
        if route not in GATEWAY_ROUTE_PATHS:
            await self.app(scope, receive, send)
            return

        timing = StageTimings()
        scope.setdefault("state", {})["gateway_timing"] = timing
        status = None
        first_body_ms = None
        complete = False
        total_ms = None
        disconnected = False

        async def timed_receive() -> Message:
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect" and not complete:
                disconnected = True
            return message

        async def timed_send(message: Message) -> None:
            nonlocal status, first_body_ms, complete, total_ms
            await send(message)
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body":
                if first_body_ms is None and message.get("body"):
                    first_body_ms = (perf_counter() - timing.started) * 1000
                if not message.get("more_body", False):
                    complete = not disconnected
                    total_ms = (perf_counter() - timing.started) * 1000

        try:
            await self.app(scope, timed_receive, timed_send)
        except BaseException:
            # BaseHTTPMiddleware can send a final body before re-raising a stream error.
            complete = False
            raise
        finally:
            logger.info(
                json.dumps(
                    {
                        "route": route,
                        "status": status,
                        "complete": complete,
                        **timing.stages,
                        "first_body_ms": first_body_ms,
                        "total_ms": total_ms
                        if complete
                        else (perf_counter() - timing.started) * 1000,
                    }
                )
            )
