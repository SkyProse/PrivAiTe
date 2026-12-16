"""Opt-in, value-free timings for gateway POST requests."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from time import perf_counter
from typing import Any, Literal

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from privaite.gateway.diagnostics import AliasCounts, observe_text, visible_texts
from privaite.gateway.protocols import GATEWAY_ROUTE_PATHS
from privaite.pii.mapping import PIIMapping
from privaite.pii.probe import ScrubProbe, scrub_probe

logger = logging.getLogger(__name__)
Stage = Literal["scrub_ms", "upstream_ms", "restore_ms"]
TextSource = Literal["delta", "done", "item_done", "final"]


class StageTimings:
    def __init__(self) -> None:
        self.started = perf_counter()
        self.stages: dict[Stage, float | None] = dict.fromkeys(
            ("scrub_ms", "upstream_ms", "restore_ms")
        )
        self.scrub_aliases: int | None = None
        self.restore_aliases: int | None = None
        self.visible_text: dict[TextSource, AliasCounts] = {}
        self.scrub = ScrubProbe()

    def alias_counts(self, source: TextSource) -> AliasCounts:
        return self.visible_text.setdefault(source, {"known": 0, "unknown": 0, "remaining": 0})

    def observe_payload(
        self,
        mapping: PIIMapping,
        incoming: Any,
        outgoing: Any,
        protocol: str,
        source: TextSource = "final",
    ) -> None:
        for text in visible_texts(incoming, protocol):
            observe_text(self.alias_counts(source), mapping, text, "")
        for text in visible_texts(outgoing, protocol):
            observe_text(self.alias_counts(source), mapping, "", text)

    @contextmanager
    def measure(self, stage: Stage) -> Iterator[None]:
        start = perf_counter()
        token = scrub_probe.set(self.scrub) if stage == "scrub_ms" else None
        try:
            yield
        finally:
            if token is not None:
                scrub_probe.reset(token)
            self.stages[stage] = (self.stages[stage] or 0) + (perf_counter() - start) * 1000

    def scrub_detail(self) -> dict[str, Any]:
        probe = self.scrub
        return {
            "texts": probe.texts,
            "chars": probe.chars,
            "max_chars": probe.max_chars,
            "slowest_chars": probe.slowest_chars,
            "slowest_ms": round(probe.slowest_ms, 1),
            "cache_hits": probe.cache_hits,
            "cache_misses": probe.cache_misses,
            "miss_chars": probe.miss_chars,
            "flight_joins": probe.flight_joins,
            **{name: round(value, 1) for name, value in probe.steps.items()},
        }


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
                        "scrub_aliases": timing.scrub_aliases,
                        "restore_aliases": timing.restore_aliases,
                        "visible_text": timing.visible_text,
                        "scrub_detail": timing.scrub_detail(),
                        "first_body_ms": first_body_ms,
                        "total_ms": total_ms
                        if complete
                        else (perf_counter() - timing.started) * 1000,
                    }
                )
            )
