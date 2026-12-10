"""Opt-in exact token counts; no request bodies or credentials retained."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import Any

import httpx

from privaite.config.schema import CountTokensCacheConfig


def _text_content(content: Any) -> bool:
    if isinstance(content, str):
        return True
    if not isinstance(content, list):
        return False
    for block in content:
        if not isinstance(block, dict):
            return False
        kind = block.get("type")
        if kind in ("text", "tool_use", "thinking", "redacted_thinking"):
            continue
        if kind == "tool_result" and _text_content(block.get("content")):
            continue
        return False
    return True


def cacheable_body(body: dict[str, Any]) -> bool:
    # Unknown fields, server tools and dereferenceable media can depend on
    # provider state not represented by the request bytes.
    if body.keys() - {"model", "messages", "system", "tools", "tool_choice", "thinking"}:
        return False
    messages = body.get("messages")
    tools = body.get("tools", [])
    return (
        isinstance(messages, list)
        and all(isinstance(m, dict) and _text_content(m.get("content")) for m in messages)
        and _text_content(body.get("system", ""))
        and isinstance(tools, list)
        and all(isinstance(t, dict) and "input_schema" in t for t in tools)
    )


class CountTokensCache:
    def __init__(self, config: CountTokensCacheConfig) -> None:
        self._config = config
        self._salt = os.urandom(32)
        self._entries: OrderedDict[bytes, tuple[float, int]] = OrderedDict()
        self._counters = dict.fromkeys(
            (
                "bypass_scrub",
                "bypass_body",
                "bypass_credentials",
                "hit",
                "miss",
                "expired",
                "stored",
                "response_status",
                "response_policy",
                "response_shape",
                "transport_error",
                "incomplete_response",
                "same_request",
                "body_changed",
                "headers_changed",
                "url_changed",
            ),
            0,
        )
        self._previous: tuple[bytes, bytes, bytes] | None = None

    def record(self, reason: str) -> None:
        self._counters[reason] = min(self._counters[reason] + 1, 2**64 - 1)

    def stats(self) -> dict[str, int]:
        return {**self._counters, "entries": len(self._entries)}

    def _digest(self, *parts: bytes) -> bytes:
        digest = hashlib.blake2b(key=self._salt, digest_size=32)
        for part in parts:
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
        return digest.digest()

    def key(self, request: httpx.Request) -> bytes | None:
        if not (request.headers.get("authorization") or request.headers.get("x-api-key")):
            self.record("bypass_credentials")
            return None
        current = (
            self._digest(str(request.url).encode()),
            self._digest(*(p for pair in request.headers.raw for p in pair)),
            self._digest(request.content),
        )
        if self._previous is not None:
            if current == self._previous:
                self.record("same_request")
            else:
                for reason, a, b in zip(
                    ("url_changed", "headers_changed", "body_changed"), current, self._previous
                ):
                    if a != b:
                        self.record(reason)
        # Only compare with the preceding eligible request, never retain a history.
        self._previous = current
        return self._digest(*current)

    def get(self, key: bytes) -> int | None:
        entry = self._entries.get(key)
        if entry is None:
            self.record("miss")
            return None
        if time.monotonic() - entry[0] >= self._config.ttl_seconds:
            del self._entries[key]
            self.record("miss")
            self.record("expired")
            return None
        self._entries.move_to_end(key)
        self.record("hit")
        return entry[1]

    def response_rejection(self, response: httpx.Response) -> str | None:
        if response.status_code != 200:
            return "response_status"
        if any(h in response.headers for h in ("set-cookie", "cache-control", "expires", "pragma")):
            return "response_policy"
        if response.headers.get("content-type", "").split(";", 1)[0] != "application/json":
            return "response_shape"
        return None

    def remember(self, key: bytes, response: httpx.Response, data: bytes) -> None:
        rejection = self.response_rejection(response)
        if rejection is not None:
            self.record(rejection)
            return
        if len(data) > 1024:
            self.record("response_shape")
            return
        try:
            parsed = json.loads(data)
        except ValueError:
            self.record("response_shape")
            return
        if not isinstance(parsed, dict) or parsed.keys() != {"input_tokens"}:
            self.record("response_shape")
            return
        count = parsed["input_tokens"]
        if type(count) is not int or not 0 <= count <= 2**63 - 1:
            self.record("response_shape")
            return
        now = time.monotonic()
        self._entries[key] = (now, count)
        self._entries.move_to_end(key)
        self.record("stored")
        for expired in [
            k for k, (ts, _) in self._entries.items() if now - ts >= self._config.ttl_seconds
        ]:
            del self._entries[expired]
        while len(self._entries) > self._config.max_entries:
            self._entries.popitem(last=False)

    async def stream(self, key: bytes, response: httpx.Response) -> AsyncIterator[bytes]:
        data = bytearray()
        complete = False
        try:
            async for chunk in response.aiter_bytes():
                if len(data) <= 1024:
                    if len(data) + len(chunk) <= 1024:
                        data.extend(chunk)
                    else:
                        # Stop buffering oversized or unexpected upstream replies.
                        data = bytearray(1025)
                yield chunk
            self.remember(key, response, bytes(data))
            complete = True
        finally:
            if not complete:
                self.record("incomplete_response")
            await response.aclose()
