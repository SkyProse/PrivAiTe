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

    def key(self, request: httpx.Request) -> bytes | None:
        if not (request.headers.get("authorization") or request.headers.get("x-api-key")):
            return None
        digest = hashlib.blake2b(key=self._salt, digest_size=32)
        for part in (
            str(request.url).encode(),
            *[p for pair in request.headers.raw for p in pair],
            request.content,
        ):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
        return digest.digest()

    def get(self, key: bytes) -> int | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if time.monotonic() - entry[0] >= self._config.ttl_seconds:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return entry[1]

    def remember(self, key: bytes, response: httpx.Response, data: bytes) -> None:
        if (
            response.status_code != 200
            or len(data) > 1024
            or "set-cookie" in response.headers
            or "cache-control" in response.headers
            or "expires" in response.headers
            or "pragma" in response.headers
            or response.headers.get("content-type", "").split(";", 1)[0] != "application/json"
        ):
            return
        try:
            parsed = json.loads(data)
        except ValueError:
            return
        if not isinstance(parsed, dict) or parsed.keys() != {"input_tokens"}:
            return
        count = parsed["input_tokens"]
        if type(count) is not int or not 0 <= count <= 2**63 - 1:
            return
        now = time.monotonic()
        self._entries[key] = (now, count)
        self._entries.move_to_end(key)
        for expired in [
            k for k, (ts, _) in self._entries.items() if now - ts >= self._config.ttl_seconds
        ]:
            del self._entries[expired]
        while len(self._entries) > self._config.max_entries:
            self._entries.popitem(last=False)

    async def stream(self, key: bytes, response: httpx.Response) -> AsyncIterator[bytes]:
        data = bytearray()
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
        finally:
            await response.aclose()
