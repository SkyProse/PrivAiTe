"""Count-only observations of numbered placeholders in visible response text."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any, TypedDict

from privaite.pii.mapping import PIIMapping

# Diagnostic grammar only: current numbered aliases have at most 29 digits.
# The extra room includes malformed lengths without unbounded stream holdback.
_NUMBERED = re.compile(r"<[^<>]{1,100}?_\d{1,64}>")
_MAX_PREFIX = 166


class AliasCounts(TypedDict):
    known: int
    unknown: int
    remaining: int


def observe_text(counts: AliasCounts, mapping: PIIMapping, incoming: str, outgoing: str) -> None:
    for match in _NUMBERED.finditer(incoming):
        if mapping.get_original(match.group()) is not None:
            counts["known"] += 1
        else:
            counts["unknown"] += 1
    counts["remaining"] += sum(1 for _ in _NUMBERED.finditer(outgoing))


class _FragmentScanner:
    def __init__(self) -> None:
        self.tail = ""

    def complete(self, fragment: str) -> str:
        text = self.tail + fragment
        self.tail = ""
        start = text.rfind("<")
        if start >= 0 and start > text.rfind(">") and len(text) - start <= _MAX_PREFIX:
            self.tail = text[start:]
            return text[:start]
        return text


class VisibleStreamObserver:
    def __init__(self, counts: AliasCounts, mapping: PIIMapping) -> None:
        self._counts = counts
        self._mapping = mapping
        self._incoming = _FragmentScanner()
        self._outgoing = _FragmentScanner()

    def observe(self, incoming: str, outgoing: str) -> None:
        observe_text(
            self._counts,
            self._mapping,
            self._incoming.complete(incoming),
            self._outgoing.complete(outgoing),
        )

    def finish(self, remaining: str) -> None:
        self.observe("", remaining)
        self._incoming.tail = self._outgoing.tail = ""


def visible_texts(value: Any, protocol: str) -> Iterator[str]:
    """Only normal message text, never thinking, tool arguments or opaque items."""
    if not isinstance(value, dict):
        return
    if protocol == "anthropic_messages":
        yield from _text_parts(value.get("content"), "text")
    elif protocol == "openai_responses":
        output = value.get("output")
        if isinstance(output, list):
            for item in output:
                if isinstance(item, dict) and item.get("type") == "message":
                    yield from _text_parts(item.get("content"), "output_text")


def _text_parts(parts: Any, part_type: str) -> Iterator[str]:
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict) and part.get("type") == part_type:
                text = part.get("text")
                if isinstance(text, str):
                    yield text
