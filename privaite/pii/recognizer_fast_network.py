"""Fast, lossless regex gates for the stock IBAN and IP recognizers.

Both upstream recognizers already use regexes, but searching their full
patterns on every long document is expensive. Reject only text that cannot
contain a match. On candidate-bearing text, keep upstream boundary, checksum,
IP validation, context, score and offset semantics unchanged.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
from collections.abc import Iterable
from typing import Any

import regex
from presidio_analyzer.predefined_recognizers import IbanRecognizer, IpRecognizer

# Necessary lexical fragments of the stock patterns in presidio-analyzer
# 2.2.366. A candidate IPv4 contains digit-dot-digit; a candidate IPv6 has
# either a double colon or two colons with a 1–4 digit hex group between them.
# IBAN begins with two letters and two check digits, including spaced IBANs.
_GATES: dict[type[Any], tuple[frozenset[str], re.Pattern[str]]] = {
    IbanRecognizer: (
        frozenset(
            {
                # Default constructor and stock registry (IGNORECASE).
                "a599bff410e5265b996c4cb51fbdb621c3b03e5de04e34a66cd98af377779de5",
                "5823e6f2e053e031177e5640d63f0ade491fc1dc4db92ab324c051ecbf5eaeb7",
            }
        ),
        # Accept every non-ASCII character at letter positions, not just the
        # currently known case-fold variants. This remains a necessary test
        # even if regex and Python use different Unicode case-fold tables.
        re.compile(r"[A-Za-z\u0080-\U0010ffff]{2}[0-9]{2}"),
    ),
    IpRecognizer: (
        frozenset({"a00dc3a7bd59bbca9626645a836ee814d8193eaed9d1085380e72ab8f3feb297"}),
        re.compile(r"[0-9]\.[0-9]|:[0-9A-Fa-f\u0080-\U0010ffff]{0,4}:"),
    ),
}
_IBAN_STARTS = {
    # The stock negative lookbehind is case-sensitive in the constructor
    # and case-insensitive in the registry. Never exclude an allowed start.
    24: re.compile(r"(?<![A-Z0-9])[A-Za-z\u0080-\U0010ffff]{2}[0-9]{2}"),
    26: re.compile(r"(?<![A-Za-z0-9])[A-Za-z\u0080-\U0010ffff]{2}[0-9]{2}"),
}


class _NoIbanValues(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Presidio shares one logger among its recognizers. Drop the upstream
        # IBAN diagnostic that interpolates the original candidate, including
        # for unrecognized pattern versions that use the stock scan.
        return not (
            record.module == "iban_recognizer" and record.msg == "Failed to validate text %s"
        )


_NO_IBAN_VALUES = _NoIbanValues()


def _iban_scan(
    text: str,
    original: Any,
    stock: regex.Pattern,
    starts: re.Pattern[str],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> list[Any]:
    """Anchor the stock regex at necessary prefixes, then validate tiny windows."""
    results = []
    next_start = 0
    for candidate in starts.finditer(text):
        start = candidate.start()
        if start < next_start:
            continue
        raw = stock.match(text, pos=start, timeout=0.5)
        if raw is None:
            continue
        # Stock finditer advances past the full raw match even if checksum
        # validation later rejects it or selects a shorter capture group.
        next_start = raw.end()
        left = max(0, start - 1)
        right = min(len(text), next_start + 1)
        # Preserve both one-character lookarounds. The reviewed grammar
        # has at most 43 characters, so checksum work stays local.
        window_results = original(text[left:right], *args, **kwargs)
        for result in window_results:
            if result.start != start - left or result.end > next_start - left:
                return original(text, *args, **kwargs)
            result.start += left
            result.end += left
            results.append(result)
    return results


def _patterns(recognizer: Any) -> tuple[int, tuple[tuple[str, str], ...]]:
    return (
        int(recognizer.global_regex_flags),
        tuple((pattern.name, pattern.regex) for pattern in recognizer.patterns),
    )


def _install_gate(recognizer: Any) -> None:
    # Do not apply a syntactic assumption to custom recognizers/subclasses.
    gate = _GATES.get(type(recognizer))
    if gate is None or regex.DEFAULT_VERSION != regex.VERSION0:
        return
    expected, candidate_regex = gate
    settings = _patterns(recognizer)
    encoded = json.dumps(settings, ensure_ascii=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() not in expected:
        # Dependency updates or customized regexes can introduce new syntax.
        # The original scan is the safe default for any unproved pattern set.
        return
    original = recognizer.analyze
    iban_pattern = None
    if type(recognizer) is IbanRecognizer:
        iban_pattern = regex.compile(settings[1][0][1], flags=settings[0])

    @functools.wraps(original)
    def guarded(text: str, *args: Any, **kwargs: Any) -> Any:
        if (
            len(args) <= 2
            and kwargs.get("regex_flags") in (None, settings[0])
            and _patterns(recognizer) == settings
        ):
            if iban_pattern is not None:
                return _iban_scan(
                    text, original, iban_pattern, _IBAN_STARTS[settings[0]], args, kwargs
                )
            if candidate_regex.search(text) is None:
                return []
        return original(text, *args, **kwargs)

    recognizer.analyze = guarded


def install_fast_network_gates(recognizers: Iterable[Any]) -> None:
    """Install per-instance gates, leaving registry names and policies intact."""
    for recognizer in recognizers:
        if isinstance(recognizer, IbanRecognizer):
            logging.getLogger("presidio-analyzer").addFilter(_NO_IBAN_VALUES)
        _install_gate(recognizer)
