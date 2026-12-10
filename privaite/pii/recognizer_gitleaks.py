"""Offline exact-prefix subset of Gitleaks rules, dispatched by Aho–Corasick.

Every selected rule has a single required keyword at the start of its regex
match. The automaton finds candidate offsets once; the original pattern is
matched only there. No external processes, provider probing or network calls.
"""

from __future__ import annotations

import string
from functools import lru_cache

import ahocorasick
import regex
from presidio_analyzer import RecognizerResult

from privaite.pii.gitleaks_rules import RULES

_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_TOKEN_EDGE = frozenset(string.ascii_letters + string.digits + "_-")
_MATCH_TIMEOUT = 0.5
_SOURCE_DELIMITER = r"""(?:[\x60'"\s;]|\\[nr]|$)"""
_EXTRA_CONTINUATION = {
    "frameio-api-token": "=",
    "grafana-cloud-api-token": "+/=",
    "planetscale-api-token": "=.",
    "planetscale-oauth-token": "=.",
    "planetscale-password": "=.",
}


def _compile(rule_id: str, pattern: str, group: int) -> regex.Pattern:
    if group == 1:
        # Each selected captured-token rule has this exact source delimiter.
        # In chat/tool text, commas and brackets terminate credentials too.
        # Match the unchanged captured body and check its continuation below.
        if not pattern.endswith(_SOURCE_DELIMITER):
            raise ValueError(f"Unexpected source delimiter in Gitleaks rule {rule_id}")
        pattern = pattern.removesuffix(_SOURCE_DELIMITER)
    return regex.compile(pattern, regex.ASCII)


class GitleaksCatalog:
    def __init__(self) -> None:
        self._compiled = [
            (rule_id, _compile(rule_id, pattern, group), group)
            for rule_id, _, pattern, group in RULES
        ]
        prefixes: dict[str, list[int]] = {}
        for index, (_, keyword, _, _) in enumerate(RULES):
            prefixes.setdefault(keyword.lower(), []).append(index)
        automaton = ahocorasick.Automaton()
        for keyword, indexes in prefixes.items():
            automaton.add_word(keyword, (len(keyword), tuple(indexes)))
        automaton.make_automaton()
        self._index = automaton

    def detect(self, text: str) -> list[RecognizerResult]:
        # Unicode lower() may expand a codepoint and shift offsets. ASCII-only
        # folding is length-preserving and matches the ASCII credential syntax.
        folded = text.lower() if text.isascii() else text.translate(_ASCII_LOWER)
        found: set[tuple[int, int]] = set()
        for end, (length, indexes) in self._index.iter(folded):
            start = end + 1 - length
            if start and text[start - 1] in _TOKEN_EDGE:
                continue
            for index in indexes:
                rule_id, compiled, group = self._compiled[index]
                match = compiled.match(text, pos=start, timeout=_MATCH_TIMEOUT)
                if match is None:
                    continue
                left, right = match.span(group)
                if left != start or right <= left:
                    continue
                # Reject a fragment of a longer identifier/token; punctuation
                # outside the rule's body alphabet is allowed.
                if right < len(text):
                    if text[right] in _TOKEN_EDGE or text[right] in _EXTRA_CONTINUATION.get(
                        rule_id, ""
                    ):
                        continue
                found.add((left, right))
        return [
            RecognizerResult(entity_type="SECRET", start=start, end=end, score=0.85)
            for start, end in sorted(found)
        ]


@lru_cache(maxsize=1)
def curated_gitleaks_catalog() -> GitleaksCatalog:
    # Immutable compiled patterns and automaton; no request data is cached.
    return GitleaksCatalog()
