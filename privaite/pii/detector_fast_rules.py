"""Opt-in Adaptive foreground: direct structured rules, no NLP artifacts."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from typing import Any

import phonenumbers
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    EmailRecognizer,
    IbanRecognizer,
    IpRecognizer,
)

from privaite.config.schema import PresidioDetectorConfig
from privaite.pii.boundaries import refine_boundary
from privaite.pii.cache import DetectionCache
from privaite.pii.detector_base import PIIDetector
from privaite.pii.detector_presidio import (
    _use_bundled_suffix_list,
    build_recognizers,
    not_cards,
)
from privaite.pii.entity import PIIEntity
from privaite.pii.recognizer_fast_network import install_fast_network_gates

# International numbers only: local number formats need contextual analysis.
_INTERNATIONAL_PHONE = re.compile(r"(?<![\w+])\+[1-9](?:[ .()-]{0,2}[0-9]){7,14}(?![0-9])")
_LANGUAGES = frozenset({"en", "fr", "de", "es", "it", "pt", "nl"})


class FastRulesDetector(PIIDetector):
    def __init__(
        self,
        config: PresidioDetectorConfig,
        custom_patterns: Sequence[Any] = (),
        *,
        secret_span_cache: DetectionCache | None = None,
    ) -> None:
        self.config = config
        self._custom_patterns = custom_patterns
        self._secret_span_cache = secret_span_cache
        self._recognizers: list[Any] = []
        self._ready = False

    @property
    def name(self) -> str:
        return "presidio"

    async def initialize(self) -> None:
        _use_bundled_suffix_list()
        languages = self.config.languages
        if not languages or set(languages) - _LANGUAGES:
            raise ValueError("Fast foreground requires supported name-rule languages")
        self._recognizers = [
            EmailRecognizer(),
            IpRecognizer(),
            IbanRecognizer(regex_flags=26),
            CreditCardRecognizer(),
        ]
        install_fast_network_gates(self._recognizers)
        # Only contextual names, plates and device numbers carry language
        # vocabulary. Neutral credentials, morphology and operator patterns run
        # once, not once per language.
        for index, lang in enumerate(dict.fromkeys(languages)):
            for recognizer in build_recognizers(
                lang,
                self._custom_patterns if index == 0 else (),
                self.config.disabled_recognizers,
                self.config.russian_names and index == 0,
                self._secret_span_cache,
            ):
                if recognizer.name in {"ContextualLocationRecognizer", "FrenchDateRecognizer"}:
                    continue
                if index and recognizer.name not in {
                    "ContextualNameRecognizer",
                    "DeviceIdentifierRecognizer",
                    "LicensePlateRecognizer",
                }:
                    continue
                self._recognizers.append(recognizer)
        self._ready = True

    async def detect(self, text: str, language: str = "en") -> list[PIIEntity]:
        if not self._ready:
            raise RuntimeError("Fast rules detector not initialized")
        return await asyncio.to_thread(self._detect, text)

    def _detect(self, text: str) -> list[PIIEntity]:
        configured = set(self.config.entities or ())
        matches: list[tuple[str, Any]] = []
        results = []
        for recognizer in self._recognizers:
            types = recognizer.supported_entities
            own = recognizer.name in {
                "StructuredSecretRecognizer",
                "ContextualNameRecognizer",
                "RussianNameRecognizer",
                "DeviceIdentifierRecognizer",
                "LicensePlateRecognizer",
                "CustomPatternRecognizer",
            }
            if not own and configured and not configured.intersection(types):
                continue
            if isinstance(recognizer, EmailRecognizer) and "@" not in text:
                continue
            for match in recognizer.analyze(text, types):
                if match.score < self.config.score_threshold and match.entity_type not in {
                    "SECRET",
                    "PERSON",
                }:
                    continue
                matches.append((recognizer.name, match))
        imeis = not_cards(text, matches, self._custom_patterns)
        for name, match in matches:
            entity = PIIEntity(
                "IMEI"
                if match.entity_type == "CREDIT_CARD" and (match.start, match.end) in imeis
                else match.entity_type,
                text[match.start : match.end],
                match.start,
                match.end,
                match.score,
                self.name,
            )
            results.append(
                entity if name == "CustomPatternRecognizer" else refine_boundary(text, entity)
            )
        if (not configured or "PHONE_NUMBER" in configured) and "+" in text:
            for match in _INTERNATIONAL_PHONE.finditer(text):
                try:
                    number = phonenumbers.parse(match.group())
                except phonenumbers.NumberParseException:
                    continue
                if phonenumbers.is_valid_number(number) and self.config.score_threshold <= 0.85:
                    results.append(
                        PIIEntity("PHONE_NUMBER", match.group(), *match.span(), 0.85, self.name)
                    )
        return results
