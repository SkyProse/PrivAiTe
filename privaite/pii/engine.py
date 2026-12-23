from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from bisect import bisect_right
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from contextvars import ContextVar
from itertools import accumulate
from pathlib import Path
from time import perf_counter
from typing import Any, NamedTuple

from privaite.config.schema import PIIConfig
from privaite.pii.adaptive import FAST_EXCLUDED_ENTITY_TYPES, AdaptiveLearner, AdaptiveQueueProducer
from privaite.pii.allow_list import (
    ALWAYS_PROTECTED,
    apply_allow_list,
    compile_rules,
    content_address_spans,
    in_content_address,
)
from privaite.pii.anonymizer import Anonymizer
from privaite.pii.cache import (
    CachedDetection,
    CachedSpan,
    DetectionCache,
    entities_from_spans,
    spans_from_entities,
)
from privaite.pii.cooperate import cooperate
from privaite.pii.deanonymizer import DeAnonymizer
from privaite.pii.detector_base import PIIDetector
from privaite.pii.entity import PIIEntity, merge_entities
from privaite.pii.mapping import PIIMapping, new_request_mapping
from privaite.pii.probe import probe_step, scrub_probe
from privaite.pii.signatures import SignatureStore
from privaite.pii.window_cache import inference_request

logger = logging.getLogger("privaite.pii.engine")

learning_suppressed: ContextVar[bool] = ContextVar("learning_suppressed", default=False)
pre_scan_end: ContextVar[float | None] = ContextVar("pre_scan_end", default=None)

# A credential the structured rules identified is a credential wherever the
# request repeats it afterwards. An agent given a restored password repeats it
# bare, in its reasoning or in the next command, where no detector has any
# context to recognise it. The rules are the gate on purpose: a model labels
# identifiers as secrets often enough that spreading its guesses rewrites the
# text the agent works on (24 copies of a plugin name in one Codex session).
# Shorter values, plain words and bare numbers stay out for the same reason:
# after a credential field they are as often code (api_key=api_key) as a value.
_PROPAGATED_MIN_LENGTH = 8


def _token_shaped(value: str) -> bool:
    return (
        len(value) >= _PROPAGATED_MIN_LENGTH
        and any(c.isdigit() for c in value)
        and not value.isdigit()
    )


_NAME_WORD_MIN_LENGTH = 4


def _name_values(value: str) -> list[str]:
    """The whole name and each word of it worth matching on its own: capitalised,
    letters only (a hyphen or apostrophe inside), long enough not to be an initial."""
    words = [
        w
        for w in value.split()
        if len(w) >= _NAME_WORD_MIN_LENGTH
        and w[0].isupper()
        and w.replace("-", "").replace("'", "").isalpha()
    ]
    return [value, *words] if len(value.split()) > 1 else words


def _coverage(entities: Iterable[PIIEntity]) -> Callable[[int, int], bool]:
    """covers(start, end): does one entity span [start, end)? O(log n) per query:
    among entities starting at or before `start`, the largest end decides."""
    spans = sorted((e.start, e.end) for e in entities)
    starts = [s for s, _ in spans]
    furthest = list(accumulate((e for _, e in spans), max))

    def covers(start: int, end: int) -> bool:
        i = bisect_right(starts, start)
        return i > 0 and furthest[i - 1] >= end

    return covers


def _stands_alone(text: str, start: int, end: int) -> bool:
    """False when the match is the middle of a longer identifier: a different string."""
    before = text[start - 1] if start else ""
    after = text[end] if end < len(text) else ""
    return not (text[start].isalnum() and before.isalnum()) and not (
        text[end - 1].isalnum() and after.isalnum()
    )


_KNOWN_MEDIA_PART_TYPES = frozenset(
    {"image_url", "image", "input_audio", "audio", "video", "file", "document", "refusal"}
)


class UnsupportedContentError(Exception):
    """Raised in strict mode when a payload shape cannot be inspected for PII."""


class PIIProcessingError(RuntimeError):
    """A safe error for an unexpected PII-processing failure.

    Detector and anonymizer exceptions can include the text they were given. Do
    not let those exceptions cross a request boundary: integration hosts commonly
    log unhandled exceptions, which would turn a fail-closed request into a PII
    log leak.
    """

    def __init__(self) -> None:
        super().__init__("PII processing failed")


class PIIBlockedError(Exception):
    """Raised when a request contains a PII type configured to be blocked outright
    (pii.block_entities). Carries the entity TYPES that triggered the block, never
    the underlying PII values."""

    def __init__(self, entity_types: set[str]) -> None:
        self.entity_types = sorted(entity_types)
        super().__init__(
            "request blocked: contains disallowed PII type(s): " + ", ".join(self.entity_types)
        )


class DetectionReport(NamedTuple):
    """One text's merged detections (what gets replaced), plus what
    pii.allow_list let through and the detections that kept a listed value
    redacted. The last two are empty without the list."""

    entities: list[PIIEntity]
    allowed: list[PIIEntity]
    not_allowed: list[PIIEntity]
    learnable: tuple[CachedSpan, ...] = ()
    complete: bool = True


class _FlightResult(NamedTuple):
    spans: CachedDetection
    raw: tuple[CachedSpan, ...] | None


class PIIEngine:
    def __init__(self, config: PIIConfig) -> None:
        self.config = config
        self.detectors: list[PIIDetector] = []
        self._signatures: SignatureStore | None = None
        self._learner: AdaptiveLearner | None = None
        self._learning_producer: AdaptiveQueueProducer | None = None
        self._adaptive_external_learner: bool | None = None
        self._adaptive_pre_scan: bool | None = None
        self._adaptive_foreground_profile: str | None = None
        self._pre_scan_sessions = DetectionCache(4096, 3600)
        self._pre_scan_lock = asyncio.Lock()
        self._pre_scan_task: asyncio.Task[list[PIIEntity]] | None = None
        self._pre_scan_learned = self._pre_scan_unsearchable = 0
        self.anonymizer = Anonymizer(config.anonymization)
        self.deanonymizer = DeAnonymizer(config.deanonymization)
        # Types that cause a hard reject (empty = default: mask everything).
        self._blocked: set[str] = set(config.block_entities or [])
        # Operator exemptions (pii.allow_list): compiled once, applied in
        # _detect_all. Entries without entity_types never touch a credential or
        # a blocked type.
        self._allow_rules = compile_rules(config.allow_list)
        self._allow_protected = ALWAYS_PROTECTED | frozenset(self._blocked)
        # pii.max_concurrent_detections: how many texts run through the
        # detectors at once; None leaves them unbounded, as before.
        self._detections: asyncio.Semaphore | None = (
            asyncio.Semaphore(config.max_concurrent_detections)
            if config.max_concurrent_detections
            else None
        )
        # Opt-in detection cache (spans only, never values); None when disabled
        # so the disabled path is byte-for-byte the pre-cache code path.
        self._cache: DetectionCache | None = (
            DetectionCache(
                config.detection_cache.max_entries,
                config.detection_cache.ttl_seconds,
            )
            if config.detection_cache.enabled
            else None
        )
        self._flights: dict[
            tuple[asyncio.AbstractEventLoop, bytes], asyncio.Future[_FlightResult | bool | None]
        ] = {}
        # The rules that qualify a value for propagation (_with_known_values).
        # They follow the Presidio detector: switched off with it, or by name.
        self._secret_rules: Any = None
        presidio = config.detectors.presidio
        if presidio.enabled and "StructuredSecretRecognizer" not in presidio.disabled_recognizers:
            from privaite.pii.recognizer_secret import StructuredSecretRecognizer

            self._secret_rules = StructuredSecretRecognizer(
                span_cache=self._cache if config.adaptive.enabled else None
            )
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    def _producible_entity_types(self) -> set[str] | None:
        """The union of entity types the ENABLED detectors can emit, from config
        alone. None means "cannot be determined precisely" (Presidio without an
        entity allowlist, an ML detector with an empty label_mapping, or no
        detector enabled at all): callers must then skip validation rather than
        risk rejecting a working config."""
        detectors = self.config.detectors
        enabled_ml = [
            cfg
            for cfg in (
                detectors.bert_ner,
                detectors.mlmodel,
                detectors.onnx,
                detectors.minilm,
                detectors.gliner,
            )
            if cfg.enabled
        ]
        if not detectors.presidio.enabled and not enabled_ml and not detectors.dictionary.enabled:
            return None  # the dedicated zero-detector startup check reports it
        producible: set[str] = {"PERSON", "LOCATION"} if detectors.dictionary.enabled else set()
        if detectors.presidio.enabled:
            if not detectors.presidio.entities:
                return None  # full Presidio registry: could emit nearly any type
            from privaite.pii.detector_presidio import builtin_recognizer_entity_types

            producible |= set(detectors.presidio.entities)
            # Custom patterns and the recognizers PrivAiTe registers itself run
            # inside the Presidio detector and are exempt from its entity
            # allowlist, so they widen what it can emit.
            producible |= {p.entity_type for p in self.config.custom_patterns}
            producible |= builtin_recognizer_entity_types(detectors.presidio.disabled_recognizers)
        for cfg in enabled_ml:
            if not cfg.label_mapping:
                return None  # unknown label set: treat as able to emit anything
            producible |= set(cfg.label_mapping.values())
        return producible

    def _validate_block_entities(self) -> None:
        """Refuse to start when block_entities lists a type that no enabled
        detector can emit: the gate would silently never fire, which is
        fail-open by configuration. Deliberately conservative: skipped whenever
        the producible set is unknown (better to under-warn than to break a
        legitimate startup)."""
        if not self._blocked:
            return
        producible = self._producible_entity_types()
        if producible is None:
            return
        unenforceable = sorted(self._blocked - producible)
        if unenforceable:
            raise ValueError(
                "block_entities lists type(s) that no enabled detector can "
                "emit, so they would never block anything: "
                + ", ".join(unenforceable)
                + ". Remove them from block_entities or enable a detector that "
                "produces them (presidio entities, a label_mapping, or a "
                "custom_patterns entity_type)."
            )

    def _warn_allow_list_on_blocked_types(self) -> None:
        """An entry that names a blocked type is a deliberate hole in the hard
        policy gate: a value it matches is forwarded instead of rejected. Say so
        at startup, naming the types, never a value."""
        named = sorted(
            {
                entity_type
                for entry in self.config.allow_list
                for entity_type in entry.entity_types or ()
                if entity_type in self._blocked
            }
        )
        if named:
            logger.warning(
                "allow_list entries name blocked type(s) %s: a value they match is "
                "forwarded instead of rejected",
                ", ".join(named),
            )

    def _warn_unmapped_labels(self) -> None:
        """A label_mapping in the config replaces the default one, it is not
        merged into it: a label left out of it is dropped, so what the model finds
        under that label is sent in clear. That is how a type is switched off, and
        also what a forgotten or misspelled line does. Say so once at startup,
        naming the labels. Only for the built-in models: the labels of another
        model are not known here."""
        # Labels a built-in model reports although the default mapping leaves
        # them out on purpose: naming one is a choice, not a typo.
        unmapped = {"bert_ner": {"MISC"}}
        detectors = self.config.detectors
        for name in ("bert_ner", "mlmodel", "onnx", "minilm", "gliner"):
            cfg = getattr(detectors, name)
            fields = type(cfg).model_fields
            if not cfg.enabled or cfg.model_name != fields["model_name"].default:
                continue
            # GLiNER looks for the labels it is asked for; the other models have
            # a fixed set, which the default mapping lists.
            known = set(
                cfg.labels
                if name == "gliner"
                else fields["label_mapping"].get_default(call_default_factory=True)
            )
            masked = {label for label, entity_type in cfg.label_mapping.items() if entity_type}
            dropped = sorted(known - masked)
            if dropped:
                logger.warning(
                    "%s.label_mapping leaves out %s: what the model finds under "
                    "these labels is not masked",
                    name,
                    ", ".join(dropped),
                )
            # Without a mapping in the config there is nothing the operator wrote:
            # a shorter GLiNER `labels` list alone is not a mistake.
            unknown = sorted(set(cfg.label_mapping) - known - unmapped.get(name, set()))
            if unknown and "label_mapping" in cfg.model_fields_set:
                logger.warning(
                    "%s.label_mapping names %s, which the model never reports; it knows %s",
                    name,
                    ", ".join(unknown),
                    ", ".join(sorted(known)),
                )

    async def initialize(self) -> None:
        self._ready = False
        self.config.validate_adaptive()
        self._adaptive_foreground_profile = (
            self.config.adaptive.foreground_profile if self.config.adaptive.enabled else None
        )
        self._adaptive_external_learner = (
            self.config.adaptive.external_learner if self.config.adaptive.enabled else None
        )
        # Config-only validation first: it must fail before any model download
        # or load is paid for.
        self._validate_block_entities()
        self._warn_allow_list_on_blocked_types()
        self._warn_unmapped_labels()
        if self.config.detectors.dictionary.enabled:
            from privaite.pii.detector_dictionary import DictionaryDetector

            dictionary = DictionaryDetector(self.config.detectors.dictionary)
            await dictionary.initialize()
            self.detectors = [d for d in self.detectors if d.name != dictionary.name]
            self.detectors.append(dictionary)
            if self._cache is not None:
                self._cache.clear()

        if self.config.detectors.presidio.enabled:
            from privaite.pii.detector_presidio import PresidioDetector

            detector_factory: Any = PresidioDetector
            if self._adaptive_foreground_profile == "fast":
                from privaite.pii.detector_fast_rules import FastRulesDetector

                detector_factory = FastRulesDetector
            detector: PIIDetector = detector_factory(
                self.config.detectors.presidio,
                custom_patterns=self.config.custom_patterns,
                secret_span_cache=self._cache if self.config.adaptive.enabled else None,
            )
            await detector.initialize()
            self.detectors.append(detector)
            logger.info("Presidio detector initialized")

        if self.config.detectors.bert_ner.enabled:
            from privaite.pii.detector_bert_ner import BertNERDetector

            detector = BertNERDetector(self.config.detectors.bert_ner)
            await detector.initialize()
            self.detectors.append(detector)
            logger.info("BERT NER detector initialized")

        if self.config.detectors.mlmodel.enabled:
            from privaite.pii.detector_mlmodel import MLModelDetector

            detector = MLModelDetector(self.config.detectors.mlmodel)
            await detector.initialize()
            self.detectors.append(detector)
            logger.info("ML model detector initialized")

        if self.config.detectors.onnx.enabled:
            from privaite.pii.detector_onnx import OnnxPrivacyFilterDetector

            detector = OnnxPrivacyFilterDetector(self.config.detectors.onnx)
            await detector.initialize()
            self.detectors.append(detector)
            logger.info("ONNX privacy-filter detector initialized")

        if self.config.detectors.minilm.enabled:
            from privaite.pii.detector_minilm import MiniLMDetector

            adaptive = self.config.adaptive
            if adaptive.enabled:
                self._adaptive_pre_scan = adaptive.pre_scan
                assert adaptive.database and adaptive.key_file
                if Path(adaptive.database).resolve() == Path(adaptive.key_file).resolve():
                    raise ValueError("Adaptive database and key must be separate files")
                key = Path(adaptive.key_file).read_bytes()
                self._signatures = SignatureStore(
                    adaptive.database,
                    key,
                    cache_bytes=adaptive.cache_bytes,
                    read_only=adaptive.database_read_only,
                )
                try:
                    if adaptive.external_learner:
                        from privaite.pii.learning_queue import DiskLearningQueue

                        path = DiskLearningQueue.checked_path(adaptive.database, adaptive.key_file)
                        self._learning_producer = AdaptiveQueueProducer(
                            DiskLearningQueue(
                                path, key, adaptive.queue_disk_bytes, producer_only=True
                            ),
                            learning_enabled=lambda: self.config.adaptive.learning,
                            settings=lambda: self._detector_fingerprint(include_revision=False),
                        )
                    elif self._adaptive_pre_scan or adaptive.learning:
                        detector = MiniLMDetector(self.config.detectors.minilm)
                        await detector.initialize()
                        disk_queue = None
                        if not self._adaptive_pre_scan:
                            from privaite.pii.learning_queue import DiskLearningQueue

                            path = DiskLearningQueue.checked_path(
                                adaptive.database, adaptive.key_file
                            )
                            disk_queue = DiskLearningQueue(path, key, adaptive.queue_disk_bytes)
                        if self._adaptive_pre_scan:
                            self.detectors.append(detector)
                        self._learner = AdaptiveLearner(
                            self._signatures,
                            detector,
                            self._allow_rules,
                            self._allow_protected,
                            disk_queue=disk_queue,
                            lock=self._pre_scan_lock if self._adaptive_pre_scan else None,
                            learning_enabled=lambda: self.config.adaptive.learning,
                            detect_model=(
                                self._detect_pre_scan_model if self._adaptive_pre_scan else None
                            ),
                            settings=lambda: self._detector_fingerprint(include_revision=False),
                            exempt_content_addresses=lambda: self.config.exempt_content_addresses,
                            blocked=frozenset(self._blocked),
                            excluded_types=(
                                FAST_EXCLUDED_ENTITY_TYPES
                                if self._adaptive_foreground_profile == "fast"
                                else frozenset()
                            ),
                        )
                except BaseException:
                    self._signatures.close()
                    self._signatures = None
                    raise
                if self._adaptive_pre_scan:
                    logger.info("Adaptive enabled: complete detection required before forwarding")
                else:
                    logger.warning(
                        "Adaptive pre_scan disabled: previously unknown PII may reach the provider"
                    )
            else:
                detector = MiniLMDetector(self.config.detectors.minilm)
                await detector.initialize()
                self.detectors.append(detector)
                logger.info("PrivAiTe MiniLM detector initialized")

        if self.config.detectors.gliner.enabled:
            from privaite.pii.detector_gliner import GlinerDetector

            detector = GlinerDetector(self.config.detectors.gliner)
            await detector.initialize()
            self.detectors.append(detector)
            logger.info("GLiNER detector initialized")

        if self.config.enabled and not self.detectors:
            # pii.enabled=true with every detector switched off would serve every
            # request with detection silently doing nothing. Refuse to start; an
            # operator who wants passthrough must set pii.enabled=false explicitly.
            raise ValueError(
                "pii.enabled is true but no detector is enabled: detection would "
                "be silently off. Enable a detector or set pii.enabled: false"
            )

        if self.config.merge_strategy == "intersection" and len(self.detectors) < 2:
            # Intersection keeps only spans confirmed by >=2 detectors. With fewer
            # detectors NOTHING can ever be confirmed, so every request would be
            # forwarded with all its PII raw. Refuse to start instead.
            raise ValueError(
                "merge_strategy 'intersection' requires at least 2 enabled "
                f"detectors, got {len(self.detectors)}: it would silently disable "
                "all PII detection"
            )

        self._ready = True
        logger.info("PII engine ready with %d detector(s)", len(self.detectors))

    async def warmup(self) -> None:
        """Exercise the detectors once so the first real request does not pay
        cold-start cost (onnxruntime graph warm, spaCy first-parse JIT). Models
        are already loaded by initialize(); this just runs one throwaway pass."""
        if not self.detectors:
            return
        try:
            if self._signatures is not None:
                await self.inspect_text("warm up jean@example.com")
            else:
                await self.process_request(
                    [{"role": "user", "content": "warm up jean@example.com"}]
                )
        except Exception:  # pragma: no cover - warmup is best-effort, never fatal
            # Never include an exception or traceback here: a detector may have
            # copied its input into the exception message.
            logger.warning("PII engine warmup pass failed (non-fatal)")

    def adaptive_stats(self) -> dict[str, Any] | None:
        if self._signatures is None:
            return None
        return {
            "learning": self.config.adaptive.learning,
            "pre_scan": self._adaptive_pre_scan,
            "foreground_profile": self._adaptive_foreground_profile,
            "external_learner": self._adaptive_external_learner,
            "cache_bytes": self._signatures.cache_size,
            "database_read_only": self.config.adaptive.database_read_only,
            **(self._learner.stats() if self._learner is not None else {}),
            **(self._learning_producer.stats() if self._learning_producer is not None else {}),
            "learned": self._pre_scan_learned + (self._learner.learned if self._learner else 0),
            "unsearchable": self._pre_scan_unsearchable
            + (self._learner.unsearchable if self._learner else 0),
        }

    def pre_scan_budget(self, session_id: str | None) -> int:
        if not session_id:
            return 10
        key = self._pre_scan_sessions.key(session_id, "", b"session")
        seen = self._pre_scan_sessions.peek(key)
        self._pre_scan_sessions.put(key, ((), (), (), ()))
        return 5 if seen else 10

    async def shutdown(self) -> None:
        self._ready = False
        # Close prediction caches before any potentially failing shutdown step,
        # including a learner-owned model not present in the detector list.
        models = self.detectors + ([self._learner.model] if self._learner is not None else [])
        for model in models:
            close_window_cache = getattr(model, "close_window_cache", None)
            if close_window_cache is not None:
                close_window_cache()
        if self._pre_scan_task is not None:
            await asyncio.gather(self._pre_scan_task, return_exceptions=True)
        self._pre_scan_sessions.clear()
        # Drop the cached detection metadata FIRST: even if a detector refuses
        # to shut down cleanly, nothing PII-derived may outlive the engine.
        if self._cache is not None:
            self._cache.clear()
        if self._learner is not None:
            await self._learner.close(shutdown_model=not self._adaptive_pre_scan)
            self._learner = None
        if self._learning_producer is not None:
            await self._learning_producer.close()
            self._learning_producer = None
        if self._signatures is not None:
            self._signatures.close()
            self._signatures = None
        for detector in self.detectors:
            await detector.shutdown()

    @inference_request
    async def process_request(
        self, messages: list[dict[str, Any]], other_fields: Any = None
    ) -> tuple[list[dict[str, Any]], PIIMapping]:
        """Anonymize a request, exposing only safe failures to callers.

        Both in-process integrations let this exception propagate to their host,
        which may log it. Keep expected policy errors intact, but deliberately
        discard all other exception details because they may contain raw input.

        ``other_fields`` is the rest of the request body (tools, prediction...).
        It is only read, for the placeholder-shaped strings it already holds: no
        placeholder issued for this request may equal one of them.
        """
        try:
            return await self._process_request(messages, other_fields)
        except (PIIBlockedError, UnsupportedContentError, PIIProcessingError):
            raise
        except Exception:
            logger.error("PII request processing failed; request will be blocked")
            raise PIIProcessingError() from None

    async def _process_request(
        self, messages: list[dict[str, Any]], other_fields: Any = None
    ) -> tuple[list[dict[str, Any]], PIIMapping]:
        mapping = new_request_mapping()
        # Before any placeholder is issued: a literal "<PERSON_1>" in a later
        # message, a passthrough system message or a tool definition must keep
        # that number to itself (see Anonymizer._shield_literals).
        mapping.reserve(messages)
        mapping.reserve(other_fields)
        language = self._language()
        anonymized_messages = []

        for message in messages:
            role = message.get("role", "")

            if self.config.passthrough.system_messages and role == "system":
                anonymized_messages.append(dict(message))
                continue

            new_msg = dict(message)

            if "content" in message:
                new_msg["content"] = await self._anonymize_content(
                    message["content"], mapping, language
                )

            # These plaintext response fields are restored for the client and
            # can return in assistant history on the next request.
            for field in ("reasoning_content", "reasoning", "refusal"):
                value = message.get(field)
                if isinstance(value, str):
                    new_msg[field] = await self._anonymize_text(value, mapping, language)
            audio = message.get("audio")
            if isinstance(audio, dict) and isinstance(audio.get("transcript"), str):
                new_audio = dict(audio)
                new_audio["transcript"] = await self._anonymize_text(
                    audio["transcript"], mapping, language
                )
                new_msg["audio"] = new_audio

            if not self.config.passthrough.tool_calls and message.get("tool_calls"):
                new_msg["tool_calls"] = await self._anonymize_tool_calls(
                    message["tool_calls"], mapping, language
                )

            # Legacy (pre-tool_calls) OpenAI function calling.
            if not self.config.passthrough.tool_calls and message.get("function_call"):
                new_msg["function_call"] = await self._anonymize_function_call(
                    message["function_call"], mapping, language
                )

            anonymized_messages.append(new_msg)

        return anonymized_messages, mapping

    def _language(self) -> str:
        langs = self.config.detectors.presidio.languages
        return langs[0] if langs else "en"

    @inference_request
    async def process_request_value(self, value: Any, mapping: PIIMapping) -> Any:
        """Anonymize one auxiliary request-side value (a string, or a JSON-like
        dict/list structure whose string and long-numeric leaves are scrubbed)
        into an existing per-request mapping.

        Used for text-bearing request fields outside ``messages`` that would
        otherwise be forwarded verbatim by the kwargs passthrough: chat
        ``prediction.content`` (predicted outputs carry the client's current
        document), ``web_search_options.user_location``, and the completions
        ``suffix``. These are request inputs, so they only need scrubbing, never
        a dedicated restore path. Same single choke point (``_anonymize_text``,
        so the block gate applies) and same safe-error policy as
        ``process_request``.
        """
        try:
            return await self._walk_anonymize(value, mapping, self._language())
        except (PIIBlockedError, UnsupportedContentError, PIIProcessingError):
            raise
        except Exception:
            logger.error("PII request processing failed; request will be blocked")
            raise PIIProcessingError() from None

    async def _anonymize_text(self, text: Any, mapping: PIIMapping, language: str) -> Any:
        if not text or not isinstance(text, str):
            return text
        probe = scrub_probe.get()
        started = 0.0
        if probe is not None:
            started = perf_counter()
            probe.text(len(text))
        try:
            with probe_step(probe, "detect_ms"):
                report = await self._detect_all_detailed(text, language)
            if not report.complete:
                raise PIIProcessingError()
            entities = report.entities
            if report.learnable and self.config.adaptive.learning and not learning_suppressed.get():
                assert self._signatures is not None
                inserted, unsupported = self._signatures.learn_gaps(
                    text, entities_from_spans(report.learnable, text)
                )
                self._pre_scan_learned += inserted
                self._pre_scan_unsearchable += unsupported
            with probe_step(probe, "known_ms"):
                entities = self._with_known_values(text, entities, mapping)
            # Hard policy gate: if any detected type is blocked, reject the whole
            # request before anonymizing (nothing is forwarded). This single choke
            # point covers message content, multimodal text, and tool-call arguments.
            if self._blocked:
                hit = {e.entity_type for e in entities if e.entity_type in self._blocked}
                if hit:
                    raise PIIBlockedError(hit)
            with probe_step(probe, "anonymize_ms"):
                masked = self.anonymizer.anonymize(text, entities, mapping)
            if not self._adaptive_pre_scan and not learning_suppressed.get():
                submitter = self._learning_producer or self._learner
                if submitter is not None:
                    with probe_step(probe, "submit_ms"):
                        await submitter.submit_async(text, language, entities)
            if probe is not None:
                probe.finish_text(len(text), (perf_counter() - started) * 1000)
            return masked
        except (PIIBlockedError, PIIProcessingError):
            raise
        except Exception:
            # The anonymizer receives raw text too, so it must not expose an
            # implementation error (or its traceback) to a host logger.
            logger.error("PII anonymization failed; request will be blocked")
            raise PIIProcessingError() from None

    def _type_priorities(self, entities: list[PIIEntity]) -> dict[str, int]:
        return {
            entity.entity_type: (
                2
                if entity.entity_type in self._blocked
                else int(self.anonymizer.is_irreversible(entity.entity_type))
            )
            for entity in entities
        }

    def _with_known_values(
        self, text: str, entities: list[PIIEntity], mapping: PIIMapping
    ) -> list[PIIEntity]:
        """Add the copies of already identified credentials (and, with
        propagate_names, names) that no detector reported.

        A value qualifies when a structured secret rule matches it and a detection
        covers that match, in this text or in one scrubbed earlier in the request.
        A copy enters the usual overlap resolution: the span is the union of every
        detection it touches, so no part of the value is left out, and the
        configured policy still decides the type (a blocked type keeps blocking,
        an irreversible one stays irreversible).
        """
        if self.config.propagate_names:
            for e in entities:
                if e.entity_type == "PERSON":
                    for value in _name_values(text[e.start : e.end].strip()):
                        mapping.remember(value, "PERSON")
        any_covers = _coverage(entities)
        for match in self._secret_rules.analyze(text, ["SECRET"]) if self._secret_rules else ():
            value = text[match.start : match.end]
            if _token_shaped(value) and any_covers(match.start, match.end):
                mapping.remember(value, match.entity_type)
        copies: list[PIIEntity] = []
        type_covers: dict[str, Callable[[int, int], bool]] = {}
        for value, entity_type in mapping.known_values().items():
            if entity_type not in type_covers:
                type_covers[entity_type] = _coverage(
                    e for e in entities if e.entity_type == entity_type
                )
            covers = type_covers[entity_type]
            start = text.find(value)
            while start != -1:
                end = start + len(value)
                if not covers(start, end) and _stands_alone(text, start, end):
                    copies.append(PIIEntity(entity_type, value, start, end, 1.0, "known"))
                start = text.find(value, end)
        if not copies:
            return entities
        merged = entities + copies
        return merge_entities(
            merged,
            overlap_resolution=self.config.overlap_resolution,
            source_text=text,
            type_priorities=self._type_priorities(merged),
        )

    async def _anonymize_content(self, content: Any, mapping: PIIMapping, language: str) -> Any:
        if isinstance(content, str):
            return await self._anonymize_text(content, mapping, language)
        if content is None:
            return content

        # Multimodal parts: [{"type": "text", "text": ...}, {"type": "image_url", ...}]
        if isinstance(content, list):
            new_parts: list[Any] = []
            for part in content:
                if isinstance(part, str):
                    # A bare string inside a content list is user text: scan it.
                    # Skipping it let PII (and blocked types) through whenever a
                    # client sent content as a plain string list.
                    new_parts.append(await self._anonymize_text(part, mapping, language))
                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                    new_part = dict(part)
                    new_part["text"] = await self._anonymize_text(part["text"], mapping, language)
                    new_parts.append(new_part)
                elif self._is_known_media_part(part):
                    new_parts.append(part)
                else:
                    self._reject_if_strict(part)
                    new_parts.append(part)
            return new_parts

        self._reject_if_strict(content)
        return content

    def _is_known_media_part(self, part: Any) -> bool:
        # A media part (image/audio/...) carries no text to scrub, so passing it
        # through is safe even in strict mode.
        return isinstance(part, dict) and part.get("type") in _KNOWN_MEDIA_PART_TYPES

    def _reject_if_strict(self, value: Any) -> None:
        if self.config.strict:
            raise UnsupportedContentError(
                f"strict mode: content of type {type(value).__name__} cannot be inspected"
            )

    async def _anonymize_tool_calls(
        self, tool_calls: Any, mapping: PIIMapping, language: str
    ) -> Any:
        if not isinstance(tool_calls, list):
            return tool_calls

        new_calls: list[Any] = []
        for call in tool_calls:
            if not isinstance(call, dict):
                new_calls.append(call)
                continue
            new_call = dict(call)
            function = call.get("function")
            if isinstance(function, dict) and isinstance(function.get("arguments"), str):
                new_function = dict(function)
                new_function["arguments"] = await self._anonymize_arguments(
                    function["arguments"], mapping, language
                )
                new_call["function"] = new_function
            new_calls.append(new_call)
        return new_calls

    async def _anonymize_function_call(
        self, function_call: Any, mapping: PIIMapping, language: str
    ) -> Any:
        if not isinstance(function_call, dict) or not isinstance(
            function_call.get("arguments"), str
        ):
            return function_call
        new_call = dict(function_call)
        new_call["arguments"] = await self._anonymize_arguments(
            function_call["arguments"], mapping, language
        )
        return new_call

    async def _anonymize_arguments(self, arguments: str, mapping: PIIMapping, language: str) -> str:
        try:
            parsed = json.loads(arguments)
        except (json.JSONDecodeError, ValueError):
            # Arguments are not valid JSON: anonymize the raw string instead.
            return await self._anonymize_text(arguments, mapping, language)
        walked = await self._walk_anonymize(parsed, mapping, language)
        return json.dumps(walked, ensure_ascii=False)

    async def _walk_anonymize(self, value: Any, mapping: PIIMapping, language: str) -> Any:
        if isinstance(value, str):
            await cooperate()
            return await self._anonymize_text(value, mapping, language)
        # bool is a subclass of int; leave true/false alone.
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            # A credit card or SSN sent as a bare JSON number would otherwise skip
            # detection AND the block gate entirely. Scan the digits; only if PII is
            # actually found does the leaf become a (masked) string, so ordinary
            # numbers keep their type. The block gate still fires inside
            # _anonymize_text for a blocked type. Numbers with fewer than 7 digits
            # are skipped outright: the shortest realistic numeric PII (phone
            # fragments, SSN, cards) is longer, and scanning every count/year/
            # coordinate would run the full detector stack per leaf and risk
            # rewriting schema-typed numbers on a false positive.
            as_text = str(value)
            if sum(ch.isdigit() for ch in as_text) < 7:
                return value
            anonymized = await self._anonymize_text(as_text, mapping, language)
            return anonymized if anonymized != as_text else value
        if isinstance(value, dict):
            result: dict[Any, Any] = {}
            for key, item in value.items():
                result[key] = await self._walk_anonymize(item, mapping, language)
            return result
        if isinstance(value, list):
            return [await self._walk_anonymize(item, mapping, language) for item in value]
        return value

    @inference_request
    async def scrub_document(
        self, value: Any, mapping: PIIMapping | None = None
    ) -> tuple[Any, PIIMapping]:
        """Anonymize an arbitrary JSON document (or bare string), for the gateway.

        Public wrapper around the request walker so callers never touch the
        private walkers. Every string leaf (and numeric leaf with >=7 digits)
        still flows through the single choke point (_anonymize_text), including
        the block_entities gate. Pass an existing mapping to share placeholders
        across several subtrees of one request. Failure policy matches
        process_request: only the safe policy errors cross this boundary, never
        an exception that may carry raw input.
        """
        if mapping is None:
            mapping = PIIMapping()
        try:
            return await self._walk_anonymize(value, mapping, self._language()), mapping
        except (PIIBlockedError, UnsupportedContentError, PIIProcessingError):
            raise
        except Exception:
            logger.error("PII document processing failed; request will be blocked")
            raise PIIProcessingError() from None

    async def gate_document(self, value: Any) -> None:
        """Apply the block_entities gate to a document WITHOUT rewriting it.

        For request fields that are deliberately relayed verbatim: the agent's
        own prompt (Responses `instructions`, Anthropic `system`). An operator
        who sets block_entities expects a hard stop on the whole REQUEST, not
        only on the fields that get rewritten, so those fields are scanned for
        the gate and the scrubbed copy is thrown away. The mapping is thrown
        away with it, so nothing here can reach the relayed body or /stats.

        No-op when no type is blocked: the default posture (`block_entities: []`)
        pays no detection cost and relays exactly what it relayed before.

        Raises PIIBlockedError when a blocked type is present, and the safe
        PIIProcessingError on a detection failure (fail closed, same policy as
        scrub_document).
        """
        if not self._blocked or not value:
            return
        await self.scrub_document(value)

    def restore_document(self, value: Any, mapping: PIIMapping | None) -> Any:
        """Restore originals in an arbitrary JSON document (or bare string).

        Respects deanonymization.enabled. A restore failure raises the safe
        PIIProcessingError: the mapping's originals must never reach a log via
        an exception message.
        """
        if not self.config.deanonymization.enabled or mapping is None or mapping.is_empty:
            return value
        try:
            return self._walk_deanonymize(value, mapping)
        except Exception:
            logger.error("PII document deanonymization failed")
            raise PIIProcessingError() from None

    async def inspect_text(self, text: str) -> list[PIIEntity]:
        """Detections for one text, exactly as the request path would see them.

        Returns the MERGED entity list (same merge strategy and overlap
        resolution as `_anonymize_text`), so the result corresponds 1:1 with
        what would be replaced. Read-only: nothing is anonymized, no mapping is
        created, the block gate is not raised (callers report would-block types
        instead). Powers the dry-run /v1/pii/inspect endpoint.
        """
        return (await self.inspect_text_detailed(text)).entities

    async def inspect_text_detailed(self, text: str) -> DetectionReport:
        """`inspect_text`, plus what `pii.allow_list` let through and what kept
        a listed value redacted, so an operator can check an entry before
        trusting it."""
        if not text or not isinstance(text, str):
            return DetectionReport([], [], [])
        try:
            return await self._detect_all_detailed(text, self._language())
        except PIIProcessingError:
            raise
        except Exception:
            logger.error("PII inspection failed")
            raise PIIProcessingError() from None

    async def process_response(self, content: str, mapping: PIIMapping) -> str:
        if not self.config.deanonymization.enabled:
            return content
        try:
            return self.deanonymizer.deanonymize(content, mapping)
        except Exception:
            # A restore failure can include the original value from the mapping.
            logger.error("PII response deanonymization failed")
            raise PIIProcessingError() from None

    async def process_response_tool_calls(self, tool_calls: Any, mapping: PIIMapping | None) -> Any:
        if (
            not self.config.deanonymization.enabled
            or mapping is None
            or mapping.is_empty
            or not isinstance(tool_calls, list)
        ):
            return tool_calls

        try:
            new_calls: list[Any] = []
            for call in tool_calls:
                if not isinstance(call, dict):
                    new_calls.append(call)
                    continue
                new_call = dict(call)
                function = call.get("function")
                if isinstance(function, dict) and isinstance(function.get("arguments"), str):
                    new_function = dict(function)
                    new_function["arguments"] = self._deanonymize_arguments(
                        function["arguments"], mapping
                    )
                    new_call["function"] = new_function
                new_calls.append(new_call)
            return new_calls
        except Exception:
            logger.error("PII tool-call deanonymization failed")
            raise PIIProcessingError() from None

    async def process_response_function_call(
        self, function_call: Any, mapping: PIIMapping | None
    ) -> Any:
        if (
            not self.config.deanonymization.enabled
            or mapping is None
            or mapping.is_empty
            or not isinstance(function_call, dict)
            or not isinstance(function_call.get("arguments"), str)
        ):
            return function_call
        try:
            new_call = dict(function_call)
            new_call["arguments"] = self._deanonymize_arguments(function_call["arguments"], mapping)
            return new_call
        except Exception:
            logger.error("PII function-call deanonymization failed")
            raise PIIProcessingError() from None

    def _deanonymize_arguments(self, arguments: str, mapping: PIIMapping) -> str:
        try:
            parsed = json.loads(arguments)
        except (json.JSONDecodeError, ValueError):
            return self.deanonymizer.deanonymize(arguments, mapping)
        return json.dumps(self._walk_deanonymize(parsed, mapping), ensure_ascii=False)

    def _walk_deanonymize(self, value: Any, mapping: PIIMapping) -> Any:
        if isinstance(value, str):
            return self.deanonymizer.deanonymize(value, mapping)
        if isinstance(value, dict):
            return {k: self._walk_deanonymize(v, mapping) for k, v in value.items()}
        if isinstance(value, list):
            return [self._walk_deanonymize(v, mapping) for v in value]
        return value

    def _detector_fingerprint(self, *, include_revision: bool = True) -> bytes:
        """Fingerprint of everything that shapes a detection result, so a
        configuration change can never serve stale cached spans. Recomputed on
        every lookup (a few microseconds) rather than frozen at init: detectors
        read parts of their config per call (e.g. score_threshold), so even an
        in-place mutation of a live config must invalidate."""
        cfg = self.config
        payload = "\x1f".join(
            (
                cfg.detectors.model_dump_json(),
                json.dumps([p.model_dump() for p in cfg.custom_patterns], sort_keys=True),
                json.dumps([e.model_dump() for e in cfg.allow_list], sort_keys=True),
                str(cfg.exempt_content_addresses),
                cfg.merge_strategy,
                cfg.overlap_resolution,
                self.anonymizer.config.model_dump_json(),
                json.dumps(sorted(self._blocked)),
                str(self._adaptive_pre_scan),
                str(self._adaptive_foreground_profile),
                str(self._adaptive_external_learner),
                str(cfg.adaptive.shared_policy),
                str(cfg.adaptive.learning),
                str(self._signatures.revision)
                if include_revision and self._signatures is not None
                else "",
            )
        )
        return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).digest()

    async def _detect_all(self, text: str, language: str = "en") -> list[PIIEntity]:
        return (await self._detect_all_detailed(text, language)).entities

    def _require_adaptive_mode(self) -> None:
        # Switching the detection mode requires a restart: the model's ownership
        # and the foreground detector list were established at initialization.
        if (
            (
                self._adaptive_pre_scan is not None
                and self._adaptive_pre_scan != self.config.adaptive.pre_scan
            )
            or (
                self._adaptive_foreground_profile is not None
                and self._adaptive_foreground_profile != self.config.adaptive.foreground_profile
            )
            or (
                self._adaptive_external_learner is not None
                and self._adaptive_external_learner != self.config.adaptive.external_learner
            )
        ):
            raise PIIProcessingError()

    async def _detect_all_detailed(self, text: str, language: str = "en") -> DetectionReport:
        self._require_adaptive_mode()
        report = await self._detect_all_detailed_impl(text, language)
        self._require_adaptive_mode()
        return report

    async def _detect_all_detailed_impl(self, text: str, language: str) -> DetectionReport:
        cache = self._cache
        if cache is None or not self.detectors:
            return await self._detect_text(text, language)

        loop = asyncio.get_running_loop()
        while True:
            fingerprint = self._detector_fingerprint()
            key = cache.key(text, language, fingerprint)
            flight_key = (loop, key)
            cached = cache.get(key)
            probe = scrub_probe.get()
            if cached is not None:
                if probe is not None:
                    probe.cache_hits += 1
                if self._signatures is not None and fingerprint != self._detector_fingerprint():
                    continue
                return DetectionReport(
                    entities_from_spans(cached[0], text),
                    entities_from_spans(cached[1], text),
                    entities_from_spans(cached[2], text),
                    cached[3],
                )
            settings = (
                self._detector_fingerprint(include_revision=False)
                if self._signatures is not None
                else None
            )
            if probe is not None:
                probe.cache_misses += 1
                probe.miss_chars += len(text)
            flight = self._flights.get(flight_key)
            if flight is not None:
                if probe is not None:
                    probe.flight_joins += 1
                end = pre_scan_end.get()
                if end is not None and not learning_suppressed.get():
                    done, _ = await asyncio.wait({flight}, timeout=max(0, end - loop.time()))
                    if not done and not flight.done():
                        return await self._detect_text(text, language)
                result = await asyncio.shield(flight)
                if result is None:  # owner cancelled; another caller may take over
                    continue
                if isinstance(result, bool):
                    raise PIIProcessingError()
                if fingerprint != self._detector_fingerprint():
                    if result.raw is not None and settings == self._detector_fingerprint(
                        include_revision=False
                    ):
                        report = self._stable_finalize_detection(
                            text, entities_from_spans(result.raw, text)
                        )
                        if settings != self._detector_fingerprint(include_revision=False):
                            continue
                        return report
                    continue
                return DetectionReport(
                    entities_from_spans(result.spans[0], text),
                    entities_from_spans(result.spans[1], text),
                    entities_from_spans(result.spans[2], text),
                    result.spans[3],
                )

            # No await between lookup and publication, and each loop has its own
            # flight. Only span metadata is shared, never the mutable report.
            flight = loop.create_future()
            self._flights[flight_key] = flight
            try:
                entities, complete, signatures = await self._scan_text(text, language)
                raw = spans_from_entities(entities) if settings is not None and complete else None
                report = self._stable_finalize_detection(text, entities, complete, signatures)
                if not report.complete:
                    flight.set_result(None)
                    return report
                current = self._detector_fingerprint()
                # If a writer commits after finalization, refresh the signature
                # verdict from completed raw spans before returning or caching.
                while (
                    current != fingerprint
                    and settings is not None
                    and raw is not None
                    and settings == self._detector_fingerprint(include_revision=False)
                ):
                    fingerprint = current
                    report = self._stable_finalize_detection(text, entities_from_spans(raw, text))
                    current = self._detector_fingerprint()
                if current != fingerprint:
                    flight.set_result(None)
                    continue
                spans: CachedDetection = (
                    spans_from_entities(report.entities),
                    spans_from_entities(report.allowed),
                    spans_from_entities(report.not_allowed),
                    report.learnable,
                )
                cache.put(cache.key(text, language, fingerprint), spans)
                # Waiters must merge completed raw spans against fresh signatures.
                flight.set_result(_FlightResult(spans, raw))
                return report
            except asyncio.CancelledError:
                flight.set_result(None)
                raise
            except BaseException:
                # Don't retain an exception traceback (which can hold request text).
                flight.set_result(False)
                raise
            finally:
                del self._flights[flight_key]

    def _raw_cache_key(self, text: str, language: str, component: bytes) -> bytes | None:
        if self._cache is None or self._signatures is None:
            return None
        return self._cache.key(
            text, language, component + self._detector_fingerprint(include_revision=False)
        )

    def _cached_raw(self, key: bytes | None, text: str) -> list[PIIEntity] | None:
        if key is not None and self._cache is not None:
            cached = self._cache.get(key)
            if cached is not None:
                return entities_from_spans(cached[0], text)
        return None

    async def _detect_pre_scan_model(self, text: str, language: str) -> list[PIIEntity]:
        # Called under the shared model lock, including by the background learner.
        learner = self._learner
        assert learner is not None
        key = self._raw_cache_key(text, language, b"model")
        cached = self._cached_raw(key, text)
        if cached is not None:
            return cached
        entities = await learner.model.detect(text, language)
        if (
            key is not None
            and self._cache is not None
            and self._ready
            and key == self._raw_cache_key(text, language, b"model")
        ):
            self._cache.put(key, (spans_from_entities(entities), (), (), ()))
        return entities

    async def _pre_scan_model(self, text: str, language: str) -> list[PIIEntity] | None:
        learner = self._learner
        assert learner is not None
        cached = self._cached_raw(self._raw_cache_key(text, language, b"model"), text)
        if cached is not None:
            return cached
        end = pre_scan_end.get()
        if learning_suppressed.get():
            end = None  # Inspection is a full, read-only scan.
        try:
            if end is None:
                await self._pre_scan_lock.acquire()
            else:
                if asyncio.get_running_loop().time() >= end:
                    raise TimeoutError
                async with asyncio.timeout_at(end):
                    await self._pre_scan_lock.acquire()
        except TimeoutError:
            if not learning_suppressed.get():
                learner.submit(text, language, [], refill_detection=self._cache is not None)
            return None

        settings = self._detector_fingerprint(include_revision=False)
        task = asyncio.create_task(self._detect_pre_scan_model(text, language))
        self._pre_scan_task = task
        deferred = False
        learning = self.config.adaptive.learning and not learning_suppressed.get()

        def finished(done: asyncio.Task[list[PIIEntity]]) -> None:
            self._pre_scan_task = None
            self._pre_scan_lock.release()
            error = None if done.cancelled() else done.exception()
            if not deferred:
                return
            if done.cancelled() or error is not None:
                learner.errors += 1
                logger.warning("Adaptive background detection failed")
            elif (
                learning
                and self.config.adaptive.learning
                and settings == self._detector_fingerprint(include_revision=False)
            ):
                try:
                    assert self._signatures is not None
                    addresses = (
                        content_address_spans(text) if self.config.exempt_content_addresses else ()
                    )
                    inserted, unsupported = self._signatures.learn_gaps(
                        text,
                        [
                            e
                            for e in done.result()
                            if not any(
                                rule.allows(e.entity_type, e.text, self._allow_protected)
                                for rule in self._allow_rules
                            )
                            and not in_content_address(e, addresses, frozenset(self._blocked))
                        ],
                    )
                    self._pre_scan_learned += inserted
                    self._pre_scan_unsearchable += unsupported
                except Exception:
                    learner.errors += 1
                    logger.warning("Adaptive background learning failed")

        task.add_done_callback(finished)
        try:
            if end is None:
                return await asyncio.shield(task)
            done, _ = await asyncio.wait(
                {task}, timeout=max(0, end - asyncio.get_running_loop().time())
            )
            if task in done or task.done():
                return task.result()
        except asyncio.CancelledError:
            if task.cancelled():
                raise PIIProcessingError() from None
            raise
        deferred = True
        return None

    async def _detect_text(self, text: str, language: str) -> DetectionReport:
        """Run detectors and apply the allow list before any result is shared."""
        if not self.detectors:
            return DetectionReport([], [], [])
        entities, complete, signatures = await self._scan_text(text, language)
        return self._stable_finalize_detection(text, entities, complete, signatures)

    def _stable_finalize_detection(
        self,
        text: str,
        entities: list[PIIEntity],
        complete: bool = True,
        signatures: tuple[int, list[PIIEntity]] | None = None,
    ) -> DetectionReport:
        if self._signatures is None or not complete:
            return self._finalize_detection(text, entities, complete, signatures)
        # Finalization merges signatures into its input. Keep the original
        # detector spans intact so a concurrent signature commit can refresh
        # the verdict without re-running any detector.
        while True:
            revision = self._signatures.revision
            result = self._finalize_detection(text, entities.copy(), complete, signatures)
            if revision == self._signatures.revision:
                return result
            signatures = None

    async def _scan_text(
        self, text: str, language: str
    ) -> tuple[list[PIIEntity], bool, tuple[int, list[PIIEntity]] | None]:
        model = self._learner.model if self._adaptive_pre_scan and self._learner else None
        key = self._raw_cache_key(text, language, b"rules")
        all_entities = self._cached_raw(key, text)
        if all_entities is None:
            all_entities = await self._scan_rules(text, language, model)
            if (
                key is not None
                and self._cache is not None
                and self._ready
                and key == self._raw_cache_key(text, language, b"rules")
            ):
                self._cache.put(key, (spans_from_entities(all_entities), (), (), ()))

        try:
            signatures = self._scan_signatures(text)
            complete = True
            if self._adaptive_pre_scan:
                model_entities = await self._pre_scan_model(text, language)
                complete = model_entities is not None
                if model_entities is not None:
                    all_entities.extend(model_entities)
        except Exception:
            logger.error("PII detection result processing failed; request will be blocked")
            raise PIIProcessingError() from None
        return all_entities, complete, signatures

    async def _scan_rules(
        self, text: str, language: str, model: PIIDetector | None
    ) -> list[PIIEntity]:
        try:
            async with self._detections or nullcontext():
                tasks = [
                    detector.detect(text, language)
                    for detector in self.detectors
                    if detector is not model
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)
        except Exception:
            logger.error("PII detector execution failed; request will be blocked")
            raise PIIProcessingError() from None

        all_entities: list[PIIEntity] = []
        for result in results:
            if isinstance(result, BaseException):
                # Do not log or re-raise the original exception: detector
                # libraries (and custom detectors) may put their input text in
                # the message. The safe error keeps all callers fail-closed.
                logger.error("PII detector failed; request will be blocked")
                raise PIIProcessingError() from None
            all_entities.extend(result)
        return all_entities

    def _scan_signatures(self, text: str) -> tuple[int, list[PIIEntity]] | None:
        if self._signatures is None:
            return None
        # An external writer may commit during lookup.
        while True:
            revision = self._signatures.revision
            entities = self._signatures.detect(text)
            if revision == self._signatures.revision:
                return revision, entities

    def _finalize_detection(
        self,
        text: str,
        all_entities: list[PIIEntity],
        complete: bool = True,
        signatures: tuple[int, list[PIIEntity]] | None = None,
    ) -> DetectionReport:
        try:
            if self._signatures is not None:
                # Refresh only signatures if learning changed the database while
                # the optional model was running, not the completed detector results.
                if signatures is None or signatures[0] != self._signatures.revision:
                    signatures = self._scan_signatures(text)
                assert signatures is not None
                sig_entities = signatures[1]
                if self.config.detectors.minilm.enabled:
                    allowed_sig_types = set(self.config.detectors.minilm.label_mapping.values())
                    sig_entities = [
                        entity for entity in sig_entities if entity.entity_type in allowed_sig_types
                    ]
                all_entities.extend(sig_entities)
            if self._adaptive_foreground_profile == "fast":
                all_entities = [
                    entity
                    for entity in all_entities
                    if entity.entity_type not in FAST_EXCLUDED_ENTITY_TYPES
                ]
            merged = merge_entities(
                all_entities,
                strategy=self.config.merge_strategy,
                overlap_resolution=self.config.overlap_resolution,
                source_text=text,
                type_priorities=self._type_priorities(all_entities),
            )
            # Operator exemptions, on the merged result and against every raw
            # detection under it (see privaite/pii/allow_list.py). A span with
            # a detection the list does not cover stays whole.
            verdict = apply_allow_list(
                text,
                merged,
                all_entities,
                self._allow_rules,
                self._allow_protected,
                content_addresses=(
                    content_address_spans(text) if self.config.exempt_content_addresses else ()
                ),
                blocked=frozenset(self._blocked),
            )
        except Exception:
            # merge_entities receives source_text for overlap resolution; keep
            # its errors safe for the same reason as detector errors.
            logger.error("PII detection result processing failed; request will be blocked")
            raise PIIProcessingError() from None

        learnable: tuple[CachedSpan, ...] = ()
        if self._adaptive_pre_scan and self.config.adaptive.learning:
            addresses = content_address_spans(text) if self.config.exempt_content_addresses else ()
            learnable = spans_from_entities(
                e
                for e in all_entities
                if e.source == "minilm"
                and not any(
                    rule.allows(e.entity_type, e.text, self._allow_protected)
                    for rule in self._allow_rules
                )
                and not in_content_address(e, addresses, frozenset(self._blocked))
            )
        return DetectionReport(
            verdict.redacted, verdict.allowed, verdict.not_allowed, learnable, complete
        )
