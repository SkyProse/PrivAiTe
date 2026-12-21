from __future__ import annotations

import ipaddress
import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

_TORCH_DEVICE_RE = re.compile(r"^(auto|cpu|(cuda|mps)(:\d+)?)$")
_ONNX_DEVICES = ("auto", "cpu", "cuda", "coreml", "mps")


def _check_torch_device(value: str) -> str:
    if not _TORCH_DEVICE_RE.match(value):
        raise ValueError("device must be auto, cpu, cuda[:N] or mps[:N]")
    return value


def _check_onnx_device(value: str) -> str:
    if value not in _ONNX_DEVICES:
        raise ValueError(f"device must be one of {', '.join(_ONNX_DEVICES)}")
    return value


TorchDevice = Annotated[str, AfterValidator(_check_torch_device)]


def _check_disabled_recognizers(value: list[str]) -> list[str]:
    """A typo here would silently protect nothing.

    Switching a recognizer off is the one knob that widens what reaches the
    provider, and an unknown name is indistinguishable from a working config at
    runtime: the operator reads their own YAML as proof the masking is off while
    it is still on. Refuse it at load time, like every other unsafe config.
    """
    from privaite.pii.recognizer_names import BUILTIN_RECOGNIZER_NAMES

    unknown = [name for name in value if name not in BUILTIN_RECOGNIZER_NAMES]
    if unknown:
        raise ValueError(
            f"unknown recognizer(s) {', '.join(sorted(unknown))}. "
            f"Valid names: {', '.join(sorted(BUILTIN_RECOGNIZER_NAMES))}"
        )
    return value


DisabledRecognizers = Annotated[list[str], AfterValidator(_check_disabled_recognizers)]

OnnxDevice = Annotated[str, AfterValidator(_check_onnx_device)]


class StrictModel(BaseModel):
    """Base for every config section: an unknown key is a startup error.

    Pydantic ignores unknown keys by default, so a typo such as `block_entites`
    used to load fine and leave the real `block_entities` gate empty, and a
    misspelled gateway key left the gateway off. That is exactly the silent
    degradation invariant #6 forbids: unsafe or misunderstood config must fail
    at boot, never quietly do something else.
    """

    model_config = ConfigDict(extra="forbid")


class ServerConfig(StrictModel):
    host: str = "0.0.0.0"
    port: int = 8400
    workers: int = 1
    log_level: str = "info"
    max_request_bytes: int = 10_000_000


class AuthConfig(StrictModel):
    enabled: bool = True


class LiteLLMParams(BaseModel):
    model: str
    api_key: str | None = None
    api_base: str | None = None

    # The ONE deliberately permissive section: these are passed straight to
    # litellm, whose per-provider parameters (api_version, aws_region_name,
    # vertex_project, timeouts...) change with every litellm release. Forbidding
    # unknown keys here would reject valid provider configs.
    model_config = ConfigDict(extra="allow")


# Request fields an operator may not add to forward_params: litellm reads them
# as call settings, not as provider parameters. A client-sent `api_base` sent
# the operator's API key to the client's server, and `extra_body` is merged over
# the anonymized payload (`extra_body.messages` replaced the scrubbed messages).
_UNFORWARDABLE_PARAMS = frozenset(
    {
        "api_base",
        "api_key",
        "api_version",
        "base_url",
        "custom_llm_provider",
        "default_headers",
        "extra_body",
        "extra_headers",
        "headers",
        "model_list",
        "organization",
        "user_config",
    }
)
_UNFORWARDABLE_PREFIXES = ("aws_", "azure_", "vertex_")


def _check_forward_params(value: list[str]) -> list[str]:
    refused = sorted(
        name
        for name in value
        if name in _UNFORWARDABLE_PARAMS or name.startswith(_UNFORWARDABLE_PREFIXES)
    )
    if refused:
        raise ValueError(
            f"forward_params cannot include {', '.join(refused)}: litellm reads it as a "
            "call setting (endpoint, credentials, or a body merged over the anonymized "
            "request). Set it in litellm_params instead."
        )
    return value


ForwardParams = Annotated[list[str], AfterValidator(_check_forward_params)]


class ProviderConfig(StrictModel):
    model_name: str
    litellm_params: LiteLLMParams
    # Request fields forwarded to this provider on top of the OpenAI parameters
    # (top_k for an Ollama model, say). They reach the provider unscanned.
    forward_params: ForwardParams = Field(default_factory=list)


class PresidioDetectorConfig(StrictModel):
    enabled: bool = True
    languages: list[str] = Field(default_factory=lambda: ["fr", "en"])
    score_threshold: float = 0.4
    entities: list[str] | None = None

    disabled_recognizers: DisabledRecognizers = Field(default_factory=list)

    nlp_engine: Literal["spacy", "blank"] = "spacy"

    russian_names: bool = False

    max_chunk_chars: int | None = Field(default=None, ge=1_000)


_PRIVACY_FILTER_LABELS = {
    "private_person": "PERSON",
    "private_email": "EMAIL_ADDRESS",
    "private_phone": "PHONE_NUMBER",
    "private_address": "LOCATION",
    "private_date": "DATE_TIME",
    "private_url": "URL",
    "account_number": "FINANCIAL",
    "secret": "SECRET",
}


_PRIVACY_FILTER_REVISION = "7ffa9a043d54d1be65afb281eddf0ffbe629385b"
_BERT_NER_REVISION = "d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc"
_GLINER_PII_REVISION = "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d"
_MINILM_REVISION = "e7ea9dd38cd6d03198aeba57174a1d6d3a95618d"


_MINILM_LABELS = {
    "PERSON": "PERSON",
    "CONTACT": "CONTACT",
    "ADDRESS": "LOCATION",
    "LOCATION": "LOCATION",
    "ORGANIZATION": "ORGANIZATION",
    "DATE": "DATE_TIME",
    "DATE_OF_BIRTH": "DATE_TIME",
    "AGE": "AGE",
    "DEMOGRAPHIC": "DEMOGRAPHIC",
    "GOV_ID": "GOV_ID",
    "FINANCIAL": "FINANCIAL",
    "NETWORK_ID": "NETWORK_ID",
    "RECORD_ID": "RECORD_ID",
    "SECRET": "SECRET",
    "OTHER": "OTHER",
}


class _PrivacyFilterDetectorConfig(StrictModel):
    """Shared config for the two openai/privacy-filter backends; they differ only in
    runtime knobs (ONNX variant vs torch dtype/cache)."""

    enabled: bool = False
    model_name: str = "openai/privacy-filter"

    revision: str | None = _PRIVACY_FILTER_REVISION

    trust_remote_code: bool = False
    device: TorchDevice = "auto"
    score_threshold: float = 0.5
    label_mapping: dict[str, str] = Field(default_factory=lambda: dict(_PRIVACY_FILTER_LABELS))


class MLModelDetectorConfig(_PrivacyFilterDetectorConfig):
    torch_dtype: str = "float16"
    batch_size: int = 1


class OnnxDetectorConfig(_PrivacyFilterDetectorConfig):
    device: OnnxDevice = "auto"

    onnx_variant: str = "q4"
    max_length: int = 128000
    cache_dir: str | None = None

    deduplicate_windows: bool = True


class MiniLMDetectorConfig(StrictModel):
    """PrivAiTe's own multilingual PII model (MiniLM L12, 117M parameters, 15
    types), trained for this proxy. Off by default; the minilm and ultrafast
    presets turn it on. Its model card lists the data, licenses and scores."""

    enabled: bool = False
    model_name: str = "crp4222/privaite-pii-minilm"
    # The built-in model is pinned to an immutable commit; None follows main.
    revision: str | None = _MINILM_REVISION
    # "onnx" is the fp32 export, span-identical to the trained model; "onnx_int8"
    # is 4x smaller and about twice as fast on CPU for a point of recall or less;
    # "coreml" runs on the Apple Neural Engine (macOS, pip install
    # 'privaite[ane]'), about 4x faster again. The ultrafast preset selects
    # "coreml" unless this is set explicitly.
    backend: Literal["onnx", "onnx_int8", "coreml"] = "onnx"
    onnx_intra_op_num_threads: int | None = Field(default=None, ge=1, strict=True)
    onnx_window_workers: int = Field(default=1, ge=1, strict=True)
    onnx_allow_spinning: bool = True
    # The model was trained and evaluated with argmax decoding, no threshold.
    # Raise it to trade recall for precision.
    score_threshold: float = 0.0
    # Map each model type to the entity type it is masked as. A type left out of
    # the mapping is not masked by this detector.
    label_mapping: dict[str, str] = Field(default_factory=lambda: dict(_MINILM_LABELS))
    cache_dir: str | None = None
    # Reuse identical input windows within one scrub by default.
    deduplicate_windows: bool = True
    # Optional detector-local LRU across requests. Zero keeps request isolation.
    shared_window_cache_max_windows: int = Field(default=0, ge=0, strict=True)
    shared_window_cache_ttl_seconds: int = Field(default=300, ge=1, strict=True)

    @model_validator(mode="after")
    def _validate_shared_window_cache(self) -> MiniLMDetectorConfig:
        if self.shared_window_cache_max_windows and not self.deduplicate_windows:
            raise ValueError("Shared MiniLM window cache requires deduplicate_windows")
        return self


class BertNERDetectorConfig(StrictModel):
    enabled: bool = False
    model_name: str = "dslim/bert-base-NER"
    # The built-in model is pinned to an immutable commit; None follows main.
    revision: str | None = _BERT_NER_REVISION
    device: TorchDevice = "auto"
    score_threshold: float = 0.5
    label_mapping: dict[str, str] = Field(
        default_factory=lambda: {
            "PER": "PERSON",
            "LOC": "LOCATION",
            "ORG": "ORGANIZATION",
        }
    )


class GlinerDetectorConfig(StrictModel):
    enabled: bool = False

    model_name: str = "urchade/gliner_multi_pii-v1"

    revision: str | None = _GLINER_PII_REVISION
    device: TorchDevice = "auto"
    score_threshold: float = 0.5

    labels: list[str] = Field(
        default_factory=lambda: [
            "person",
            "first name",
            "last name",
            "email",
            "phone number",
            "address",
            "social security number",
            "iban",
            "swift bic code",
            "credit card number",
            "date of birth",
            "password",
            "ip address",
            "passport number",
        ]
    )

    label_mapping: dict[str, str] = Field(
        default_factory=lambda: {
            "person": "PERSON",
            "first name": "PERSON",
            "last name": "PERSON",
            "email": "EMAIL_ADDRESS",
            "phone number": "PHONE_NUMBER",
            "address": "LOCATION",
            "social security number": "US_SSN",
            "iban": "IBAN_CODE",
            "swift bic code": "FINANCIAL",
            "credit card number": "CREDIT_CARD",
            "date of birth": "DATE_TIME",
            "password": "SECRET",
            "ip address": "IP_ADDRESS",
            "passport number": "US_PASSPORT",
        }
    )


class DictionaryDetectorConfig(StrictModel):
    enabled: bool = False
    path: str | None = None

    require_capital: bool = True

    person_min_words: int = Field(default=2, ge=1)


class DetectorsConfig(StrictModel):
    presidio: PresidioDetectorConfig = Field(default_factory=PresidioDetectorConfig)
    mlmodel: MLModelDetectorConfig = Field(default_factory=MLModelDetectorConfig)
    onnx: OnnxDetectorConfig = Field(default_factory=OnnxDetectorConfig)
    minilm: MiniLMDetectorConfig = Field(default_factory=MiniLMDetectorConfig)
    bert_ner: BertNERDetectorConfig = Field(default_factory=BertNERDetectorConfig)
    gliner: GlinerDetectorConfig = Field(default_factory=GlinerDetectorConfig)
    dictionary: DictionaryDetectorConfig = Field(default_factory=DictionaryDetectorConfig)


class EntityOverride(StrictModel):
    method: str = "placeholder"
    masking_char: str = "*"


class AnonymizationConfig(StrictModel):
    method: str = "placeholder"
    faker_locale: list[str] = Field(default_factory=lambda: ["fr_FR", "en_US"])
    entity_overrides: dict[str, EntityOverride] = Field(default_factory=dict)


class DeanonymizationConfig(StrictModel):
    enabled: bool = True

    fuzzy_matching: bool = False
    fuzzy_threshold: float = 0.85


class SessionRestoreConfig(StrictModel):
    enabled: bool = False
    database: str | None = None
    key_file: str | None = None
    ttl_seconds: int = Field(default=7 * 86400, ge=1, le=7 * 86400)


class DetectionCacheConfig(StrictModel):
    enabled: bool = False
    max_entries: int = Field(default=4096, ge=1)

    ttl_seconds: int = Field(default=1800, ge=1)


class InspectConfig(StrictModel):
    enabled: bool = False


class CustomPatternConfig(StrictModel):
    pattern: str
    entity_type: str
    score: float = 0.9


class AllowListEntry(StrictModel):
    """One value-level exemption (pii.allow_list): a detection whose whole text
    is `value`, or matches `pattern` in full, is forwarded unredacted.
    `entity_types` limits the entry to those types; without it the entry never
    applies to SECRET or to a type in block_entities. The checks live in
    privaite/pii/allow_list.py next to the rule they protect."""

    value: str | None = None
    pattern: str | None = None
    entity_types: list[str] | None = None

    @model_validator(mode="after")
    def _check(self) -> AllowListEntry:
        from privaite.pii.allow_list import check_entry

        check_entry(self.value, self.pattern, self.entity_types)
        return self


class PassthroughConfig(StrictModel):
    system_messages: bool = False
    tool_calls: bool = False


_ONNX_PRESIDIO_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "DATE_TIME",
    "US_SSN",
    "UK_NHS",
]


class AdaptiveConfig(StrictModel):
    enabled: bool = False
    database: str | None = None
    key_file: str | None = None
    learning: bool = True
    database_read_only: bool = False
    pre_scan: bool = False
    foreground_profile: Literal["standard", "fast"] = "standard"
    external_learner: bool = False
    shared_policy: bool = False
    cache_bytes: int = Field(default=100 * 1024 * 1024, ge=0, le=100 * 1024 * 1024)
    queue_disk_bytes: int = Field(default=1024**3, ge=1, le=10 * 1024**3)


class PIIConfig(StrictModel):
    enabled: bool = True

    preset: str | None = "onnx"
    detectors: DetectorsConfig = Field(default_factory=DetectorsConfig)
    custom_patterns: list[CustomPatternConfig] = Field(default_factory=list)

    allow_list: list[AllowListEntry] = Field(default_factory=list)
    # A commit pinned after owner/repo@ and an image digest after @ are public
    # content addresses, and a shape the models take for a credential. A model
    # detection inside one is let through; false redacts them like the rest.
    exempt_content_addresses: bool = True
    merge_strategy: str = "union"
    overlap_resolution: str = "highest_score"
    #
    on_error: Literal["block", "allow"] = "block"

    block_entities: list[str] = Field(default_factory=list)
    strict: bool = False
    anonymization: AnonymizationConfig = Field(default_factory=AnonymizationConfig)
    deanonymization: DeanonymizationConfig = Field(default_factory=DeanonymizationConfig)
    session_restore: SessionRestoreConfig = Field(default_factory=SessionRestoreConfig)
    passthrough: PassthroughConfig = Field(default_factory=PassthroughConfig)
    inspect: InspectConfig = Field(default_factory=InspectConfig)
    detection_cache: DetectionCacheConfig = Field(default_factory=DetectionCacheConfig)
    adaptive: AdaptiveConfig = Field(default_factory=AdaptiveConfig)

    max_concurrent_detections: int | None = Field(default=None, ge=1)

    propagate_names: bool = False

    def model_post_init(self, __context: object) -> None:
        if self.preset is None:
            return
        if self.preset == "light":
            self.detectors.presidio.enabled = True
            self.detectors.bert_ner.enabled = False
            self.detectors.mlmodel.enabled = False
            self.detectors.onnx.enabled = False
        elif self.preset == "standard":
            self.detectors.presidio.enabled = True
            self.detectors.bert_ner.enabled = True
            self.detectors.mlmodel.enabled = False
            self.detectors.onnx.enabled = False
        elif self.preset == "full":
            self.detectors.presidio.enabled = True
            self.detectors.bert_ner.enabled = True
            self.detectors.mlmodel.enabled = True
            self.detectors.onnx.enabled = False
        elif self.preset == "onnx":
            self.detectors.presidio.enabled = True
            if not self.detectors.presidio.entities:
                self.detectors.presidio.entities = list(_ONNX_PRESIDIO_ENTITIES)
            self.detectors.bert_ner.enabled = False
            self.detectors.mlmodel.enabled = False
            self.detectors.onnx.enabled = True
        elif self.preset == "max":
            self.detectors.presidio.enabled = True
            if not self.detectors.presidio.entities:
                self.detectors.presidio.entities = list(_ONNX_PRESIDIO_ENTITIES)
            self.detectors.bert_ner.enabled = False
            self.detectors.mlmodel.enabled = False
            self.detectors.onnx.enabled = True
            self.detectors.gliner.enabled = True
        elif self.preset in ("minilm", "ultrafast"):
            self.detectors.presidio.enabled = True
            if not self.detectors.presidio.entities:
                self.detectors.presidio.entities = list(_ONNX_PRESIDIO_ENTITIES)
            self.detectors.bert_ner.enabled = False
            self.detectors.mlmodel.enabled = False
            self.detectors.onnx.enabled = False
            self.detectors.minilm.enabled = True
            if self.preset == "ultrafast":
                if "backend" not in self.detectors.minilm.model_fields_set:
                    self.detectors.minilm.backend = "coreml"
                if "nlp_engine" not in self.detectors.presidio.model_fields_set:
                    self.detectors.presidio.nlp_engine = "blank"
        else:
            raise ValueError(
                f"Unknown PII preset '{self.preset}'. "
                "Valid presets: light, standard, full, onnx, max, minilm, ultrafast"
            )

    @model_validator(mode="after")
    def _validate_adaptive_config(self) -> PIIConfig:
        if self.session_restore.enabled and (
            not self.enabled
            or not self.deanonymization.enabled
            or self.deanonymization.fuzzy_matching
            or self.on_error != "block"
            or not self.session_restore.database
            or not self.session_restore.key_file
        ):
            raise ValueError(
                "Session restore requires exact deanonymization, fail-closed PII, "
                "database and key_file"
            )
        if self.session_restore.enabled and (
            self.anonymization.method == "fake_replacement"
            or any(
                override.method == "fake_replacement"
                for override in self.anonymization.entity_overrides.values()
            )
        ):
            raise ValueError(
                "Session restore does not support fake_replacement; use numbered placeholders"
            )
        return self.validate_adaptive()

    def validate_adaptive(self) -> PIIConfig:
        a = self.adaptive
        if a.shared_policy and not a.external_learner:
            raise ValueError("Adaptive shared_policy requires external_learner")
        if a.external_learner and (
            not a.enabled
            or a.pre_scan
            or not a.database_read_only
            or not a.learning
            or (self.allow_list and not a.shared_policy)
        ):
            raise ValueError(
                "Adaptive external learner requires no pre-scan, read-only signatures, "
                "learning enabled and no unshared per-proxy allow list"
            )
        if a.foreground_profile == "fast" and (
            not a.enabled
            or a.pre_scan
            or self.strict
            or not self.detectors.presidio.enabled
            or {"StructuredSecretRecognizer", "ContextualNameRecognizer"}.intersection(
                self.detectors.presidio.disabled_recognizers
            )
        ):
            raise ValueError(
                "Adaptive fast foreground requires no pre-scan, non-strict mode, "
                "and enabled structured secret and contextual name rules"
            )
        if not a.enabled:
            if a.pre_scan:
                raise ValueError("Adaptive pre_scan requires Adaptive enabled")
            return self
        if "pre_scan" not in a.model_fields_set:
            raise ValueError("Adaptive requires explicit pre_scan: true or false")
        d = self.detectors
        if (
            not self.enabled
            or self.block_entities
            or self.on_error != "block"
            or self.merge_strategy != "union"
            or not d.minilm.enabled
            or not (d.presidio.enabled or d.dictionary.enabled)
            or any((d.onnx.enabled, d.bert_ner.enabled, d.mlmodel.enabled, d.gliner.enabled))
        ):
            raise ValueError(
                "Adaptive requires PII, union, block on error, no blocked types, "
                "MiniLM and rules or dictionary only"
            )
        if a.database_read_only and a.learning and not a.external_learner:
            raise ValueError("Read-only Adaptive database requires learning: false")
        if not a.database or not a.key_file:
            raise ValueError("Adaptive requires database and key_file")
        return self


class LoggingConfig(StrictModel):
    format: str = "json"
    level: str = "info"


class GatewayUpstreamConfig(StrictModel):
    base_url: str

    forward_headers: list[str] | None = None


class CountTokensCacheConfig(StrictModel):
    enabled: bool = False
    max_entries: int = Field(default=4096, ge=1)
    ttl_seconds: int = Field(default=60, ge=1)


class GatewayConfig(StrictModel):
    enabled: bool = False
    stage_timings: bool = False
    count_tokens_cache: CountTokensCacheConfig = Field(default_factory=CountTokensCacheConfig)
    anthropic: GatewayUpstreamConfig = Field(
        default_factory=lambda: GatewayUpstreamConfig(base_url="https://api.anthropic.com/v1")
    )
    openai_responses: GatewayUpstreamConfig = Field(
        default_factory=lambda: GatewayUpstreamConfig(base_url="https://api.openai.com/v1")
    )


class PrivAiTeConfig(StrictModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    providers: list[ProviderConfig] = Field(default_factory=list)
    pii: PIIConfig = Field(default_factory=PIIConfig)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="after")
    def validate_adaptive_workers(self) -> PrivAiTeConfig:
        if self.pii.adaptive.enabled and self.server.workers != 1:
            raise ValueError("Adaptive requires exactly one server worker")
        if self.pii.session_restore.enabled:
            try:
                local = ipaddress.ip_address(self.server.host).is_loopback
            except ValueError:
                local = False
            if not local:
                raise ValueError("Session restore requires a loopback server.host")
        return self
