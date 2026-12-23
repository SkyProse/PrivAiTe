"""A label_mapping replaces the default one, so a line left out of it stops the
masking of that type. It has to be visible at startup: dropping a type is
allowed, losing one to an oversight or a typo looks exactly the same."""

from __future__ import annotations

import logging

import pytest

from privaite.config.schema import (
    BertNERDetectorConfig,
    DetectorsConfig,
    GlinerDetectorConfig,
    MiniLMDetectorConfig,
    OnnxDetectorConfig,
    PIIConfig,
    PresidioDetectorConfig,
)
from privaite.pii.engine import PIIEngine

LOGGER = "privaite.pii.engine"


def _warnings(caplog, **detectors) -> list[str]:
    config = PIIConfig(
        preset=None,
        detectors=DetectorsConfig(presidio=PresidioDetectorConfig(enabled=False), **detectors),
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        PIIEngine(config)._warn_unmapped_labels()
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


def _without(cls, *labels: str) -> dict[str, str]:
    return {k: v for k, v in cls().label_mapping.items() if k not in labels}


@pytest.mark.parametrize(
    "name, cls",
    [
        ("minilm", MiniLMDetectorConfig),
        ("onnx", OnnxDetectorConfig),
        ("bert_ner", BertNERDetectorConfig),
        ("gliner", GlinerDetectorConfig),
    ],
)
def test_the_defaults_are_silent(caplog, name, cls):
    assert _warnings(caplog, **{name: cls(enabled=True)}) == []


@pytest.mark.parametrize(
    "name, cls, label",
    [
        ("minilm", MiniLMDetectorConfig, "ADDRESS"),
        ("onnx", OnnxDetectorConfig, "private_address"),
        ("gliner", GlinerDetectorConfig, "address"),
    ],
)
def test_a_label_left_out_is_named(caplog, name, cls, label):
    cfg = cls(enabled=True, label_mapping=_without(cls, label))
    (message,) = _warnings(caplog, **{name: cfg})
    assert message.startswith(f"{name}.label_mapping leaves out {label}:")


def test_a_typo_is_named_with_the_labels_the_model_has(caplog):
    mapping = _without(MiniLMDetectorConfig, "ADDRESS") | {"ADRESS": "LOCATION"}
    left_out, unknown = _warnings(
        caplog, minilm=MiniLMDetectorConfig(enabled=True, label_mapping=mapping)
    )
    assert "leaves out ADDRESS:" in left_out
    assert "names ADRESS," in unknown and "ADDRESS" in unknown


def test_renaming_a_type_is_silent(caplog):
    mapping = MiniLMDetectorConfig().label_mapping | {"ADDRESS": "HOME"}
    cfg = MiniLMDetectorConfig(enabled=True, label_mapping=mapping)
    assert _warnings(caplog, minilm=cfg) == []


def test_a_label_the_default_mapping_leaves_out_is_not_a_typo(caplog):
    """dslim/bert-base-NER reports MISC; it is unmapped by default."""
    mapping = BertNERDetectorConfig().label_mapping | {"MISC": "OTHER"}
    cfg = BertNERDetectorConfig(enabled=True, label_mapping=mapping)
    assert _warnings(caplog, bert_ner=cfg) == []


def test_a_shorter_gliner_label_list_alone_is_silent(caplog):
    assert _warnings(caplog, gliner=GlinerDetectorConfig(enabled=True, labels=["person"])) == []


def test_an_empty_mapping_names_every_label(caplog):
    (message,) = _warnings(caplog, minilm=MiniLMDetectorConfig(enabled=True, label_mapping={}))
    assert all(label in message for label in MiniLMDetectorConfig().label_mapping)


def test_another_model_or_a_detector_that_is_off_is_not_judged(caplog):
    other = MiniLMDetectorConfig(
        enabled=True, model_name="someone/else", revision=None, label_mapping={"PER": "PERSON"}
    )
    off = MiniLMDetectorConfig(enabled=False, label_mapping={"PERSON": "PERSON"})
    assert _warnings(caplog, minilm=other) == []
    assert _warnings(caplog, minilm=off) == []


async def test_the_engine_says_it_at_startup(caplog, monkeypatch):
    seen = []
    monkeypatch.setattr(PIIEngine, "_warn_unmapped_labels", lambda self: seen.append(self))
    engine = PIIEngine(
        PIIConfig.model_validate(
            {
                "preset": None,
                "detectors": {"presidio": {"languages": ["en"], "nlp_engine": "blank"}},
            }
        )
    )
    await engine.initialize()
    assert seen == [engine]
