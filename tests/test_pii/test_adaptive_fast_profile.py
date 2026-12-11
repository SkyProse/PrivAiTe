import pytest
import yaml

from privaite.config.loader import load_config
from privaite.config.schema import PIIConfig
from privaite.pii.engine import PIIEngine, PIIProcessingError
from privaite.pii.entity import PIIEntity
from privaite.pii.signatures import SignatureStore


def _config(tmp_path, **adaptive):
    key = tmp_path / "key"
    key.write_bytes(b"k" * 32)
    return {
        "preset": "minilm",
        "detectors": {"presidio": {"languages": ["en"], "nlp_engine": "blank"}},
        "adaptive": {
            "enabled": True,
            "pre_scan": False,
            "foreground_profile": "fast",
            "database": str(tmp_path / "signatures.db"),
            "key_file": str(key),
            **adaptive,
        },
    }


@pytest.mark.parametrize("overrides", [{"pre_scan": True}, {"enabled": False}])
def test_fast_requires_explicit_no_pre_scan_adaptive(tmp_path, overrides):
    with pytest.raises(ValueError, match="fast foreground"):
        PIIConfig.model_validate(_config(tmp_path, **overrides))


@pytest.mark.parametrize("disabled", ["StructuredSecretRecognizer", "ContextualNameRecognizer"])
def test_fast_requires_secret_and_name_rules(tmp_path, disabled):
    raw = _config(tmp_path)
    raw["detectors"]["presidio"]["disabled_recognizers"] = [disabled]
    with pytest.raises(ValueError, match="fast foreground"):
        PIIConfig.model_validate(raw)


def test_compose_foreground_override(tmp_path, monkeypatch):
    raw = _config(tmp_path, foreground_profile="standard")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"pii": raw}), encoding="utf-8")
    monkeypatch.setenv("PRIVAITE_ADAPTIVE_FOREGROUND_PROFILE", "fast")
    assert load_config(path).pii.adaptive.foreground_profile == "fast"


def test_default_foreground_profile_is_unchanged():
    assert PIIConfig().adaptive.foreground_profile == "standard"


@pytest.mark.parametrize("profile,masks_date", [("fast", False), ("standard", True)])
async def test_adaptive_date_signatures_and_overlapping_secrets(tmp_path, profile, masks_date):
    raw = _config(tmp_path, foreground_profile=profile, learning=False, database_read_only=True)
    config = PIIConfig.model_validate(raw)
    date = "14 December"
    text = f"Plan for {date}."
    offset = text.index(date)
    date_span = PIIEntity("DATE_TIME", date, offset, offset + len(date), 0.99, "fixture")
    with SignatureStore(config.adaptive.database, b"k" * 32) as writer:
        writer.learn(text, [date_span])
        engine = PIIEngine(config)
        await engine.initialize()
        try:
            masked, _ = await engine.scrub_document(text)
            assert (date not in masked) is masks_date
            secret = "December"
            start = text.index(secret)
            writer.learn(
                text, [PIIEntity("SECRET", secret, start, start + len(secret), 0.99, "fixture")]
            )
            if not masks_date:
                masked, mapping = await engine.scrub_document(text)
                assert masked == "Plan for 14 <SECRET_1>."
                assert engine.restore_document(masked, mapping) == text
        finally:
            await engine.shutdown()


async def test_fast_engine_scrubs_without_nlp_and_learns_other_pii(tmp_path, monkeypatch):
    from privaite.pii import detector_minilm, detector_presidio

    value = "Sampleword Testword"

    class Model:
        name = "minilm"

        def __init__(self, config):
            pass

        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def detect(self, text, language="en"):
            if value in text:
                start = text.index(value)
                return [PIIEntity("LOCATION", value, start, start + len(value), 0.99, self.name)]
            return []

    async def forbidden(*args, **kwargs):
        pytest.fail("Full NLP detector must not initialize in fast foreground")

    monkeypatch.setattr(detector_minilm, "MiniLMDetector", Model)
    monkeypatch.setattr(detector_presidio.PresidioDetector, "initialize", forbidden)
    raw = _config(tmp_path)
    dictionary = tmp_path / "names.tsv"
    dictionary.write_text("PERSON\tDictionary\nPERSON\tSample\n", encoding="utf-8")
    raw["detectors"]["dictionary"] = {"enabled": True, "path": str(dictionary)}
    engine = PIIEngine(PIIConfig.model_validate(raw))
    await engine.initialize()
    try:
        assert engine.adaptive_stats()["foreground_profile"] == "fast"
        assert all(d.name != "minilm" for d in engine.detectors)
        fixtures = {
            "SECRET": "lin_api_" + "Ab12" * 10,
            "PERSON": "Example Sample",
            "EMAIL_ADDRESS": "example" + "@example.com",
            "IP_ADDRESS": "203.0.113.7",
            "IBAN_CODE": "GB82WEST" + "12345698765432",
            "CREDIT_CARD": "4111" * 1 + "1111" * 3,
            "PHONE_NUMBER": "+1 202 555 0100",
        }
        text = (
            f"Name: {fixtures['PERSON']}; "
            + "; ".join(v for k, v in fixtures.items() if k != "PERSON")
            + f"; {value}"
        )
        masked, mapping = await engine.scrub_document(text)
        assert not [kind for kind, value in fixtures.items() if value in masked]
        assert value in masked
        assert engine.restore_document(masked, mapping) == text
        masked, mapping = await engine.scrub_document("Dictionary Sample; test input")
        assert "Dictionary Sample" not in masked
        assert engine.restore_document(masked, mapping) == "Dictionary Sample; test input"
        await engine._learner.drain()
        masked, mapping = await engine.scrub_document(text)
        assert value not in masked
        engine.config.adaptive.foreground_profile = "standard"
        with pytest.raises(PIIProcessingError):
            await engine.scrub_document(text)
        engine.config.adaptive.foreground_profile = "fast"

        async def fail(*args, **kwargs):
            raise RuntimeError("synthetic failure")

        monkeypatch.setattr(
            next(d for d in engine.detectors if d.name == "presidio"), "detect", fail
        )
        with pytest.raises(PIIProcessingError):
            await engine.scrub_document("different synthetic input")
    finally:
        await engine.shutdown()
