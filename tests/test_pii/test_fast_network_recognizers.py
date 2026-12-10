"""Performance gate must never remove a valid IBAN or IP detection."""

import pytest
from presidio_analyzer import Pattern
from presidio_analyzer.predefined_recognizers import IbanRecognizer, IpRecognizer

from privaite.config.schema import PresidioDetectorConfig
from privaite.pii.detector_presidio import PresidioDetector
from privaite.pii.recognizer_fast_network import install_fast_network_gates


@pytest.mark.asyncio
async def test_candidate_free_text_does_not_run_expensive_regexps(monkeypatch):
    calls = {"iban": 0, "ip": 0}

    def counted(original, name):
        def analyze(self, *args, **kwargs):
            calls[name] += 1
            return original(self, *args, **kwargs)

        return analyze

    monkeypatch.setattr(IbanRecognizer, "analyze", counted(IbanRecognizer.analyze, "iban"))
    monkeypatch.setattr(IpRecognizer, "analyze", counted(IpRecognizer.analyze, "ip"))
    detector = PresidioDetector(
        PresidioDetectorConfig(
            languages=["en"], nlp_engine="blank", entities=["IBAN_CODE", "IP_ADDRESS"]
        )
    )
    await detector.initialize()
    await detector.detect("Review the project document. Contact: example. " * 200)
    assert calls == {"iban": 0, "ip": 0}
    result = await detector.detect("Test IP 203.0.113.7, IBAN GB82 WEST 1234 5698 7654 32")
    assert {item.entity_type for item in result} >= {"IP_ADDRESS", "IBAN_CODE"}
    assert calls == {"iban": 1, "ip": 1}


def _spans(recognizer, text):
    return [
        (result.entity_type, result.start, result.end, result.score)
        for result in recognizer.analyze(text, recognizer.supported_entities)
    ]


@pytest.mark.parametrize("flags", [24, 26])
def test_iban_parity(flags):
    # Published, synthetic IBAN example (also used by the stock library).
    value = "GB82 WEST 1234 5698 7654 32"
    variants = [
        value,
        " ".join(value[i : i + 4] for i in range(0, len(value), 4)),
        "-".join(value[i : i + 4] for i in range(0, len(value), 4)),
        value.lower(),
        value.replace("S", "\u017f"),
        value[:-1] + "X",
        "GB12",
        "integer 42 and words",
        "project \u00e9\u00e9 54",
    ]
    stock = IbanRecognizer(regex_flags=flags)
    fast = IbanRecognizer(regex_flags=flags)
    install_fast_network_gates([fast])
    for variant in variants:
        for text in (variant, f"Before: {variant}\nAfter", "word " * 100 + variant):
            assert _spans(fast, text) == _spans(stock, text)
    assert _spans(fast, value)


@pytest.mark.parametrize(
    "value",
    [
        "203.0.113.7",
        "203.0.113.7/24",
        "2001:db8::1",
        "2001:DB8:0:0:0:0:0:1",
        "[fe80::1%eth0]",
        "::ffff:192.0.2.1",
        "::",
        "2001:db8::/32",
        "256.0.0.1",
        "ordinary words",
        "version: alpha",
    ],
)
def test_ip_parity(value):
    stock, fast = IpRecognizer(), IpRecognizer()
    install_fast_network_gates([fast])
    for text in (value, f"ip: {value} end", "word " * 100 + value):
        assert _spans(fast, text) == _spans(stock, text)


def test_unrecognized_patterns_and_runtime_changes_fall_back(monkeypatch):
    custom = IpRecognizer(patterns=[Pattern("custom", "marker", 1.0)])
    stock = IpRecognizer()
    calls = []

    def analyze(text, *args, **kwargs):
        calls.append(text)
        return []

    for recognizer in (custom, stock):
        monkeypatch.setattr(recognizer, "analyze", analyze)
        install_fast_network_gates([recognizer])
    stock.patterns = [Pattern("other", "marker", 1.0)]
    for recognizer in (custom, stock):
        recognizer.analyze("marker", ["IP_ADDRESS"])
    assert len(calls) == 2


def test_iban_validator_only_receives_bounded_candidate_windows(monkeypatch):
    stock = IbanRecognizer(regex_flags=26)
    fast = IbanRecognizer(regex_flags=26)
    original = fast.analyze
    sizes = []

    def counted(text, *args, **kwargs):
        sizes.append(len(text))
        return original(text, *args, **kwargs)

    monkeypatch.setattr(fast, "analyze", counted)
    install_fast_network_gates([fast])
    # Candidate-like fragments inside opaque tokens must not cause a full
    # document scan. Include two valid IBANs and an invalid nearby candidate.
    value = "GB82 WEST 1234 5698 7654 32"
    text = ("syntheticAB12a1b2c3d4 " * 3000) + value + ", GB12abcdef1234; " + value
    assert _spans(fast, text) == _spans(stock, text)
    assert sizes and max(sizes) <= 45


def test_invalid_iban_candidate_is_never_logged(caplog):
    # Unicode letters accepted by the upstream case-insensitive regex can
    # fail its integer conversion. That dependency logs the raw candidate.
    recognizer = IbanRecognizer(regex_flags=26)
    install_fast_network_gates([recognizer])
    marker = "GB12" + "\u212a" * 12
    assert not _spans(recognizer, marker)
    assert marker not in caplog.text
    assert "Failed to validate text" not in caplog.text
