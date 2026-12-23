"""IMEI and ICCID under their own types.

An IMEI that starts with 35 passes Presidio's card pattern and its checksum, so
it was reported as CREDIT_CARD: masked for good under the shipped configs, and
a rejected request with block_entities: ["CREDIT_CARD"].

The numbers are invented: a check digit is added to a made-up body.
"""

from __future__ import annotations

import pytest

from privaite.config.schema import CustomPatternConfig, PIIConfig, PresidioDetectorConfig
from privaite.pii.detector_fast_rules import FastRulesDetector
from privaite.pii.detector_presidio import PresidioDetector, builtin_recognizer_entity_types
from privaite.pii.engine import PIIBlockedError, PIIEngine
from privaite.pii.recognizer_device_id import DeviceIdentifierRecognizer, _luhn, is_iccid, is_imei


def _checked(body: str) -> str:
    return next(body + str(d) for d in range(10) if _luhn(body + str(d)))


IMEI = _checked("35209900000001")
IMEI_CHINA = _checked("86209900000001")
AMEX = _checked("37000000000001")
ICCID = _checked("893407690000000001")
ICCID_20 = _checked("8934076900000000012")


def _found(text: str) -> list[tuple[str, str]]:
    results = DeviceIdentifierRecognizer().analyze(text, ["IMEI", "ICCID"], None)
    return [(r.entity_type, text[r.start : r.end]) for r in results]


@pytest.mark.parametrize("prefix", ["01", "35", "86", "91", "98", "99"])
def test_an_imei_is_found_without_a_cue(prefix):
    imei = _checked(prefix + "209900000001")
    assert _found(f"Unit {imei} is offline.") == [("IMEI", imei)]


@pytest.mark.parametrize(
    "text",
    [
        "log_{}.txt",
        '{{"id": {}}}',
        "https://example.com/device/{}/state",
        "IMEI{}",
        "{}",
    ],
)
def test_an_imei_is_found_inside_code_and_paths(text):
    assert _found(text.format(IMEI)) == [("IMEI", IMEI)]


@pytest.mark.parametrize("sizes", [(2, 6, 6, 1), (6, 2, 6, 1), (4, 4, 4, 3)])
@pytest.mark.parametrize("separator", ["-", " "])
def test_printed_forms_of_an_imei(sizes, separator):
    parts, rest = [], IMEI
    for size in sizes:
        parts.append(rest[:size])
        rest = rest[size:]
    printed = separator.join(parts)
    assert _found(f"Label: {printed}") == [("IMEI", printed)]


@pytest.mark.parametrize(
    "text",
    [
        "IMEI: {}",
        "imei={}",
        '"imei": "{}"',
        "IMEI1 {}",
        "IMEI 2: {}",
        "IMEI\n{}",
        "IMEISV: {}",
        "IMEI number: {}",
        "deviceImei={}",
        "| IMEI | {} |",
        "<imei>{}</imei>",
        r"{{\"imei\": \"{}\"}}",
    ],
)
@pytest.mark.parametrize(
    "value", ["352099000000019", "35209900000001", "3520990000000199"], ids=["15", "14", "16"]
)
def test_behind_its_name_an_imei_needs_no_checksum(text, value):
    assert ("IMEI", value) in _found(text.format(value))


@pytest.mark.parametrize(
    "lang, word",
    [
        ("en", "is"),
        ("fr", "est"),
        ("de", "lautet"),
        ("es", "es"),
        ("it", "è"),
        ("pt", "é"),
        ("nl", "is"),
    ],
)
def test_is_follows_the_language(lang, word):
    text = f"IMEI {word} 35209900000001"
    recognizer = DeviceIdentifierRecognizer(supported_language=lang)
    assert [r.entity_type for r in recognizer.analyze(text, ["IMEI"], None)] == ["IMEI"]


def test_one_name_announces_a_whole_list_or_column():
    values = ["35209900000001", "35209900000002", "35209900000003"]
    for text in ("IMEIs: {}, {}; {}", "IMEI\n{}\n{}\n{}\n"):
        assert _found(text.format(*values)) == [("IMEI", v) for v in values]


def test_a_timestamp_after_an_imei_is_not_a_second_one():
    assert _found(f"IMEI {IMEI} 20250101120000") == [("IMEI", IMEI)]


@pytest.mark.parametrize("value", [ICCID, ICCID_20])
def test_an_iccid_is_found_without_a_cue(value):
    assert _found(f"The card {value} has no data.") == [("ICCID", value)]


def test_a_printed_iccid_and_a_trailing_filler():
    printed = " ".join(ICCID[i : i + 4] for i in range(0, 19, 4))
    assert _found(f"SIM {printed}") == [("ICCID", printed)]
    assert _found("ICCID: 8934076900000000000F") == [("ICCID", "8934076900000000000")]
    for cue in ("SIM", "SIM card:", "sim_card=", '"sim":', "simIccid "):
        assert _found(f"{cue} 8934076900000000000") == [("ICCID", "8934076900000000000")]


@pytest.mark.parametrize(
    "text",
    [
        AMEX,  # a real card length and prefix
        IMEI[:-1] + str((int(IMEI[-1]) + 1) % 10),  # wrong check digit, no cue
        "7" + IMEI,  # part of a longer number
        IMEI + "7",
        "a" + IMEI + "b",  # part of a token
        "0." + IMEI,  # a decimal fraction
        "1734912000000",  # epoch, milliseconds
        "1734912000000000000",  # epoch, nanoseconds
        "the SIM card is new",
        "IMEI: unknown",
        "Sim 8934076900000000000 vezes",  # Portuguese "yes"
    ],
)
def test_other_numbers_are_left_alone(text):
    assert _found(text) == []


def test_only_ascii_digits_count():
    assert not is_imei("٣٥٢٠٩٩٠٠٠٠٠٠٠١٥")
    assert not is_iccid("")
    assert is_imei(IMEI) and is_iccid(ICCID)


@pytest.fixture(params=[PresidioDetector, FastRulesDetector], ids=["presidio", "fast"])
def detector_class(request):
    return request.param


async def _types(detector, text: str) -> set[str]:
    return {e.entity_type for e in await detector.detect(text, "en")}


def _config(**overrides) -> PresidioDetectorConfig:
    return PresidioDetectorConfig(
        **{
            "enabled": True,
            "languages": ["en"],
            "nlp_engine": "blank",
            "entities": ["CREDIT_CARD"],
            **overrides,
        }
    )


async def test_an_imei_is_not_a_card(detector_class):
    detector = detector_class(_config())
    await detector.initialize()
    assert await _types(detector, f"Tracker {IMEI} is offline.") == {"IMEI"}
    assert await _types(detector, f"Tracker {IMEI_CHINA} is offline.") == {"IMEI"}
    assert await _types(detector, f"Paid with {AMEX}.") == {"CREDIT_CARD"}
    # Cards that start with 35 are JCB and have 16 digits.
    jcb = _checked("352800000000000")
    assert await _types(detector, f"Paid with {jcb}.") == {"CREDIT_CARD"}


@pytest.mark.parametrize("prefix", ["30", "33", "44", "49", "50", "54"])
async def test_a_rarer_prefix_counts_behind_the_word_imei(detector_class, prefix):
    detector = detector_class(_config())
    await detector.initialize()
    imei = _checked(prefix + "209900000001")
    assert await _types(detector, f"IMEI: {imei}") == {"IMEI"}
    # A 15-digit number that starts with 30 may be a card.
    if prefix == "30":
        assert await _types(detector, f"Paid with {imei}") == {"CREDIT_CARD"}


async def test_the_word_imei_does_not_hide_a_real_card(detector_class):
    detector = detector_class(_config())
    await detector.initialize()
    for card in (AMEX, _checked("411111111111111")):
        assert "CREDIT_CARD" in await _types(detector, f"IMEI: {card}")


async def test_an_operators_card_pattern_keeps_its_type(detector_class):
    pattern = CustomPatternConfig(pattern=r"\b\d{13,19}\b", entity_type="CREDIT_CARD", score=1.0)
    detector = detector_class(_config(), custom_patterns=[pattern])
    await detector.initialize()
    assert "CREDIT_CARD" in await _types(detector, f"Tracker {IMEI} is offline.")


async def test_switched_off_an_imei_stays_masked_as_before(detector_class):
    detector = detector_class(_config(disabled_recognizers=["DeviceIdentifierRecognizer"]))
    await detector.initialize()
    assert await _types(detector, f"Tracker {IMEI} is offline.") == {"CREDIT_CARD"}
    assert await _types(detector, f"Tracker {IMEI_CHINA} is offline.") == set()


def _engine(**pii) -> PIIEngine:
    return PIIEngine(
        PIIConfig.model_validate(
            {
                "preset": None,
                "detectors": {"presidio": {"languages": ["en"], "nlp_engine": "blank"}},
                **pii,
            }
        )
    )


async def test_blocking_cards_does_not_reject_an_imei():
    engine = _engine(block_entities=["CREDIT_CARD"])
    await engine.initialize()
    masked, _ = await engine.scrub_document(f"Tracker {IMEI} is offline.")
    assert masked == "Tracker <IMEI_1> is offline."
    with pytest.raises(PIIBlockedError):
        await engine.scrub_document(f"Paid with {AMEX}.")


async def test_an_imei_can_be_blocked_by_its_own_name():
    assert {"IMEI", "ICCID"} <= builtin_recognizer_entity_types()
    engine = _engine(block_entities=["IMEI"])
    await engine.initialize()
    with pytest.raises(PIIBlockedError):
        await engine.scrub_document(f"Tracker {IMEI} is offline.")


async def test_masking_cards_for_good_keeps_an_imei_reversible():
    """The shipped configs mask CREDIT_CARD, which cannot be undone."""
    engine = _engine(
        anonymization={
            "method": "placeholder",
            "entity_overrides": {"CREDIT_CARD": {"method": "mask"}},
        }
    )
    await engine.initialize()
    masked, mapping = await engine.scrub_document(f"Tracker {IMEI} is offline.")
    assert masked == "Tracker <IMEI_1> is offline."
    assert mapping.get_original("<IMEI_1>") == IMEI
