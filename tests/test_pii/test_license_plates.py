"""Licence plates: reported behind a word that names one, and in one shape that
is distinctive by itself. All values are invented."""

from __future__ import annotations

import time

import pytest

from privaite.config.schema import PresidioDetectorConfig
from privaite.pii.detector_fast_rules import FastRulesDetector
from privaite.pii.detector_presidio import PresidioDetector
from privaite.pii.recognizer_license_plate import LICENSE_PLATE_PATTERNS, LicensePlateRecognizer
from privaite.pii.recognizer_vocab import SUPPORTED_LANGUAGES


def _found(text: str, lang: str = "en") -> list[str]:
    results = LicensePlateRecognizer(supported_language=lang).analyze(text, ["LICENSE_PLATE"], None)
    return [text[r.start : r.end] for r in results]


@pytest.mark.parametrize(
    "plate",
    [
        "AB12 CDE",
        "B-XY 4821",
        "MÜ-XY 123",
        "1234 BCD",
        "WX 8127K",
        "ABC-123-D",
        "34 ABC 567",
        "KL 07 CD 1234",
        "KL07CD1234",
        "12-AB-34",
        "ab12cde",
        "ab12 cde",
        "KA-01-HH-12-34",
        "AB12  CDE",
        "AB12\tCDE",
        "AB12/CDE",
        "AB12.CDE",
        "AB12_CDE",
        "AB12–CDE",
        "AB12\u2011CDE",
        "BBCL-23",
        "WOBXY123",
        "LDSAB1234",
        "HELLO1",
        "AB12 — CDE",
        "AB12   CDE",
    ],
)
def test_national_formats_behind_a_cue(plate):
    assert _found(f"The license plate is {plate}.") == [plate]


@pytest.mark.parametrize(
    "lang, text",
    [
        ("en", "Licence plate: AB12 CDE"),
        ("en", "number plate AB12 CDE"),
        ("en", "Plate no. AB12 CDE"),
        ("en", "vehicle registration number AB12 CDE"),
        ("en", "truck reg AB12 CDE"),
        ("fr", "plaque d'immatriculation AB12 CDE"),
        ("fr", "véhicule immatriculé AB12 CDE"),
        ("fr", "Immatriculation : AB12 CDE"),
        ("de", "Kennzeichen: AB12 CDE"),
        ("de", "Das Kfz-Kennzeichen lautet AB12 CDE"),
        ("es", "camión con placa AB12 CDE"),
        ("es", "Matrícula: AB12 CDE"),
        ("es", "el número de placa es AB12 CDE"),
        ("it", "targa AB12 CDE"),
        ("pt", "caminhão placa AB12 CDE"),
        ("pt", "Placa: AB12 CDE"),
        ("nl", "kenteken AB12 CDE"),
        ("nl", "nummerplaat AB12 CDE"),
        ("it", "veicolo targato AB12 CDE"),
        ("en", "| License plate | AB12 CDE |"),
        ("en", "license plate “AB12 CDE”"),
        ("en", "license plate:\nAB12 CDE"),
    ],
)
def test_each_language_has_its_cue(lang, text):
    assert _found(text, lang) == ["AB12 CDE"]


def test_german_has_one_word_for_a_plate_and_for_plates():
    text = "Kennzeichen B-XY 4821, M-AB 123E und WOB-X 7"
    assert _found(text, "de") == ["B-XY 4821", "M-AB 123E", "WOB-X 7"]
    text = "Kennzeichen: WOBXY123, LDSAB1234; BA1234 und M-AB 12"
    assert _found(text, "de") == ["WOBXY123", "LDSAB1234", "BA1234", "M-AB 12"]
    text = "Nummernschilder: AB12 CDE, CD34 EFG"
    assert _found(text, "de") == ["AB12 CDE", "CD34 EFG"]
    for other in ("EURO6", "FMB920", "IP67", "GPS 5G"):
        assert _found(f"Kennzeichen B-XY 4821, {other}", "de") == ["B-XY 4821"]
    text = "Kennzeichen B-XY 4821, EURO 6, MAN TGX 18 und GPS 5G"
    assert _found(text, "de") == ["B-XY 4821"]


def test_every_configurable_language_is_covered():
    assert LICENSE_PLATE_PATTERNS.languages == SUPPORTED_LANGUAGES


@pytest.mark.parametrize(
    "text",
    [
        '{"license_plate": "AB12CDE"}',
        "licensePlate=AB12CDE",
        "plate_number: 'AB12CDE'",
        '"plateNumber":"AB12CDE"',
        '"vehiclePlateNumber":"AB12CDE"',
        "license-plate: AB12CDE",
        "<license_plate>AB12CDE</license_plate>",
        r"{\"license_plate\": \"AB12CDE\"}",
    ],
)
@pytest.mark.parametrize("lang", ["en", "fr", "nl"])
def test_field_names_work_in_every_language(lang, text):
    assert _found(text, lang) == ["AB12CDE"]


@pytest.mark.parametrize("lang", sorted(SUPPORTED_LANGUAGES))
def test_the_french_shape_needs_no_cue(lang):
    assert _found("The van AB-123-CD is parked.", lang) == ["AB-123-CD"]


def test_words_after_a_plate_do_not_hide_it():
    assert _found("license plate AB12 CDE IMEI 352099000000015")[0].startswith("AB12 CDE")
    assert _found("license plate AB12 CDE STOPPED TODAY") == ["AB12 CDE"]
    assert _found("license plate AB12 CDE, FMB920") == ["AB12 CDE"]
    assert _found("license plate AB12 CDE. IMEI unknown") == ["AB12 CDE"]


def test_a_plate_is_never_cut_inside_a_token():
    assert _found("license plate AB-12-CDE-3456-7") == ["AB-12-CDE-3456-7"]


@pytest.mark.parametrize(
    "lang, text",
    [
        ("en", "Licence plates: AB12 CDE, CD34 EFG and B-XY 4821."),
        ("en", "Plate numbers are AB12 CDE; CD34 EFG, B-XY 4821"),
        ("fr", "véhicules immatriculés AB12 CDE, CD34 EFG et B-XY 4821"),
        ("es", "camiones con placas AB12 CDE, CD34 EFG y B-XY 4821"),
        ("it", "targhe AB12 CDE, CD34 EFG e B-XY 4821"),
        ("pt", "placas: AB12 CDE, CD34 EFG e B-XY 4821"),
        ("nl", "kentekens AB12 CDE, CD34 EFG en B-XY 4821"),
    ],
)
def test_a_plural_cue_covers_the_whole_list(lang, text):
    assert _found(text, lang) == ["AB12 CDE", "CD34 EFG", "B-XY 4821"]


@pytest.mark.parametrize(
    "lang, text",
    [
        ("en", "The license plate is missing."),
        ("en", "license plate recognition"),
        ("en", "license plate 7"),
        ("en", "Budget FY24 USD, port 47776, EURO 6, MAN TGX 18"),
        ("en", "Boil it on a hot plate 20 minutes"),
        ("en", "part US-101-CA, ticket BA-12345, ISO-9001"),
        ("en", "x-AB-123-CD-y"),
        ("fr", "immatriculation RCS 123 456 789"),
        ("en", "LICENSE PLATE LIGHT 12V"),
        ("en", "number plates 520 MM"),
        ("en", "license_plate: int64, plate_number = utf8mb4"),
        ("en", "license plate ab12 and more"),
        ("de", "Kennzeichen IP67"),
        ("en", "vehicle registration 2024 Q3"),
        ("en", "Number plates\n\nQ3 AB12"),
        ("en", 'Clean the boilerplate first. templateNo: "T1234X"'),
        ("en", 'license plate, TEMPLATE_NUMBER: "T1234X", nameplate_no: "T1234X"'),
        ("it", "Porsche 911 Targa 4 GTS"),
        ("es", "la placa ESP8266 no arranca"),
        ("es", "la matrícula 2024 está abierta"),
        ("pt", "a placa ESP8266 queimou"),
    ],
)
def test_other_text_is_left_alone(lang, text):
    assert _found(text, lang) == []


@pytest.mark.parametrize("lang", sorted(SUPPORTED_LANGUAGES))
def test_the_gates_never_hide_a_match(lang):
    """The cheap search that decides whether the cues run has to let through
    every text a cue would match, in any casing."""
    cues = {
        "en": "licence plate,number plates,registration plate,reg. plate,plate no.,truck reg,"
        "car registration mark,van\nreg. no",
        "fr": "plaque d'immatriculation,plaques minéralogiques,plaque mineralogique,immatriculée,"
        "numéro d'immatriculation",
        "de": "Kennzeichen,Kfz-Kennzeichen,Autokennzeichen,Nummernschild,Nummernschilder",
        "es": "número de placa,placas del vehículo,camión matrícula,matricula:",
        "it": "targa,targhe,numero di targa",
        "pt": "número da placa,matrícula do carro,veículo placa,placa:",
        "nl": "kenteken,kentekennummer,kentekenplaat",
    }
    for cue in f"{cues[lang]},license_plate,licencePlateNumber,plate_no,regPlate".split(","):
        for variant in (cue, cue.upper(), cue.title()):
            assert _found(f"{variant} AB12 CDE", lang) == ["AB12 CDE"], variant


def test_a_cue_stays_in_its_language():
    assert _found("targa AB12 CDE", "en") == []
    assert _found("license plate AB12 CDE", "it") == []


@pytest.mark.parametrize("detector_class", [PresidioDetector, FastRulesDetector])
async def test_both_foregrounds_use_every_configured_language(detector_class):
    detector = detector_class(
        PresidioDetectorConfig(
            enabled=True,
            languages=["en", "de"],
            nlp_engine="blank",
            entities=["CREDIT_CARD"],
        )
    )
    await detector.initialize()
    for text in ("license plate B-XY 4821", "Kennzeichen B-XY 4821"):
        found = {(e.entity_type, e.text) for e in await detector.detect(text, "en")}
        assert found == {("LICENSE_PLATE", "B-XY 4821")}


@pytest.mark.parametrize(
    "text",
    [
        "license plate " * 20_000,
        "license" + " " * 200_000 + "plate placa",
        "plate placa " + "A1 " * 80_000,
        "license plates placas: " + "A1-" * 80_000,
        "plate placa " + "9" * 200_000,
        "license plates placas: " + "AB12 CDE, " * 20_000,
        "plate placa " + "camión " * 30_000,
        "KENNZEICHENNR.A123." * 10_000,
        "PLATE_NO.A123." * 14_000,
        "license plates: AB12 CDE, license plates: " * 5_000,
    ],
    ids=["cues", "spaces", "groups", "one-value", "digits", "list", "vehicles"]
    + ["cues-in-a-token", "fields-in-a-token", "cues-in-a-list"],
)
@pytest.mark.parametrize("lang", ["en", "es", "de"])
def test_long_text_is_read_in_linear_time(lang, text):
    started = time.perf_counter()
    _found(text, lang)
    assert time.perf_counter() - started < 1
