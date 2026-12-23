"""IMEI and ICCID: the identifiers of a mobile device and of a SIM card.

Without a rule of their own they come out under a wrong type: Presidio's card
pattern accepts 15 digits that start with 3 and pass the Luhn check, which fits
every IMEI that starts with 35, so those were reported as ``CREDIT_CARD``. The
mask was right and the type was not, and the type decides what happens next:
``block_entities: ["CREDIT_CARD"]`` rejected requests that named a phone or a
GPS tracker.
"""

from __future__ import annotations

import re

from presidio_analyzer import EntityRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpArtifacts

from privaite.pii.recognizer_vocab import IS_WORDS, LanguagePatterns

NAME = "DeviceIdentifierRecognizer"

# The first two digits of an IMEI name the body that allocated it. These are the
# common ones that no payment card of 15 digits starts with: that length is
# American Express (34, 37), UATP (1), possibly Diners Club (30), and the retired
# JCB (1800, 2131) and enRoute (2014, 2149); a JCB card that starts with 35 has
# 16 digits or more. Other IMEI prefixes, such as the 30 of satellite modems, are
# reported only behind the word IMEI.
_IMEI_PREFIXES = ("01", "35", "86", "91", "98", "99")
_CARD_PREFIXES = ("1", "2", "34", "37")

# Not a part of a longer number, a word or a decimal fraction. An underscore
# does not count as a letter here, so `log_<imei>.txt` is still read.
_START = r"(?<![^\W_])(?<!\d\.)"
_END = r"(?![^\W_])(?!\.\d)"

# Printed forms: AA-BBBBBB-CCCCCC-D, AAAAAA-BB-CCCCCC-D from before 2004, and
# groups of four.
_IMEI_SHAPES = (
    r"\d{15}|\d{2}[- ]\d{6}[- ]\d{6}[- ]\d|\d{6}[- ]\d{2}[- ]\d{6}[- ]\d"
    r"|\d{4}(?:[- ]\d{4}){2}[- ]\d{3}"
)
_ICCID_SHAPES = r"89\d{17,18}|89\d{2}(?:[- ]\d{4}){3}[- ]\d{3,4}"

_IMEI = re.compile(rf"{_START}(?:{_IMEI_SHAPES}){_END}")
_ICCID = re.compile(rf"{_START}(?:{_ICCID_SHAPES}){_END}")

# Behind its own name the number needs no checksum: 14 digits is an IMEI without
# its check digit, 16 is an IMEISV, and a SIM may print a trailing filler F.
# Phones list "IMEI1" and "IMEI 2". IMEI and ICCID are the same in every
# language, and "number" after them cannot match anything without the acronym
# and a number of that length, so only "is" follows the language. "sim" alone
# is Portuguese for "yes": it counts in capitals, with "card" or as a field name.
_IMEI_NAME = r"(?:(?<![^\W_])(?i:imei)|(?<=[a-z])I(?:mei|MEI))(?i:sv|s)?"
_SIM_NAME = (
    r"(?:(?<![^\W_])(?i:iccid|sim[ _-]?card)|(?<=[a-z])I(?:ccid|CCID)|(?<![^\W_])SIM"
    r"|(?<![^\W_])sim(?=[\\\"'\]]*\s*[:=]))s?"
)
_FILLER = r"(?:[ _-]?[12](?!\d))?(?:[ _-]?(?i:numbers?|num|no\.?|nr\.?|code|n[º°]))?"
_GAP_CHAR = r"[^\S\n]|[\"'`“”„«»:=#(\[|>*\\]"
_GAP = rf"(?:{_GAP_CHAR}){{0,8}}(?:\n(?:{_GAP_CHAR}){{0,8}})?"
# In a list or a column one name announces all the numbers under it.
_NEXT = r"[\s,;|\"']{1,8}"
_IMEI_VALUE = rf"(?P<value>{_IMEI_SHAPES}|\d{{14}}|\d{{16}}){_END}"
_ICCID_VALUE = rf"(?P<value>{_ICCID_SHAPES}|89\d{{16}})[Ff]?{_END}"
_CUED = tuple(
    (
        LanguagePatterns(
            {
                lang: [rf"{name}{_FILLER}{_GAP}(?:(?i:{words}){_GAP})?{value}"]
                for lang, words in IS_WORDS.items()
            }
        ),
        re.compile(rf"{_NEXT}{value}"),
        entity_type,
    )
    for name, value, entity_type in (
        (_IMEI_NAME, _IMEI_VALUE, "IMEI"),
        (_SIM_NAME, _ICCID_VALUE, "ICCID"),
    )
)

# Every pattern above needs at least 14 digits with single separators. Looking
# for that first keeps the rules free on text without such a number.
_CANDIDATE = re.compile(r"\d(?:[- ]?\d){13}")


def _size(value: str) -> int:
    return sum(c.isdigit() for c in value)


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def is_imei(value: str) -> bool:
    """Whether ``value`` can only be an IMEI: 15 digits, a prefix that no
    payment card of that length uses, and a valid check digit."""
    digits = re.sub(r"[- ]", "", value)
    return (
        len(digits) == 15
        and digits.isascii()
        and digits.isdigit()
        and digits.startswith(_IMEI_PREFIXES)
        and _luhn(digits)
    )


def is_iccid(value: str) -> bool:
    """Whether ``value`` is a SIM card number: 19 or 20 digits that start with
    89 (telecom) and end with a valid check digit."""
    digits = re.sub(r"[- ]", "", value)
    return (
        len(digits) in (19, 20)
        and digits.isascii()
        and digits.isdigit()
        and digits.startswith("89")
        and _luhn(digits)
    )


def is_card_like(value: str) -> bool:
    """Whether ``value`` could be a payment card although the text calls it an
    IMEI: the length of a card, or 15 digits that start like the cards above."""
    digits = re.sub(r"[- ]", "", value)
    return len(digits) != 15 or digits.startswith(_CARD_PREFIXES)


def is_distinctive_device_id(entity_type: str, value: str) -> bool:
    """Whether ``value`` would be reported anywhere, without its name next to it."""
    return is_imei(value) if entity_type == "IMEI" else is_iccid(value)


class DeviceIdentifierRecognizer(EntityRecognizer):
    def __init__(self, supported_language: str = "en") -> None:
        super().__init__(
            supported_entities=["IMEI", "ICCID"],
            supported_language=supported_language,
            name=NAME,
        )
        self._cued = [
            (pattern, following, entity_type)
            for patterns, following, entity_type in _CUED
            for pattern in patterns.for_language(supported_language)
        ]

    def load(self) -> None:
        pass

    def analyze(
        self, text: str, entities: list[str], nlp_artifacts: NlpArtifacts | None = None
    ) -> list[RecognizerResult]:
        if not _CANDIDATE.search(text):
            return []
        spans = {
            (*match.span(), entity_type)
            for pattern, check, entity_type in (
                (_IMEI, is_imei, "IMEI"),
                (_ICCID, is_iccid, "ICCID"),
            )
            for match in pattern.finditer(text)
            if check(match.group())
        }
        for pattern, following, entity_type in self._cued:
            for first in pattern.finditer(text):
                match: re.Match[str] | None = first
                size = _size(first["value"])
                # A log puts a timestamp of 14 digits after the IMEI, so the next
                # number has to be as long as the first, or a full IMEI.
                while match and _size(match["value"]) in (size, 15):
                    spans.add((*match.span("value"), entity_type))
                    match = following.match(text, match.end())
        # The checksum or the name of the field settles the type, so the score
        # is the one of a checksum-valid card: a model that only sees "some
        # number" must not win the overlap and rename it.
        return [
            RecognizerResult(entity_type=entity_type, start=start, end=end, score=1.0)
            for start, end, entity_type in sorted(spans)
        ]
