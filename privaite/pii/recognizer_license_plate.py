"""Vehicle licence plates, behind a cue that names one.

A plate has no checksum, and most national formats read like a product code or
a unit ("FY24 USD" has the letters and digits of a British plate), so the value
alone is not enough. A plate is reported when the text calls it a plate, and in
one shape that is distinctive by itself: the French AB-123-CD.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from presidio_analyzer import EntityRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpArtifacts

from privaite.pii.recognizer_vocab import IS_WORDS, LanguagePatterns

NAME = "LicensePlateRecognizer"

_START = r"(?<![^\W_])"
_END = r"(?![^\W_])"

# What else follows the same cues: company registers and tax numbers
# ("immatriculation RCS 123 456"), quarters ("vehicle registrations 2024 Q3"),
# sizes ("number plates 520 MM"), protection classes ("Kennzeichen IP67") and
# types in code ("plate_number: int64").
_NOT_A_PLATE = (
    r"(?!(?:RCS|RCCM|SIREN|SIRET|TVA|VAT|HRA|HRB)\b"
    r"|(?:19|20)\d\d[ ]?Q[1-4]\b|Q[1-4][ ]?(?:19|20)\d\d\b"
    r"|\d{1,4}[ ]?[CM]M\b(?![ -]?\d)|IP\d\dK?\b|(?:u?int|float|utf)\d)"
)

# Up to five groups of capitals and digits: "AB12 CDE", "B-XY 4821",
# "KA-01-HH-12-34". A group of five letters or more with no digit is a word of a
# heading ("LICENSE PLATE LIGHT 12V"). A dot, a slash or an underscore separates
# only without a space, or a sentence would go on into the next one.
_SPACE = r"[^\S\n]"
_DASH = r"[-‐‑–—·]"
_SEPARATOR = rf"(?:{_SPACE}{{1,3}}|{_SPACE}?{_DASH}{_SPACE}?|[./_])"
_GROUP = rf"(?![A-ZÄÖÜ]{{5,}}{_END})[A-ZÄÖÜ0-9]{{1,10}}{_END}"
# Lower case only in one group with both letters and digits, or in the British
# form: the words after a plate would read as a part of it.
_LOWER = (
    r"(?=[a-z]*\d)(?=\d*[a-z])[a-z0-9]{5,10}"
    r"|[a-z]{2}\d{2}[ -](?!(?:and|are|but|for|has|not|the|was)\b)[a-z]{3}"
)
_VALUE = rf"{_NOT_A_PLATE}(?P<plate>{_GROUP}(?:{_SEPARATOR}{_GROUP}){{0,4}}|(?:{_LOWER}){_END})"

_GROUP_END = re.compile(r"[^\W_](?=[\W_]|$)")
# The rest of a token that the length limit would cut in two.
_TOKEN_REST = re.compile(rf"(?:(?:{_DASH}|[./_])[A-ZÄÖÜ0-9]{{1,10}}{_END})+")

# Between the cue and the value: spaces, quotes, a field or table separator, an
# escaped quote. At most one line break, a blank line ends the cue.
_GAP_CHAR = r"[^\S\n]|[\"'`“”„«»:=#(\[|>*\\]"
_GAP = rf"(?:{_GAP_CHAR}){{0,8}}(?:\n(?:{_GAP_CHAR}){{0,8}})?"


class _Cue(NamedTuple):
    names: str
    # Words that may stand between the cue and the value.
    filler: str
    # The cue announces several plates, so the ones after the first count too.
    plural: str
    joiner: str
    # A cue that is the same word for one plate and for several, and what the
    # plates after the first have to look like behind it.
    unclear: str = ""
    item: str = ""


_VEHICLE_ES = (
    r"(?:veh[íi]culos?|cami[óo]n(?:es)?|camionetas?|coches?|carros?|autos?|motos?"
    r"|furgonetas?|remolques?)"
)
_VEHICLE_PT = r"(?:ve[íi]culos?|caminh(?:[ãa]o|[õo]es)|carros?|carretas?|motos?)"

# Spanish and Portuguese "placa" is also a circuit board and "matrícula" a
# university enrolment, so there the cue needs a vehicle, "número de" or a field
# separator next to it. Italian "Targa" is a car model too ("911 Targa 4 GTS");
# Italian plates start with a letter.
_CUES = {
    "en": _Cue(
        r"(?:licen[cs]e|number|registration|reg\.?|vehicle)[\s-]+plates?(?:\s+(?:numbers?|no\.?))?"
        r"|plates?\s+(?:numbers?|no\.?)"
        r"|(?:vehicle|car|truck|van|trailer)\s+reg(?:istration)?\.?(?:\s+(?:number|no\.?|mark))?",
        IS_WORDS["en"],
        r"plates|numbers",
        r"and|or",
    ),
    "fr": _Cue(
        r"plaques?\s+(?:d['’]\s?immatriculation|min[ée]ralogiques?)"
        r"|(?:num[ée]ros?\s+d['’]\s?)?immatriculations?|immatricul[ée]e?s?",
        IS_WORDS["fr"] + r"|n°",
        r"plaques|num[ée]ros|immatriculations|immatricul[ée]e?s",
        r"et|ou",
    ),
    "de": _Cue(
        r"(?:kfz-?|auto)?kennzeichen|nummernschild(?:er)?",
        IS_WORDS["de"] + r"|nr\.?",
        r"schilder",
        r"und|oder",
        r"kennzeichen",
        # District, letters, number: not "Kennzeichen B-XY 4821, EURO 6".
        # Written as one word it needs four letters or four digits, or the EURO6
        # and the FMB920 of a fleet list would be plates.
        r"(?=(?:[A-ZÄÖÜ]{1,3}[- ][A-ZÄÖÜ]{1,2}[- ]?\d{1,4}"
        r"|(?!EURO)[A-ZÄÖÜ]{4,5}\d{1,4}|[A-ZÄÖÜ]{2,3}\d{4})[EH]?(?![^\W_]))",
    ),
    "es": _Cue(
        r"n[úu]meros?\s+de\s+(?:placas?|matr[íi]culas?)"
        r"|(?:placas?|matr[íi]culas?)\s+(?:del?\s+)?(?:veh[íi]culo|vehicular(?:es)?)"
        rf"|{_VEHICLE_ES},?\s+(?:con\s+|de\s+)?(?:placas?|matr[íi]culas?)"
        r"|(?:placas?|matr[íi]culas?)(?=[\"'\\*]*\s*[:=#|])",
        IS_WORDS["es"] + r"|n[úu]meros?|n[º°.]",
        r"placas|matr[íi]culas|n[úu]meros",
        r"y|e|o",
    ),
    "it": _Cue(
        r"(?:(?:numero\s+di\s+)?targ(?:a|he)|targat[oaie])(?!\s+\d)",
        IS_WORDS["it"],
        r"targhe|targat[ie]",
        r"ed?|o",
    ),
    "pt": _Cue(
        r"n[úu]meros?\s+d[ae]s?\s+(?:placas?|matr[íi]culas?)"
        rf"|(?:placas?|matr[íi]culas?)\s+d[eo]s?\s+{_VEHICLE_PT}"
        rf"|{_VEHICLE_PT},?\s+(?:com\s+|de\s+)?(?:placas?|matr[íi]culas?)"
        r"|(?:placas?|matr[íi]culas?)(?=[\"'\\*]*\s*[:=#|])",
        IS_WORDS["pt"] + r"|n[º°.]",
        r"placas|matr[íi]culas|n[úu]meros",
        r"e|ou",
    ),
    "nl": _Cue(
        r"kenteken(?:s|nummers?|plaat|platen)?|nummerpla(?:at|ten)",
        IS_WORDS["nl"],
        r"kentekens|nummers|platen",
        r"en|of",
    ),
}

LICENSE_PLATE_PATTERNS = LanguagePatterns(
    {
        lang: [
            rf"{_START}(?P<cue>(?i:{cue.names})){_GAP}(?:(?i:{cue.filler}){_GAP})?{_START}{_VALUE}"
        ]
        for lang, cue in _CUES.items()
    },
    neutral=[
        # Field names in code and JSON: not a language, an identifier. "plate"
        # has to start a word there, or `template_number` would be one.
        r"(?P<cue>(?i:licen[cs]e[_-]?plate(?:[_-]?(?:number|no))?|reg[_-]?plate)"
        r"|(?:(?<![^\W_])(?i:plate)|(?<=[a-z])Plate)[_-]?(?i:number|no))s?"
        rf"{_GAP}{_START}{_VALUE}",
    ],
)


def _next_plate(joiner: str, item: str = "") -> re.Pattern[str]:
    return re.compile(
        rf"{_GAP}(?:[,;&]{_GAP}(?:(?i:{joiner})\s{_GAP})?|(?i:{joiner})\s{_GAP})"
        rf"{_START}{item}{_VALUE}"
    )


# Which cues announce a list, and how the list goes on.
_LISTS = {
    lang: [(re.compile(rf"(?i:{cue.plural})"), _next_plate(cue.joiner))]
    + (
        [(re.compile(rf"(?i:{cue.unclear})"), _next_plate(cue.joiner, cue.item))]
        if cue.unclear
        else []
    )
    for lang, cue in _CUES.items()
}

# What a text has to contain, casefolded, for a cue above to match. The cues are
# searched only then: on ordinary text they cost more than everything else here.
# Each gate starts with a literal, which is what makes the search cheap.
_PLATE = r"plate(?<!template)"
_GATES = {
    "en": (_PLATE, r"reg(?<=\sreg)(?:istration)?\b"),
    "fr": (r"immatricul", r"min[ée]ralogique"),
    "de": (r"kennzeichen", r"nummernschild"),
    "es": (r"placa", r"matr[íi]cula"),
    "it": (r"targ(?:a|he)",),
    "pt": (r"placa", r"matr[íi]cula"),
    "nl": (r"kenteken", r"nummerpla"),
}
_FRENCH_GATE = re.compile(r"-\d{3}-")

# France since 2009. The letters I, O and U are never used, which keeps out
# names of the "US-101-..." kind.
_FRENCH_SHAPE = re.compile(
    r"(?<![\w-])(?P<plate>[A-HJ-NP-TV-Z]{2}-\d{3}-[A-HJ-NP-TV-Z]{2})(?![\w-])"
)


def is_distinctive_plate(value: str) -> bool:
    """Whether ``value`` would be reported as a plate anywhere, with no cue."""
    return _FRENCH_SHAPE.fullmatch(value) is not None


def _plate_end(text: str, start: int, end: int) -> int:
    """Where the plate in ``text[start:end]`` ends: after the longest run of
    whole groups with 4 to 10 letters and digits, at least one of each. Equal to
    ``start`` if there is none.

    The text after a plate can be in capitals too ("AB12 CDE IMEI 35..."): those
    groups are left out, they never make the plate itself go unreported. A group
    joined without a space belongs to the same token and stays covered.
    """
    best = start
    for match in _GROUP_END.finditer(text, start, end):
        chars = [c for c in text[start : match.end()] if c.isalnum()]
        if (
            4 <= len(chars) <= 10
            and any(c.isdigit() for c in chars)
            and any(c.isalpha() for c in chars)
        ):
            best = match.end()
    rest = _TOKEN_REST.match(text, best) if best > start else None
    return rest.end() if rest else best


class LicensePlateRecognizer(EntityRecognizer):
    def __init__(self, supported_language: str = "en") -> None:
        super().__init__(
            supported_entities=["LICENSE_PLATE"],
            supported_language=supported_language,
            name=NAME,
        )
        self._cued = LICENSE_PLATE_PATTERNS.for_language(supported_language)
        self._gates = [re.compile(g) for g in {_PLATE, *_GATES.get(supported_language, ())}]
        self._lists = _LISTS.get(supported_language, [])

    def load(self) -> None:
        pass

    def _cued_spans(self, text: str) -> set[tuple[int, int]]:
        spans: set[tuple[int, int]] = set()
        folded = text.casefold()
        if not any(gate.search(folded) for gate in self._gates):
            return spans
        for pattern in self._cued:
            done = 0
            for match in pattern.finditer(text):
                if match.end("plate") <= done:
                    # Inside a token that is covered already. Reading the rest of
                    # it again from every cue in it would take quadratic time.
                    continue
                more = next((p for cue, p in self._lists if cue.search(match["cue"])), None)
                found: re.Match[str] | None = match
                while found:
                    start = found.start("plate")
                    end = _plate_end(text, start, found.end("plate"))
                    if end == start:
                        break
                    spans.add((start, end))
                    done = end
                    found = more.match(text, end) if more else None
        return spans

    def analyze(
        self, text: str, entities: list[str], nlp_artifacts: NlpArtifacts | None = None
    ) -> list[RecognizerResult]:
        # The bare shape leaves the type to a surer detection of the same span.
        # A cue settles it, so it outranks a model that saw "some record number".
        scores: dict[tuple[int, int], float] = {}
        if _FRENCH_GATE.search(text):
            scores = {m.span("plate"): 0.85 for m in _FRENCH_SHAPE.finditer(text)}
        scores.update(dict.fromkeys(self._cued_spans(text), 1.0))
        return [
            RecognizerResult(entity_type="LICENSE_PLATE", start=start, end=end, score=score)
            for (start, end), score in sorted(scores.items())
        ]
