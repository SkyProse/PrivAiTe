"""Synthetic examples of curated upstream provider key formats."""

import pytest

from privaite.pii.recognizer_gitleaks import GitleaksCatalog
from privaite.pii.recognizer_secret import StructuredSecretRecognizer


@pytest.mark.parametrize(
    ("prefix", "body"),
    [
        ("AGE-SECRET-KEY-1", "Q" * 58),
        ("dapi", "0123456789abcdef" * 2),
        ("dp.pt.", "Ab1" * 14 + "Z"),
        ("fio-u-", "Ab0_" * 16),
        ("glc_", "Ab12" * 8),
        ("glsa_", "Ab12" * 8 + "_0123abcd"),
        ("ico-", "Ab12" * 8),
        ("lin_api_", "Ab12" * 10),
        ("ntn_", "01234567890" + "Ab12" * 8 + "XYZ"),
        ("pscale_tkn_", "Ab12" * 8),
        ("pscale_oauth_", "Ab12" * 8),
        ("pscale_pw_", "Ab12" * 8),
        ("pnu_", "Ab12" * 9),
        ("pul-", "0123abcd" * 5),
        ("rubygems_", "0123abcd" * 6),
        ("sntryu_", "0123abcd" * 8),
        ("shippo_live_", "0123abcd" * 5),
        ("shpat_", "0123abcd" * 4),
        ("shpca_", "0123abcd" * 4),
        ("shppa_", "0123abcd" * 4),
        ("shpss_", "0123abcd" * 4),
    ],
)
def test_curated_provider_token_is_detected_without_assignment(prefix, body):
    recognizer = StructuredSecretRecognizer()
    value = prefix + body
    text = "synthetic example " + value + " end"
    spans = recognizer.analyze(text, ["SECRET"])
    assert any(text[r.start : r.end] == value for r in spans)
    for suffix in (",", ")", "]", ";"):
        # Unicode before a credential must not shift the original offsets.
        text = "İ Straße " + value + suffix
        assert any(text[r.start : r.end] == value for r in recognizer.analyze(text, ["SECRET"]))

    short = prefix + body[:-1]
    assert not recognizer.analyze(short, ["SECRET"])
    assert not recognizer.analyze("ordinary words " + prefix, ["SECRET"])
    assert not recognizer.analyze("identifier_" + value, ["SECRET"])


def test_catalog_only_runs_regex_at_candidate_prefixes():
    catalog = GitleaksCatalog()

    class Unexpected:
        def match(self, *args, **kwargs):
            pytest.fail("Unrelated text must not run provider regexes")

    catalog._compiled = [(rule, Unexpected(), group) for rule, _, group in catalog._compiled]
    assert catalog.detect("Ordinary review of the project document. " * 1000) == []
