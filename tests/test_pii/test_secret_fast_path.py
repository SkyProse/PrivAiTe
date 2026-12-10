import pytest
from presidio_analyzer import RecognizerResult

from privaite.pii.cache import DetectionCache
from privaite.pii.recognizer_base import RegexSpanRecognizer
from privaite.pii.recognizer_secret import StructuredSecretRecognizer


def test_plain_text_skips_secret_pattern_families():
    recognizer = StructuredSecretRecognizer()
    calls = []

    class Counted:
        def __init__(self, compiled, index):
            self.compiled, self.index = compiled, index

        def finditer(self, text):
            calls.append(self.index)
            return self.compiled.finditer(text)

    recognizer._specs = [
        (Counted(compiled, index), entity, score, group)
        for index, (compiled, entity, score, group) in enumerate(recognizer._specs)
    ]
    assert not recognizer.analyze("ordinary project words and review " * 300, ["SECRET"])
    # Provider-specific keys still run; assignment, URI, PEM, CLI, JWT and
    # environment rules cannot match this text and need no scan.
    assert len(calls) <= 1


def test_raw_secret_spans_are_shared_without_objects_or_values(monkeypatch):
    cache = DetectionCache(16, 60)
    original = RegexSpanRecognizer.analyze
    calls = 0

    def counted(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RegexSpanRecognizer, "analyze", counted)
    first = StructuredSecretRecognizer("en", span_cache=cache)
    second = StructuredSecretRecognizer("fr", span_cache=cache)
    value = "syntheticDemo12345"
    text = "PASSWORD=" + value
    a = first.analyze(text, ["SECRET"])
    assert a and text[a[0].start : a[0].end] == value
    original_score = a[0].score
    # The analyzer can mutate scores and result metadata. A cache hit must
    # recreate pristine raw rule spans, not reuse the same mutable result.
    a[0].score = 0.1
    a[0].recognition_metadata = {"test": "changed"}
    b = second.analyze(text, ["SECRET"])
    assert isinstance(b[0], RecognizerResult)
    assert b[0].score == original_score
    assert b[0] is not a[0]
    assert text[b[0].start : b[0].end] == value
    assert calls == 1
    assert value not in repr(cache._entries)


@pytest.mark.parametrize(
    "text",
    [
        "ordinary words and documents",
        "PASSWORD=" + "demo1234Value",
        "paſſword: " + "demo1234Value",
        "API_TOKEN=" + "demo1234Token9876",
        "export APP_SECRET=" + "demo1234Token9876",
        "redis://:" + "demo1234Value" + "@example.invalid",
        "mysql --password " + "demo1234Value",
        "Authorization: Bearer " + "demo1234Value",
        "lin_api_" + "Ab12" * 10,
    ],
)
def test_family_gates_preserve_ungated_spans(monkeypatch, text):
    recognizer = StructuredSecretRecognizer()
    normal = recognizer.analyze(text, ["SECRET"])
    monkeypatch.setattr(recognizer, "_specs_for", lambda _: recognizer._specs)
    ungated = recognizer.analyze(text, ["SECRET"])
    assert [(r.start, r.end, r.score) for r in normal] == [
        (r.start, r.end, r.score) for r in ungated
    ]
