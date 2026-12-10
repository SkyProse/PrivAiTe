import hmac
import sqlite3
from pathlib import Path

import pytest

from privaite.pii import signatures
from privaite.pii.entity import PIIEntity
from privaite.pii.signatures import SignatureStore, _candidates, _matching_candidates

KEY = b"a" * 32
VALUE = "Sampleword Testword"


def entity(value: str) -> PIIEntity:
    return PIIEntity("PERSON", value, 0, len(value), 0.95, "minilm")


def test_lookup_exact_and_boundaries(tmp_path):
    with SignatureStore(str(tmp_path / "test.db"), KEY) as store:
        assert store.learn(VALUE, [entity(VALUE)]) == 1
        assert store.learn(VALUE, [entity(VALUE)]) == 0
        text = f"hello {VALUE}, {VALUE.lower()} and Not{VALUE}."
        assert [(e.start, e.end, e.text) for e in store.detect(text)] == [
            (6, 6 + len(VALUE), VALUE)
        ]


def test_shared_namespace_and_key(tmp_path):
    path = str(tmp_path / "test.db")
    with SignatureStore(path, KEY) as store:
        assert store.learn(VALUE, [entity(VALUE)]) == 1
    with SignatureStore(path, KEY) as store:
        assert [e.text for e in store.detect(VALUE)] == [VALUE]
        assert store.learn(VALUE, [entity(VALUE)]) == 0
    with pytest.raises(ValueError, match="key"):
        SignatureStore(path, b"b" * 32)
    with pytest.raises(ValueError, match="key"):
        SignatureStore(path, b"short")


def test_legacy_database_rejected(tmp_path):
    path = str(tmp_path / "legacy.db")
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE identity (keycheck BLOB NOT NULL)")
        db.execute(
            "INSERT INTO identity VALUES (?)",
            (hmac.digest(KEY, b"privaite/database/v1", "sha256"),),
        )
        db.execute(
            "CREATE TABLE signatures (scope TEXT, digest BLOB, words INTEGER, "
            "length INTEGER, kind TEXT)"
        )
        db.execute("INSERT INTO signatures VALUES ('alpha', ?, 2, 19, 'PERSON')", (b"x" * 32,))
    with pytest.raises(ValueError, match="format"):
        SignatureStore(path, KEY)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT scope,digest FROM signatures").fetchall() == [
            ("alpha", b"x" * 32)
        ]


def test_reopen_and_negative_cache(tmp_path):
    path = str(tmp_path / "test.db")
    other = "Anotherword Testword"
    with SignatureStore(path, KEY) as reader, SignatureStore(path, KEY) as writer:
        writer.learn(VALUE, [entity(VALUE)])
        assert not reader.detect(other)
        before = reader.revision
        writer.learn(other, [entity(other)])
        assert reader.revision != before
        assert [e.text for e in reader.detect(other)] == [other]
    with SignatureStore(path, KEY) as store:
        assert [e.text for e in store.detect(other)] == [other]


def test_two_read_only_readers_refresh_from_one_writer(tmp_path):
    path = str(tmp_path / "test.db")
    other = "Anotherword Testword"
    with SignatureStore(path, KEY) as writer:
        writer.learn(VALUE, [entity(VALUE)])
        with (
            SignatureStore(path, KEY, read_only=True) as direct,
            SignatureStore(path, KEY, read_only=True) as router,
        ):
            for reader in (direct, router):
                assert reader.detect(VALUE)[0].text == VALUE
                assert reader.detect(other) == []
                with pytest.raises(ValueError, match="read-only"):
                    reader.learn(other, [entity(other)])
            writer.learn(other, [entity(other)])
            for reader in (direct, router):
                assert [e.text for e in reader.detect(other)] == [other]
    with pytest.raises(ValueError, match="key"):
        SignatureStore(path, b"b" * 32, read_only=True)
    missing = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        SignatureStore(str(missing), KEY, read_only=True)
    assert not missing.exists()


def test_bounded_cache_and_no_plaintext(tmp_path):
    path = str(tmp_path / "test.db")
    with SignatureStore(path, KEY, cache_bytes=2048) as store:
        store.learn(VALUE, [entity(VALUE)])
        store.detect(" ".join(f"Sampleword Testword{i:03d}" for i in range(100)))
        assert store.cache_size <= 2048
        assert store.detect(VALUE)[0].text == VALUE
        for file in tmp_path.iterdir():
            assert VALUE.encode() not in Path(file).read_bytes()
            assert KEY not in Path(file).read_bytes()


def test_unsearchable_span(tmp_path):
    with SignatureStore(str(tmp_path / "test.db"), KEY) as store:
        for value in ("x", "a b c d e", "foo\nbar", "x" * 129):
            assert store.learn(value, [entity(value)]) == 0
        text = "prefixSynthetic suffix"
        assert store.learn(text, [PIIEntity("PERSON", text[6:15], 6, 15, 0.9, "minilm")]) == 0


def test_repeated_exact_candidates_are_hashed_once_per_scan(tmp_path, monkeypatch):
    with SignatureStore(str(tmp_path / "test.db"), KEY) as store:
        store.learn(VALUE, [entity(VALUE)])
        original = hmac.digest
        calls = 0

        def counted(key, value, algorithm):
            nonlocal calls
            calls += 1
            return original(key, value, algorithm)

        monkeypatch.setattr(hmac, "digest", counted)
        text = " ".join([VALUE] * 200)
        found = store.detect(text)
        assert len(found) == 200
        assert all(e.text == VALUE for e in found)
        # Only the two distinct 2-word candidates of the stored length.
        assert calls <= 2


@pytest.mark.parametrize(
    "shapes",
    [
        {(1, 4), (1, 8), (1, 128)},
        {(2, 9), (4, 19)},
        {(count, length) for count in range(1, 5) for length in range(4, 129)},
        set(),
    ],
)
def test_matching_candidates_preserve_learning_grammar(shapes):
    text = (
        "word next\ttext\nword,another-word word@host word's "
        "école четыре слова " + "x" * 128 + " long " + " " * 129 + "next " + "word " * 50
    )
    expected = [
        (start, end) for start, end, count in _candidates(text) if (count, end - start) in shapes
    ]
    assert list(_matching_candidates(text, shapes)) == expected


def test_memo_hash_collision_cannot_mask_or_expose_another_value(tmp_path, monkeypatch):
    # Both values have the same length and word count, and every local
    # memo hash collides. Only the actual signed value may be reported.
    signed = "SyntheticOne"
    absent = "SyntheticTwo"
    with SignatureStore(str(tmp_path / "test.db"), KEY) as store:
        store.learn(signed, [entity(signed)])
        monkeypatch.setattr(signatures, "hash", lambda _: 0, raising=False)
        for text in (
            " ".join([absent, signed] * 200),
            " ".join([signed, absent] * 200),
        ):
            found = store.detect(text)
            assert len(found) == 200
            assert all(e.text == signed and text[e.start : e.end] == signed for e in found)


def test_scan_memo_is_bounded_and_does_not_survive_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(signatures, "_SCAN_MEMO_LIMIT", 1)
    path = str(tmp_path / "test.db")
    signed, fresh = "SyntheticOne", "SyntheticTwo"
    with SignatureStore(path, KEY) as reader, SignatureStore(path, KEY) as writer:
        writer.learn(signed, [entity(signed)])
        text = " ".join([fresh, signed] * 200)
        assert len(reader.detect(text)) == 200
        writer.learn(fresh, [entity(fresh)])
        assert len(reader.detect(text)) == 400
