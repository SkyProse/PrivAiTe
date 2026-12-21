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


def test_small_store_uses_complete_budgeted_index(tmp_path, monkeypatch):
    path = str(tmp_path / "test.db")
    with SignatureStore(path, KEY) as writer:
        writer.learn(VALUE, [entity(VALUE)])
        writer.learn(VALUE, [PIIEntity("SECRET", VALUE, 0, len(VALUE), 0.9, "minilm")])
        with SignatureStore(path, KEY, cache_bytes=2048, read_only=True) as reader:

            def unexpected(*args):
                pytest.fail("A complete small index must not use batched SQLite lookup")

            monkeypatch.setattr(reader, "_lookup", unexpected)
            text = f"{VALUE}; {VALUE.lower()}; Not{VALUE}; {VALUE}"
            matches = reader.detect(text)
            assert [(e.text, e.entity_type) for e in matches] == [
                (VALUE, "PERSON"),
                (VALUE, "SECRET"),
                (VALUE, "PERSON"),
                (VALUE, "SECRET"),
            ]
            assert 0 < reader.cache_size <= 2048
            assert not reader._cache
            assert reader._index is not None
            assert all(isinstance(key, bytes) and len(key) == 32 for key in reader._index)
            reader.close()
            assert reader.cache_size == 0 and reader._index is None


@pytest.mark.parametrize(("budget", "rows"), [(0, 10), (400, 10), (700, 10), (2048, 1)])
def test_index_budget_or_row_limit_falls_back_without_losing_hits(
    tmp_path, monkeypatch, budget, rows
):
    monkeypatch.setattr(signatures, "_INDEX_MAX_ROWS", rows)
    path = str(tmp_path / "test.db")
    with SignatureStore(path, KEY) as writer:
        for value in (VALUE, "Anotherword Testword"):
            writer.learn(value, [entity(value)])
        with SignatureStore(path, KEY, cache_bytes=budget, read_only=True) as reader:
            text = VALUE + "; Anotherword Testword"
            assert [e.text for e in reader.detect(text)] == [VALUE, "Anotherword Testword"]
            assert reader._index is None
            assert reader.cache_size <= budget


def test_index_refreshes_on_external_insert_delete_and_type_change(tmp_path):
    path = str(tmp_path / "test.db")
    fresh = "Anotherword Testword"
    with SignatureStore(path, KEY) as writer:
        writer.learn(VALUE, [entity(VALUE)])
        with SignatureStore(path, KEY, read_only=True) as reader:
            text = VALUE + "; " + fresh
            assert [e.text for e in reader.detect(text)] == [VALUE]
            writer.learn(fresh, [entity(fresh)])
            writer.learn(VALUE, [PIIEntity("SECRET", VALUE, 0, len(VALUE), 0.9, "minilm")])
            assert [(e.text, e.entity_type) for e in reader.detect(text)] == [
                (VALUE, "PERSON"),
                (VALUE, "SECRET"),
                (fresh, "PERSON"),
            ]
            with writer._db:
                writer._db.execute("DELETE FROM signatures WHERE kind='PERSON'")
            assert [(e.text, e.entity_type) for e in reader.detect(text)] == [(VALUE, "SECRET")]


def test_index_refreshes_if_writer_commits_during_build(tmp_path, monkeypatch):
    path = str(tmp_path / "test.db")
    fresh = "Unrelated Long Synthetic Name"
    with SignatureStore(path, KEY) as writer:
        writer.learn(VALUE, [entity(VALUE)])
        with SignatureStore(path, KEY, read_only=True) as reader:
            original = reader._load_index
            calls = 0

            def concurrent_commit():
                nonlocal calls
                original()
                calls += 1
                if calls == 1:
                    writer.learn(fresh, [entity(fresh)])

            monkeypatch.setattr(reader, "_load_index", concurrent_commit)
            assert [e.text for e in reader.detect(fresh)] == [fresh]
            assert calls == 2


def test_index_transition_preserves_matches_when_store_grows_and_shrinks(tmp_path, monkeypatch):
    monkeypatch.setattr(signatures, "_INDEX_MAX_ROWS", 1)
    path = str(tmp_path / "test.db")
    fresh = "Anotherword Testword"
    with SignatureStore(path, KEY) as writer:
        writer.learn(VALUE, [entity(VALUE)])
        with SignatureStore(path, KEY, read_only=True) as reader:
            text = VALUE + "; " + fresh
            assert [e.text for e in reader.detect(text)] == [VALUE]
            assert reader._index is not None
            writer.learn(fresh, [entity(fresh)])
            assert [e.text for e in reader.detect(text)] == [VALUE, fresh]
            assert reader._index is None
            with writer._db:
                writer._db.execute(
                    "DELETE FROM signatures WHERE digest=?",
                    (hmac.digest(writer._key, VALUE.encode(), "sha256"),),
                )
            assert [e.text for e in reader.detect(text)] == [fresh]
            assert reader._index is not None and not reader._cache


def test_index_retry_if_writer_commits_during_scan(tmp_path, monkeypatch):
    path = str(tmp_path / "test.db")
    fresh = "Unrelated Long Synthetic Name"
    with SignatureStore(path, KEY) as writer:
        writer.learn(VALUE, [entity(VALUE)])
        with SignatureStore(path, KEY, read_only=True) as reader:
            original = reader._detect_indexed
            calls = 0

            def concurrent_commit(text, index):
                nonlocal calls
                result = original(text, index)
                calls += 1
                if calls == 1:
                    writer.learn(fresh, [entity(fresh)])
                return result

            monkeypatch.setattr(reader, "_detect_indexed", concurrent_commit)
            assert [e.text for e in reader.detect(fresh)] == [fresh]
            assert calls == 2


def test_index_database_failure_does_not_turn_into_a_negative_verdict(tmp_path):
    path = str(tmp_path / "test.db")
    with SignatureStore(path, KEY) as writer:
        writer.learn(VALUE, [entity(VALUE)])
        with SignatureStore(path, KEY, read_only=True) as reader:
            assert reader.detect(VALUE)
            with writer._db:
                writer._db.execute("DROP TABLE signatures")
            with pytest.raises(sqlite3.OperationalError):
                reader.detect(VALUE)


def test_oversized_store_does_not_build_partial_index_after_each_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(signatures, "_INDEX_MAX_ROWS", 1)
    path = str(tmp_path / "test.db")
    with SignatureStore(path, KEY) as writer:
        writer.learn(VALUE, [entity(VALUE)])
        writer.learn("Anotherword Testword", [entity("Anotherword Testword")])
        with SignatureStore(path, KEY, read_only=True) as reader:
            queries = []
            reader._db.set_trace_callback(queries.append)
            for value in ("Thirdword Testword", "Fourthword Testword"):
                writer.learn(value, [entity(value)])
                assert [e.text for e in reader.detect(value)] == [value]
                assert reader._index is None
            assert not any("ORDER BY digest,kind LIMIT" in query for query in queries)


@pytest.mark.parametrize(
    ("kind", "value", "score", "expected"),
    [
        ("PERSON", "Marie Dupont", 0.806, True),
        ("PERSON", "Jean-Luc Picard", 0.9, True),
        ("PERSON", "Sean O'Connor", 0.9, True),
        ("PERSON", "Connor McDonald", 0.9, True),
        ("PERSON", "Ludwig van Beethoven", 0.9, True),
        ("PERSON", "Марии Петровны", 0.9, True),
        ("PERSON", "Marie Dupont", 0.79, False),
        ("PERSON", "Claude", 0.99, False),
        ("PERSON", "await asyncio", 0.99, False),
        ("PERSON", "BERT NER", 0.99, False),
        ("PERSON", "LiteLLM Proxy", 0.99, False),
        ("PERSON", "True False", 0.99, False),
        ("SECRET", "SyntheticCredential123", 0.75, True),
        ("SECRET", "9f86d081884c7d659a2feaa0c55ad015", 0.9, True),
        ("SECRET", "SyntheticCredential123", 0.74, False),
        ("SECRET", "PrivAiTe", 0.99, False),
        ("SECRET", "true", 0.99, False),
        ("SECRET", "false", 0.99, False),
        ("SECRET", "sha256", 0.99, False),
        ("SECRET", "104857600", 0.99, False),
        ("GOV_ID", "4512 839104", 0.85, True),
        ("GOV_ID", "BSD-3-Clause", 0.99, False),
        ("FINANCIAL", "4111222233334444", 0.85, True),
        ("FINANCIAL", "4111", 0.99, False),
    ],
)
def test_is_learnable_signature_gates_shape_and_score(kind, value, score, expected):
    from privaite.pii.signatures import is_learnable_signature

    text = f"prefix {value} suffix"
    start = text.index(value)
    span = PIIEntity(kind, value, start, start + len(value), score, "minilm")
    assert is_learnable_signature(text, span) is expected


def test_forget_and_prune_policy_refresh_readers_without_plaintext(tmp_path):
    path = str(tmp_path / "test.db")
    with SignatureStore(path, KEY) as writer:
        for kind, val in (
            ("PERSON", "Marie Dupont"),
            ("PERSON", "Claude"),
            ("PERSON", "Claude Code"),
            ("SECRET", "SyntheticCredential123"),
            ("SECRET", "true"),
            ("CONTACT", "config"),
        ):
            writer.learn(val, [PIIEntity(kind, val, 0, len(val), 0.99, "minilm")])

        with SignatureStore(path, KEY, read_only=True) as reader:
            assert reader.counts_by_kind() == {
                "PERSON": 3,
                "SECRET": 2,
                "CONTACT": 1,
            }
            with pytest.raises(ValueError, match="read-only"):
                reader.forget(["Claude Code"])
            with pytest.raises(ValueError, match="read-only"):
                reader.prune_policy(keep_kinds=("PERSON", "SECRET"))

            pruned = writer.prune_policy(
                keep_kinds=("PERSON", "SECRET"),
                min_person_words=2,
                min_secret_length=8,
            )
            assert pruned == {"CONTACT": 1, "PERSON": 1, "SECRET": 1}
            assert reader.detect("config Claude true") == []
            assert [e.text for e in reader.detect("Marie Dupont Claude Code")] == [
                "Marie Dupont",
                "Claude Code",
            ]

            forgotten = writer.forget(["Claude Code", "absent"], kinds=("PERSON",))
            assert forgotten == {"PERSON": 1}
            assert reader.detect("Claude Code") == []
            assert [
                (e.text, e.entity_type)
                for e in reader.detect("Marie Dupont SyntheticCredential123")
            ] == [("Marie Dupont", "PERSON"), ("SyntheticCredential123", "SECRET")]
