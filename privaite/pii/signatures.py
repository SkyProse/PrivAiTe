"""Local exact-value signatures; SQLite never receives source text or the key."""

from __future__ import annotations

import hmac
import re
import sqlite3
from collections import Counter, OrderedDict, deque
from collections.abc import Collection, Iterable, Iterator
from itertools import pairwise
from pathlib import Path
from types import TracebackType

from privaite.pii.entity import PIIEntity

_TOKEN = re.compile(r"\w+(?:[-'@]\w+)*")
_MAX_WORDS = 4
_MAX_CHARS = 128
_MIN_CHARS = 4
_BATCH = 128
_INDEX_MAX_ROWS = 8192
_SCAN_MEMO_LIMIT = 4096

_SIGNATURE_MIN_SCORES: dict[str, float] = {
    "PERSON": 0.8,
    "ORGANIZATION": 0.8,
    "DEMOGRAPHIC": 0.8,
    "GOV_ID": 0.85,
    "FINANCIAL": 0.85,
    "SECRET": 0.75,
}
_DEFAULT_SIGNATURE_MIN_SCORE = 0.8
_NON_SECRET_LITERALS = frozenset(
    {
        "localhost",
        "iso8859-1",
        "utf-16le",
        "utf-16be",
        "utf-32le",
        "utf-32be",
        "windows-1251",
        "windows-1252",
    }
)
_NAME_PARTICLES = frozenset(
    {
        "de",
        "da",
        "di",
        "do",
        "dos",
        "das",
        "del",
        "della",
        "der",
        "den",
        "van",
        "von",
        "la",
        "le",
        "du",
        "al",
        "el",
        "bin",
        "ibn",
        "st",
    }
)
_CODE_WORD_BLOCKLIST = frozenset(
    {
        "true",
        "false",
        "null",
        "none",
        "self",
        "cls",
        "async",
        "await",
        "return",
        "import",
        "from",
        "class",
        "def",
    }
)


def _is_title_name_word(word: str) -> bool:
    if not word or not word[0].isupper() or not any(c.islower() for c in word):
        return False
    if not all(c.isalpha() or c in "-'\u2019" for c in word):
        return False
    return not any(a.isupper() and b.isupper() for a, b in pairwise(word))


def is_learnable_signature(text: str, entity: PIIEntity) -> bool:
    """Whether an in-context model span is safe to persist as a global
    context-free signature.

    A stored signature matches its exact string across every future request
    and project without surrounding syntax. Values that are only PII in context
    (a boolean after ``SECRET=``, a single given name, a lowercase code pair,
    an ALL-CAPS acronym, or a short integer) must not enter the global index.
    """
    min_score = _SIGNATURE_MIN_SCORES.get(entity.entity_type, _DEFAULT_SIGNATURE_MIN_SCORE)
    if entity.score < min_score:
        return False
    if not (0 <= entity.start < entity.end <= len(text)):
        return False
    value = text[entity.start : entity.end]
    if not (_MIN_CHARS <= len(value) <= _MAX_CHARS):
        return False
    kind = entity.entity_type
    if kind == "SECRET":
        if len(value) < 8 or any(c.isspace() for c in value):
            return False
        if value.isalpha() or value.isdigit() or not any(c.isdigit() for c in value):
            return False
        return value.casefold() not in _NON_SECRET_LITERALS
    if kind == "PERSON":
        if any(c.isdigit() or c in "_@" for c in value):
            return False
        parts = value.split()
        if not (2 <= len(parts) <= _MAX_WORDS):
            return False
        if any(w.casefold() in _CODE_WORD_BLOCKLIST for w in parts):
            return False
        titled = 0
        for index, word in enumerate(parts):
            if _is_title_name_word(word):
                titled += 1
            elif not (0 < index < len(parts) - 1 and word.casefold() in _NAME_PARTICLES):
                return False
        return titled >= 2
    if kind == "GOV_ID":
        return sum(c.isdigit() for c in value) >= 6
    if kind == "FINANCIAL":
        return sum(c.isdigit() for c in value) >= 8
    return True


def _candidates(text: str) -> Iterator[tuple[int, int, int]]:
    previous: deque[tuple[int, int]] = deque(maxlen=_MAX_WORDS)
    for match in _TOKEN.finditer(text):
        start, end = match.span()
        if previous:
            gap_start = previous[-1][1]
            if start - gap_start > _MAX_CHARS or not all(c in " \t" for c in text[gap_start:start]):
                previous.clear()
        previous.append((start, end))
        for count, (left, _) in enumerate(reversed(previous), 1):
            if end - left > _MAX_CHARS:
                break
            if end - left >= _MIN_CHARS:
                yield left, end, count


def _matching_candidates(text: str, shapes: set[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    """Enumerate only shapes the current database can match.

    Keep the learning grammar identical to _candidates: maximal tokens,
    spaces/tabs between words and exact character lengths.
    """
    by_count: dict[int, set[int]] = {}
    for count, length in shapes:
        if 1 <= count <= _MAX_WORDS and _MIN_CHARS <= length <= _MAX_CHARS:
            by_count.setdefault(count, set()).add(length)
    if not by_count:
        return
    if set(by_count) == {1}:
        lengths = by_count[1]
        for match in _TOKEN.finditer(text):
            start, end = match.span()
            if end - start in lengths:
                yield start, end
        return

    active = sorted(by_count.items())
    starts: deque[int] = deque(maxlen=active[-1][0])
    previous_end = 0
    for match in _TOKEN.finditer(text):
        start, end = match.span()
        if starts and (start - previous_end > _MAX_CHARS or text[previous_end:start].strip(" \t")):
            starts.clear()
        starts.append(start)
        previous_end = end
        for count, lengths in active:
            if count > len(starts):
                break
            left = starts[-count]
            if end - left in lengths:
                yield left, end


class SignatureStore:
    def __init__(
        self, path: str, key: bytes, *, cache_bytes: int = 8 * 1024 * 1024, read_only: bool = False
    ):
        if len(key) != 32 or cache_bytes < 0:
            raise ValueError("Invalid signature key or cache budget")
        self._key = hmac.digest(key, b"privaite/signatures/v2", "sha256")
        self._budget = cache_bytes
        self._cache: OrderedDict[bytes, tuple[str, ...]] = OrderedDict()
        self._index: dict[bytes, tuple[str, ...]] | None = None
        self._indexed_generation = -1
        self.cache_size = 0
        self._generation = 0
        self._read_only = read_only
        self._db = (
            sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
            if read_only
            else sqlite3.connect(path)
        )
        try:
            if read_only:
                self._open_reader(key)
                return
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA cache_size=-4096")
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                self._db.execute("CREATE TABLE IF NOT EXISTS identity (keycheck BLOB NOT NULL)")
                check = hmac.digest(key, b"privaite/database/v2", "sha256")
                row = self._db.execute("SELECT keycheck FROM identity").fetchone()
                if (
                    row is None
                    and self._db.execute(
                        "SELECT 1 FROM sqlite_master WHERE name='signatures'"
                    ).fetchone()
                ):
                    raise ValueError("Signature database identity missing")
                if row is None:
                    self._db.execute("INSERT INTO identity VALUES (?)", (check,))
                elif not hmac.compare_digest(row[0], check):
                    raise ValueError("Signature database key mismatch or incompatible format")
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS signatures ("
                    "digest BLOB NOT NULL, words INTEGER NOT NULL CHECK(words BETWEEN 1 AND 4), "
                    "length INTEGER NOT NULL CHECK(length BETWEEN 4 AND 128), "
                    "kind TEXT NOT NULL CHECK(length(kind) BETWEEN 1 AND 64), "
                    "PRIMARY KEY(digest,kind)) WITHOUT ROWID"
                )
                self._db.execute(
                    "CREATE INDEX IF NOT EXISTS signature_shapes ON signatures(words,length)"
                )
            self._version = self._data_version()
            self._shapes = self._read_shapes()
        except BaseException:
            self._db.close()
            raise

    def _open_reader(self, key: bytes) -> None:
        self._db.execute("PRAGMA query_only=ON")
        self._db.execute("PRAGMA cache_size=-4096")
        row = self._db.execute("SELECT keycheck FROM identity").fetchone()
        check = hmac.digest(key, b"privaite/database/v2", "sha256")
        if row is None or not hmac.compare_digest(row[0], check):
            raise ValueError("Signature database key mismatch or incompatible format")
        self._version = self._data_version()
        self._shapes = self._read_shapes()

    def _data_version(self) -> int:
        return int(self._db.execute("PRAGMA data_version").fetchone()[0])

    def _read_shapes(self) -> set[tuple[int, int]]:
        return set(self._db.execute("SELECT DISTINCT words,length FROM signatures"))

    @property
    def revision(self) -> int:
        version = self._data_version()
        if version != self._version:
            self._invalidate()
            self._version = version
        return self._generation

    def _invalidate(self) -> None:
        self._shapes = self._read_shapes()
        self._cache.clear()
        self._index = None
        self._indexed_generation = -1
        self.cache_size = 0
        self._generation += 1

    def learn(self, text: str, entities: Iterable[PIIEntity]) -> int:
        return self.learn_gaps(text, entities)[0]

    def learn_gaps(self, text: str, entities: Iterable[PIIEntity]) -> tuple[int, int]:
        if self._read_only:
            raise ValueError("Signature store is read-only")
        wanted: dict[tuple[int, int], set[str]] = {}
        for e in entities:
            if 0 < len(e.entity_type) <= 64:
                wanted.setdefault((e.start, e.end), set()).add(e.entity_type)
        if not wanted:
            return 0, 0
        before = self._db.total_changes
        with self._db:
            for start, end, count in _candidates(text):
                kinds = wanted.pop((start, end), None)
                if kinds is None:
                    continue
                digest = hmac.digest(self._key, text[start:end].encode(), "sha256")
                self._db.executemany(
                    "INSERT OR IGNORE INTO signatures VALUES (?,?,?,?)",
                    ((digest, count, end - start, kind) for kind in kinds),
                )
                if not wanted:
                    break
        inserted = self._db.total_changes - before
        if inserted:
            self._invalidate()
        return inserted, sum(map(len, wanted.values()))

    def counts_by_kind(self) -> dict[str, int]:
        return {
            kind: int(count)
            for kind, count in self._db.execute(
                "SELECT kind, COUNT(*) FROM signatures GROUP BY kind ORDER BY 2 DESC, 1 ASC"
            )
        }

    def forget(
        self, values: Iterable[str], *, kinds: Collection[str] | None = None
    ) -> dict[str, int]:
        if self._read_only:
            raise ValueError("Signature store is read-only")
        digests = list(
            dict.fromkeys(
                hmac.digest(self._key, value.encode("utf-8"), "sha256") for value in values if value
            )
        )
        if not digests:
            return {}
        kind_filter = tuple(dict.fromkeys(kinds)) if kinds is not None else ()
        if kinds is not None and not kind_filter:
            return {}
        removed: Counter[str] = Counter()
        with self._db:
            for offset in range(0, len(digests), _BATCH):
                chunk = digests[offset : offset + _BATCH]
                d_marks = ",".join("?" for _ in chunk)
                if kind_filter:
                    k_marks = ",".join("?" for _ in kind_filter)
                    params: tuple[object, ...] = (*chunk, *kind_filter)
                    where = f"digest IN ({d_marks}) AND kind IN ({k_marks})"
                else:
                    params = tuple(chunk)
                    where = f"digest IN ({d_marks})"
                for (kind,) in self._db.execute(
                    f"SELECT kind FROM signatures WHERE {where}", params
                ).fetchall():
                    removed[kind] += 1
                self._db.execute(f"DELETE FROM signatures WHERE {where}", params)
        if removed:
            self._invalidate()
        return dict(removed)

    def prune_policy(
        self,
        *,
        keep_kinds: Collection[str] | None = None,
        min_person_words: int = 2,
        min_secret_length: int = 8,
    ) -> dict[str, int]:
        if self._read_only:
            raise ValueError("Signature store is read-only")
        clauses: list[str] = []
        params: list[object] = []
        if keep_kinds is not None:
            allowed = tuple(dict.fromkeys(keep_kinds))
            if allowed:
                marks = ",".join("?" for _ in allowed)
                clauses.append(f"kind NOT IN ({marks})")
                params.extend(allowed)
            else:
                clauses.append("1=1")
        if min_person_words > 1:
            clauses.append("(kind = 'PERSON' AND words < ?)")
            params.append(min_person_words)
        if min_secret_length > _MIN_CHARS:
            clauses.append("(kind = 'SECRET' AND length < ?)")
            params.append(min_secret_length)
        if not clauses:
            return {}
        where = " OR ".join(clauses)
        removed: Counter[str] = Counter()
        with self._db:
            for kind, count in self._db.execute(
                f"SELECT kind, COUNT(*) FROM signatures WHERE {where} GROUP BY kind",
                params,
            ).fetchall():
                removed[kind] += int(count)
            if removed:
                self._db.execute(f"DELETE FROM signatures WHERE {where}", params)
        if removed:
            self._invalidate()
        return dict(removed)

    @staticmethod
    def _cost(kinds: tuple[str, ...]) -> int:
        # Conservative accounting includes OrderedDict nodes, digest, tuple and strings.
        return 384 + sum(128 + 4 * len(kind) for kind in kinds)

    def _remember(self, digest: bytes, kinds: tuple[str, ...]) -> None:
        cost = self._cost(kinds)
        if cost > self._budget:
            return
        while self.cache_size + cost > self._budget:
            _, removed = self._cache.popitem(last=False)
            self.cache_size -= self._cost(removed)
        self._cache[digest] = kinds
        self.cache_size += cost

    def _lookup(self, digests: list[bytes]) -> dict[bytes, tuple[str, ...]]:
        found = {}
        missing = []
        for digest in dict.fromkeys(digests):
            if digest in self._cache:
                self._cache.move_to_end(digest)
                found[digest] = self._cache[digest]
            else:
                missing.append(digest)
        if missing:
            rows: dict[bytes, list[str]] = {}
            placeholders = ",".join("?" for _ in missing)
            for digest, kind in self._db.execute(
                f"SELECT digest,kind FROM signatures WHERE digest IN ({placeholders})",
                missing,
            ):
                rows.setdefault(digest, []).append(kind)
            for digest in missing:
                kinds = tuple(rows.get(digest, ()))
                found[digest] = kinds
                self._remember(digest, kinds)
        return found

    def _load_index(self) -> None:
        """Build an all-or-nothing positive index within the existing cache budget.

        It contains only the persisted keyed digests and entity types. Large
        stores retain the bounded SQLite/LRU path. Never publish a partial index:
        an absent digest is conclusive only when every row was loaded.
        """
        if not self._budget or not self._shapes:
            return
        # Decide whether a full index could fit before transferring rows or
        # allocating Python digest/type objects. COUNT is bounded by the row cap;
        # each row costs at least 128 bytes in the conservative accounting.
        row_limit = min(_INDEX_MAX_ROWS, self._budget // 128)
        if not row_limit:
            return
        count = self._db.execute(
            "SELECT COUNT(*) FROM (SELECT 1 FROM signatures LIMIT ?)", (row_limit + 1,)
        ).fetchone()[0]
        if count > row_limit:
            return
        index: dict[bytes, tuple[str, ...]] = {}
        cost = 0
        cursor = self._db.execute(
            "SELECT digest,kind FROM signatures ORDER BY digest,kind LIMIT ?",
            (_INDEX_MAX_ROWS + 1,),
        )
        try:
            for count, (digest, kind) in enumerate(cursor, 1):
                if count > _INDEX_MAX_ROWS:
                    return
                previous = index.get(digest, ())
                kinds = (*previous, kind)
                cost += self._cost(kinds) - (self._cost(previous) if previous else 0)
                if cost > self._budget:
                    return
                index[digest] = kinds
        finally:
            cursor.close()
        self._cache.clear()
        self._index = index
        self.cache_size = cost

    def _detect_indexed(self, text: str, index: dict[bytes, tuple[str, ...]]) -> list[PIIEntity]:
        entities = []
        memo: dict[int, tuple[int, int, tuple[str, ...]]] = {}
        for start, end in _matching_candidates(text, self._shapes):
            value = text[start:end]
            key = hash(value)
            cached = memo.get(key)
            if (
                cached is not None
                and len(value) == cached[1] - cached[0]
                and text.startswith(value, cached[0], cached[1])
            ):
                kinds = cached[2]
            else:
                kinds = index.get(hmac.digest(self._key, value.encode(), "sha256"), ())
                if len(memo) < _SCAN_MEMO_LIMIT:
                    memo.setdefault(key, (start, end, kinds))
            for kind in kinds:
                entities.append(PIIEntity(kind, value, start, end, 0.9, "signature"))
        return sorted(entities, key=lambda e: (e.start, e.end, e.entity_type))

    def detect(self, text: str) -> list[PIIEntity]:
        while True:
            generation = self.revision
            if self._indexed_generation != generation:
                self._load_index()
                if self.revision != generation:
                    continue
                self._indexed_generation = generation
            if not self._shapes:
                entities: list[PIIEntity] = []
            elif self._index is not None:
                entities = self._detect_indexed(text, self._index)
            else:
                entities = self._detect_batched(text)
            # An external writer can commit between shape/index reads or while
            # candidates are scanned. Discard the obsolete verdict and retry.
            if self.revision == generation:
                return entities

    def _detect_batched(self, text: str) -> list[PIIEntity]:
        entities: list[PIIEntity] = []
        batch: list[tuple[int, int, int, bytes]] = []
        # A bounded memo exists only for this scan. It stores salted Python
        # hashes, offsets and types (not strings); verify exact equality against
        # the live text before reusing either a digest or a negative verdict.
        # Hash collisions can only cause extra work, never a wrong match.
        memo: dict[int, tuple[int, int, tuple[str, ...]]] = {}
        pending: dict[int, tuple[int, int, bytes]] = {}

        def same(value: str, start: int, end: int) -> bool:
            return len(value) == end - start and text.startswith(value, start, end)

        def hits(start: int, end: int, kinds: tuple[str, ...]) -> None:
            for kind in kinds:
                entities.append(PIIEntity(kind, text[start:end], start, end, 0.9, "signature"))

        def flush() -> None:
            found = self._lookup([digest for _, _, _, digest in batch])
            for start, end, key, digest in batch:
                kinds = found[digest]
                if len(memo) < _SCAN_MEMO_LIMIT:
                    memo.setdefault(key, (start, end, kinds))
                if kinds:
                    hits(start, end, kinds)
            batch.clear()
            pending.clear()

        for start, end in _matching_candidates(text, self._shapes):
            value = text[start:end]
            key = hash(value)
            cached = memo.get(key)
            if cached is not None and same(value, cached[0], cached[1]):
                if cached[2]:
                    hits(start, end, cached[2])
                continue
            flight = pending.get(key)
            if flight is not None and same(value, flight[0], flight[1]):
                digest = flight[2]
            else:
                digest = hmac.digest(self._key, value.encode(), "sha256")
                pending[key] = (start, end, digest)
            batch.append((start, end, key, digest))
            if len(batch) == _BATCH:
                flush()
        if batch:
            flush()
        return sorted(entities, key=lambda e: (e.start, e.end, e.entity_type))

    def close(self) -> None:
        self._cache.clear()
        self._index = None
        self._indexed_generation = -1
        self.cache_size = 0
        self._key = b""
        self._db.close()

    def __enter__(self) -> SignatureStore:
        return self

    def __exit__(self, *args: type[BaseException] | BaseException | TracebackType | None) -> None:
        self.close()
