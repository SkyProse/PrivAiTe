from __future__ import annotations

import hmac
import json
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from privaite.config.schema import PIIConfig, SessionRestoreConfig
from privaite.pii.mapping import PLACEHOLDER_LITERAL, PIIMapping

History = dict[str, tuple[str, str, float]]
NewEntries = dict[str, tuple[str, str]]
_MAX_SESSION_BYTES = 4 * 1024 * 1024


class SessionRestoreStore:
    """Shared encrypted local history; only scoped hashes and timestamps are indexed."""

    def __init__(self, config: SessionRestoreConfig) -> None:
        assert config.database and config.key_file
        self.path = Path(config.database).resolve()
        key_path = Path(config.key_file).resolve()
        if self.path == key_path:
            raise ValueError("Session restore database and key must be separate")
        key = key_path.read_bytes()
        if len(key) < 32:
            raise ValueError("Invalid session restore key")
        self._key = hmac.digest(key, b"privaite/session-restore/v1/scope", "sha256")
        self._cipher = AESGCM(hmac.digest(key, b"privaite/session-restore/v1/encryption", "sha256"))
        self._ttl = config.ttl_seconds
        self._lock = threading.Lock()
        self._cache: OrderedDict[bytes, tuple[bytes, float, History]] = OrderedDict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                os.close(fd)
            except FileExistsError:
                pass
        self._db = sqlite3.connect(self.path, timeout=5, check_same_thread=False)
        try:
            self._db.execute("PRAGMA secure_delete=ON")
            self._db.execute("PRAGMA synchronous=FULL")
            with self._db:
                self._db.execute("BEGIN IMMEDIATE")
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY, keycheck BLOB)"
                )
                check = hmac.digest(self._key, b"identity", "sha256")
                self._db.execute("INSERT OR IGNORE INTO identity VALUES (1, ?)", (check,))
                actual = self._db.execute("SELECT keycheck FROM identity WHERE id=1").fetchone()[0]
                if not hmac.compare_digest(actual, check):
                    raise ValueError("Session restore key mismatch")
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS sessions (scope BLOB PRIMARY KEY, "
                    "revision BLOB NOT NULL)"
                )
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS mappings (scope BLOB NOT NULL, "
                    "alias BLOB NOT NULL, "
                    "updated REAL NOT NULL, payload BLOB NOT NULL, PRIMARY KEY(scope, alias))"
                )
                self._db.execute("CREATE INDEX IF NOT EXISTS session_expiry ON mappings(updated)")
            self.prune()
        except BaseException:
            self._db.close()
            raise

    def scope(self, headers: Any, policy: PIIConfig) -> bytes:
        explicit = headers.get("x-privaite-session")
        if explicit is not None and not re.fullmatch(r"[0-9a-f]{64}", explicit):
            raise ValueError("Invalid local session key")
        identity = ("local", explicit or "shared")
        # A changed redaction/block policy cannot resurrect older mappings.
        policy_id = (
            policy.anonymization.model_dump(mode="json"),
            sorted(policy.block_entities),
            [item.model_dump(mode="json") for item in policy.allow_list],
        )
        return hmac.digest(
            self._key, json.dumps((identity, policy_id), sort_keys=True).encode(), "sha256"
        )

    def _alias(self, fake: str) -> bytes:
        return hmac.digest(self._key, b"alias:" + fake.encode(), "sha256")

    def _remember(self, scope: bytes, revision: bytes, history: History) -> None:
        expiry = min((value[2] + self._ttl for value in history.values()), default=0.0)
        self._cache[scope] = (revision, expiry, history)
        self._cache.move_to_end(scope)
        while len(self._cache) > 8:
            self._cache.popitem(last=False)

    def _read(self, scope: bytes, now: float) -> tuple[bytes | None, History]:
        row = self._db.execute("SELECT revision FROM sessions WHERE scope=?", (scope,)).fetchone()
        if row is None:
            self._cache.pop(scope, None)
            return None, {}
        revision = row[0]
        cached = self._cache.get(scope)
        if cached and cached[0] == revision and now < cached[1]:
            self._cache.move_to_end(scope)
            return revision, cached[2]
        history: History = {}
        total_bytes = 0
        for alias, updated, payload in self._db.execute(
            "SELECT alias, updated, payload FROM mappings WHERE scope=? AND updated>?",
            (scope, now - self._ttl),
        ):
            total_bytes += len(payload)
            if total_bytes > _MAX_SESSION_BYTES:
                raise ValueError("Session restore capacity exceeded")
            fake, original, entity_type = json.loads(
                self._cipher.decrypt(payload[:12], payload[12:], scope + alias)
            )
            if not hmac.compare_digest(alias, self._alias(fake)):
                raise ValueError("Session restore alias mismatch")
            history[fake] = (original, entity_type, updated)
        self._remember(scope, revision, history)
        return revision, history

    def begin(self, scope: bytes, raw: Any) -> SessionMapping:
        with self._lock, self._db:
            self._db.execute("BEGIN")
            _, history = self._read(scope, time.time())
        return SessionMapping(scope, self._key, history, raw)

    def _refresh_revision(self, scope: bytes) -> bytes | None:
        if not self._db.execute(
            "SELECT 1 FROM mappings WHERE scope=? LIMIT 1", (scope,)
        ).fetchone():
            self._db.execute("DELETE FROM sessions WHERE scope=?", (scope,))
            return None
        revision = os.urandom(16)
        self._db.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?)", (scope, revision))
        return revision

    def finish(self, mapping: SessionMapping, persist: bool = True) -> PIIMapping:
        if persist:
            scope = mapping.scope
            now = time.time()
            with self._lock:
                with self._db:
                    self._db.execute("BEGIN IMMEDIATE")
                    revision, latest = self._read(scope, now)
                    merged = dict(latest)
                    changed = bool(
                        self._db.execute(
                            "DELETE FROM mappings WHERE scope=? AND updated<=?",
                            (scope, now - self._ttl),
                        ).rowcount
                    )
                    for fake, value in latest.items():
                        if value[0] in mapping.irreversible:
                            self._db.execute(
                                "DELETE FROM mappings WHERE scope=? AND alias=?",
                                (scope, self._alias(fake)),
                            )
                            del merged[fake]
                            changed = True
                    for fake, (original, entity_type) in mapping.new_entries.items():
                        if original in mapping.irreversible:
                            continue
                        previous = merged.get(fake)
                        alias = self._alias(fake)
                        if previous is not None:
                            if previous[:2] != (original, entity_type):
                                raise ValueError("Session placeholder collision")
                            if now - previous[2] < min(60, self._ttl / 10):
                                continue
                            self._db.execute(
                                "UPDATE mappings SET updated=? WHERE scope=? AND alias=?",
                                (now, scope, alias),
                            )
                        else:
                            nonce = os.urandom(12)
                            plain = json.dumps(
                                (fake, original, entity_type), ensure_ascii=False
                            ).encode()
                            if len(plain) > _MAX_SESSION_BYTES:
                                raise ValueError("Session restore capacity exceeded")
                            encrypted = nonce + self._cipher.encrypt(nonce, plain, scope + alias)
                            self._db.execute(
                                "INSERT INTO mappings VALUES (?, ?, ?, ?)",
                                (scope, alias, now, encrypted),
                            )
                        merged[fake] = (original, entity_type, now)
                        changed = True
                    if changed:
                        size = self._db.execute(
                            "SELECT COALESCE(SUM(length(payload)), 0) FROM mappings WHERE scope=?",
                            (scope,),
                        ).fetchone()[0]
                        if size > _MAX_SESSION_BYTES:
                            raise ValueError("Session restore capacity exceeded")
                        revision = self._refresh_revision(scope)
                if revision is not None:
                    self._remember(scope, revision, merged)
                else:
                    self._cache.pop(scope, None)
        return mapping.for_restore(merged) if persist else PIIMapping()

    def prune(self) -> None:
        cutoff = time.time() - self._ttl
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            scopes = [
                row[0]
                for row in self._db.execute(
                    "SELECT DISTINCT scope FROM mappings WHERE updated<=?", (cutoff,)
                )
            ]
            self._db.execute("DELETE FROM mappings WHERE updated<=?", (cutoff,))
            for scope in scopes:
                self._refresh_revision(scope)
                self._cache.pop(scope, None)
            for scope in list(self._cache):
                if self._cache[scope][1] <= time.time():
                    del self._cache[scope]

    def close(self) -> None:
        with self._lock:
            self._cache.clear()
            self._db.close()


def _plain_body(raw: Any) -> Any:
    """A signed assistant thinking field is previous provider context, not a
    fresh literal from the user. Never change the actual block or its signature.
    Other occurrences (even in system/tools) remain protected literals.
    """
    if not isinstance(raw, dict):
        return raw
    if isinstance(raw.get("input"), list):
        items = raw["input"]
        plain = [
            {k: v for k, v in item.items() if k != "summary"}
            if isinstance(item, dict) and "role" not in item and item.get("type") == "reasoning"
            else item
            for item in items
        ]
        return {**raw, "input": plain} if plain != items else raw
    if not isinstance(raw.get("messages"), list):
        return raw
    messages = []
    changed = False
    for message in raw["messages"]:
        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or not isinstance(message.get("content"), list)
        ):
            messages.append(message)
            continue
        blocks = []
        for block in message["content"]:
            if (
                isinstance(block, dict)
                and block.get("type") == "thinking"
                and isinstance(block.get("signature"), str)
                and block["signature"]
            ):
                blocks.append({name: value for name, value in block.items() if name != "thinking"})
                changed = True
            else:
                blocks.append(block)
        messages.append({**message, "content": blocks})
    return {**raw, "messages": messages} if changed else raw


class SessionMapping(PIIMapping):
    """History never enters the detection, propagation or request statistics map."""

    def __init__(self, scope: bytes, key: bytes, history: History, raw: Any) -> None:
        super().__init__()
        self.scope = scope
        self._key = key
        self._history = history
        self.new_entries: NewEntries = {}
        self.irreversible: set[str] = set()
        plain_body = _plain_body(raw) if history else raw
        self._opaque_only: set[str] = set()
        if plain_body is not raw:
            plain = PIIMapping()
            plain.reserve(plain_body)
            self.reserve(raw)
            self._opaque_only = self._reserved - plain._reserved

    def reserve(self, value: Any, _seen: set[int] | None = None) -> None:
        super().reserve(value, _seen)
        if isinstance(value, str) and _seen is None and hasattr(self, "_opaque_only"):
            self._opaque_only.difference_update(
                m.group(0) for m in PLACEHOLDER_LITERAL.finditer(value)
            )

    def numbered_placeholder(self, entity_type: str, original: str | None = None) -> str:
        if original is None:
            return super().numbered_placeholder(entity_type)
        attempt = 0
        while True:
            material = json.dumps((entity_type, original, attempt), ensure_ascii=False).encode()
            number = int.from_bytes(
                hmac.digest(self._key, self.scope + material, "sha256")[:12], "big"
            )
            fake = f"<{entity_type}_{number}>"
            value = (original, entity_type)
            record = self._history.get(fake)
            previous = record[:2] if record is not None else None
            if (
                (previous is None or previous == value)
                and self.get_original(fake) is None
                and (
                    fake not in self._reserved or (previous == value and fake in self._opaque_only)
                )
            ):
                self.new_entries[fake] = value
                return fake
            attempt += 1

    def note(self, original: str, entity_type: str) -> None:
        super().note(original, entity_type)
        self.irreversible.add(original)

    def for_restore(self, history: History | None = None) -> PIIMapping:
        result = PIIMapping()
        history = self._history if history is None else history
        for fake, (original, entity_type, _) in history.items():
            if original not in self.irreversible and (
                fake not in self._reserved or fake in self._opaque_only
            ):
                result.add(original, fake, entity_type)
        for fake, original in self.get_all_fakes().items():
            if original not in self.irreversible:
                result.add(original, fake, self.get_entity_type(original) or "")
        return result
