from __future__ import annotations

import re
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType
from typing import Any

# The shape of an issued numbered placeholder (<PERSON_1>, <EMAIL_ADDRESS_12>).
# The type part is loose on purpose (any run without brackets): a custom entity
# type is a free-form name, and a missed literal is a collision while a junk
# match only reserves a string no placeholder would ever take.
PLACEHOLDER_LITERAL = re.compile(r"<([^<>]{1,100}?)_(\d+)>")


@lru_cache(maxsize=65536)
def is_placeholder(fake: str) -> bool:
    return PLACEHOLDER_LITERAL.fullmatch(fake) is not None


@dataclass
class PIIMapping:
    _original_to_fake: dict[str, str] = field(default_factory=dict)
    _fake_to_original: dict[str, str] = field(default_factory=dict)
    _entity_types: dict[str, str] = field(default_factory=dict)
    _type_counters: dict[str, int] = field(default_factory=dict)
    # Placeholder-shaped strings that were already in the request. The restore
    # replaces every occurrence of an issued placeholder, so issuing one of
    # these would write a real value into the client's own "<PERSON_1>" (a test
    # fixture, a template variable, or a planted "?to=<EMAIL_ADDRESS_1>").
    _reserved: set[str] = field(default_factory=set)
    _known: dict[str, str] = field(default_factory=dict)
    _non_placeholder_fakes: int = 0

    def _count_fake(self, fake: str) -> None:
        if fake and fake not in self._fake_to_original and not is_placeholder(fake):
            self._non_placeholder_fakes += 1

    def add(self, original: str, fake: str, entity_type: str) -> None:
        self._original_to_fake[original] = fake
        self._count_fake(fake)
        self._fake_to_original[fake] = original
        self._entity_types[original] = entity_type
        self._type_counters[entity_type] = self._type_counters.get(entity_type, 0) + 1

    def note(self, original: str, entity_type: str) -> None:
        # Record a detection for stats/counting WITHOUT a reversible substitution.
        # Used by lossy methods (mask, redact): they must never be restored, and
        # two different originals that mask to the same string ("****") must not
        # collide in the reverse map and cross-restore each other's PII. Counts
        # once per unique original, matching add()'s semantics, so /stats does not
        # inflate when the same value is masked at several positions.
        if original not in self._entity_types:
            self._type_counters[entity_type] = self._type_counters.get(entity_type, 0) + 1
        self._entity_types[original] = entity_type

    def add_literal(self, literal: str, fake: str) -> None:
        # A placeholder-shaped string from the input that an earlier text of the
        # same request already got issued as a placeholder. It is sent as a
        # fresh placeholder and restored to itself. Not a detection: it stays
        # out of the type counts and /stats.
        self._original_to_fake[literal] = fake
        self._count_fake(fake)
        self._fake_to_original[fake] = literal

    def reserve(self, value: Any, _seen: set[int] | None = None) -> None:
        """Reserve every placeholder-shaped string in value (a string or a
        JSON-like tree, dict keys included) so no placeholder issued for this
        request can equal it. Read only: value is not modified. An in-process
        host (the LiteLLM guardrail) passes its whole request dict, which may
        hold a container twice or reference itself: each is walked once."""
        if isinstance(value, str):
            self._reserved.update(m.group(0) for m in PLACEHOLDER_LITERAL.finditer(value))
            return
        if not isinstance(value, (dict, list, tuple)):
            return
        seen = set() if _seen is None else _seen
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, dict):
            for key, item in value.items():
                self.reserve(key, seen)
                self.reserve(item, seen)
        else:
            for item in value:
                self.reserve(item, seen)

    def is_taken(self, fake: str) -> bool:
        return fake in self._reserved or fake in self._fake_to_original

    def numbered_placeholder(self, entity_type: str, original: str | None = None) -> str:
        idx = self.next_index(entity_type)
        while self.is_taken(f"<{entity_type}_{idx}>"):
            idx += 1
        return f"<{entity_type}_{idx}>"

    def next_index(self, entity_type: str) -> int:
        return self._type_counters.get(entity_type, 0) + 1

    def get_fake(self, original: str) -> str | None:
        return self._original_to_fake.get(original)

    def get_original(self, fake: str) -> str | None:
        return self._fake_to_original.get(fake)

    def has_original(self, original: str) -> bool:
        return original in self._original_to_fake

    def get_all_fakes(self) -> dict[str, str]:
        return dict(self._fake_to_original)

    def fakes_view(self) -> Mapping[str, str]:
        """The issued fakes without a copy; read only."""
        return MappingProxyType(self._fake_to_original)

    @property
    def all_placeholders(self) -> bool:
        """True when every issued fake is a numbered placeholder."""
        return self._non_placeholder_fakes == 0

    def get_entity_type(self, original: str) -> str | None:
        return self._entity_types.get(original)

    def remember(self, value: str, entity_type: str) -> None:
        # A value the engine propagates to the rest of the request (see
        # PIIEngine._with_known_values). Kept apart from _entity_types, which a
        # later detection of the same string under another type overwrites.
        self._known.setdefault(value, entity_type)

    def known_values(self) -> dict[str, str]:
        return dict(self._known)

    def entity_type_counts(self) -> dict[str, int]:
        # Per-type detection counts, including lossy mask/redact ones that never
        # enter the reversible map. Used for /stats.
        return dict(self._type_counters)

    @property
    def has_detections(self) -> bool:
        # True if ANY PII was detected (reversible or lossy). is_empty only tracks
        # reversible substitutions, so a mask-only request is is_empty but not this.
        return bool(self._entity_types)

    @property
    def alias_count(self) -> int:
        return len(self._fake_to_original)

    @property
    def count(self) -> int:
        return len(self._original_to_fake)

    @property
    def is_empty(self) -> bool:
        return len(self._original_to_fake) == 0


# Only server-side anonymization scopes set this; dry runs and embedded hosts
# continue to create ordinary request-local maps.
request_mapping: ContextVar[PIIMapping | None] = ContextVar("request_mapping", default=None)


def new_request_mapping() -> PIIMapping:
    mapping = request_mapping.get()
    return mapping if mapping is not None else PIIMapping()
