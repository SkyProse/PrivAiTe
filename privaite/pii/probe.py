from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter

SCRUB_STEPS = ("detect_ms", "known_ms", "anonymize_ms", "submit_ms")


@dataclass
class ScrubProbe:
    texts: int = 0
    chars: int = 0
    max_chars: int = 0
    steps: dict[str, float] = field(default_factory=lambda: dict.fromkeys(SCRUB_STEPS, 0.0))
    slowest_chars: int = 0
    slowest_ms: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    miss_chars: int = 0
    flight_joins: int = 0

    def text(self, chars: int) -> None:
        self.texts += 1
        self.chars += chars
        self.max_chars = max(self.max_chars, chars)

    def finish_text(self, chars: int, elapsed_ms: float) -> None:
        if elapsed_ms > self.slowest_ms:
            self.slowest_ms = elapsed_ms
            self.slowest_chars = chars

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            self.steps[name] += (perf_counter() - start) * 1000


scrub_probe: ContextVar[ScrubProbe | None] = ContextVar("scrub_probe", default=None)


def probe_step(probe: ScrubProbe | None, name: str) -> AbstractContextManager[None]:
    return probe.step(name) if probe is not None else nullcontext()
