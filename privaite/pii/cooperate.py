from __future__ import annotations

import asyncio
import threading
from time import perf_counter

YIELD_INTERVAL = 0.005

_state = threading.local()


async def cooperate() -> None:
    """Hand the event loop back once synchronous work has run for a while.

    Scrubbing a document whose texts are all cached, and restoring a burst of
    stream events, never wait on anything, so one request could hold the loop
    for the whole walk and delay every other request. Called between leaves
    and between events, never inside a step that must not be interleaved; one
    leaf or event that is slow in itself can still exceed the interval.

    The timestamp is per thread: a loop runs in one thread, so activity on
    another loop can neither postpone nor trigger a yield here.
    """
    now = perf_counter()
    if now - getattr(_state, "mark", 0.0) >= YIELD_INTERVAL:
        await asyncio.sleep(0)
        _state.mark = perf_counter()
