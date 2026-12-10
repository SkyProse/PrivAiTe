"""Offline import of operator-attributed, chronologically ordered session records."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from privaite.config.schema import PIIConfig
from privaite.pii.engine import PIIEngine


def training_texts(stream: BinaryIO, cutoff: int, max_bytes: int = 512 * 1024) -> Iterator[str]:
    previous = 0
    while line := stream.readline(max_bytes + 1):
        try:
            if len(line) > max_bytes:
                raise ValueError
            record = json.loads(line)
            session, text = record["session"], record["text"]
            if type(session) is not int or session < max(previous, 1) or not isinstance(text, str):
                raise ValueError
        except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
            raise ValueError("Invalid import record") from None
        previous = session
        if session < cutoff:
            yield text


async def import_records(
    config: PIIConfig, stream: BinaryIO, *, database: Path, key_file: Path, cutoff: int
) -> dict:
    if cutoff <= 1:
        raise ValueError("Import requires a positive training interval")
    if config.adaptive.database and database.resolve() == Path(config.adaptive.database).resolve():
        raise ValueError("Import destination must differ from the configured database")
    if database.resolve() == key_file.resolve():
        raise ValueError("Import destination must differ from the key file")
    config = config.model_copy(deep=True)
    config.adaptive = type(config.adaptive)(
        enabled=True, database=str(database), key_file=str(key_file), learning=True, pre_scan=True
    )
    config.validate_adaptive()
    if len(key_file.read_bytes()) != 32:
        raise ValueError("Invalid signature key")
    # Never append to an existing database, including an active production DB.
    with database.open("xb"):
        pass
    engine = PIIEngine(config)
    count = 0
    try:
        await engine.initialize()
        learner = engine._learner
        assert learner is not None
        for text in training_texts(stream, cutoff):
            await engine.scrub_document(text)
            await learner.drain()
            if learner.errors or learner.dropped:
                raise ValueError("Import learning failed")
            count += 1
        return {"training_records": count, **learner.stats()}
    finally:
        await engine.shutdown()
