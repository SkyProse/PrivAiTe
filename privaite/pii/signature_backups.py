"""Consistent, rotating SQLite snapshots for a local signature store."""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

_PERIODS = {
    "hourly": ("%Y-%m-%d-%H", 24, r"\d{4}-\d{2}-\d{2}-\d{2}\.db"),
    "daily": ("%Y-%m-%d", 7, r"\d{4}-\d{2}-\d{2}\.db"),
    "weekly": ("%G-W%V", 4, r"\d{4}-W\d{2}\.db"),
}


def _publish(source: Path, destination: Path) -> None:
    fd, name = tempfile.mkstemp(prefix=".", suffix=".partial", dir=destination.parent)
    partial = Path(name)
    try:
        with os.fdopen(fd, "wb") as output, source.open("rb") as input_file:
            shutil.copyfileobj(input_file, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def backup_signatures(source: Path, target: Path, now: datetime | None = None) -> int:
    """Publish at most one verified snapshot per UTC period, then rotate each tier.

    A separate read-only connection sees a consistent snapshot even when the
    learner writes to the live WAL. No active database files are synchronized.
    """
    now = (now or datetime.now(UTC)).astimezone(UTC)
    destinations = []
    tiers = []
    for tier, (date_format, retention, pattern) in _PERIODS.items():
        directory = target / tier
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        destination = directory / f"{now.strftime(date_format)}.db"
        if not destination.exists():
            destinations.append(destination)
        tiers.append((directory, retention, pattern))
    if destinations:
        # Build and verify in an unsynchronized temporary directory first.
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "snapshot.db"
            uri = source.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as reader:
                with closing(sqlite3.connect(snapshot)) as writer:
                    reader.backup(writer)
                    if writer.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
                        raise ValueError("Snapshot journal mode check failed")
                    if writer.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                        raise ValueError("Snapshot integrity check failed")
            for destination in destinations:
                _publish(snapshot, destination)
    for directory, retention, pattern in tiers:
        snapshots = sorted(p for p in directory.iterdir() if re.fullmatch(pattern, p.name))
        for expired in snapshots[:-retention]:
            expired.unlink()
    return len(destinations)
