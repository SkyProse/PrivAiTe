import sqlite3
from datetime import UTC, datetime, timedelta

from privaite.pii.entity import PIIEntity
from privaite.pii.signature_backups import backup_signatures
from privaite.pii.signatures import SignatureStore


def test_snapshot_is_consistent_while_source_is_open(tmp_path):
    source = tmp_path / "active.db"
    target = tmp_path / "backups"
    key = b"a" * 32
    value = "Fictitious Example"
    now = datetime(2026, 12, 10, 12, tzinfo=UTC)
    with SignatureStore(str(source), key) as store:
        store.learn(value, [PIIEntity("PERSON", value, 0, len(value), 0.95, "model")])
        backup_signatures(source, target, now)
        for tier in ("hourly", "daily", "weekly"):
            (snapshot,) = (target / tier).glob("*.db")
            with sqlite3.connect(snapshot) as db:
                assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
                assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
            assert value.encode() not in snapshot.read_bytes()
            # Verify the backup format with a temporary restore, not the snapshot itself.
            restore = tmp_path / f"restore-{tier}.db"
            restore.write_bytes(snapshot.read_bytes())
            with SignatureStore(str(restore), key) as restored:
                assert restored.detect(value)[0].entity_type == "PERSON"


def test_retention_and_same_period_idempotence(tmp_path):
    source = tmp_path / "active.db"
    target = tmp_path / "backups"
    with SignatureStore(str(source), b"a" * 32):
        now = datetime(2026, 12, 10, 12, tzinfo=UTC)
        for i in range(35):
            backup_signatures(source, target, now + timedelta(days=i))
        backup_signatures(source, target, now + timedelta(days=34))
        assert len(list((target / "hourly").glob("*.db"))) == 24
        assert len(list((target / "daily").glob("*.db"))) == 7
        assert len(list((target / "weekly").glob("*.db"))) == 4
        assert not list(target.rglob("*.partial"))
