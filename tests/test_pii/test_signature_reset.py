import sqlite3

import pytest
from click.testing import CliRunner
from filelock import FileLock

from privaite.cli import main
from privaite.pii.entity import PIIEntity
from privaite.pii.learning_queue import DiskLearningQueue
from privaite.pii.signature_reset import reset_legacy_signatures
from privaite.pii.signatures import SignatureStore


@pytest.fixture
def state(tmp_path):
    db, key = tmp_path / "signatures.db", tmp_path / "key"
    key.write_bytes(b"x" * 32)
    with SignatureStore(str(db), key.read_bytes()) as store:
        store.learn("testvalue", [PIIEntity("LOCATION", "testvalue", 0, 9, 0.99, "test")])
    return db, key


def test_preview_reset_and_repeat(state, tmp_path):
    db, key = state
    backup = tmp_path / "backup.db"
    assert reset_legacy_signatures(db, key)["total"] == 1
    assert reset_legacy_signatures(db, key, backup)["applied"]
    with SignatureStore(str(backup), key.read_bytes(), read_only=True) as saved:
        assert saved.counts_by_kind() == {"LOCATION": 1}
    with SignatureStore(str(db), key.read_bytes()) as store:
        assert store.counts_by_kind() == {}
        store.learn("otherword", [PIIEntity("LOCATION", "otherword", 0, 9, 0.99, "test")])
    assert reset_legacy_signatures(db, key, tmp_path / "second.db")["already_done"]
    with SignatureStore(str(db), key.read_bytes(), read_only=True) as store:
        assert store.counts_by_kind() == {"LOCATION": 1}


def test_cli_requires_confirmation(state, tmp_path):
    db, key = state
    args = [
        "signatures",
        "reset-legacy",
        "--database",
        str(db),
        "--key-file",
        str(key),
        "--backup",
        str(tmp_path / "backup"),
        "--stopped",
    ]
    result = CliRunner().invoke(main, args, input="n\n")
    assert result.exit_code != 0
    assert reset_legacy_signatures(db, key)["total"] == 1


def test_nonempty_queue_refused(state, tmp_path):
    db, key = state
    queue_path = DiskLearningQueue.path_for(db)
    queue = DiskLearningQueue(queue_path, key.read_bytes())
    queue.put("test", "en", (), queue.digest("test", "en"))
    queue.close()
    with pytest.raises(ValueError, match="not empty"):
        reset_legacy_signatures(db, key, tmp_path / "backup")
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(*) FROM signatures").fetchone()[0] == 1


def test_busy_learner_and_wrong_key_refused(state, tmp_path):
    db, key = state
    queue = DiskLearningQueue(DiskLearningQueue.path_for(db), key.read_bytes())
    try:
        with pytest.raises(Exception):
            reset_legacy_signatures(db, key, tmp_path / "busy.db")
    finally:
        queue.close()
    wrong = tmp_path / "wrong-key"
    wrong.write_bytes(b"y" * 32)
    with pytest.raises(ValueError):
        reset_legacy_signatures(db, wrong, tmp_path / "wrong.db")
    assert reset_legacy_signatures(db, key)["total"] == 1


def test_existing_backup_is_not_overwritten(state, tmp_path):
    db, key = state
    backup = tmp_path / "backup.db"
    backup.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        reset_legacy_signatures(db, key, backup)
    assert backup.read_bytes() == b"existing"
    assert reset_legacy_signatures(db, key)["total"] == 1


def test_backup_failure_does_not_delete_signatures(state, tmp_path, monkeypatch):
    db, key = state
    backup = tmp_path / "backup.db"

    def fail(*args, **kwargs):
        raise OSError("simulated snapshot failure")

    monkeypatch.setattr("privaite.pii.signature_reset.sqlite3.connect", fail)
    with pytest.raises(OSError):
        reset_legacy_signatures(db, key, backup)
    monkeypatch.undo()
    assert reset_legacy_signatures(db, key)["total"] == 1
    assert not backup.exists()


def test_delete_failure_rolls_back_and_preserves_backup(state, tmp_path):
    db, key = state
    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TRIGGER fail_reset BEFORE DELETE ON signatures "
            "BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END"
        )
    backup = tmp_path / "backup.db"
    with pytest.raises(sqlite3.IntegrityError):
        reset_legacy_signatures(db, key, backup)
    assert backup.exists()
    with SignatureStore(str(backup), key.read_bytes(), read_only=True) as saved:
        assert saved.counts_by_kind() == {"LOCATION": 1}
    result = reset_legacy_signatures(db, key)
    assert result["total"] == 1
    assert not result["already_done"]


def test_reset_lock_prevents_concurrent_resets(state, tmp_path):
    db, key = state
    with FileLock(str(db) + ".reset.lock", timeout=0):
        with pytest.raises(Exception):
            reset_legacy_signatures(db, key, tmp_path / "backup.db")
    assert reset_legacy_signatures(db, key)["total"] == 1
