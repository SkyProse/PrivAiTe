import io
import json

import pytest

from privaite.pii.adaptive_import import training_texts


def row(session, text):
    return json.dumps({"session": session, "text": text}).encode() + b"\n"


def test_whole_session_holdout():
    stream = io.BytesIO(row(1, "training") + row(1, "training again") + row(2, "holdout"))
    assert list(training_texts(stream, cutoff=2)) == ["training", "training again"]


@pytest.mark.parametrize(
    "data", [b'{"text":"private"}\n', b"x" * 100, row(2, "holdout") + row(1, "out of order")]
)
def test_invalid_input(data):
    with pytest.raises(ValueError, match="Invalid import record"):
        list(training_texts(io.BytesIO(data), cutoff=2, max_bytes=80))


async def test_import_refuses_existing_database(tmp_path):
    from privaite.config.schema import PIIConfig
    from privaite.pii.adaptive_import import import_records

    database = tmp_path / "existing.db"
    database.write_bytes(b"existing data")
    key = tmp_path / "key"
    key.write_bytes(b"a" * 32)
    with pytest.raises(FileExistsError):
        await import_records(
            PIIConfig(preset="minilm"),
            io.BytesIO(),
            database=database,
            key_file=key,
            cutoff=2,
        )
    assert database.read_bytes() == b"existing data"
