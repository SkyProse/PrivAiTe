import asyncio

import httpx
import pytest

from privaite.pii.detector_base import PIIDetector
from privaite.pii.entity import PIIEntity
from privaite.pii.learning_queue import DiskLearningQueue
from privaite.pii.learning_service import create_learning_app

VALUE = "SyntheticCredential123"


class Model(PIIDetector):
    @property
    def name(self):
        return "test-model"

    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False

    async def initialize(self):
        pass

    async def detect(self, text, language="en"):
        self.entered.set()
        await self.release.wait()
        offset = text.find(VALUE)
        if offset < 0:
            return []
        return [PIIEntity("SECRET", VALUE, offset, offset + len(VALUE), 0.95, "model")]

    async def shutdown(self):
        self.closed = True


def client_for(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local")


async def test_learning_returns_before_model_and_persists(tmp_path):
    key = tmp_path / "key" / "signatures.key"
    db = tmp_path / "db" / "signatures.db"
    model = Model()
    app = create_learning_app(db, key, model=model)
    async with app.router.lifespan_context(app), client_for(app) as client:
        try:
            response = await asyncio.wait_for(client.post("/learn", json={"text": VALUE}), 2)
            assert response.status_code == 202
            assert VALUE not in response.text
            await asyncio.wait_for(model.entered.wait(), 2)
            assert (await client.post("/check", json={"text": VALUE})).json() == {"counts": {}}
            assert (await client.get("/stats")).json()["pending_bytes"] > 0
        finally:
            model.release.set()
        await app.state.learner.drain()
        assert (await client.post("/check", json={"text": VALUE})).json() == {
            "counts": {"SECRET": 1}
        }
    assert model.closed
    assert VALUE.encode() not in db.read_bytes()
    restarted = create_learning_app(db, key, model=Model())
    async with restarted.router.lifespan_context(restarted), client_for(restarted) as client:
        assert (await client.post("/check", json={"text": VALUE})).json() == {
            "counts": {"SECRET": 1}
        }


async def test_fast_analysis_and_background_learning_share_signature_store(tmp_path):
    model = Model()
    app = create_learning_app(tmp_path / "db", tmp_path / "key", model=model)
    async with app.router.lifespan_context(app), client_for(app) as client:
        try:
            request = {"text": f"{VALUE} and contact demo@example.org"}
            first = await asyncio.wait_for(client.post("/analyze", json=request), 2)
            assert first.status_code == 200
            assert first.json()["learning"] == "accepted"
            assert first.json()["counts"].get("EMAIL_ADDRESS") == 1
            assert first.json()["counts"].get("SECRET", 0) == 0
            assert VALUE not in first.text
            await asyncio.wait_for(model.entered.wait(), 2)
            assert not model.release.is_set()
        finally:
            model.release.set()
        await app.state.learner.drain()
        second = await client.post("/analyze", json=request)
        assert second.status_code == 200
        assert second.json()["counts"] == {"SECRET": 1, "EMAIL_ADDRESS": 1}
        assert second.json()["learning"] == "duplicate"


@pytest.mark.parametrize("profile", ["fast", "standard"])
async def test_only_confident_and_well_shaped_predictions_become_shared_signatures(
    tmp_path, profile
):
    text = (
        "Fixture Role Widget Team Duty Quartz Stone Quartz await asyncio BERT NER "
        "Vellum01 Vellum99 December WeakCred123 PrivAiTe true sha256 Credential123"
    )
    model = Model()

    async def detect(source, language):
        return [
            PIIEntity(
                kind, span, source.index(span), source.index(span) + len(span), score, "model"
            )
            for span, kind, score in (
                ("Fixture Role", "PERSON", 0.79),
                ("Widget", "ORGANIZATION", 0.79),
                ("Duty", "DEMOGRAPHIC", 0.79),
                ("Quartz Stone", "PERSON", 0.8),
                ("Quartz", "PERSON", 0.95),
                ("await asyncio", "PERSON", 0.99),
                ("BERT NER", "PERSON", 0.99),
                ("Vellum01", "RECORD_ID", 0.79),
                ("Vellum99", "RECORD_ID", 0.8),
                ("December", "DATE_TIME", 0.99),
                ("WeakCred123", "SECRET", 0.74),
                ("PrivAiTe", "SECRET", 0.99),
                ("true", "SECRET", 0.99),
                ("sha256", "SECRET", 0.99),
                ("Credential123", "SECRET", 0.75),
            )
        ]

    model.detect = detect
    app = create_learning_app(
        tmp_path / "db", tmp_path / "key", model=model, foreground_profile=profile
    )
    async with app.router.lifespan_context(app), client_for(app) as client:
        assert (await client.post("/learn", json={"text": text})).status_code == 202
        await asyncio.wait_for(app.state.learner.drain(), timeout=5)
        counts = (await client.post("/check", json={"text": text})).json()["counts"]
        expected = {"PERSON": 1, "RECORD_ID": 1, "SECRET": 1}
        if profile == "standard":
            expected["DATE_TIME"] = 1
        assert counts == expected
        for rejected in ("Quartz", "await asyncio", "BERT NER", "PrivAiTe", "true", "sha256"):
            assert (await client.post("/check", json={"text": rejected})).json()["counts"] == {}
        assert (await client.get("/stats")).json()["disk_queue_jobs"] == 0


async def test_learning_service_honors_shared_pii_config_and_allow_list(tmp_path):
    from privaite.config.schema import PIIConfig

    text = "config crp4222 Claude Code Marie Dupont SyntheticCredential123"
    model = Model()

    async def detect(source, language):
        return [
            PIIEntity(
                kind, span, source.index(span), source.index(span) + len(span), score, "minilm"
            )
            for span, kind, score in (
                ("config", "CONTACT", 0.99),
                ("crp4222", "RECORD_ID", 0.99),
                ("Claude Code", "PERSON", 0.95),
                ("Marie Dupont", "PERSON", 0.85),
                ("SyntheticCredential123", "SECRET", 0.95),
            )
        ]

    model.detect = detect
    pii_cfg = PIIConfig.model_validate(
        {
            "preset": "minilm",
            "allow_list": [{"value": "Claude Code", "entity_types": ["PERSON"]}],
            "detectors": {
                "presidio": {"languages": ["en"], "nlp_engine": "blank"},
                "minilm": {
                    "enabled": True,
                    "label_mapping": {"PERSON": "PERSON", "SECRET": "SECRET"},
                },
            },
            "adaptive": {
                "enabled": True,
                "pre_scan": False,
                "foreground_profile": "fast",
                "external_learner": True,
                "shared_policy": True,
                "learning": True,
                "database_read_only": True,
                "database": str(tmp_path / "db"),
                "key_file": str(tmp_path / "key"),
            },
        }
    )
    app = create_learning_app(
        tmp_path / "db",
        tmp_path / "key",
        model=model,
        foreground_profile="fast",
        pii_config=pii_cfg,
    )
    async with app.router.lifespan_context(app), client_for(app) as client:
        assert (await client.post("/learn", json={"text": text})).status_code == 202
        await asyncio.wait_for(app.state.learner.drain(), timeout=5)
        for excluded in ("config", "crp4222", "Claude Code"):
            assert (await client.post("/check", json={"text": excluded})).json()["counts"] == {}
        assert (await client.post("/check", json={"text": "Marie Dupont"})).json()["counts"] == {
            "PERSON": 1
        }
        assert (await client.post("/check", json={"text": "SyntheticCredential123"})).json()[
            "counts"
        ] == {"SECRET": 1}


async def test_analysis_failure_does_not_echo_or_enqueue(tmp_path, monkeypatch):
    app = create_learning_app(tmp_path / "db", tmp_path / "key", model=Model())
    async with app.router.lifespan_context(app), client_for(app) as client:

        async def fail(*args):
            raise RuntimeError(VALUE)

        monkeypatch.setattr(app.state.rules, "detect", fail)
        response = await client.post("/analyze", json={"text": VALUE})
        assert response.status_code == 503
        assert VALUE not in response.text
        assert (await client.get("/stats")).json()["accepted"] == 0


async def test_invalid_or_large_inputs_do_not_echo_or_enqueue(tmp_path):
    app = create_learning_app(tmp_path / "db", tmp_path / "key", model=Model())
    async with app.router.lifespan_context(app), client_for(app) as client:
        for body in ({"text": {"bad": VALUE}}, {"text": "x", "other": VALUE}):
            result = await client.post("/learn", json=body)
            assert result.status_code == 400 and VALUE not in result.text
        result = await client.post("/learn", content=b"x" * (512 * 1024 + 1))
        assert result.status_code == 413
        assert (await client.get("/stats")).json()["accepted"] == 0


async def test_queue_limit_and_duplicate_are_distinct(tmp_path):
    model = Model()
    app = create_learning_app(tmp_path / "db", tmp_path / "key", model=model, queue_bytes=2048)
    async with app.router.lifespan_context(app), client_for(app) as client:
        try:
            assert (await client.post("/learn", json={"text": VALUE})).status_code == 202
            await asyncio.wait_for(model.entered.wait(), 2)
            assert (await client.post("/learn", json={"text": VALUE})).status_code == 409
            assert (await client.post("/learn", json={"text": "x" * 1000})).status_code == 429
            assert (await client.get("/stats")).json()["dropped"] == 1
        finally:
            model.release.set()


def test_missing_key_for_existing_database_is_rejected(tmp_path):
    db = tmp_path / "db"
    db.touch()
    key = tmp_path / "key"
    with pytest.raises(ValueError, match="key"):
        create_learning_app(db, key, model=Model())
    assert not key.exists()


async def test_initial_snapshot_created_at_startup(tmp_path):
    db, key = tmp_path / "db", tmp_path / "key"
    backups = tmp_path / "backups"
    app = create_learning_app(db, key, model=Model(), backup_dir=backups)
    async with app.router.lifespan_context(app), client_for(app) as client:
        assert (await client.get("/stats")).json()["backup_errors"] == 0
        assert len(list(backups.rglob("*.db"))) == 3


async def test_graceful_shutdown_preserves_accepted_work(tmp_path):
    model = Model()
    model.release.set()
    db, key = tmp_path / "db", tmp_path / "key"
    app = create_learning_app(db, key, model=model)
    async with app.router.lifespan_context(app), client_for(app) as client:
        assert (await client.post("/learn", json={"text": VALUE})).status_code == 202
    restarted = Model()
    restarted.release.set()
    other = create_learning_app(db, key, model=restarted)
    async with other.router.lifespan_context(other), client_for(other) as client:
        await asyncio.wait_for(other.state.learner.drain(), timeout=2)
        assert (await client.post("/check", json={"text": VALUE})).json() == {
            "counts": {"SECRET": 1}
        }


async def test_disk_backlog_survives_restart_and_is_deleted_after_processing(tmp_path):
    model = Model()
    db, key = tmp_path / "db", tmp_path / "key"
    app = create_learning_app(db, key, model=model, queue_bytes=64 * 1024)
    texts = [f"{VALUE} {i} " + "x" * 1000 for i in range(12)]
    async with app.router.lifespan_context(app), client_for(app) as client:
        try:
            for body in texts:
                assert (
                    await asyncio.wait_for(client.post("/learn", json={"text": body}), timeout=2)
                ).status_code == 202
            await asyncio.wait_for(model.entered.wait(), timeout=2)
            stats = (await client.get("/stats")).json()
            assert stats["disk_queue_jobs"] == 12
            assert stats["dropped"] == 0
            assert VALUE.encode() not in DiskLearningQueue.path_for(db).read_bytes()
        finally:
            model.release.set()
    restarted = Model()
    calls = []
    original_detect = restarted.detect

    async def record(text, language):
        calls.append(text)
        return await original_detect(text, language)

    restarted.detect = record
    restarted.release.set()
    other = create_learning_app(db, key, model=restarted)
    async with other.router.lifespan_context(other), client_for(other) as client:
        await asyncio.wait_for(other.state.learner.drain(), timeout=5)
        stats = (await client.get("/stats")).json()
        assert stats["disk_queue_jobs"] == stats["pending_bytes"] == 0
        assert stats["errors"] == 0
        assert calls and all(text in texts for text in calls)
        assert (await client.post("/check", json={"text": VALUE})).json() == {
            "counts": {"SECRET": 1}
        }
    import sqlite3

    with sqlite3.connect(DiskLearningQueue.path_for(db)) as queue:
        assert queue.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
    assert VALUE.encode() not in DiskLearningQueue.path_for(db).read_bytes()


async def test_disk_queue_retries_model_failure(tmp_path):
    model = Model()
    original_detect = model.detect
    attempts = 0

    async def fail_once(text, language):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError(VALUE)
        return await original_detect(text, language)

    model.detect = fail_once
    model.release.set()
    app = create_learning_app(tmp_path / "db", tmp_path / "key", model=model)
    async with app.router.lifespan_context(app), client_for(app) as client:
        assert (await client.post("/learn", json={"text": VALUE})).status_code == 202
        await asyncio.wait_for(app.state.learner.drain(), timeout=5)
        stats = (await client.get("/stats")).json()
        assert attempts == 2 and stats["errors"] == 1
        assert stats["disk_queue_jobs"] == stats["pending_bytes"] == 0
