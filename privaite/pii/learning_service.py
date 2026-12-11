"""Local, standalone asynchronous signature learner; never a provider relay."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from privaite.config.schema import PresidioDetectorConfig
from privaite.middleware.limits import RequestSizeLimitMiddleware
from privaite.pii.adaptive import FAST_EXCLUDED_ENTITY_TYPES, AdaptiveLearner
from privaite.pii.detector_base import PIIDetector
from privaite.pii.detector_presidio import PresidioDetector
from privaite.pii.entity import PIIEntity, merge_entities
from privaite.pii.learning_queue import DEFAULT_DISK_QUEUE_BYTES, DiskLearningQueue
from privaite.pii.signature_backups import backup_signatures
from privaite.pii.signatures import SignatureStore

logger = logging.getLogger(__name__)
MAX_BODY_BYTES = 512 * 1024
CACHE_BYTES = 100 * 1024 * 1024
_CONTEXTUAL_SIGNATURE_TYPES = frozenset({"PERSON", "ORGANIZATION", "DEMOGRAPHIC"})
_CONTEXTUAL_SIGNATURE_MIN_SCORE = 0.8


def _private_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(data)


def _prepare_store(database: Path, key_file: Path) -> None:
    if database.resolve() == key_file.resolve():
        raise ValueError("Database and key must be separate")
    DiskLearningQueue.checked_path(database, key_file)
    if not key_file.exists():
        if database.exists():
            raise ValueError("Existing database requires its original key")
        _private_file(key_file, os.urandom(32))
    if len(key_file.read_bytes()) != 32:
        raise ValueError("Invalid signature key")


async def _read_text(request: Request) -> str | None:
    try:
        body = await request.json()
        if not isinstance(body, dict) or body.keys() != {"text"}:
            return None
        text = body["text"]
        if not isinstance(text, str) or not text.strip():
            return None
        text.encode("utf-8")
        return text
    except (ValueError, TypeError, UnicodeError, RecursionError):
        return None


def create_learning_app(
    database: Path,
    key_file: Path,
    *,
    model: PIIDetector,
    queue_bytes: int = DEFAULT_DISK_QUEUE_BYTES,
    backup_dir: Path | None = None,
    foreground_profile: Literal["standard", "fast"] = "standard",
) -> FastAPI:
    """A single-worker service. Use only on a private local transport."""
    _prepare_store(database, key_file)

    async def detect_for_learning(text: str, language: str) -> list[PIIEntity]:
        entities = await model.detect(text, language)
        return [
            entity
            for entity in entities
            if entity.entity_type not in _CONTEXTUAL_SIGNATURE_TYPES
            or entity.score >= _CONTEXTUAL_SIGNATURE_MIN_SCORE
        ]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not database.exists():
            _private_file(database, b"")
        with SignatureStore(str(database), key_file.read_bytes(), cache_bytes=CACHE_BYTES) as store:
            rules = PresidioDetector(PresidioDetectorConfig(nlp_engine="blank", languages=["en"]))
            await rules.initialize()
            try:
                await model.initialize()
            except BaseException:
                await rules.shutdown()
                raise
            try:
                queue = DiskLearningQueue(
                    DiskLearningQueue.path_for(database), key_file.read_bytes(), queue_bytes
                )
            except BaseException:
                await model.shutdown()
                await rules.shutdown()
                raise
            learner = AdaptiveLearner(
                store,
                model,
                (),
                frozenset(),
                disk_queue=queue,
                detect_model=detect_for_learning,
                excluded_types=FAST_EXCLUDED_ENTITY_TYPES
                if foreground_profile == "fast"
                else frozenset(),
            )
            app.state.rules = rules
            app.state.learner = learner
            app.state.store = store
            app.state.backup_errors = 0
            stop_backups = asyncio.Event()

            async def snapshot() -> None:
                assert backup_dir is not None
                try:
                    await asyncio.to_thread(backup_signatures, database, backup_dir)
                except Exception:
                    app.state.backup_errors += 1
                    logger.warning("Signature backup failed")

            async def backup_loop() -> None:
                while not stop_backups.is_set():
                    try:
                        await asyncio.wait_for(stop_backups.wait(), timeout=60)
                    except TimeoutError:
                        await snapshot()

            backup_task = None
            try:
                if backup_dir is not None:
                    await snapshot()
                    backup_task = asyncio.create_task(backup_loop())
                yield
            finally:
                stop_backups.set()
                if backup_task is not None:
                    await backup_task
                # Finish active work; any remaining encrypted jobs are retried
                # by this same learner on its next startup.
                try:
                    await learner.close()
                finally:
                    await rules.shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=MAX_BODY_BYTES)

    @app.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        learner = getattr(request.app.state, "learner", None)
        ok = learner is not None and not learner._worker.done()
        return JSONResponse({"ready": ok}, status_code=200 if ok else 503)

    @app.get("/stats")
    async def stats(request: Request) -> JSONResponse:
        learner = request.app.state.learner
        store = request.app.state.store
        return JSONResponse(
            {
                **learner.stats(),
                "cache_bytes": store.cache_size,
                "cache_budget": CACHE_BYTES,
                "backup_errors": request.app.state.backup_errors,
            }
        )

    @app.post("/learn")
    async def learn(request: Request) -> JSONResponse:
        text = await _read_text(request)
        if text is None:
            return JSONResponse({"error": "invalid text"}, status_code=400)
        learner = request.app.state.learner
        if learner._worker.done():
            return JSONResponse({"error": "learner unavailable"}, status_code=503)
        status = await learner.enqueue(text, "en", [])
        if status == "accepted":
            return JSONResponse({"accepted": True}, status_code=202)
        if status == "unavailable":
            return JSONResponse({"error": "queue unavailable"}, status_code=503)
        if status == "full":
            return JSONResponse({"error": "queue full"}, status_code=429)
        return JSONResponse({"error": "already submitted"}, status_code=409)

    @app.post("/analyze")
    async def analyze(request: Request) -> JSONResponse:
        """Local measurement only: counts, never text for forwarding."""
        text = await _read_text(request)
        if text is None:
            return JSONResponse({"error": "invalid text"}, status_code=400)
        learner = request.app.state.learner
        if learner._worker.done():
            return JSONResponse({"error": "learner unavailable"}, status_code=503)
        try:
            base: list[PIIEntity] = await request.app.state.rules.detect(text, "en")
            signatures = request.app.state.store.detect(text)
            entities = merge_entities(base + signatures, source_text=text)
            counts = Counter(entity.entity_type for entity in entities)
            status = await learner.enqueue(text, "en", entities)
        except Exception:
            return JSONResponse({"error": "analysis failed"}, status_code=503)
        if status == "full":
            status = "queue_full"
        elif status == "unavailable":
            return JSONResponse({"error": "queue unavailable"}, status_code=503)
        return JSONResponse({"counts": dict(counts), "learning": status})

    @app.post("/check")
    async def check(request: Request) -> JSONResponse:
        text = await _read_text(request)
        if text is None:
            return JSONResponse({"error": "invalid text"}, status_code=400)
        try:
            counts = Counter(e.entity_type for e in request.app.state.store.detect(text))
        except Exception:
            return JSONResponse({"error": "signature lookup failed"}, status_code=503)
        return JSONResponse({"counts": dict(counts)})

    return app


def main() -> None:
    import uvicorn

    from privaite.config.schema import MiniLMDetectorConfig
    from privaite.pii.detector_minilm import MiniLMDetector

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--queue-disk-bytes", type=int, default=DEFAULT_DISK_QUEUE_BYTES)
    parser.add_argument("--port", type=int, default=8410)
    parser.add_argument(
        "--foreground-profile",
        choices=("standard", "fast"),
        default=os.environ.get("PRIVAITE_ADAPTIVE_FOREGROUND_PROFILE", "standard"),
    )
    args = parser.parse_args()
    if args.foreground_profile not in ("standard", "fast"):
        parser.error("PRIVAITE_ADAPTIVE_FOREGROUND_PROFILE must be standard or fast")
    model = MiniLMDetector(
        MiniLMDetectorConfig(
            backend="onnx_int8", onnx_intra_op_num_threads=2, onnx_allow_spinning=False
        )
    )
    app = create_learning_app(
        args.database,
        args.key_file,
        model=model,
        backup_dir=args.backup_dir,
        queue_bytes=args.queue_disk_bytes,
        foreground_profile=args.foreground_profile,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
