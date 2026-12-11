"""Synthetic concurrent, long-context gateway benchmark for the local Compose canary."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import resource
import statistics
import sys
import tempfile
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, Request

from privaite.app import create_app
from privaite.config.loader import load_config
from privaite.pii.entity import PIIEntity
from privaite.pii.signatures import SignatureStore

WORDS = (
    "the team plan review project update note task work build test check result "
    "change design process output input report next item step list file data "
    "system request response code state status time record document review "
    "group method query issue action"
).split()
LEAF_TOKENS = 10_000


def secret_fixtures(agent: int) -> tuple[str, ...]:
    """Fake credentials only; enable explicitly for secret-bearing workloads."""
    if os.environ.get("CANARY_SECRET_FIXTURE") != "1":
        return ()
    digest = hashlib.sha256(("synthetic-canary-" + str(agent)).encode()).hexdigest()
    return (
        "lin_api_" + digest[:40],
        "syntheticPassword" + digest[:16],
        "syntheticToken" + digest[16:40],
    )


def timings(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "p50_ms": round(statistics.median(ordered), 3),
        "p95_ms": round(ordered[(95 * len(ordered) + 99) // 100 - 1], 3),
        "max_ms": round(ordered[-1], 3),
    }


def payloads(tokenizer: Any, agents: int, tokens: int) -> list[tuple[str, dict, str, int]]:
    # Count with the actual local MiniLM tokenizer, not a chars/4 estimate.
    words = [word for word in WORDS if len(tokenizer.encode(word, add_special_tokens=False)) == 1]
    assert words
    output = []
    for agent in range(agents):
        rng = random.Random(agent)
        leaves = []
        email = f"synthetic.{agent}@example.com"
        remaining = tokens
        while remaining:
            count = min(remaining, LEAF_TOKENS)
            prefix = f"Test document {len(leaves)}. Contact: {email}. "
            fixtures = secret_fixtures(agent)
            if fixtures:
                prefix += (
                    fixtures[0] + " PASSWORD=" + fixtures[1] + " API_TOKEN=" + fixtures[2] + " "
                )
            prefix_tokens = len(tokenizer.encode(prefix.rstrip(), add_special_tokens=False))
            assert count > prefix_tokens
            leaf = prefix + " ".join(rng.choices(words, k=count - prefix_tokens))
            assert len(tokenizer.encode(leaf, add_special_tokens=False)) == count
            leaves.append(leaf)
            remaining -= count
        route = "messages" if agent % 2 == 0 else "responses"
        messages = [{"role": "user", "content": leaf} for leaf in leaves]
        request: dict[str, Any] = {"model": f"canary-{agent}"}
        if route == "messages":
            request.update(messages=messages, max_tokens=32)
        else:
            request["input"] = messages
        output.append((route, request, email, sum(len(leaf.encode()) for leaf in leaves)))
    return output


async def start_server(app: FastAPI, port: int) -> tuple[uvicorn.Server, asyncio.Task]:
    server = uvicorn.Server(
        # Long CPU-bound scrub waves may leave a loopback connection idle for
        # several seconds; avoid a coincident keep-alive close in the test.
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            access_log=False,
            log_level="error",
            timeout_keep_alive=120,
        )
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            raise RuntimeError("Canary HTTP server did not start")
        await asyncio.sleep(0.01)
    return server, task


def seed_signatures(store: SignatureStore) -> int:
    if os.environ.get("CANARY_SEED_SIGNATURES") != "1":
        return 0
    values = (
        "xqvz",
        "xqvza",
        "xqvzab",
        "xqvzabc",
        "xqvzabcd",
        "xqvz xqvza",
        "xqvz xqvzab xqvza",
        "xqvz xqvza xqvzab xqvzabc",
    )
    count = 0
    for value in values:
        inserted, _ = store.learn_gaps(
            value, [PIIEntity("PERSON", value, 0, len(value), 0.99, "synthetic")]
        )
        count += inserted
    assert count == len(values)
    return count


async def stop_learner(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), 60)
        except TimeoutError:
            process.kill()
            await process.wait()


async def start_learner(stack: AsyncExitStack, root: Path, key: Path) -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "privaite.pii.learning_service",
        "--database",
        str(root / "signatures.db"),
        "--key-file",
        str(key),
        "--port",
        "19082",
        "--foreground-profile",
        "fast",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    stack.push_async_callback(stop_learner, process)
    async with httpx.AsyncClient(timeout=2) as client:
        deadline = time.monotonic() + 180
        while process.returncode is None and time.monotonic() < deadline:
            try:
                if (await client.get("http://127.0.0.1:19082/ready")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.2)
    raise RuntimeError("External canary learner did not become ready")


async def main() -> None:
    agents = int(os.environ.get("CANARY_AGENTS", "8"))
    tokens = int(os.environ.get("CANARY_CONTEXT_TOKENS", "350000"))
    async with AsyncExitStack() as stack:
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        root = Path(directory)
        key = root / "key"
        key.write_bytes(os.urandom(32))
        with SignatureStore(str(root / "signatures.db"), key.read_bytes()) as store:
            seeded = seed_signatures(store)
        await start_learner(stack, root, key)
        config_file = root / "config.yaml"
        config_file.write_text(
            yaml.safe_dump(
                {
                    "auth": {"enabled": False},
                    "server": {"host": "127.0.0.1"},
                    "logging": {"level": "warning"},
                    "gateway": {
                        "enabled": True,
                        "anthropic": {"base_url": "http://127.0.0.1:19080/v1"},
                        "openai_responses": {"base_url": "http://127.0.0.1:19080/v1"},
                    },
                    "pii": {
                        "preset": "minilm",
                        "on_error": "block",
                        "detection_cache": {"enabled": True},
                        "session_restore": {
                            "enabled": os.environ.get("CANARY_SESSION_RESTORE") == "1",
                            "database": str(root / "restore.db"),
                            "key_file": str(key),
                        },
                        "detectors": {
                            "presidio": {"nlp_engine": "blank", "languages": ["en"]},
                        },
                        "adaptive": {
                            "enabled": True,
                            "pre_scan": False,
                            "foreground_profile": "fast",
                            "learning": True,
                            "external_learner": True,
                            "database_read_only": True,
                            "database": str(root / "signatures.db"),
                            "key_file": str(key),
                        },
                    },
                }
            )
        )
        config = load_config(config_file)
        assert config.pii.adaptive.enabled and not config.pii.adaptive.pre_scan
        assert config.pii.adaptive.foreground_profile == "fast"
        upstream = FastAPI()
        arrivals: dict[str, float] = {}

        @upstream.post("/v1/{route}")
        async def echo(route: str, request: Request) -> dict:
            data = await request.json()
            arrivals[data["model"]] = time.perf_counter()
            leaves = data["messages"] if route == "messages" else data["input"]
            email = f"synthetic.{data['model'].split('-')[-1]}@example.com"
            assert all(email not in leaf["content"] for leaf in leaves)
            fixtures = secret_fixtures(int(data["model"].split("-")[-1]))
            exposed = tuple(
                index
                for index, value in enumerate(fixtures)
                if any(value in leaf["content"] for leaf in leaves)
            )
            assert not exposed, f"Synthetic fixture categories exposed: {exposed}"
            # Echo one masked leaf to validate exact restoration without
            # measuring a 350k-token response.
            content = leaves[0]["content"]
            if route == "messages":
                return {
                    "id": "test",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": content}],
                }
            return {
                "id": "test",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": content}],
                    }
                ],
            }

        upstream_server, upstream_task = await start_server(upstream, 19080)
        app = create_app(config)
        proxy, proxy_task = await start_server(app, 19081)
        try:
            engine = app.state.pii_engine
            assert engine.adaptive_stats()["pre_scan"] is False
            from transformers import AutoTokenizer

            assert engine._learner is None and engine._learning_producer is not None
            tokenizer = AutoTokenizer.from_pretrained(
                config.pii.detectors.minilm.model_name,
                revision=config.pii.detectors.minilm.revision,
                local_files_only=True,
            )
            tokenizer.model_max_length = sys.maxsize
            cases = payloads(tokenizer, agents, tokens)
            print(
                json.dumps(
                    {
                        "ready": True,
                        "agents": agents,
                        "tokens_per_agent": tokens,
                        "context_bytes": [case[3] for case in cases],
                        "pre_scan": False,
                        "external_learner": True,
                        "seed_signatures": seeded,
                        "session_restore": config.pii.session_restore.enabled,
                        "secret_fixtures_per_leaf": len(secret_fixtures(0)),
                    }
                ),
                flush=True,
            )
            async with httpx.AsyncClient(
                base_url="http://127.0.0.1:19081",
                timeout=600,
                limits=httpx.Limits(max_connections=agents + 1),
            ) as client:
                assert (await client.get("/ready")).status_code == 200

                async def wave(label: str) -> None:
                    arrivals.clear()
                    barrier = asyncio.Event()

                    async def agent(case: tuple[str, dict, str, int]) -> dict:
                        route, request, email, _ = case
                        await barrier.wait()
                        started = time.perf_counter()
                        response = await client.post(f"/v1/{route}", json=request)
                        ended = time.perf_counter()
                        assert response.status_code == 200, f"HTTP {response.status_code}"
                        data = response.json()
                        restored = (
                            data["content"][0]["text"]
                            if route == "messages"
                            else data["output"][0]["content"][0]["text"]
                        )
                        assert (
                            restored
                            == (request["messages"] if route == "messages" else request["input"])[
                                0
                            ]["content"]
                        )
                        assert email in restored
                        return {
                            "agent": request["model"],
                            "route": route,
                            "to_upstream_ms": round(
                                (arrivals[request["model"]] - started) * 1000, 3
                            ),
                            "roundtrip_ms": round((ended - started) * 1000, 3),
                        }

                    jobs = [asyncio.create_task(agent(case)) for case in cases]
                    cpu = time.process_time()
                    wall = time.perf_counter()
                    barrier.set()
                    results = await asyncio.gather(*jobs)
                    learner_stats = (await client.get("http://127.0.0.1:19082/stats")).json()
                    print(
                        json.dumps(
                            {
                                "phase": label,
                                "results": results,
                                "to_upstream": timings([r["to_upstream_ms"] for r in results]),
                                "roundtrip": timings([r["roundtrip_ms"] for r in results]),
                                "wall_ms": round((time.perf_counter() - wall) * 1000, 3),
                                "cpu_ms": round((time.process_time() - cpu) * 1000, 3),
                                "peak_rss_mib": round(
                                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
                                ),
                                "adaptive": engine.adaptive_stats(),
                                "external_learner_stats": learner_stats,
                            }
                        ),
                        flush=True,
                    )

                await wave("cold")
                await wave("replay")
        finally:
            proxy.should_exit = upstream_server.should_exit = True
            await asyncio.gather(proxy_task, upstream_task)


if __name__ == "__main__":
    asyncio.run(main())
