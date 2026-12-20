"""Run an isolated, live HTTP + CUDA check with python -m scripts.verify_backend."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
from uuid import uuid4

import httpx
import uvicorn

from backend.api import create_app
from backend.models import Generation
from backend.store import Store

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "an old stone bridge over clear water, storybook animation look, gentle colors"


@asynccontextmanager
async def serve(directory: Path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(directory), access_log=False))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Backend failed to start")
                await asyncio.sleep(0.05)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
                yield client
        finally:
            server.should_exit = True
            await task


async def wait_for_jobs(client, ids):
    last = {}
    for _ in range(1200):
        rows = (await client.get("/jobs")).raise_for_status().json()
        jobs = {row["id"]: row for row in rows if row["id"] in ids}
        assert len(jobs) == len(ids)
        assert sum(job["status"] == "running" for job in jobs.values()) <= 1
        for key, job in jobs.items():
            assert job["progress"] >= last.get(key, 0)
            last[key] = job["progress"]
            if job["status"] == "failed":
                raise RuntimeError(job["error"])
        if all(j["status"] == "succeeded" for j in jobs.values()):
            return [jobs[key] for key in ids]
        await asyncio.sleep(0.25)
    raise TimeoutError("HTTP jobs did not finish in 5 minutes")


async def check():
    name = datetime.now().strftime("http_%Y%m%d_%H%M%S_") + uuid4().hex[:6]
    directory = ROOT / "artifacts/backend_checks" / name
    print(f"Validation output: {directory}", flush=True)
    store = Store(directory)
    store.initialize()
    # Reproduce one previously interrupted job, then a real file collision.
    stale = store.enqueue(Generation(prompt=PROMPT))
    assert store.claim().id == stale.id
    conflict = store.enqueue(Generation(prompt=PROMPT))
    (directory / "jobs" / conflict.id).mkdir(parents=True)

    async with serve(directory) as client:
        health = (await client.get("/health")).raise_for_status().json()
        assert health["worker_alive"] and health["worker_pid"] != os.getpid()
        assert (await client.post("/jobs", json={"prompt": " "})).status_code == 422
        ids = []
        for params in ({"mode": "pair"}, {"mode": "baseline"}, {"mode": "lora", "lora_scale": 0.5},
                       {"mode": "lora", "lora_scale": 1.0}):
            response = await client.post("/jobs", json={"prompt": PROMPT, **params})
            assert response.status_code == 202, response.text
            ids.append(response.json()["id"])
        jobs = await wait_for_jobs(client, ids)
        assert (await client.get(f"/jobs/{stale.id}")).json()["status"] == "interrupted"
        failure = (await client.get(f"/jobs/{conflict.id}")).json()
        assert failure["status"] == "failed" and "FileExistsError" in failure["error"]
        for left, right in zip(jobs, jobs[1:]):
            assert left["finished_at"] <= right["started_at"]
        for job in jobs:
            assert job["progress"] == 100
            for image in job["result"]["images"].values():
                data = (await client.get(image["url"])).raise_for_status().content
                assert data.startswith(b"\x89PNG")
                assert hashlib.sha256(data).hexdigest() == image["sha256"]
                assert (directory / image["file"]).read_bytes() == data
        pair, off, half, full = [j["result"]["images"] for j in jobs]
        assert pair["baseline"]["sha256"] == off["baseline"]["sha256"]
        assert pair["lora"]["sha256"] == full["lora"]["sha256"]
        assert len({off["baseline"]["sha256"], half["lora"]["sha256"], full["lora"]["sha256"]}) == 3
    async with serve(directory) as client:
        for job in jobs:
            assert (await client.get("/jobs/" + job["id"])).raise_for_status().json() == job
    report = {"http_and_cuda_passed": True, "health_during_run": health, "interrupted": stale.id,
              "expected_failure": conflict.id, "jobs": jobs}
    (directory / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"HTTP/CUDA validation passed: {directory}", flush=True)


if __name__ == "__main__":
    asyncio.run(check())
