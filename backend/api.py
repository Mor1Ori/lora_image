"""Local image generation service, backed by an independent GPU process."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import logging
import multiprocessing as mp
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .evaluation import evaluation_routes
from .models import Generation, GenerationRequest, ImageKind, Job, JobPage, Status
from .store import Store
from .worker import worker_main
from scripts.base_models import StoredBaseModelId, LABELS, available
from scripts.style_adapters import ink_available, background_available

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "artifacts/backend"
log = logging.getLogger("backend.api")


def create_app(root: Path | None = None, *, start_worker: bool = True) -> FastAPI:
    root = Path(root or os.getenv("LORA_BACKEND_DIR", DEFAULT_ROOT)).resolve()
    store = Store(root)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store.initialize()
        app.state.worker = None
        if not start_worker:
            yield
            return

        ctx = mp.get_context("spawn")

        def launch():
            stop, ready = ctx.Event(), ctx.Event()
            worker = ctx.Process(name="sd15-worker", target=worker_main, args=(root, stop, ready))
            worker.start()
            app.state.worker = worker
            return worker, stop, ready

        async def supervise():
            nonlocal worker, stop, ready
            while True:
                await asyncio.sleep(1)
                if not worker.is_alive():
                    if not ready.is_set():
                        log.error("Replacement worker failed to start. Check the lock and restart the server.")
                        return
                    log.error("GPU worker exited (%s). Restarting.", worker.exitcode)
                    worker.close()
                    worker, stop, ready = launch()

        worker, stop, ready = launch()
        try:
            for _ in range(300):
                if not worker.is_alive():
                    raise RuntimeError("GPU worker failed to start. Check the worker log and directory lock.")
                if ready.is_set():
                    break
                await asyncio.sleep(0.1)
            else:
                raise RuntimeError("GPU worker startup timed out")
            watcher = asyncio.create_task(supervise())
            try:
                yield
            finally:
                watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await watcher
        finally:
            if worker.is_alive():
                stop.set()
                await asyncio.to_thread(worker.join, 90)
            if worker.is_alive():
                worker.terminate()
                await asyncio.to_thread(worker.join)
            worker.close()
            app.state.worker = None

    app = FastAPI(title="LoRA 图像生成服务", version="1.0", lifespan=lifespan)
    app.include_router(evaluation_routes(store))
    dist = Path(__file__).resolve().parents[1] / "frontend/dist"
    if (dist / "index.html").is_file() and (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"))

        @app.get("/", include_in_schema=False)
        def studio():
            return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"],
    )

    def find(job_id: str) -> Job:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job

    @app.get("/health")
    async def health():
        worker = app.state.worker
        alive = worker is not None and worker.is_alive()
        return {"worker_alive": alive, "worker_pid": worker.pid if alive else None}

    @app.get("/models")
    def models():
        return [{"id": key, "name": name, "available": available(key),
                 "ink_available": ink_available(), "background_available": background_available()}
                for key, name in LABELS.items()]

    def check_model(params: Generation):
        if params.base_model not in LABELS:
            raise HTTPException(409, "旧底模已移除，请选择当前底模重新生成")
        if (params.mode == "ghibli_compare" or (params.style == "background" and params.mode != "baseline")) and not background_available():
            raise HTTPException(409, "本机缺少 GHIBLI_Background，请运行 python -m scripts.prepare_ghibli_background")
        if (params.mode == "styles" or (params.style == "ink" and params.mode != "baseline")) and not ink_available():
            raise HTTPException(409, "本机缺少水墨 LoRA，请运行 python -m scripts.prepare_ink")
        if not available(params.base_model):
            raise HTTPException(409, f"本机缺少 {LABELS[params.base_model]} 模型文件，请先准备权重")

    @app.post("/jobs", status_code=202)
    def create_job(request: GenerationRequest) -> Job:
        enhance = request.can_enhance("lora")
        params = Generation(**request.model_dump(), prompt_policy="style_v2" if enhance else "original")
        check_model(params)
        return store.enqueue(params)

    @app.get("/jobs")
    def list_jobs(
        status: Status | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
        q: Annotated[str, Query(max_length=500)] = "",
        batch: Annotated[str, Query(max_length=64)] = "",
        seed: Annotated[int | None, Query(ge=0, le=4294967295)] = None,
        base_model: StoredBaseModelId | None = None,
        include_total: bool = False,
    ) -> list[Job] | JobPage:
        items, total = store.history_page(status, limit, offset, q.strip(), batch.strip(), seed,
                                          base_model, count=include_total)
        return JobPage(items=items, total=total) if total is not None else items

    @app.get("/batches")
    def batches() -> list[str]:
        return store.batches()

    @app.get("/examples/{scene}/{kind}", response_class=FileResponse)
    def example(scene: str, kind: ImageKind):
        # Read-only real samples for an empty workspace. Never add them to job history.
        samples = {"bridge": ("local_sd15_validation", "00"),
                   "town": ("local_sd15_validation_extra", "00"),
                   "room": ("local_sd15_validation_extra", "01")}
        if scene not in samples:
            raise HTTPException(404, "Unknown sample")
        subdir, index = samples[scene]
        path = DEFAULT_ROOT.parent / subdir / kind / f"prompt_{index}.png"
        if not path.is_file():
            raise HTTPException(404, "Example not available")
        return FileResponse(path, media_type="image/png")

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> Job:
        return find(job_id)

    @app.delete("/jobs/{job_id}")
    def delete_job(job_id: str):
        try:
            return {"files_removed": store.delete_job(job_id)}
        except KeyError:
            raise HTTPException(404, "记录不存在或已删除")
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        except OSError:
            raise HTTPException(409, "无法移动任务目录，请检查文件占用和权限")

    @app.post("/jobs/{job_id}/retry", status_code=202)
    def retry(job_id: str) -> Job:
        original = find(job_id)
        if original.status in ("queued", "running"):
            raise HTTPException(409, "Job is still pending")
        check_model(original.params)
        params = original.params
        if not params.can_enhance("lora"):
            params = params.model_copy(update={"prompt_policy": "original"})
        return store.enqueue(params, parent_id=original.id)

    @app.get("/jobs/{job_id}/images/{kind}", response_class=FileResponse)
    def get_image(job_id: str, kind: ImageKind):
        job = find(job_id)
        if job.status != "succeeded" or not job.result or kind not in job.result.images:
            raise HTTPException(404, "Image not available")
        path = root / "jobs" / job.id / f"{kind}.png"
        if not path.is_file():
            raise HTTPException(404, "Image file missing")
        return FileResponse(path, media_type="image/png")

    return app


app = create_app()
