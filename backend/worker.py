"""Single consumer for the persistent queue. Only this process loads PyTorch."""
from __future__ import annotations

import gc
import logging
from multiprocessing import parent_process
from pathlib import Path
import signal
import sys

from filelock import FileLock, Timeout

from .models import Job, Result
from .store import Store
from scripts.style_adapters import COMPARISONS, conditions, image_style, style_prompt

log = logging.getLogger("backend.worker")


class Renderer:
    def __init__(self):
        self.engine = None
        self.scorer = None

    def reset(self):
        # Offload hooks and scheduler state may be incomplete after a GPU error.
        self.engine = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def render(self, job: Job, store: Store) -> Result:
        from scripts.sd15_engine import SD15Engine, file_hash, write_json
        from scripts.image_metrics import VERSION, compute_metrics, load_rgb

        folder = store.root / "jobs" / job.id
        folder.mkdir(parents=True, exist_ok=False)
        params = job.params
        write_json(folder / "request.json", job.model_dump(mode="json", include={"id", "parent_id", "created_at", "params"}))
        kinds = conditions(params.mode)
        pair = len(kinds) > 1

        def select(style):
            if self.engine is not None and (self.engine.base_model != params.base_model or self.engine.style != style):
                self.reset()
            if self.engine is None:
                self.engine = SD15Engine(base_model=params.base_model, style=style)

        def report(kind: str, done: int, total: int):
            percent = int(95 * (kinds.index(kind) + done / total) / len(kinds))
            store.update_progress(job.id, kind, percent)

        options = params.model_dump(exclude={"batch", "base_model", "style", "mode", "ink_scale", "reference_strength", "prompt_policy"})
        prompts = {}
        for kind in kinds:
            style = image_style(params.mode, params.style, kind)
            enhance = params.prompt_policy != "original" and params.can_enhance(kind)
            prompts[kind] = style_prompt(params.prompt, style, params.prompt_policy) if enhance else params.prompt
        multi = COMPARISONS.get(params.mode)
        # Keep the reference identical across modes, even after a prior adapter run.
        if params.reference_strength is not None and self.engine is not None:
            self.reset()
        select("ghibli" if multi or params.mode == "baseline" else params.style)
        model = dict(self.engine.metadata)
        images = self.engine.generate(**options, mode="pair" if multi else params.mode, progress=report,
                                      lora_prompt=prompts.get("lora"),
                                      reference_strength=None if multi else params.reference_strength)
        if multi:
            # External LoRAs also target CLIP text layers. Always rebuild from the clean base.
            report(multi, 0, params.steps)
            select(multi)
            external = self.engine.metadata
            for key in ("model_id", "revision", "scheduler", "checkpoint_sha256"):
                if model.get(key) != external.get(key):
                    raise RuntimeError("Base model changed during comparison")
            for key in ("lora", "lora_sha256", "lora_revision", "loaded_layers", "text_layers"):
                model[f"{multi}_{key}"] = external[key]
            if multi == "ink":
                options["lora_scale"] = params.ink_scale
            images[multi] = self.engine.generate(
                **options, mode="lora", lora_prompt=prompts[multi], reference_strength=params.reference_strength,
                reference_image=images["baseline"].image if params.reference_strength is not None else None,
                progress=lambda _, done, total: report(multi, done, total)
            )["lora"]
        if params.reference_strength is not None:
            # The img2img pipeline shares the scheduler and offload hooks with txt2img.
            self.reset()
        for kind, effective in prompts.items():
            model[f"prompt_{kind}"] = effective
        store.update_progress(job.id, "clip", 96)
        scores, clip_error = {}, None
        try:
            if self.scorer is None:
                from scripts.clip_score import ClipScorer
                self.scorer = ClipScorer()
            scores = self.scorer.score(params.prompt, {k: v.image for k, v in images.items()})
        except Exception as exc:
            log.exception("CLIP unavailable, retaining images for %s", job.id)
            clip_error = f"{type(exc).__name__}: {exc}"[:240]
        store.update_progress(job.id, "saving", 99)
        outputs = {}
        for kind, generated in images.items():
            path = folder / f"{kind}.png"
            generated.image.save(path)
            outputs[kind] = {
                "url": f"/jobs/{job.id}/images/{kind}",
                "file": path.relative_to(store.root).as_posix(),
                "sha256": file_hash(path),
                "clip_cosine": scores.get(kind),
                **generated.metrics,
            }
        if params.reference_strength is not None:
            model["reference_sha256"] = outputs["baseline"]["sha256"]
            model["redraw_steps"] = int(params.steps * params.reference_strength)
        baseline = load_rgb(folder / "baseline.png") if pair else None
        metrics = compute_metrics(baseline, load_rgb(folder / "lora.png")) if pair else None
        result = Result(
            model=model, images=outputs,
            mean_abs_pixel_diff=metrics["delta"]["mean_abs_pixel_diff"] if metrics else None,
            metrics=metrics, metric_version=VERSION if metrics else None,
            ink_metrics=compute_metrics(baseline, load_rgb(folder / "ink.png")) if multi == "ink" else None,
            background_metrics=compute_metrics(baseline, load_rgb(folder / "background.png"))
                if multi == "background" else None,
            half_metrics=compute_metrics(baseline, load_rgb(folder / "half.png"))
                if "half" in images else None,
            clip_model=self.scorer.meta if scores else None, clip_error=clip_error,
        )
        write_json(folder / "result.json", result.model_dump(mode="json"))
        return result


def process_one(store: Store, renderer: Renderer) -> bool:
    job = store.claim()
    if job is None:
        return False
    log.info("Running job %s (%s)", job.id, job.params.mode)
    try:
        result = renderer.render(job, store)
        store.finish(job.id, result)
        log.info("Completed job %s", job.id)
        return True
    except Exception as exc:
        log.exception("Job %s failed", job.id)
        store.fail(job.id, f"{type(exc).__name__}: {exc}"[:1000])
    # Drop the exception traceback before freeing memory.
    renderer.reset()
    return True


def worker_main(root: Path, stop, ready):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    store = Store(root)
    renderer = Renderer()
    parent = parent_process()
    try:
        with FileLock(root / "worker.lock", timeout=0):
            recovered = store.recover()
            log.info("Worker ready, marked %d interrupted job(s)", recovered)
            ready.set()
            while not stop.is_set() and (parent is None or parent.is_alive()):
                if not process_one(store, renderer):
                    stop.wait(0.25)
    except Timeout:
        log.error("Another worker is already using %s", root)
        raise SystemExit(1)
