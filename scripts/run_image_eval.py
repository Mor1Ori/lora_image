"""Run the fixed three-strength study on a single GPU, with resumable job IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock

from backend.models import Generation, Job
from backend.store import Store
from backend.worker import Renderer, process_one

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/image_eval_v1.json"
RUN = ROOT / "artifacts/runs/image_eval_v1"
BATCH = "三档强度实验 v1"
KINDS = {"baseline": 0.0, "half": 0.5, "lora": 1.0}


def plan(config, pilot=False):
    prompts = config["prompts"]
    seeds = config["seeds"]
    settings = config["inference"]
    assert len({p["id"] for p in prompts}) == len(prompts) == len({p["prompt"] for p in prompts}) == 20
    assert seeds == [42, 123, 2026]
    assert [c["id"] for c in config["conditions"]] == ["base", "half", "full"]
    assert len({p["category"] for p in prompts}) == 5
    assert all(len({p["category"] for p in prompts[i : i + 4]}) == 1 for i in range(0, 20, 4))
    assert [c["scale"] for c in config["conditions"]] == list(KINDS.values())
    assert [c["enabled"] for c in config["conditions"]] == [False, True, True]
    assert settings["reset_generator_per_image"] and settings["batch_size"] == 1
    if pilot:
        prompts = prompts[::4]
        seeds = seeds[:1]
    for row in prompts:
        for seed in seeds:
            yield row, Generation(
                mode="triplet",
                prompt=row["prompt"],
                seed=seed,
                batch="pilot15" if pilot else BATCH,
                steps=settings["steps"],
                guidance_scale=settings["guidance_scale"],
                negative_prompt=settings["negative_prompt"],
            )


def verify(job, params, spec, root):
    result = job.result
    assert job.status == "succeeded" and result, (job.id, job.status, job.error)
    assert job.params == params
    assert result.model["revision"] == spec["model"]["revision"]
    assert result.model["lora_sha256"] == spec["model"]["adapter_sha256"]
    for key in ("scheduler", "generator", "dtype", "offload"):
        assert result.model[key] == spec["inference"][key]
    assert not result.clip_error and result.clip_model, result.clip_error
    assert result.metrics and result.half_metrics
    assert set(result.images) == set(KINDS)
    assert len({im.sha256 for im in result.images.values()}) == 3
    for kind, image in result.images.items():
        assert image.scale == KINDS[kind] and -1 <= image.clip_cosine <= 1
        assert image.stats["nonconstant"] and image.stats["not_all_black"]
        assert all(image.stats[key] == spec["inference"][key] for key in ("height", "width"))
        assert image.file == f"jobs/{job.id}/{kind}.png"
        assert hashlib.sha256((root / image.file).read_bytes()).hexdigest() == image.sha256


def freeze(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(PROTOCOL.read_bytes())
    if path.read_bytes() != PROTOCOL.read_bytes():
        raise ValueError("Protocol changed. Use a new version for a different study.")
    return json.loads(path.read_text(encoding="utf-8"))


def check_switching(store: Store, reference: Job, renderer: Renderer | None = None):
    controls = {}
    history = store.history("succeeded", 100, 0, batch="pilot-control")
    for kind in ("baseline", "lora"):
        params = Generation(
            **{
                **reference.params.model_dump(),
                "mode": kind,
                "batch": "pilot-control",
                "lora_scale": KINDS[kind],
            }
        )
        job = next((old for old in history if old.params == params), None)
        if job is None and renderer is not None:
            job = store.enqueue(params)
            process_one(store, renderer)
            job = store.get(job.id)
        assert job and job.result and job.result.model == reference.result.model
        image = job.result.images[kind]
        assert image.scale == KINDS[kind] and image.sha256 == reference.result.images[kind].sha256
        assert hashlib.sha256((store.root / image.file).read_bytes()).hexdigest() == image.sha256
        controls[kind] = {"job_id": job.id, "sha256": image.sha256}
    return controls


def run(pilot=False):
    folder = RUN / "pilot" if pilot else RUN
    config = freeze(folder / "protocol.json")
    store = Store(ROOT / ("artifacts/backend_checks/week2" if pilot else "artifacts/backend"))
    store.initialize()
    renderer = Renderer()
    cases = list(plan(config, pilot))
    with FileLock(store.root / "worker.lock", timeout=0):
        old = store.history(None, 100000, 0, batch=cases[0][1].batch)
        # Do not claim unrelated tasks or change their status.
        if store.history("queued", 1, 0) or store.history("running", 1, 0):
            raise RuntimeError("Start the web service to recover or drain pending jobs first")
        first = None
        for n, (row, params) in enumerate(cases, 1):
            dest = folder / f"{row['id']}-{params.seed}.json"
            previous = [j for j in old if j.params == params]
            job = next((j for j in previous if j.status == "succeeded" and j.result.clip_model), None)
            saved = None
            if dest.exists():
                # A later manual rerun with matching parameters must not replace study data.
                saved = json.loads(dest.read_text(encoding="utf-8"))
                # v1 predates model selection. Normalize the original SD 1.5 default in memory only.
                saved["job"]["params"].setdefault("base_model", "sd15")
                saved["job"]["params"].setdefault("style", "ghibli")
                saved["job"]["params"].setdefault("ink_scale", 1.0)
                saved["job"]["params"].setdefault("reference_strength", None)
                saved["job"]["params"].setdefault("prompt_policy", "original")
                saved["job"]["result"].setdefault("ink_metrics", None)
                saved["job"]["result"].setdefault("background_metrics", None)
                job = store.get(saved["job"]["id"])
                if job is None or job.model_dump(mode="json") != saved["job"]:
                    raise ValueError(f"Database and snapshot differ: {dest}")
            if job is None:
                job = store.enqueue(params, previous[0].id if previous else None)
                process_one(store, renderer)
                job = store.get(job.id)
            verify(job, params, config, store.root)
            if n == 1:
                first = job
            record = {
                "prompt_id": row["id"],
                "category": row["category"],
                "check": row["check"],
                "job": job.model_dump(mode="json"),
            }
            if saved is None:
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, dest)
            elif saved != record:
                raise ValueError(f"Study metadata changed: {dest}")
            print(f"{n}/{len(cases)} {row['id']} seed={params.seed} {job.id} {job.finished_at}", flush=True)
        if pilot:
            print("Single-condition controls:", check_switching(store, first, renderer))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args().pilot)
