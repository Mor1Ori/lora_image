"""Audit the study, build an offline comparison viewer and ZIP the original PNGs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile, ZIP_STORED

from PIL import Image

from backend.models import Job
from backend.store import Store
from scripts.image_metrics import compute_metrics, load_rgb, VERSION
from scripts.run_image_eval import KINDS, PROTOCOL, ROOT, RUN, check_switching, plan, verify
from scripts.verify_clip_offline import MODEL, REV, SHA256

OUT = ROOT / "reports/image_eval_v1"
WEB = ROOT / "artifacts/backend"
NAMES = {"baseline": "base", "half": "half", "lora": "full"}
META = {"model": MODEL, "revision": REV, "sha256": SHA256, "metric": "clip-cosine-v1"}


def read_records(config, pilot=False):
    folder = RUN / "pilot" if pilot else RUN
    root = ROOT / "artifacts/backend_checks/week2" if pilot else WEB
    store = Store(root)
    assert (folder / "protocol.json").read_bytes() == PROTOCOL.read_bytes()
    for prompt, params in plan(config, pilot):
        record = json.loads((folder / f"{prompt['id']}-{params.seed}.json").read_text(encoding="utf-8"))
        job = Job.model_validate(record["job"])
        assert store.get(job.id) == job
        assert prompt["id"] == record["prompt_id"] and prompt["category"] == record["category"]
        verify(job, params, config, root)
        assert job.result.metric_version == VERSION
        baseline = load_rgb(root / job.result.images["baseline"].file)
        for kind, metrics in [("half", job.result.half_metrics), ("lora", job.result.metrics)]:
            actual = compute_metrics(baseline, load_rgb(root / job.result.images[kind].file))
            assert actual == metrics, (job.id, kind, "pixel metrics differ")
        assert all(job.result.clip_model[k] == v for k, v in META.items())
        yield prompt, job


def flatten(prompt, job):
    base = job.result.images["baseline"]
    for k, strength in KINDS.items():
        im = job.result.images[k]
        metrics = job.result.half_metrics if k == "half" else job.result.metrics
        delta = metrics["delta"]
        stats = metrics["baseline" if k == "baseline" else "lora"]
        path = f"images/{prompt['id']}/seed-{job.params.seed}/{NAMES[k]}.png"
        yield dict(
            prompt_id=prompt["id"],
            category=prompt["category"],
            prompt=prompt["prompt"],
            check=prompt["check"],
            seed=job.params.seed,
            condition=NAMES[k],
            strength=strength,
            job_id=job.id,
            file=path,
            sha256=im.sha256,
            source=im.file,
            seconds=im.seconds,
            peak_cuda_allocated_bytes=im.peak_cuda_allocated_bytes,
            clip_cosine=im.clip_cosine,
            clip_delta=im.clip_cosine - base.clip_cosine,
            pixel_mae=delta["mean_abs_pixel_diff"] if k != "baseline" else 0.0,
            **stats,
            **{"delta_" + s: delta[s] if k != "baseline" else 0.0 for s in stats},
        )


def csv_content(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def summarize(rows):
    """Treat each prompt as one observation after averaging matched seed pairs."""
    metrics = (
        "clip_delta",
        "pixel_mae",
        "delta_brightness",
        "delta_contrast",
        "delta_saturation",
        "delta_edge_strength",
    )
    questions, summaries = [], []
    for condition in ("half", "full"):
        paired = [r for r in rows if r["condition"] == condition]
        for pid in dict.fromkeys(r["prompt_id"] for r in paired):
            group = [r for r in paired if r["prompt_id"] == pid]
            assert sorted(r["seed"] for r in group) == [42, 123, 2026]
            questions.append(
                dict(
                    condition=condition,
                    category=group[0]["category"],
                    prompt_id=pid,
                    pairs=len(group),
                    **{key: mean(r[key] for r in group) for key in metrics},
                )
            )
        for category in [*dict.fromkeys(r["category"] for r in paired), "总体"]:
            prompts = [
                r
                for r in questions
                if r["condition"] == condition and (category == "总体" or r["category"] == category)
            ]
            assert len(prompts) == (20 if category == "总体" else 4)
            row = dict(
                condition=condition,
                category=category,
                prompts=len(prompts),
                pairs=sum(r["pairs"] for r in prompts),
                clip_decreased_prompts=sum(r["clip_delta"] < 0 for r in prompts),
                lowest_clip_delta_prompt=min(prompts, key=lambda r: r["clip_delta"])["prompt_id"],
            )
            for key in metrics:
                values = [r[key] for r in prompts]
                row[key + "_mean"] = mean(values)
                row[key + "_sd"] = stdev(values)
            summaries.append(row)
    return questions, summaries


def gallery(rows, local=False):
    template = Path(__file__).with_name("study_viewer.html").read_text(encoding="utf-8")
    data = [{**r, "url": "../../artifacts/backend/" + r["source"] if local else r["file"]} for r in rows]
    return template.replace("__RECORDS__", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c"))


def rescore(cases):
    from scripts.clip_score import ClipScorer

    scorer = ClipScorer()
    errors = []
    for _, job in cases:
        assert job.result.clip_model == scorer.meta
        images = {}
        for k in KINDS:
            with Image.open(WEB / job.result.images[k].file) as im:
                images[k] = im.convert("RGB")
        scores = scorer.score(job.params.prompt, images)
        errors.extend(abs(score - job.result.images[k].clip_cosine) for k, score in scores.items())
    assert len(errors) == 180 and max(errors) < 1e-6
    return {"count": len(errors), "max_error": max(errors)}


def collect(recheck_clip=False):
    config = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    pilot = {(p["id"], j.params.seed): j for p, j in read_records(config, True)}
    cases = list(read_records(config))
    assert len(cases) == 60 and len(pilot) == 5
    controls = check_switching(Store(ROOT / "artifacts/backend_checks/week2"), pilot["N01", 42])
    inputs = {j.id for _, j in cases}
    assert len(inputs) == 60 and not inputs.intersection(j.id for j in pilot.values())
    repeat_count = 0
    rows, records = [], []
    for p, job in cases:
        assert job.result.clip_model == cases[0][1].result.clip_model
        assert job.result.model == cases[0][1].result.model
        previous = pilot.get((p["id"], job.params.seed))
        if previous:
            for k in KINDS:
                a, b = job.result.images[k], previous.result.images[k]
                assert a.sha256 == b.sha256 and abs(a.clip_cosine - b.clip_cosine) < 1e-6
                repeat_count += 1
        data = list(flatten(p, job))
        rows.extend(data)
        record = job.model_dump(mode="json")
        for k, item in zip(KINDS, data):
            record["result"]["images"][k]["file"] = item["file"]
        records.append(record)
    assert len(rows) == 180 and len({r["file"] for r in rows}) == 180 and repeat_count == 15
    audit = dict(
        groups=len(cases),
        images=len(rows),
        single_controls=controls,
        distinct_sha256=len({r["sha256"] for r in rows}),
        pilot_exact_repeats=repeat_count,
        seeds=config["seeds"],
        conditions=list(NAMES.values()),
        first_start=cases[0][1].started_at,
        last_finish=cases[-1][1].finished_at,
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        mean_clip={c: mean(r["clip_cosine"] for r in rows if r["condition"] == c) for c in NAMES.values()},
        mean_seconds=mean(r["seconds"] for r in rows),
        model=cases[0][1].result.model,
        clip_model=cases[0][1].result.clip_model,
    )
    if recheck_clip:
        audit["clip_recheck"] = rescore(cases)
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / "image_eval_v1.zip"
    temp = archive.with_suffix(".partial")
    questions, summaries = summarize(rows)
    assets = {
        "images.csv": csv_content(rows),
        "protocol.json": PROTOCOL.read_bytes(),

        "by_prompt.csv": csv_content(questions),
        "by_category.csv": csv_content(summaries),
        "jobs.json": json.dumps(records, ensure_ascii=False, indent=2).encode(),
        "verification.json": json.dumps(audit, ensure_ascii=False, indent=2).encode(),
    }
    package_note = ROOT / 'docs/image_eval_package.md'
    if package_note.is_file():
        assets['README.md'] = package_note.read_bytes()
    with ZipFile(temp, "w", compression=ZIP_STORED) as z:
        for name, data in assets.items():
            z.writestr(name, data)
        z.writestr("index.html", gallery(rows))
        for row in rows:
            z.write(WEB / row["source"], row["file"])
    with ZipFile(temp) as z:
        assert len(z.namelist()) == len(rows) + len(assets) + 1
        assert z.read("index.html") == gallery(rows).encode("utf-8")
        for row in csv.DictReader(io.StringIO(z.read("images.csv").decode("utf-8-sig"))):
            data = z.read(row["file"])
            assert hashlib.sha256(data).hexdigest() == row["sha256"]
            with Image.open(io.BytesIO(data)) as im:
                assert im.size == (512, 512) and im.mode == "RGB"
                im.load()
        for name, data in assets.items():
            assert z.read(name) == data
    os.replace(temp, archive)
    for name, data in assets.items():
        (OUT / name).write_bytes(data)
    (OUT / "index.html").write_text(gallery(rows, local=True), encoding="utf-8")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (OUT / "image_eval_v1.zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore", action="store_true", help="Recompute CLIP from all saved PNGs on CPU")
    collect(parser.parse_args().rescore)
