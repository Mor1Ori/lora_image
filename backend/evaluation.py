"""Blind reviews and portable, checksum-verified result bundles."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import secrets
from typing import Literal
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from scripts.image_metrics import VERSION, compute_metrics, heatmap, load_rgb
from scripts.style_adapters import image_style
from .models import Job
from .store import Store, now


class Ratings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    style: int = Field(ge=1, le=5)
    semantic: int = Field(ge=1, le=5)
    structure: int = Field(ge=1, le=5)
    cleanliness: int = Field(ge=1, le=5)
    ink_style: int | None = Field(default=None, ge=1, le=5)


class Submission(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    token: str = Field(pattern="^[a-f0-9]{32}$")
    reviewer: str = Field(min_length=1, max_length=40)
    ratings: list[Ratings] = Field(min_length=1, max_length=3)
    notes: str = Field(max_length=800, default="")


def read_image(store: Store, job: Job, kind: str) -> bytes:
    path = store.root / "jobs" / job.id / f"{kind}.png"
    if not path.is_file():
        raise HTTPException(404, "原图文件缺失")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != job.result.images[kind].sha256:
        raise HTTPException(409, "原图与生成记录的哈希不符，请核对文件")
    return data


METRIC_FIELDS = {"lora": "metrics", "half": "half_metrics", "ink": "ink_metrics",
                 "background": "background_metrics"}


def comparison(store: Store, job: Job, raw=None, target="lora"):
    if "baseline" not in job.result.images or target not in job.result.images:
        raise HTTPException(409, "缺少对应的基线或风格图")
    if raw is None:
        raw = {k: read_image(store, job, k) for k in ("baseline", target)}
    a, b = (load_rgb(io.BytesIO(raw[k])) for k in ("baseline", target))
    out = io.BytesIO()
    heatmap(a, b).save(out, format="PNG")
    metrics = getattr(job.result, METRIC_FIELDS[target])
    return metrics or compute_metrics(a, b), out.getvalue()


def review_record(row):
    data = json.loads(row["response"])
    order = json.loads(row["ordering"])
    return {
        "id": row["token"], "submitted_at": row["submitted_at"], "order": order,
        "reviewer": data["reviewer"], "notes": data["notes"],
        "ratings": dict(zip(order, data["ratings"])),
    }


def completed_reviews(store: Store, job_id: str) -> list[dict]:
    with store.connection() as db:
        rows = db.execute("""SELECT * FROM reviews WHERE job_id=? AND submitted_at IS NOT NULL
                             ORDER BY submitted_at DESC""", (job_id,))
        return [review_record(row) for row in rows]


def csv_bytes(rows) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    for row in rows:
        # Prevent spreadsheet software from executing user-supplied formulas.
        writer.writerow(["'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                         else v for v in row])
    return stream.getvalue().encode("utf-8-sig")


def archive(store: Store, job: Job):
    raw = {k: read_image(store, job, k) for k in job.result.images}
    reviews = completed_reviews(store, job.id)
    files = {k: f"images/{k}.png" for k in raw}
    stats = ["brightness", "contrast", "saturation", "edge_strength"]
    image_rows = [["job_id", "batch", "condition", "file", "sha256", "prompt", "seed", "steps",
                   "cfg", "scale", "seconds", "peak_bytes", *stats, "clip_cosine", "clip_delta",
                   "base_model", "model_id", "revision", "style", "adapter", "adapter_sha256",
                   "pipeline", "reference_strength", "reference_sha256", "redraw_steps", "effective_prompt", "prompt_enhanced"]]
    review_rows = [["job_id", "review_id", "reviewer", "submitted_at", "slot", "condition", "file",
                    *Ratings.model_fields, "notes", "image_style", "style_target"]]
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as output:
        for target, field in METRIC_FIELDS.items():
            if "baseline" not in raw or target not in raw:
                continue
            suffix = "" if target == "lora" else "_" + target
            metrics, png = comparison(store, job, raw, target)
            setattr(job.result, field, metrics)
            job.result.metric_version = job.result.metric_version or VERSION
            output.writestr(f"heatmap{suffix}.png", png)
            output.writestr(f"metrics{suffix}.csv", csv_bytes([
                ["job_id", "version", "metric", "baseline", "lora", "delta"],
                *[[job.id, job.result.metric_version, name, metrics["baseline"].get(name),
                   metrics["lora"].get(name), value] for name, value in metrics["delta"].items()],
            ]))
        for kind, data in raw.items():
            image = job.result.images[kind]
            output.writestr(files[kind], data)
            image.file = files[kind]
            p = job.params
            measurements = getattr(job.result, METRIC_FIELDS.get(kind, "metrics"))
            attrs = (measurements or {}).get("baseline" if kind == "baseline" else "lora", {})
            prefix = kind + "_" if kind in ("ink", "background") else ""
            adapter = job.result.model.get(prefix + "lora") if kind != "baseline" else None
            digest = job.result.model.get(prefix + "lora_sha256") if kind != "baseline" else None
            ref = job.result.images.get("baseline")
            similarity = image.clip_cosine
            delta = None
            if ref and ref.clip_cosine is not None and similarity is not None:
                delta = similarity - ref.clip_cosine
            strength = image.scale if image.scale is not None else (p.lora_scale if kind == "lora" else 0)
            style = image_style(p.mode, p.style, kind)
            redraw = style in ("background", "ink") and p.reference_strength is not None
            effective = job.result.model.get(f"prompt_{kind}", p.prompt)
            image_rows.append([job.id, p.batch, kind, files[kind], image.sha256, p.prompt, p.seed, p.steps,
                               p.guidance_scale, strength, image.seconds, image.peak_cuda_allocated_bytes,
                               *[attrs.get(key) for key in stats], similarity, delta, p.base_model,
                               job.result.model.get("model_id"), job.result.model.get("revision"),
                               style, adapter, digest, "img2img" if redraw else "txt2img",
                               p.reference_strength if redraw else None, ref.sha256 if redraw else None,
                               int(p.steps * p.reference_strength) if redraw else None,
                               effective, effective != p.prompt])
        for review in reviews:
            for i, kind in enumerate(review["order"]):
                review_rows.append([job.id, review["id"], review["reviewer"], review["submitted_at"],
                                    "ABC"[i], kind, files[kind],
                                    *[review["ratings"][kind].get(key) for key in Ratings.model_fields], review["notes"],
                                    image_style(job.params.mode, job.params.style, kind), job.params.style])
        output.writestr("job.json", job.model_dump_json(indent=2))
        output.writestr("images.csv", csv_bytes(image_rows))
        output.writestr("reviews.csv", csv_bytes(review_rows))
        output.writestr("reviews.json", json.dumps(reviews, indent=2, ensure_ascii=False))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="studio-{job.id}.zip"'})


def evaluation_routes(store: Store) -> APIRouter:
    router = APIRouter()

    def completed(job_id: str) -> Job:
        job = store.get(job_id)
        if not job:
            raise HTTPException(404, "任务不存在")
        if job.status != "succeeded" or not job.result:
            raise HTTPException(409, "任务尚未成功完成")
        return job

    def session(token: str):
        with store.connection() as db:
            row = db.execute("SELECT * FROM reviews WHERE token=?", (token,)).fetchone()
        if row is None:
            raise HTTPException(404, "未找到盲评链接")
        return row

    @router.get("/jobs/{job_id}/heatmap")
    def heat(job_id: str, target: Literal["half", "lora", "ink", "background"] = "lora"):
        return Response(comparison(store, completed(job_id), target=target)[1], media_type="image/png")

    @router.get("/jobs/{job_id}/metrics")
    def metrics(job_id: str):
        job = completed(job_id)
        return {"version": job.result.metric_version or VERSION, "half_metrics": job.result.half_metrics,
                "ink_metrics": job.result.ink_metrics,
                "background_metrics": job.result.background_metrics,
                "metrics": job.result.metrics or comparison(store, job)[0]}

    @router.get("/jobs/{job_id}/reviews")
    def reviews(job_id: str):
        return completed_reviews(store, completed(job_id).id)

    @router.post("/jobs/{job_id}/blind", status_code=201)
    def begin(job_id: str):
        job = completed(job_id)
        order = list(job.result.images)
        secrets.SystemRandom().shuffle(order)
        token = uuid4().hex
        with store.connection() as db:
            inserted = db.execute("""INSERT INTO reviews(token,job_id,ordering,created_at)
                                     SELECT ?,id,?,? FROM jobs WHERE id=?""",
                                  (token, json.dumps(order), now(), job.id))
            if not inserted.rowcount:
                raise HTTPException(404, "Job not found")
        return {"token": token}

    @router.get("/blind/{token}")
    def view(token: str):
        row = session(token)
        job = completed(row["job_id"])
        n = len(json.loads(row["ordering"]))
        info = {"prompt": job.params.prompt, "images": [f"/blind/{token}/images/{i}" for i in range(n)]}
        # Every slot gets the same rubric. No condition, adapter or slot mapping is disclosed.
        if job.params.mode == "styles":
            info["rubric"] = "both"
        elif job.params.style == "ink":
            info["rubric"] = "ink"
        if row["submitted_at"]:
            info.update(job_id=job.id, review=review_record(row))
            if job.params.mode == "styles":
                info["ink_scale"] = job.params.ink_scale
            elif job.params.mode == "ghibli_compare" or job.params.style == "background":
                info["rubric"] = "compare" if job.params.mode == "ghibli_compare" else "background"
                info["lora_scale"] = job.params.lora_scale
        return info

    @router.get("/blind/{token}/images/{index}")
    def blind_image(token: str, index: int):
        row = session(token)
        order = json.loads(row["ordering"])
        if not 0 <= index < len(order):
            raise HTTPException(404, "图片不存在")
        return Response(read_image(store, completed(row["job_id"]), order[index]),
                        media_type="image/png", headers={"Cache-Control": "no-store"})

    @router.post("/reviews", status_code=201)
    def submit(data: Submission):
        row = session(data.token)
        order = json.loads(row["ordering"])
        if len(data.ratings) != len(order):
            raise HTTPException(422, "请为每张图填写四个评分")
        job = completed(row["job_id"])
        if any((r.ink_style is not None) != (job.params.mode == "styles") for r in data.ratings):
            raise HTTPException(422, "多风格任务每张图均需独立填写两种风格分，其他任务只填一种")
        for kind in order:
            read_image(store, job, kind)
        with store.connection() as db:
            changed = db.execute("""UPDATE reviews SET submitted_at=?, response=?
                                  WHERE token=? AND submitted_at IS NULL""",
                                 (now(), data.model_dump_json(exclude={"token"}, exclude_none=True), data.token))
            if not changed.rowcount:
                raise HTTPException(409, "此链接已提交，请新建盲评")
        return view(data.token)

    @router.get("/experiments/{job_id}/export")
    def export(job_id: str):
        return archive(store, completed(job_id))

    return router
