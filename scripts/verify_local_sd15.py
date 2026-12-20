#!/usr/bin/env python3
"""Validate the retained SD1.5 LoRA locally with paired, offline inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time
import traceback

if __package__:
    from .sd15_engine import ROOT as PROJECT_ROOT, SD15Engine, file_hash, pixel_difference, write_json
else:
    from sd15_engine import ROOT as PROJECT_ROOT, SD15Engine, file_hash, pixel_difference, write_json

from PIL import Image, ImageDraw, ImageFont
import torch

DEFAULT_PROMPTS = [
    "an old stone bridge over clear water, storybook animation look, gentle colors",
    "a cozy riverside town at sunset, hand-drawn animation style, warm light",
    "a quiet bedroom with morning sunlight, watercolor anime style, detailed scene",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "artifacts/hf_cache/local_models/sd15_fp16")
    parser.add_argument("--lora-dir", type=Path, default=PROJECT_ROOT / "artifacts/lora_image_ghibli_r8_s400")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts/local_sd15_validation")
    parser.add_argument("--prompt", action="append", help="Repeat for multiple prompts; otherwise use three fixed scenes")
    parser.add_argument("--max-prompts", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--negative-prompt", default="low quality, blurry, distorted, watermark, text")
    parser.add_argument("--offload", choices=["model", "sequential"], default="model")
    return parser.parse_args()


def save_pair(baseline: Image.Image, styled: Image.Image, path: Path, seed: int, difference: float) -> None:
    width, height = baseline.size
    canvas = Image.new("RGB", (width * 2, height + 86), "#F8FAFC")
    canvas.paste(baseline.convert("RGB"), (0, 42))
    canvas.paste(styled.convert("RGB"), (width, 42))
    draw = ImageDraw.Draw(canvas)
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = ImageFont.truetype(str(font_path), 20) if font_path.exists() else ImageFont.load_default()
    draw.text((16, 10), "Baseline (LoRA disabled)", fill="#334155", font=font)
    draw.text((width + 16, 10), "SD1.5 + LoRA (rank 8, 400 steps)", fill="#0F766E", font=font)
    draw.text((16, height + 54), f"Paired seed: {seed}    Mean absolute pixel difference: {difference:.6f}", fill="#475569", font=font)
    canvas.save(path)


def run_validation(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this environment; use the lora_video Conda Python.")
    if args.max_prompts < 1 or args.steps < 1:
        raise SystemExit("max-prompts and steps must be positive")
    if min(args.width, args.height) < 64 or args.width % 8 or args.height % 8:
        raise SystemExit("Image dimensions must be multiples of eight and at least 64")
    prompts = (args.prompt or DEFAULT_PROMPTS)[:args.max_prompts]
    model_dir, lora_dir, output = args.model_dir.resolve(), args.lora_dir.resolve(), args.output_dir.resolve()
    model_manifest = json.loads((model_dir / "download_manifest.json").read_text(encoding="utf-8"))
    weight = lora_dir / "pytorch_lora_weights.safetensors"
    if not weight.is_file():
        raise SystemExit(f"Missing LoRA weights: {weight}")
    output.mkdir(parents=True, exist_ok=True)
    for name in ["baseline", "lora", "pairs"]:
        (output / name).mkdir(exist_ok=True)
    manifest_path = output / "validation_manifest.json"
    report = {
        "status": "loading", "started_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "New local inference verification using the retained early r8/512/400 LoRA; not a recreation of the thesis main runs",
        "model": {"id": model_manifest["model_id"], "revision": model_manifest["revision"], "local_dir": str(model_dir), "variant": "fp16"},
        "lora": {"directory": str(lora_dir), "sha256": file_hash(weight), "adapter_name": "style", "scale": 1.0},
        "environment": {"python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
            "packages": {name: version(name) for name in ["torch", "diffusers", "transformers", "peft", "accelerate", "safetensors", "huggingface-hub", "numpy", "Pillow"]}},
        "hardware": {"gpu": torch.cuda.get_device_name(0), "total_vram_bytes": torch.cuda.get_device_properties(0).total_memory},
        "settings": {"steps": args.steps, "width": args.width, "height": args.height,
            "guidance_scale": args.guidance_scale, "negative_prompt": args.negative_prompt,
            "seed_base": args.seed, "generator": "cpu", "offload": args.offload,
            "batch_size": 1, "dtype": "float16", "local_files_only": True},
        "results": [],
    }
    write_json(manifest_path, report)
    started = time.perf_counter()
    try:
        print(f"GPU: {torch.cuda.get_device_name(0)}\nLoading pinned local fp16 model...", flush=True)
        engine = SD15Engine(model_dir, lora_dir, args.offload)
        pipe = engine.pipe
        report["lora"]["loaded_layers"] = engine.metadata["loaded_layers"]
        print(f"Loaded LoRA into {engine.metadata['loaded_layers']} attention projection layers.", flush=True)
        report["model"]["scheduler"] = pipe.scheduler.__class__.__name__
        report["model"]["scheduler_config"] = dict(pipe.scheduler.config)
        report["model"]["attention_processor"] = next(iter(pipe.unet.attn_processors.values())).__class__.__name__
        report["model_load_seconds"] = time.perf_counter() - started
        report["status"] = "running"
        write_json(manifest_path, report)
        comparison_records = []
        for index, prompt in enumerate(prompts):
            seed = args.seed + index

            def progress(kind, done, total):
                if done == 0:
                    print(f"[{index + 1}/{len(prompts)}] {kind}, seed={seed}, prompt={prompt}", flush=True)
                elif done == 1 or done % 5 == 0 or done == total:
                    print(f"  {kind}: {done}/{total} denoising steps", flush=True)

            images = engine.generate(
                prompt=prompt, negative_prompt=args.negative_prompt, seed=seed,
                steps=args.steps, guidance_scale=args.guidance_scale, width=args.width,
                height=args.height, progress=progress,
            )
            outputs = {}
            for mode, generated in images.items():
                filename = f"{mode}/prompt_{index:02d}.png"
                generated.image.save(output / filename)
                outputs[mode] = {"image": filename, **generated.metrics}
                print(f"  saved {filename}; {generated.metrics['seconds']:.2f}s", flush=True)
            difference = pixel_difference(images["baseline"], images["lora"])
            pair_path = f"pairs/prompt_{index:02d}.png"
            save_pair(images["baseline"].image, images["lora"].image, output / pair_path, seed, difference)
            record = {"idx": index, "prompt": prompt, "seed": seed,
                "baseline": outputs["baseline"], "lora": outputs["lora"], "pair_image": pair_path,
                "mean_abs_pixel_diff": difference, "adapter_changes_output": bool(difference > 0)}
            report["results"].append(record)
            comparison_records.append({"idx": index, "prompt": prompt, "seed": seed,
                "baseline_image": str(output / outputs["baseline"]["image"]),
                "lora_image": str(output / outputs["lora"]["image"])})
            write_json(manifest_path, report)
            write_json(output / "comparison_manifest.json", comparison_records)
        report["status"] = "complete"
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        report["total_seconds"] = time.perf_counter() - started
        report["validation_passed"] = all(record["adapter_changes_output"] for record in report["results"])
        write_json(manifest_path, report)
        if not report["validation_passed"]:
            raise RuntimeError("LoRA did not change the output in one or more pairs")
        print(f"Local validation passed. Results: {output}", flush=True)
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        write_json(manifest_path, report)
        traceback.print_exc()
        raise


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "validation_manifest.json"
    # Invalidate a previous result before any model/GPU preflight can fail.
    write_json(manifest, {"status": "preflight", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        run_validation(args)
    except BaseException as error:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        write_json(manifest, record)
        raise


if __name__ == "__main__":
    main()
