"""Offline SD 1.x engine. Use from one thread in one GPU process."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "artifacts/hf_cache/local_models/sd15_fp16"
LORA_DIR = ROOT / "artifacts/lora_image_ghibli_r8_s400"
os.environ.setdefault("HF_HOME", str(ROOT / "artifacts/hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
from PIL import Image
import torch
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline

Progress = Callable[[str, int, int], None]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def write_json(path: Path, payload: dict | list) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def image_stats(image: Image.Image) -> dict:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return {
        "width": image.width, "height": image.height,
        "mean": float(arr.mean()), "std": float(arr.std()),
        "min": float(arr.min()), "max": float(arr.max()),
        "nonconstant": bool(arr.std() > 0.001),
        "not_all_black": bool(arr.max() > 0.01),
    }


@dataclass
class Generated:
    image: Image.Image
    metrics: dict


def pixel_difference(baseline: Generated, lora: Generated) -> float:
    a = np.asarray(baseline.image, dtype=np.float32)
    b = np.asarray(lora.image, dtype=np.float32)
    return float(np.abs(a - b).mean() / 255.0)


def load_checkpoint(pipe: StableDiffusionPipeline, key: str) -> dict:
    """Reuse the local SD1 graph, tokenizer and scheduler; replace learned weights before LoRA."""
    from diffusers.pipelines.stable_diffusion.convert_from_ckpt import (
        convert_ldm_unet_checkpoint, convert_ldm_vae_checkpoint,
    )
    from safetensors.torch import load_file
    from scripts.base_models import EXTRA, checkpoint

    spec = EXTRA[key]
    path = checkpoint(key)
    if file_hash(path) != spec["sha256"]:
        raise RuntimeError(f"Checkpoint checksum mismatch: {key}")
    weights = load_file(str(path), device="cpu")
    unet = convert_ldm_unet_checkpoint(weights, pipe.unet.config)
    pipe.unet.load_state_dict(unet, strict=True)
    prefix = "cond_stage_model.transformer."
    text = {name[len(prefix):]: tensor for name, tensor in weights.items() if name.startswith(prefix)}
    # Recent CLIP versions regenerate this non-persistent buffer.
    if "text_model.embeddings.position_ids" not in pipe.text_encoder.state_dict():
        text.pop("text_model.embeddings.position_ids", None)
    pipe.text_encoder.load_state_dict(text, strict=True)
    vae = convert_ldm_vae_checkpoint(weights, pipe.vae.config)
    pipe.vae.load_state_dict(vae, strict=True)
    return {"model_id": spec["model_id"], "revision": spec["revision"],
            "checkpoint_sha256": spec["sha256"], "source": "ModelScope",
            "vae": "checkpoint"}


class SD15Engine:
    def __init__(self, model_dir: Path = MODEL_DIR, lora_dir: Path = LORA_DIR, offload: str = "model",
                 *, base_model: str = "sd15", style: str = "ghibli"):
        self.base_model = base_model
        self.style = style
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use the lora_video Python environment with an NVIDIA GPU.")
        manifest = json.loads((model_dir / "download_manifest.json").read_text(encoding="utf-8"))
        weight = lora_dir / "pytorch_lora_weights.safetensors"
        if style in ("ink", "background"):
            from scripts.style_adapters import (BG_FILE, BG_REPO, BG_REV, BG_SHA,
                                                INK_FILE, INK_REPO, INK_REV, INK_SHA)
            weight, repo, rev, expected = (
                (BG_FILE, BG_REPO, BG_REV, BG_SHA) if style == "background"
                else (INK_FILE, INK_REPO, INK_REV, INK_SHA)
            )
        elif style != "ghibli":
            raise ValueError("Unsupported LoRA style")
        self.metadata = {
            "model_id": manifest["model_id"], "revision": manifest["revision"],
            "lora": weight.parent.name, "lora_sha256": file_hash(weight),
            "gpu": torch.cuda.get_device_name(0), "dtype": "float16", "offload": offload,
            "generator": "cpu", "torch": version("torch"), "diffusers": version("diffusers"),
            "peft": version("peft"), "accelerate": version("accelerate"),
        }
        if style != "ghibli":
            if self.metadata["lora_sha256"] != expected:
                raise RuntimeError(f"{style} LoRA SHA-256 mismatch")
            self.metadata.update(lora=repo, lora_revision=rev)
        pipe = StableDiffusionPipeline.from_pretrained(
            str(model_dir), torch_dtype=torch.float16, variant="fp16",
            use_safetensors=True, local_files_only=True,
            safety_checker=None, requires_safety_checker=False,
        )
        if base_model != "sd15":
            self.metadata["sd15_revision"] = manifest["revision"]
            self.metadata.update(load_checkpoint(pipe, base_model))
        pipe.load_lora_weights(str(weight.parent), weight_name=weight.name, adapter_name="style", local_files_only=True)
        layers = sum(1 for m in pipe.unet.modules() if hasattr(m, "lora_A") and "style" in m.lora_A)
        if not layers:
            raise RuntimeError("No LoRA adapter layers were loaded")
        self.metadata.update(loaded_layers=layers, scheduler=type(pipe.scheduler).__name__)
        if style != "ghibli":
            text_layers = sum(1 for m in pipe.text_encoder.modules() if hasattr(m, "lora_A") and "style" in m.lora_A)
            if (layers, text_layers) != (192, 72):
                raise RuntimeError(f"Incomplete {style} LoRA: {layers} U-Net / {text_layers} text layers")
            self.metadata.update(text_layers=text_layers)
        if offload == "model":
            pipe.enable_model_cpu_offload()
        elif offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        else:
            raise ValueError(f"Unknown offload mode: {offload}")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def generate(
        self, *, prompt: str, negative_prompt: str, seed: int, steps: int, guidance_scale: float,
        mode: str = "pair", lora_scale: float = 1.0, width: int = 512, height: int = 512,
        lora_prompt: str | None = None,
        reference_strength: float | None = None, reference_image: Image.Image | None = None,
        progress: Progress | None = None,
    ) -> dict[str, Generated]:
        if mode not in ("baseline", "lora", "pair", "triplet"):
            raise ValueError("Unsupported generation mode")
        outputs = {}
        kinds = {"pair": ("baseline", "lora"), "triplet": ("baseline", "half", "lora")}
        for kind in kinds.get(mode, (mode,)):
            scale = {"baseline": 0.0, "half": 0.5}.get(kind, lora_scale)
            if kind == "baseline":
                self.pipe.disable_lora()
            else:
                self.pipe.enable_lora()
                # Set explicitly on every call, including after a half-strength job.
                self.pipe.set_adapters(["style"], adapter_weights=[scale])

            redraw = reference_strength is not None and kind != "baseline"
            pipeline = self.pipe
            inputs = {"width": width, "height": height}
            if redraw:
                ref = reference_image if reference_image is not None else outputs["baseline"].image
                # Share the loaded weights and CPU offload hooks. Never encode a prior stylized result.
                pipeline = StableDiffusionImg2ImgPipeline(**self.pipe.components, requires_safety_checker=False)
                pipeline.set_progress_bar_config(disable=True)
                inputs = {"image": ref, "strength": reference_strength}

            def on_step_end(pipeline, step, timestep, kwargs):
                if progress:
                    total = len(pipeline.scheduler.timesteps)
                    if redraw:
                        total -= (steps - int(steps * reference_strength)) * pipeline.scheduler.order
                    progress(kind, step + 1, total)
                return kwargs

            if progress:
                progress(kind, 0, steps)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            # no_grad keeps offloaded PEFT parameters usable after re-enabling LoRA.
            with torch.no_grad():
                image = pipeline(
                    prompt=prompt if kind == "baseline" else (lora_prompt or prompt),
                    negative_prompt=negative_prompt,
                    num_inference_steps=steps, guidance_scale=guidance_scale,
                    **inputs,
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                    callback_on_step_end=on_step_end,
                ).images[0]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if redraw:
                self.pipe.maybe_free_model_hooks()
            stats = image_stats(image)
            if not stats["nonconstant"] or not stats["not_all_black"]:
                raise RuntimeError(f"Degenerate generated image: {kind}")
            outputs[kind] = Generated(image, {
                "scale": scale,
                "seconds": elapsed, "stats": stats,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            })
        return outputs
