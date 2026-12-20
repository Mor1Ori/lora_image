"""Image comparisons on 0..1 sRGB arrays, without plotting or GPU dependencies."""
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image

VERSION = "rgb-delta-v1"


def load_rgb(path: Path | BinaryIO) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def compute_metrics(base: np.ndarray, lora: np.ndarray) -> dict[str, dict[str, float]]:
    def stats(arr: np.ndarray) -> dict[str, float]:
        gray = arr.mean(axis=2)
        maxc = arr.max(axis=2)
        minc = arr.min(axis=2)
        sat = np.where(maxc > 0, (maxc - minc) / np.maximum(maxc, 1e-6), 0.0)
        gy, gx = np.gradient(gray)
        return {
            "brightness": float(arr.mean()),
            "contrast": float(gray.std()),
            "saturation": float(sat.mean()),
            "edge_strength": float(np.mean(np.sqrt(gx * gx + gy * gy))),
        }

    base_stats = stats(base)
    lora_stats = stats(lora)
    delta = {k: lora_stats[k] - base_stats[k] for k in base_stats}
    delta["mean_abs_pixel_diff"] = float(np.mean(np.abs(lora - base)))
    return {"baseline": base_stats, "lora": lora_stats, "delta": delta}


def heatmap(base: np.ndarray, lora: np.ndarray) -> Image.Image:
    # A fixed scale across jobs, with square-root contrast for small changes.
    diff = np.sqrt(np.abs(lora - base).mean(axis=2).clip(0, 1))
    colors = np.array([[17, 24, 53], [75, 43, 124], [178, 57, 105],
                       [247, 133, 68], [255, 241, 162]])
    stops = np.linspace(0, 1, len(colors))
    rgb = np.stack([np.interp(diff, stops, channel) for channel in colors.T], axis=2)
    return Image.fromarray(rgb.round().astype(np.uint8))
