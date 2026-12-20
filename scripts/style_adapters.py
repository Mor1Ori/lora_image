"""Pinned third-party adapters and shared condition labels. No torch imports."""
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
INK_REPO = "MusePublic/405_lora_SD_1_5"
INK_REV = "5672810f47bfaf9740f919ab21541777b62c1942"
INK_SHA = "3fd52c707c31b9af2207f697d9dd26b400683d011914471814bb33645f518f07"
INK_SIZE = 151140748
INK_FILE = ROOT / "artifacts/lora_ink_moxin" / "1778.safetensors"
BG_REPO = "MusePublic/75_lora_SD_1_5"
BG_REV = "b06ae6466edcfb32e9b374fff934702393594bbb"
BG_SHA = "58549cc3d34f8ad1092120bff02a8c66b374a9ac31eb2c30b247c8c72f11b019"
BG_SIZE = 151109448
BG_FILE = ROOT / "artifacts/lora_ghibli_background" / "516.safetensors"
Style = Literal["ghibli", "ink", "background"]
COMPARISONS = {"styles": "ink", "ghibli_compare": "background"}


def background_available():
    return BG_FILE.is_file() and BG_FILE.stat().st_size == BG_SIZE


def ink_available():
    return INK_FILE.is_file() and INK_FILE.stat().st_size == INK_SIZE


STYLE_PREFIXES = {
    "background": "Studio Ghibli style, hand-painted anime background,\nwatercolor illustration, soft cel shading",
    "ink": "Traditional Chinese ink wash painting,\nexpressive brush strokes,\nink diffusion, negative space, oriental landscape",
}

# Reproduce historical jobs with their original templates.
STYLE_PREFIXES_V1 = {
    "background": "Studio Ghibli style, hand-painted 2D anime background, watercolor and gouache, soft cel shading",
    "ink": "traditional Chinese ink wash painting, expressive brush strokes, ink diffusion, rice paper texture, negative space",
}


def style_prompt(prompt: str, style: str, policy: str = "style_v2") -> str:
    prefixes = STYLE_PREFIXES_V1 if policy == "style_v1" else STYLE_PREFIXES
    prefix = prefixes["ink" if style == "ink" else "background"]
    if prompt.casefold().startswith(prefix.casefold()):
        return prompt
    return f"{prefix}, {prompt}"


def conditions(mode: str) -> tuple[str, ...]:
    if mode in COMPARISONS:
        return "baseline", "lora", COMPARISONS[mode]
    return {"pair": ("baseline", "lora"), "triplet": ("baseline", "half", "lora")}.get(mode, (mode,))


def image_style(mode: str, style: str, kind: str) -> str:
    if kind == "baseline":
        return "none"
    if mode in COMPARISONS:
        return "ghibli" if kind == "lora" else COMPARISONS[mode]
    return style
