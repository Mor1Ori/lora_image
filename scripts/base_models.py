"""Local, pinned image models. No torch or network access in the API process."""
from pathlib import Path
from typing import Literal

BaseModelId = Literal["sd15", "counterfeit25", "storybook"]
StoredBaseModelId = BaseModelId | Literal["rv51"]
ROOT = Path(__file__).resolve().parents[1] / "artifacts/hf_cache/local_models"
SD15 = ROOT / "sd15_fp16"
LABELS = {"sd15": "Stable Diffusion 1.5", "counterfeit25": "Counterfeit V2.5", "storybook": "StorybookRedmond"}
EXTRA = {
    "counterfeit25": {
        "model_id": "AI-ModelScope/Counterfeit-V2.5",
        "revision": "6facbbfe9661ffc3301279ee11993edf02ec0295",
        "file": "Counterfeit-V2.5_fp16.safetensors",
        "size": 2132626071,
        "sha256": "71e703a0fca0e284dd9868bca3ce63c64084db1f0d68835f0a31e1f4e5b7cca6",
    },
    "storybook": {
        "model_id": "Yntec/StorybookRedmond",
        "revision": "8e33b1cc63f198e1c6d375a79a9474f81832fd75",
        "file": "StorybookRedmond.safetensors",
        "size": 2132650998,
        "sha256": "470a251a435495ccabc45aa16eaaca4c4d3ed3c64674a2d093817ed39d4110bd",
    },
}


def checkpoint(key: str) -> Path:
    return ROOT / key / EXTRA[key]["file"]


def available(key: str) -> bool:
    if not all((SD15 / f).is_file() for f in (
        "download_manifest.json", "model_index.json", "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors", "text_encoder/model.fp16.safetensors",
    )):
        return False
    if key == "sd15":
        return True
    if key not in EXTRA:
        return False
    path = checkpoint(key)
    return path.is_file() and path.stat().st_size == EXTRA[key]["size"]
