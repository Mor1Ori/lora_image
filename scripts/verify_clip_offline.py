"""Preflight the CLIP image and text encoders locally. No task scores are written."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "artifacts/hf_cache/local_models/clip_b32"
MODEL = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
REV = "1a25a446712ba5ee05982a381eed697ef9b435cf"
SHA256 = "74813fbcdc750f235c9784c367ca1394d2a5c25eb0aac92761752ac239db7cff"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Only download the pinned files")
    args = parser.parse_args()
    if args.prepare:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REV, local_dir=DIR, allow_patterns=[
            "model.safetensors", "config.json", "preprocessor_config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"])
        return

    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from PIL import Image
    import torch
    from transformers import CLIPModel, CLIPProcessor
    digest = hashlib.sha256()
    with (DIR / "model.safetensors").open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise RuntimeError("CLIP weights do not match the pinned revision")
    processor = CLIPProcessor.from_pretrained(DIR, local_files_only=True)
    model = CLIPModel.from_pretrained(DIR, local_files_only=True, use_safetensors=True).eval()
    with Image.open(ROOT / "artifacts/local_sd15_validation/baseline/prompt_00.png") as image:
        inputs = processor(images=image.convert("RGB"), text=["a stone bridge over water"], return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**inputs)
    for vec in [outputs.image_embeds, outputs.text_embeds]:
        if vec.shape != (1, 512) or not torch.isfinite(vec).all() or vec.norm() < 0.99:
            raise RuntimeError("Invalid CLIP embedding")
    report = dict(model=MODEL, revision=REV, sha256=SHA256, offline=True,
                  image_shape=list(outputs.image_embeds.shape), text_shape=list(outputs.text_embeds.shape),
                  device=str(outputs.image_embeds.device))
    out = ROOT / "artifacts/backend_checks/clip_preflight.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
