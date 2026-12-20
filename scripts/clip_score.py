"""Offline CLIP cosine. No GPU use or logit temperature scaling."""

import hashlib
import os
from importlib.metadata import version

from scripts.verify_clip_offline import DIR, MODEL, REV, SHA256


class ClipScorer:
    def __init__(self):
        os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import CLIPModel, CLIPProcessor

        digest = hashlib.sha256()
        with (DIR / "model.safetensors").open("rb") as stream:
            for part in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(part)
        if digest.hexdigest() != SHA256:
            raise RuntimeError("CLIP checksum mismatch")
        self.processor = CLIPProcessor.from_pretrained(DIR, local_files_only=True)
        self.model = CLIPModel.from_pretrained(DIR, local_files_only=True, use_safetensors=True).eval()
        self.max_tokens = self.model.config.text_config.max_position_embeddings
        self.meta = {
            "model": MODEL,
            "revision": REV,
            "sha256": SHA256,
            "device": "cpu",
            "metric": "clip-cosine-v1",
            "transformers": version("transformers"),
            "preprocessor_sha256": hashlib.sha256(
                (DIR / "preprocessor_config.json").read_bytes()
            ).hexdigest(),
            "max_tokens": self.max_tokens,
        }
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def score(self, prompt, images):
        import torch

        inputs = self.processor.tokenizer(
            [prompt], return_tensors="pt", truncation=True, max_length=self.max_tokens
        )
        inputs.update(self.processor.image_processor(images=list(images.values()), return_tensors="pt"))
        with torch.no_grad():
            outputs = self.model(**inputs)
            scores = torch.nn.functional.cosine_similarity(outputs.image_embeds, outputs.text_embeds, dim=-1)
        if not torch.isfinite(scores).all() or len(scores) != len(images):
            raise RuntimeError("Invalid CLIP output")
        return dict(zip(images, scores.tolist()))
